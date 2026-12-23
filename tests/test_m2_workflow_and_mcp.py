"""Tests for M1 multi-step workflow / overwrite safety and M2 MCP Server MVP.

Compatible with both ``unittest`` and ``pytest``.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from matcalc_m1 import (
    SlurmConfig,
    VaspInputConfig,
    generate_slurm_script,
    generate_vasp_inputs,
    prepare_calculation,
    prepare_next_step,
    read_structure,
)
from mcp_server import (
    call_tool,
    list_tools,
    main as mcp_main,
)
from tests.test_m1_smoke import SAMPLE_OUTCAR, SAMPLE_POSCAR, SAMPLE_VASPRUN_XML

RELAXED_CONTCAR = """FeCoO2 relaxed cell
1.0
  4.0500000000  0.0000000000  0.0000000000
  0.0000000000  4.0500000000  0.0000000000
  0.0000000000  0.0000000000  15.2000000000
Fe Co O
1 1 2
Direct
  0.0000000000  0.0000000000  0.5010000000
  0.5000000000  0.5000000000  0.4990000000
  0.5000000000  0.0000000000  0.5520000000
  0.0000000000  0.5000000000  0.4480000000
"""


class TestM1OverwriteProtection(unittest.TestCase):
    def test_generate_vasp_inputs_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            poscar_in = tmp_dir / "POSCAR"
            poscar_in.write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            structure = read_structure(poscar_in)

            out_dir = tmp_dir / "calc"
            out_dir.mkdir()
            existing_incar = out_dir / "INCAR"
            existing_incar.write_text("# sentinel\n", encoding="utf-8", newline="\n")

            with self.assertRaises(FileExistsError) as ctx:
                generate_vasp_inputs(structure, out_dir, overwrite=False)
            self.assertIn("INCAR", str(ctx.exception))
            # Atomic pre-check: POSCAR must NOT have been written before failure
            self.assertFalse((out_dir / "POSCAR").exists())
            self.assertEqual(existing_incar.read_text(encoding="utf-8"), "# sentinel\n")

            generated = generate_vasp_inputs(structure, out_dir, overwrite=True)
            self.assertTrue(generated["POSCAR"].exists())
            self.assertIn("ENCUT", generated["INCAR"].read_text(encoding="utf-8"))

    def test_generate_slurm_script_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sub_path = Path(tmp) / "sub.sh"
            sub_path.write_text("#!/bin/bash\n# old\n", encoding="utf-8", newline="\n")

            with self.assertRaises(FileExistsError) as ctx:
                generate_slurm_script(SlurmConfig(job_name="new_job"), output_path=sub_path, overwrite=False)
            self.assertIn("sub.sh", str(ctx.exception))
            self.assertIn("# old", sub_path.read_text(encoding="utf-8"))

            generate_slurm_script(SlurmConfig(job_name="new_job"), output_path=sub_path, overwrite=True)
            content = sub_path.read_bytes()
            self.assertNotIn(b"\r\n", content)
            self.assertIn(b"#SBATCH -J new_job", content)

    def test_prepare_calculation_atomic_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            poscar_in = tmp_dir / "POSCAR"
            poscar_in.write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")

            out_dir = tmp_dir / "run_init"
            out_dir.mkdir()
            (out_dir / "sub.sh").write_text("#!/bin/bash\n", encoding="utf-8", newline="\n")

            with self.assertRaises(FileExistsError) as ctx:
                prepare_calculation(poscar_in, out_dir, overwrite=False)
            self.assertIn("sub.sh", str(ctx.exception))
            # Ensure VASP inputs were NOT partially created when sub.sh conflicted
            self.assertFalse((out_dir / "POSCAR").exists())

            generated = prepare_calculation(poscar_in, out_dir, overwrite=True)
            for key in ("POSCAR", "INCAR", "KPOINTS", "POTCAR.spec", "sub.sh"):
                self.assertTrue(generated[key].exists())
                self.assertNotIn(b"\r\n", generated[key].read_bytes())


class TestM1PrepareNextStep(unittest.TestCase):
    def test_relax_to_scf_prefers_valid_contcar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            relax_dir = tmp_dir / "01_relax"
            scf_dir = tmp_dir / "02_scf"
            relax_dir.mkdir()

            (relax_dir / "POSCAR").write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            (relax_dir / "CONTCAR").write_text(RELAXED_CONTCAR, encoding="utf-8", newline="\n")

            result = prepare_next_step(relax_dir, scf_dir, next_step="relax -> scf")
            # Must be JSON serializable
            json.dumps(result)

            self.assertEqual(result["next_step"], "scf")
            self.assertFalse(result["used_fallback"])
            self.assertTrue(result["structure_source"].endswith("CONTCAR"))

            next_poscar = Path(result["files"]["POSCAR"]).read_text(encoding="utf-8")
            self.assertIn("4.0500000000", next_poscar)
            self.assertIn("FeCoO2 relaxed cell", next_poscar)

            for file_path in result["files"].values():
                self.assertNotIn(b"\r\n", Path(file_path).read_bytes())

            # Overwrite guard on prepare_next_step
            with self.assertRaises(FileExistsError):
                prepare_next_step(relax_dir, scf_dir, next_step="scf", overwrite=False)

            result_overwrite = prepare_next_step(relax_dir, scf_dir, next_step="scf", overwrite=True)
            self.assertEqual(result_overwrite["next_step"], "scf")

    def test_contcar_missing_empty_or_corrupt_falls_back_to_poscar(self) -> None:
        cases = [
            ("missing", None),
            ("empty", "   \n\n"),
            ("corrupt", "broken contcar\nnot-a-float\n"),
        ]
        for label, contcar_content in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    prev_dir = tmp_dir / "prev"
                    next_dir = tmp_dir / "next"
                    prev_dir.mkdir()
                    (prev_dir / "POSCAR").write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
                    if contcar_content is not None:
                        (prev_dir / "CONTCAR").write_text(contcar_content, encoding="utf-8", newline="\n")

                    result = prepare_next_step(prev_dir, next_dir, next_step="scf")
                    self.assertTrue(result["used_fallback"])
                    self.assertTrue(result["structure_source"].endswith("POSCAR"))
                    self.assertTrue(any("POSCAR" in note for note in result["notes"]))

    def test_scf_to_dos_defaults_overrides_and_chgcar_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scf_dir = tmp_dir / "02_scf"
            dos_dir_no_chg = tmp_dir / "03_dos_no_chg"
            dos_dir_with_chg = tmp_dir / "03_dos_with_chg"
            scf_dir.mkdir()
            (scf_dir / "CONTCAR").write_text(RELAXED_CONTCAR, encoding="utf-8", newline="\n")

            # Case 1: CHGCAR missing
            res_missing = prepare_next_step(scf_dir, dos_dir_no_chg, next_step="dos")
            self.assertFalse(res_missing["chgcar_ready"])
            self.assertTrue(any("CHGCAR" in note for note in res_missing["notes"]))

            incar_default = Path(res_missing["files"]["INCAR"]).read_text(encoding="utf-8")
            self.assertIn("ICHARG = 11", incar_default)
            self.assertIn("LORBIT = 11", incar_default)
            self.assertIn("NEDOS = 3001", incar_default)

            # Case 2: Non-empty CHGCAR present + user_incar_settings override
            (scf_dir / "CHGCAR").write_text("dummy charge density data\n", encoding="utf-8", newline="\n")
            res_ready = prepare_next_step(
                scf_dir,
                dos_dir_with_chg,
                next_step="scf -> dos",
                user_incar_settings={"NEDOS": 5001, "ISMEAR": 0, "SIGMA": 0.1},
            )
            self.assertTrue(res_ready["chgcar_ready"])
            self.assertTrue(any("cp " in note and "CHGCAR" in note for note in res_ready["notes"]))

            incar_custom = Path(res_ready["files"]["INCAR"]).read_text(encoding="utf-8")
            self.assertIn("ICHARG = 11", incar_custom)
            self.assertIn("LORBIT = 11", incar_custom)
            self.assertIn("NEDOS = 5001", incar_custom)
            self.assertIn("ISMEAR = 0", incar_custom)
            self.assertIn("SIGMA = 0.1", incar_custom)

            for file_path in res_ready["files"].values():
                self.assertNotIn(b"\r\n", Path(file_path).read_bytes())


class TestM2McpServerMVP(unittest.TestCase):
    def test_tool_registry_and_cli_self_check(self) -> None:
        tools = list_tools()
        names = [t["name"] for t in tools]
        self.assertEqual(
            names,
            [
                "prepare_vasp_step",
                "parse_vasp_calc",
                "plot_vasp_dos",
                "generate_slurm_pipeline",
                "propose_incar_patch",
                "compute_oer_overpotential",
            ],
        )
        for spec in tools:
            self.assertIn("description", spec)
            self.assertIn("input_schema", spec)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mcp_main(["--list-tools"])
        self.assertEqual(rc, 0)
        cli_payload = json.loads(buf.getvalue())
        self.assertEqual([t["name"] for t in cli_payload["tools"]], names)

        buf_check = io.StringIO()
        with redirect_stdout(buf_check):
            rc_check = mcp_main(["--check"])
        self.assertEqual(rc_check, 0)
        check_payload = json.loads(buf_check.getvalue())
        self.assertEqual(check_payload["tools"], names)

        with self.assertRaises(ValueError):
            call_tool("nonexistent_tool", {})

    def test_mcp_tools_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            poscar_in = tmp_dir / "POSCAR"
            poscar_in.write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")

            relax_dir = tmp_dir / "01_relax"
            dos_dir = tmp_dir / "02_dos"

            # 1. prepare_vasp_step (initial)
            init_res = call_tool(
                "prepare_vasp_step",
                {
                    "structure_path": str(poscar_in),
                    "output_dir": str(relax_dir),
                    "task": "relax",
                    "encut": 520,
                    "job_name": "mcp_relax",
                },
            )
            self.assertEqual(init_res["mode"], "initial")
            for fpath in init_res["files"].values():
                self.assertTrue(Path(fpath).exists())
                self.assertNotIn(b"\r\n", Path(fpath).read_bytes())

            # Simulate completed relax + CHGCAR
            (relax_dir / "CONTCAR").write_text(RELAXED_CONTCAR, encoding="utf-8", newline="\n")
            (relax_dir / "CHGCAR").write_text("charge density\n", encoding="utf-8", newline="\n")

            # 2. prepare_vasp_step (next step -> dos)
            next_res = call_tool(
                "prepare_vasp_step",
                {
                    "prev_dir": str(relax_dir),
                    "output_dir": str(dos_dir),
                    "next_step": "dos",
                    "user_incar_settings": {"NEDOS": 4001},
                },
            )
            self.assertEqual(next_res["mode"], "next_step")
            self.assertEqual(next_res["next_step"], "dos")
            self.assertFalse(next_res["used_fallback"])
            self.assertTrue(next_res["chgcar_ready"])
            self.assertIn("NEDOS = 4001", Path(next_res["files"]["INCAR"]).read_text(encoding="utf-8"))

            # Drop synthetic OUTCAR + vasprun.xml into dos_dir
            (dos_dir / "OUTCAR").write_text(SAMPLE_OUTCAR, encoding="utf-8", newline="\n")
            (dos_dir / "vasprun.xml").write_text(SAMPLE_VASPRUN_XML, encoding="utf-8", newline="\n")

            # 3. parse_vasp_calc
            parsed_json = tmp_dir / "parsed.json"
            parse_res = call_tool(
                "parse_vasp_calc",
                {
                    "target_path": str(dos_dir),
                    "use_pymatgen": False,
                    "output_json": str(parsed_json),
                },
            )
            self.assertEqual(parse_res["target_type"], "directory")
            self.assertTrue(parse_res["outcar"]["converged_ionic"])
            self.assertAlmostEqual(parse_res["dos"]["efermi_ev"], 2.0, places=4)
            self.assertTrue(parsed_json.exists())
            self.assertNotIn(b"\r\n", parsed_json.read_bytes())

            # 4. plot_vasp_dos (from parsed JSON with d-band center enabled)
            out_png = tmp_dir / "mcp_dos.png"
            plot_res = call_tool(
                "plot_vasp_dos",
                {
                    "source_path": str(parsed_json),
                    "output_path": str(out_png),
                    "elements": ["Fe", "O"],
                    "orbital": "d",
                    "xlim": [-4.0, 2.5],
                    "sigma": 0.1,
                    "show_d_band_center": True,
                    "d_band_element": "Fe",
                    "title": "MCP DOS Test",
                    "use_pymatgen": False,
                },
            )
            self.assertTrue(out_png.exists())
            self.assertTrue(out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertAlmostEqual(plot_res["efermi_ev"], 2.0, places=4)
            self.assertEqual(plot_res["d_band_element"], "Fe")
            self.assertIsNotNone(plot_res["d_band_center_ev"])


if __name__ == "__main__":
    unittest.main()
