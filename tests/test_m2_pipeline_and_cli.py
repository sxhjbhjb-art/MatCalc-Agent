"""Tests for CLI `prepare --overwrite`, `next-step`, `pipeline`, `run_all.sh`, and M3 error diagnostics.

Compatible with both ``unittest`` and ``pytest``.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from matcalc_m1 import (
    PipelineConfig,
    diagnose_vasp_errors,
    generate_run_all_script,
    parse_outcar,
)
from matcalc_m1.cli import main as cli_main
from mcp_server import call_tool, list_tools
from tests.test_m1_smoke import SAMPLE_OUTCAR, SAMPLE_POSCAR
from tests.test_m2_workflow_and_mcp import RELAXED_CONTCAR

ALL_SIX_FINGERPRINTS = [
    "ZBRENT",
    "EDDDAV",
    "Sub-Space-Matrix",
    "BRMIX",
    "SGRCON",
    "TOO FEW BANDS",
]


class TestCliPrepareNextStepAndPipeline(unittest.TestCase):
    def test_cli_prepare_overwrite_guard_and_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            poscar_in = tmp_dir / "POSCAR"
            poscar_in.write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            calc_dir = tmp_dir / "01_relax"

            out1 = io.StringIO()
            with redirect_stdout(out1):
                rc1 = cli_main(["prepare", "-s", str(poscar_in), "-o", str(calc_dir), "--task", "relax"])
            self.assertEqual(rc1, 0)

            # Second run without --overwrite must fail with non-zero exit code and stderr message
            err2 = io.StringIO()
            with redirect_stderr(err2):
                rc2 = cli_main(["prepare", "-s", str(poscar_in), "-o", str(calc_dir), "--task", "relax"])
            self.assertNotEqual(rc2, 0)
            self.assertIn("overwrite", err2.getvalue().lower())

            # With --overwrite it must succeed
            out3 = io.StringIO()
            with redirect_stdout(out3):
                rc3 = cli_main(
                    ["prepare", "-s", str(poscar_in), "-o", str(calc_dir), "--task", "scf", "--overwrite", "--json"]
                )
            self.assertEqual(rc3, 0)
            payload = json.loads(out3.getvalue())
            self.assertIn("INCAR", payload)
            self.assertIn("LCHARG = .TRUE.", Path(payload["INCAR"]).read_text(encoding="utf-8"))

    def test_cli_next_step_fallback_chgcar_and_incar_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            relax_dir = tmp_dir / "01_relax"
            scf_dir = tmp_dir / "02_scf"
            dos_dir = tmp_dir / "03_dos"
            relax_dir.mkdir()
            # Only POSCAR (CONTCAR missing -> used_fallback=True)
            (relax_dir / "POSCAR").write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")

            buf_scf = io.StringIO()
            with redirect_stdout(buf_scf):
                rc_scf = cli_main(
                    [
                        "next-step",
                        "--prev-dir",
                        str(relax_dir),
                        "-o",
                        str(scf_dir),
                        "--target-step",
                        "relax -> scf",
                    ]
                )
            self.assertEqual(rc_scf, 0)
            summary_txt = buf_scf.getvalue()
            self.assertIn("used_fallback: True", summary_txt)
            self.assertIn("structure_source:", summary_txt)

            # Prepare CONTCAR + CHGCAR in scf_dir and run next-step -> dos with custom INCAR overrides
            (scf_dir / "CONTCAR").write_text(RELAXED_CONTCAR, encoding="utf-8", newline="\n")
            (scf_dir / "CHGCAR").write_text("mock charge density\n", encoding="utf-8", newline="\n")

            buf_dos = io.StringIO()
            with redirect_stdout(buf_dos):
                rc_dos = cli_main(
                    [
                        "next-step",
                        "--prev-dir",
                        str(scf_dir),
                        "-o",
                        str(dos_dir),
                        "--next-step",
                        "dos",
                        "--incar",
                        "NEDOS=4001",
                        "--incar",
                        "ISMEAR=0",
                        "--incar-json",
                        '{"SIGMA": 0.08}',
                        "--json",
                    ]
                )
            self.assertEqual(rc_dos, 0)
            dos_res = json.loads(buf_dos.getvalue())
            self.assertFalse(dos_res["used_fallback"])
            self.assertTrue(dos_res["chgcar_ready"])
            incar_text = Path(dos_res["files"]["INCAR"]).read_text(encoding="utf-8")
            self.assertIn("NEDOS = 4001", incar_text)
            self.assertIn("ISMEAR = 0", incar_text)
            self.assertIn("SIGMA = 0.08", incar_text)
            self.assertIn("ICHARG = 11", incar_text)

    def test_pipeline_script_generation_shared_account_safety_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script_path = tmp_dir / "run_all.sh"

            # Direct API test
            rendered = generate_run_all_script(
                PipelineConfig(
                    relax_dir="01_relax",
                    scf_dir="02_scf",
                    dos_dir="03_dos",
                    poll_interval_s=15,
                    timeout_s=3600,
                    run_vaspkit=True,
                ),
                output_path=script_path,
                overwrite=False,
            )
            self.assertTrue(script_path.exists())
            raw_bytes = script_path.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)

            # Shared-account safety red lines
            self.assertIn('squeue -h -j "$job_id"', rendered)
            self.assertNotIn("squeue -u", rendered)
            self.assertIn("set -euo pipefail", rendered)
            self.assertIn("POTCAR.spec", rendered)
            self.assertIn("CONTCAR", rendered)
            self.assertIn("CHGCAR", rendered)
            self.assertIn("login nodes", rendered.lower())
            self.assertIn("RUN_VASPKIT=1", rendered)

            # Overwrite guard on API
            with self.assertRaises(FileExistsError):
                generate_run_all_script(output_path=script_path, overwrite=False)

            # CLI pipeline overwrite failure without --overwrite
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_fail = cli_main(["pipeline", "-o", str(script_path)])
            self.assertNotEqual(rc_fail, 0)
            self.assertIn("overwrite", err_buf.getvalue().lower())

            # CLI alias `run-all` with --overwrite succeeds
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_ok = cli_main(
                    [
                        "run-all",
                        "-o",
                        str(script_path),
                        "--poll-interval",
                        "20",
                        "--timeout",
                        "7200",
                        "--overwrite",
                        "--json",
                    ]
                )
            self.assertEqual(rc_ok, 0)
            meta = json.loads(out_buf.getvalue())
            self.assertEqual(meta["poll_interval_s"], 20)
            self.assertEqual(meta["timeout_s"], 7200)
            self.assertNotIn(b"\r\n", script_path.read_bytes())


class TestM3ErrorDiagnosticsSkeleton(unittest.TestCase):
    def test_diagnose_all_six_fingerprints_readonly(self) -> None:
        synthetic_errors = "\n".join(
            [
                "ZBRENT: fatal error in bracketing",
                "Error EDDDAV: Call to ZHEGV failed",
                "WARNING: Sub-Space-Matrix is not hermitian in DAV",
                "BRMIX: very serious problems",
                "SGRCON: symmetry detection failed",
                "WARNING: TOO FEW BANDS in calculation",
            ]
        )
        raw_outcar_text = SAMPLE_OUTCAR + "\n" + synthetic_errors + "\n"

        # 1. Raw text input
        diag_from_text = diagnose_vasp_errors(raw_outcar_text)
        self.assertEqual([d["fingerprint"] for d in diag_from_text], ALL_SIX_FINGERPRINTS)
        for item in diag_from_text:
            self.assertIn("severity", item)
            self.assertIsInstance(item["incars_suggestions"], dict)
            self.assertTrue(len(item["incars_suggestions"]) >= 1)
            self.assertIsInstance(item["rationale"], str)
            self.assertTrue(len(item["rationale"]) > 10)

        # 2. OutcarSummary & Path input + strict read-only verification
        with tempfile.TemporaryDirectory() as tmp:
            outcar_path = Path(tmp) / "OUTCAR"
            outcar_path.write_text(raw_outcar_text, encoding="utf-8", newline="\n")
            before_bytes = outcar_path.read_bytes()

            summary = parse_outcar(outcar_path)
            diag_from_summary = diagnose_vasp_errors(summary)
            diag_from_path = diagnose_vasp_errors(outcar_path)

            self.assertEqual([d["fingerprint"] for d in diag_from_summary], ALL_SIX_FINGERPRINTS)
            self.assertEqual([d["fingerprint"] for d in diag_from_path], ALL_SIX_FINGERPRINTS)
            # Confirm zero mutation on disk
            self.assertEqual(outcar_path.read_bytes(), before_bytes)
            self.assertEqual(list(Path(tmp).iterdir()), [outcar_path])


class TestMcpSlurmPipelineAndDiagnostics(unittest.TestCase):
    def test_mcp_generate_slurm_pipeline_and_parse_diagnostics(self) -> None:
        tool_names = [t["name"] for t in list_tools()]
        self.assertIn("generate_slurm_pipeline", tool_names)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            run_all = tmp_dir / "run_all.sh"
            res = call_tool(
                "generate_slurm_pipeline",
                {
                    "output_path": str(run_all),
                    "relax_dir": "step1_relax",
                    "scf_dir": "step2_scf",
                    "dos_dir": "step3_dos",
                    "poll_interval_s": 25,
                    "timeout_s": 10000,
                    "run_vaspkit": True,
                },
            )
            self.assertEqual(res["output_path"], str(run_all))
            self.assertTrue(run_all.exists())
            content = run_all.read_bytes()
            self.assertNotIn(b"\r\n", content)
            decoded = content.decode("utf-8")
            self.assertIn('squeue -h -j "$job_id"', decoded)
            self.assertNotIn("squeue -u", decoded)
            self.assertIn("step1_relax", decoded)

            # Verify parse_vasp_calc attaches read-only diagnostics when OUTCAR contains errors
            outcar_file = tmp_dir / "OUTCAR"
            outcar_file.write_text(
                SAMPLE_OUTCAR + "\nBRMIX: very serious problems\nSGRCON: error\n",
                encoding="utf-8",
                newline="\n",
            )
            parsed = call_tool("parse_vasp_calc", {"target_path": str(outcar_file)})
            self.assertIn("diagnostics", parsed)
            fps = [d["fingerprint"] for d in parsed["diagnostics"]]
            self.assertEqual(fps, ["BRMIX", "SGRCON"])


if __name__ == "__main__":
    unittest.main()
