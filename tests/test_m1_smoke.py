"""Smoke tests for MatCalc-Agent M1 (compatible with both `unittest` and `pytest`)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from matcalc_m1.cli import main as cli_main
from matcalc_m1.generator import (
    SlurmConfig,
    VaspInputConfig,
    compute_kmesh,
    prepare_calculation,
)
from matcalc_m1.parser import (
    parse_calculation_dir,
    parse_outcar,
    parse_vaspkit_dos,
    parse_vasprun,
)
from matcalc_m1.plotter import PlotConfig, compute_d_band_center, plot_dos

SAMPLE_POSCAR = """FeCoO2 test cell
1.0
  4.0000000000  0.0000000000  0.0000000000
  0.0000000000  4.0000000000  0.0000000000
  0.0000000000  0.0000000000  15.0000000000
Fe Co O
1 1 2
Direct
  0.0000000000  0.0000000000  0.5000000000
  0.5000000000  0.5000000000  0.5000000000
  0.5000000000  0.0000000000  0.5500000000
  0.0000000000  0.5000000000  0.4500000000
"""

SAMPLE_OUTCAR = """ vasp.6.3.2
 aborting loop because EDIFF is reached
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      7.50000         0.001000     -0.002000      0.003000
      2.00000      2.00000      7.50000        -0.004000      0.000000      0.003000
 -----------------------------------------------------------------------------------
 E-fermi :   2.1500     XC(G=0):  -5.1234
 number of electron      36.0000000 magnetization       4.2500000
  free  energy   TOTEN  =       -28.456789 eV
  energy  without entropy=      -28.450000  energy(sigma->0) =      -28.453395
 reached required accuracy - stopping structural energy minimisation
 General timing and accounting informations for this job:
                         Elapsed time (sec):      123.450
"""

SAMPLE_VASPRUN_XML = """<?xml version="1.0" encoding="ISO-8859-1"?>
<modeling>
  <atominfo>
    <array name="atoms">
      <set>
        <rc><c>Fe</c><c>1</c></rc>
        <rc><c>O</c><c>2</c></rc>
      </set>
    </array>
  </atominfo>
  <calculation>
    <dos>
      <i name="efermi">2.0000</i>
      <total>
        <array>
          <field>energy</field>
          <field>dos</field>
          <field>integrated</field>
          <set>
            <set comment="spin 1">
              <r> -2.0  0.10  0.10 </r>
              <r> -1.0  0.80  0.90 </r>
              <r>  0.0  2.40  3.30 </r>
              <r>  1.0  1.50  4.80 </r>
              <r>  2.0  0.90  5.70 </r>
              <r>  3.0  1.80  7.50 </r>
              <r>  4.0  0.40  7.90 </r>
            </set>
            <set comment="spin 2">
              <r> -2.0  0.05  0.05 </r>
              <r> -1.0  0.60  0.65 </r>
              <r>  0.0  1.90  2.55 </r>
              <r>  1.0  1.10  3.65 </r>
              <r>  2.0  0.70  4.35 </r>
              <r>  3.0  1.40  5.75 </r>
              <r>  4.0  0.30  6.05 </r>
            </set>
          </set>
        </array>
      </total>
      <partial>
        <array>
          <field>energy</field>
          <field>s</field>
          <field>py</field>
          <field>pz</field>
          <field>px</field>
          <field>dxy</field>
          <field>dz2</field>
          <set>
            <set comment="ion 1">
              <set comment="spin 1">
                <r> -2.0 0.01 0.01 0.01 0.01 0.03 0.03 </r>
                <r> -1.0 0.02 0.03 0.03 0.02 0.35 0.35 </r>
                <r>  0.0 0.05 0.05 0.05 0.05 1.10 1.10 </r>
                <r>  1.0 0.04 0.04 0.04 0.04 0.67 0.67 </r>
                <r>  2.0 0.02 0.02 0.02 0.02 0.41 0.41 </r>
                <r>  3.0 0.03 0.03 0.03 0.03 0.84 0.84 </r>
                <r>  4.0 0.01 0.01 0.01 0.01 0.18 0.18 </r>
              </set>
              <set comment="spin 2">
                <r> -2.0 0.01 0.01 0.01 0.01 0.01 0.01 </r>
                <r> -1.0 0.01 0.02 0.02 0.02 0.26 0.27 </r>
                <r>  0.0 0.03 0.03 0.03 0.03 0.89 0.89 </r>
                <r>  1.0 0.02 0.02 0.02 0.02 0.51 0.51 </r>
                <r>  2.0 0.01 0.01 0.01 0.01 0.33 0.33 </r>
                <r>  3.0 0.02 0.02 0.02 0.02 0.66 0.66 </r>
                <r>  4.0 0.01 0.01 0.01 0.01 0.13 0.13 </r>
              </set>
            </set>
            <set comment="ion 2">
              <set comment="spin 1">
                <r> -2.0 0.02 0.02 0.02 0.02 0.00 0.00 </r>
                <r> -1.0 0.05 0.20 0.20 0.20 0.00 0.00 </r>
                <r>  0.0 0.10 0.60 0.60 0.60 0.00 0.00 </r>
                <r>  1.0 0.05 0.30 0.30 0.30 0.00 0.00 </r>
                <r>  2.0 0.02 0.15 0.15 0.15 0.00 0.00 </r>
                <r>  3.0 0.04 0.30 0.30 0.30 0.00 0.00 </r>
                <r>  4.0 0.01 0.08 0.08 0.08 0.00 0.00 </r>
              </set>
              <set comment="spin 2">
                <r> -2.0 0.01 0.01 0.01 0.01 0.00 0.00 </r>
                <r> -1.0 0.04 0.15 0.15 0.15 0.00 0.00 </r>
                <r>  0.0 0.08 0.45 0.45 0.45 0.00 0.00 </r>
                <r>  1.0 0.04 0.25 0.25 0.25 0.00 0.00 </r>
                <r>  2.0 0.02 0.12 0.12 0.12 0.00 0.00 </r>
                <r>  3.0 0.03 0.22 0.22 0.22 0.00 0.00 </r>
                <r>  4.0 0.01 0.06 0.06 0.06 0.00 0.00 </r>
              </set>
            </set>
          </set>
        </array>
      </partial>
    </dos>
  </calculation>
</modeling>
"""


class TestMatCalcM1Smoke(unittest.TestCase):
    def test_prepare_oer_slab_and_lf_endings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            poscar_in = tmp_dir / "POSCAR"
            poscar_in.write_text(SAMPLE_POSCAR, encoding="utf-8")

            out_dir = tmp_dir / "calc_oer"
            generated = prepare_calculation(
                structure_path=poscar_in,
                output_dir=out_dir,
                vasp_config=VaspInputConfig(task="oer_slab", encut=520, vdw_d3=True),
                slurm_config=SlurmConfig(job_name="he_mof_oer", partition="amd_256", ntasks_per_node=64),
            )

            for key in ("POSCAR", "INCAR", "KPOINTS", "POTCAR.spec", "sub.sh"):
                self.assertTrue(generated[key].exists(), f"Missing generated file: {key}")

            incar_bytes = generated["INCAR"].read_bytes()
            sub_bytes = generated["sub.sh"].read_bytes()
            self.assertNotIn(b"\r\n", incar_bytes)
            self.assertNotIn(b"\r\n", sub_bytes)

            incar_text = incar_bytes.decode("utf-8")
            self.assertIn("ENCUT", incar_text)
            self.assertIn("520", incar_text)
            self.assertIn("IVDW", incar_text)
            self.assertIn("LDIPOL", incar_text)

            potcar_spec = generated["POTCAR.spec"].read_text(encoding="utf-8")
            self.assertIn("Fe_pv", potcar_spec)
            self.assertIn("Co", potcar_spec)
            self.assertIn("O", potcar_spec)

            # Verify slab z k-point is 1
            mesh = compute_kmesh((4.0, 4.0, 15.0), kspacing=0.25, slab_z_single=True)
            self.assertEqual(mesh[2], 1)

    def test_parse_outcar_and_error_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outcar_path = Path(tmp) / "OUTCAR"
            outcar_path.write_text(SAMPLE_OUTCAR + "\n ZBRENT: fatal error in bracketing\n", encoding="utf-8")

            summary = parse_outcar(outcar_path)
            self.assertTrue(summary.completed)
            self.assertTrue(summary.converged_ionic)
            self.assertTrue(summary.converged_electronic)
            self.assertAlmostEqual(summary.total_energy_ev or 0.0, -28.456789, places=5)
            self.assertAlmostEqual(summary.efermi_ev or 0.0, 2.15, places=4)
            self.assertAlmostEqual(summary.total_magnetization or 0.0, 4.25, places=4)
            self.assertAlmostEqual(summary.max_force_ev_a or 0.0, 0.005, places=5)
            self.assertEqual(len(summary.errors), 1)
            self.assertIn("ZBRENT", summary.errors[0])

    def test_parse_vasprun_and_plot_dos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vr_path = tmp_dir / "vasprun.xml"
            vr_path.write_text(SAMPLE_VASPRUN_XML, encoding="utf-8")

            dos = parse_vasprun(vr_path, use_pymatgen=False)
            self.assertTrue(dos.is_spin_polarized)
            self.assertAlmostEqual(dos.efermi_ev, 2.0, places=4)
            self.assertEqual(len(dos.energies_ev), 7)
            self.assertAlmostEqual(dos.energies_ev[4], 0.0, places=4)
            self.assertIn("Fe", dos.pdos)
            self.assertIn("O", dos.pdos)
            self.assertIn("d_up", dos.pdos["Fe"])

            eps_d = compute_d_band_center([-2.0, -1.0, 0.0], [1.0, 2.0, 1.0], energy_window=(-2.0, 0.0))
            self.assertAlmostEqual(eps_d or 0.0, -1.0, places=4)

            fig_path = tmp_dir / "tdos_pdos.png"
            saved = plot_dos(
                dos,
                fig_path,
                config=PlotConfig(
                    xlim=(-4.0, 2.5),
                    elements=["Fe", "O"],
                    orbital="d",
                    sigma=0.1,
                    show_d_band_center=True,
                    d_band_element="Fe",
                    title="Fe-O Model DOS",
                ),
            )
            self.assertTrue(saved.exists())
            self.assertTrue(saved.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_parse_vaspkit_dos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "TDOS.dat").write_text(
                "#Energy TDOS_UP TDOS_DW\n-2.0 0.5 -0.4\n0.0 1.2 -1.0\n2.0 0.6 -0.5\n",
                encoding="utf-8",
            )
            (tmp_dir / "PDOS_Fe_UP.dat").write_text(
                "#Energy s p d tot\n-2.0 0.1 0.1 0.3 0.5\n0.0 0.1 0.1 1.0 1.2\n2.0 0.1 0.1 0.4 0.6\n",
                encoding="utf-8",
            )
            (tmp_dir / "PDOS_Fe_DW.dat").write_text(
                "#Energy s p d tot\n-2.0 -0.1 -0.1 -0.2 -0.4\n0.0 -0.1 -0.1 -0.8 -1.0\n2.0 -0.1 -0.1 -0.3 -0.5\n",
                encoding="utf-8",
            )
            dos = parse_vaspkit_dos(tmp_dir)
            self.assertTrue(dos.is_spin_polarized)
            self.assertIn("Fe", dos.pdos)
            self.assertAlmostEqual(dos.pdos["Fe"]["d_up"][1], 1.0, places=4)
            self.assertAlmostEqual(dos.pdos["Fe"]["d_down"][1], 0.8, places=4)

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            poscar_in = tmp_dir / "POSCAR"
            poscar_in.write_text(SAMPLE_POSCAR, encoding="utf-8")

            calc_dir = tmp_dir / "run_01"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = cli_main(["prepare", "-s", str(poscar_in), "-o", str(calc_dir), "--task", "dos", "--json"])
            self.assertEqual(rc1, 0)
            prep_out = json.loads(buf.getvalue())
            self.assertIn("sub.sh", prep_out)

            # Drop synthetic OUTCAR + vasprun.xml into calc_dir and parse via CLI
            (calc_dir / "OUTCAR").write_text(SAMPLE_OUTCAR, encoding="utf-8")
            (calc_dir / "vasprun.xml").write_text(SAMPLE_VASPRUN_XML, encoding="utf-8")

            report_json = tmp_dir / "report.json"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(
                    ["parse", str(calc_dir), "--no-pymatgen", "--json", "--output-json", str(report_json)]
                )
            self.assertEqual(rc2, 0)
            parsed = json.loads(buf2.getvalue())
            self.assertTrue(parsed["outcar"]["converged_ionic"])
            self.assertIn("Fe", parsed["dos"]["pdos"])

            # Plot DOS from parsed JSON via CLI
            out_png = tmp_dir / "cli_dos.png"
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(
                    ["plot-dos", str(report_json), "-o", str(out_png), "--xlim", "-4", "2.5", "--d-band-center"]
                )
            self.assertEqual(rc3, 0)
            self.assertTrue(out_png.exists())

            # Also verify parse_calculation_dir directly
            report = parse_calculation_dir(calc_dir, use_pymatgen=False)
            self.assertIsNotNone(report.outcar)
            self.assertIsNotNone(report.dos)


if __name__ == "__main__":
    unittest.main()
