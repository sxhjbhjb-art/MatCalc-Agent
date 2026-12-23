"""M6 (v0.2.1) unit tests: lightweight ML feature exporter, CLI export-features, and case study template."""

from __future__ import annotations

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

from matcalc_m1.cli import main as cli_main
from matcalc_m1.exporter import FEATURE_COLUMNS, export_calc_features
from matcalc_m1.parser import CalculationReport, DosData, OutcarSummary

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestM6LightExport(unittest.TestCase):
    def _sample_records(self) -> list[dict]:
        full_report = {
            "label": "he_mof_oer_01",
            "outcar": OutcarSummary(
                source_path="/calc/he_mof_oer_01/OUTCAR",
                converged_ionic=True,
                converged_electronic=True,
                completed=True,
                total_energy_ev=-120.45,
                energy_sigma0_ev=-120.42,
                efermi_ev=2.35,
                total_magnetization=8.12,
                max_force_ev_a=0.015,
                errors=["BRMIX: very serious problems (charge density mixing instability)"],
            ).to_dict(),
            "dos": DosData(
                source_path="/calc/he_mof_oer_01/vasprun.xml",
                efermi_ev=2.35,
                is_spin_polarized=True,
                energies_ev=[-1.0, 0.0, 1.0],
                tdos_up=[1.0, 0.0, 1.0],
                band_gap_ev=0.42,
            ).to_dict(),
            "d_band_center_ev": -1.48,
        }
        minimal_report = CalculationReport(
            directory="minimal_calc",
            outcar=OutcarSummary(
                source_path="minimal_calc/OUTCAR",
                converged_ionic=False,
                converged_electronic=False,
                completed=False,
                total_energy_ev=-50.0,
            ),
            dos=None,
        )
        return [full_report, minimal_report]

    def test_export_jsonl_and_csv_fields_and_pure_lf(self) -> None:
        with tempfile.TemporaryDirectory(prefix="matcalc_m6_exp_") as tmp:
            tmp_dir = Path(tmp)
            records = self._sample_records()

            jsonl_path = tmp_dir / "features.jsonl"
            res_jsonl = export_calc_features(records, jsonl_path, fmt="jsonl")
            self.assertEqual(res_jsonl["count"], 2)
            self.assertEqual(res_jsonl["columns"], list(FEATURE_COLUMNS))
            self.assertNotIn(b"\r\n", jsonl_path.read_bytes())

            lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(set(lines[0].keys()), set(FEATURE_COLUMNS))
            self.assertEqual(lines[0]["label"], "he_mof_oer_01")
            self.assertTrue(lines[0]["converged"])
            self.assertAlmostEqual(lines[0]["energy_ev"], -120.42)
            self.assertAlmostEqual(lines[0]["efermi_ev"], 2.35)
            self.assertAlmostEqual(lines[0]["tot_mag"], 8.12)
            self.assertAlmostEqual(lines[0]["max_force"], 0.015)
            self.assertAlmostEqual(lines[0]["band_gap_ev"], 0.42)
            self.assertAlmostEqual(lines[0]["d_band_center_ev"], -1.48)
            self.assertEqual(lines[0]["error_fingerprints"], ["BRMIX"])

            # Optional missing fields safely fall back to None / []
            self.assertEqual(lines[1]["label"], "minimal_calc")
            self.assertFalse(lines[1]["converged"])
            self.assertIsNone(lines[1]["band_gap_ev"])
            self.assertIsNone(lines[1]["d_band_center_ev"])
            self.assertIsNone(lines[1]["tot_mag"])
            self.assertIsNone(lines[1]["max_force"])
            self.assertEqual(lines[1]["error_fingerprints"], [])

            csv_path = tmp_dir / "features.csv"
            res_csv = export_calc_features(records, csv_path, fmt="csv")
            self.assertEqual(res_csv["count"], 2)
            self.assertNotIn(b"\r\n", csv_path.read_bytes())

            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            self.assertEqual(list(rows[0].keys()), list(FEATURE_COLUMNS))
            self.assertEqual(rows[0]["error_fingerprints"], "BRMIX")
            self.assertEqual(rows[1]["band_gap_ev"], "")
            self.assertEqual(rows[1]["d_band_center_ev"], "")
            self.assertEqual(rows[1]["error_fingerprints"], "")

    def test_export_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="matcalc_m6_guard_") as tmp:
            out = Path(tmp) / "features.jsonl"
            export_calc_features(self._sample_records(), out, fmt="jsonl")
            with self.assertRaises(FileExistsError):
                export_calc_features(self._sample_records(), out, fmt="jsonl", overwrite=False)
            res = export_calc_features(self._sample_records(), out, fmt="jsonl", overwrite=True)
            self.assertEqual(res["count"], 2)

    def test_cli_export_features_from_json_and_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="matcalc_m6_cli_") as tmp:
            tmp_dir = Path(tmp)
            calc_dir = tmp_dir / "02_scf"
            calc_dir.mkdir()
            (calc_dir / "OUTCAR").write_text(
                " free  energy   TOTEN  =       -42.10000000 eV\n"
                " energy(sigma->0) =       -42.09000000\n"
                " E-fermi :   1.8500\n"
                " General timing and accounting informations for this job:\n",
                encoding="utf-8",
                newline="\n",
            )

            out_csv = tmp_dir / "from_dir.csv"
            rc = cli_main(["export-features", "--input", str(calc_dir), "--output", str(out_csv), "--format", "csv"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.is_file())
            self.assertNotIn(b"\r\n", out_csv.read_bytes())

            # Second run without --overwrite must fail cleanly
            rc_blocked = cli_main(["export-features", "--input", str(calc_dir), "--output", str(out_csv), "--format", "csv"])
            self.assertEqual(rc_blocked, 1)

            # JSON input file export
            in_json = tmp_dir / "parsed.json"
            in_json.write_text(
                json.dumps({"label": "custom_case", "converged": True, "energy_ev": -10.5, "d_band_center_ev": -2.1}) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            out_jsonl = tmp_dir / "from_json.jsonl"
            rc2 = cli_main(["export-features", "--input", str(in_json), "--output", str(out_jsonl), "--format", "jsonl"])
            self.assertEqual(rc2, 0)
            row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(row["label"], "custom_case")
            self.assertAlmostEqual(row["d_band_center_ev"], -2.1)

    def test_case_study_template_sanitized_and_pure_lf(self) -> None:
        tpl = REPO_ROOT / "examples" / "case_study_template.md"
        self.assertTrue(tpl.is_file(), "examples/case_study_template.md is missing")
        raw = tpl.read_bytes()
        self.assertNotIn(b"\r\n", raw)
        text = raw.decode("utf-8")
        for required in (
            "relax -> scf -> dos",
            "propose_incar_patch",
            "$d$-Band Center",
            "export-features",
            "<SYSTEM_LABEL",
            "~/<your_workspace>/",
        ):
            self.assertIn(required, text)
        for forbidden in (r"[A-Za-z]:\\Users\\", r"/Users/[A-Za-z0-9_.-]+/", r"~/\d{8,}/"):
            self.assertIsNone(re.search(forbidden, text))


if __name__ == "__main__":
    unittest.main()
