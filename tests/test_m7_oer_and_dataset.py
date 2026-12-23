"""M7 (v0.3.0) unit tests: OER 4-step free energies, dataset summary, CLI oer-summary, MCP tool & hygiene."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from matcalc_m1.cli import main as cli_main
from matcalc_m1.exporter import summarize_feature_dataset
from matcalc_m1.oer_energetics import (
    DEFAULT_ZPE_TDS_CORR,
    compute_oer_free_energies,
    format_oer_summary_markdown,
)
from mcp_server import call_tool, list_tools

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestM7OerAndDataset(unittest.TestCase):
    def test_oer_four_step_free_energies_and_overpotential_accuracy(self) -> None:
        # Constructed with zpe_tds_corr={} for exact hand-checkable values:
        # h2o = -14.0, h2 = -6.0, slab = -100.0
        # dG_OH  = (-109.6) - (-100.0) - (-14.0) + 0.5*(-6.0) = 1.40 eV -> dG1 = 1.40
        # dG_O   = (-104.9) - (-100.0) - (-14.0) + (-6.0)     = 3.10 eV -> dG2 = 1.70 (PDS)
        # dG_OOH = (-114.6) - (-100.0) - 2*(-14.0) + 1.5*(-6.0) = 4.40 eV -> dG3 = 1.30
        # dG4    = 4.92 - 4.40 = 0.52 eV
        # eta    = 1.70 - 1.23 = 0.47 V
        energies = {
            "slab": -100.0,
            "oh": -109.6,
            "o": -104.9,
            "ooh": -114.6,
            "h2o": -14.0,
            "h2": -6.0,
        }
        res = compute_oer_free_energies(energies, zpe_tds_corr={}, u_electrode_v=1.23, ph=0.0)
        std = res["steps_standard_ev"]
        self.assertAlmostEqual(std["dG1"], 1.40, places=6)
        self.assertAlmostEqual(std["dG2"], 1.70, places=6)
        self.assertAlmostEqual(std["dG3"], 1.30, places=6)
        self.assertAlmostEqual(std["dG4"], 0.52, places=6)
        self.assertAlmostEqual(sum(std.values()), 4.92, places=6)
        self.assertAlmostEqual(res["delta_g_max_ev"], 1.70, places=6)
        self.assertAlmostEqual(res["overpotential_v"], 0.47, places=6)
        self.assertEqual(res["pds_step"], "dG2")

        # Applied U = 1.23 V shifts each step by -1.23 eV
        self.assertAlmostEqual(res["steps_applied_ev"]["dG2"], 0.47, places=6)

        # Default ZPE-TS corrections should be populated when zpe_tds_corr=None
        res_default = compute_oer_free_energies(energies)
        self.assertEqual(res_default["zpe_tds_corr_used"], DEFAULT_ZPE_TDS_CORR)

        md = format_oer_summary_markdown(res, label="TestCat")
        self.assertIn("TestCat", md)
        self.assertIn("**PDS**", md)
        self.assertIn("0.4700 V", md)

    def test_oer_missing_keys_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            compute_oer_free_energies({"slab": -100.0, "oh": -109.0})
        self.assertIn("Missing required OER energy key", str(ctx.exception))

    def test_summarize_feature_dataset_aggregation(self) -> None:
        rows = [
            {
                "label": "FeCo_01",
                "converged": True,
                "energy_ev": -120.5,
                "efermi_ev": 2.1,
                "tot_mag": 6.0,
                "max_force": 0.01,
                "band_gap_ev": 0.0,
                "d_band_center_ev": -1.5,
                "error_fingerprints": [],
            },
            {
                "label": "FeCo_02",
                "converged": False,
                "energy_ev": -119.0,
                "efermi_ev": None,
                "tot_mag": 8.0,
                "max_force": None,
                "band_gap_ev": 0.4,
                "d_band_center_ev": None,
                "error_fingerprints": ["BRMIX", "ZBRENT"],
            },
            {
                "label": "NiCr_01",
                "converged": True,
                "energy_ev": -115.2,
                "efermi_ev": 1.9,
                "tot_mag": None,
                "max_force": 0.02,
                "band_gap_ev": None,
                "d_band_center_ev": -1.8,
                "error_fingerprints": ["BRMIX"],
            },
        ]
        summary = summarize_feature_dataset(rows)
        self.assertEqual(summary["total_samples"], 3)
        self.assertEqual(summary["converged_count"], 2)
        self.assertAlmostEqual(summary["convergence_rate_pct"], 66.67, places=2)
        self.assertAlmostEqual(summary["mean_band_gap_ev"], 0.2, places=6)
        self.assertAlmostEqual(summary["mean_tot_mag"], 7.0, places=6)
        self.assertEqual(summary["missing_field_counts"]["tot_mag"], 1)
        self.assertEqual(summary["missing_field_counts"]["band_gap_ev"], 1)
        self.assertEqual(summary["error_fingerprint_counts"], {"BRMIX": 2, "ZBRENT": 1})
        self.assertEqual(summary["groups"]["FeCo"], {"count": 2, "converged": 1})
        self.assertEqual(summary["groups"]["NiCr"], {"count": 1, "converged": 1})

    def test_cli_oer_summary_and_overwrite_guard(self) -> None:
        sample_json = REPO_ROOT / "examples" / "oer_sample_energies.json"
        self.assertTrue(sample_json.is_file())
        self.assertNotIn(b"\r\n", sample_json.read_bytes())

        with tempfile.TemporaryDirectory(prefix="matcalc_m7_cli_") as tmp:
            out_md = Path(tmp) / "oer_report.md"
            rc = cli_main(["oer-summary", "--input", str(sample_json), "--output", str(out_md)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_md.is_file())
            self.assertNotIn(b"\r\n", out_md.read_bytes())
            self.assertIn("Theoretical Overpotential", out_md.read_text(encoding="utf-8"))

            # Overwrite protection when --overwrite is omitted
            rc_blocked = cli_main(["oer-summary", "--input", str(sample_json), "--output", str(out_md)])
            self.assertEqual(rc_blocked, 1)

            rc_overwrite = cli_main(
                ["oer-summary", "--input", str(sample_json), "--output", str(out_md), "--overwrite", "--json"]
            )
            self.assertEqual(rc_overwrite, 0)

    def test_mcp_compute_oer_overpotential_tool(self) -> None:
        names = [t["name"] for t in list_tools()]
        self.assertIn("compute_oer_overpotential", names)
        sample = json.loads((REPO_ROOT / "examples" / "oer_sample_energies.json").read_text(encoding="utf-8"))
        res = call_tool(
            "compute_oer_overpotential",
            {
                "energies_ev": sample["energies_ev"],
                "zpe_tds_corr": sample["zpe_tds_corr"],
                "include_markdown": True,
            },
        )
        self.assertIn("overpotential_v", res)
        self.assertIn("pds_step", res)
        self.assertIn("markdown", res)

    def test_sample_energies_sanitized_and_pure_lf(self) -> None:
        sample_path = REPO_ROOT / "examples" / "oer_sample_energies.json"
        raw = sample_path.read_bytes()
        self.assertNotIn(b"\r\n", raw)
        text = raw.decode("utf-8")
        for pat in (r"[A-Za-z]:\\Users\\", r"/Users/[A-Za-z0-9_.-]+/", r"~/\d{8,}/"):
            self.assertIsNone(re.search(pat, text))


if __name__ == "__main__":
    unittest.main()
