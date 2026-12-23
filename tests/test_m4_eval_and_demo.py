"""M4 unit tests: offline eval suite, dynamic NBANDS, end-to-end demo, LF & hygiene checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evals.run_eval import run_eval_suite
from examples.demo_he_mof_workflow import run_demo
from matcalc_m1.parser import diagnose_vasp_errors, parse_outcar
from matcalc_m1.patcher import collect_updates_from_diagnostics

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestM4EvalAndDemo(unittest.TestCase):
    def test_eval_suite_runs_and_passes_100_percent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="matcalc_m4_eval_") as tmp:
            tmp_dir = Path(tmp)
            json_out = tmp_dir / "eval_report.json"
            md_out = tmp_dir / "EVAL_REPORT.md"

            report = run_eval_suite(json_output=json_out, md_output=md_out)

            self.assertGreaterEqual(report["total"], 25)
            self.assertEqual(report["failed"], 0, msg=f"Unexpected eval failures: {report['failures']}")
            self.assertEqual(report["pass_rate_pct"], 100.0)
            self.assertEqual(
                set(report["by_category"].keys()),
                {"kb_diagnostics", "patcher_safety", "workflow_transition", "slurm_isolation"},
            )
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())
            self.assertNotIn(b"\r\n", json_out.read_bytes())
            self.assertNotIn(b"\r\n", md_out.read_bytes())

    def test_nbands_dynamic_calculation_and_fallback(self) -> None:
        # 1. Text with concrete NBANDS -> ceil(96 * 1.2) = 116
        text_with_n = "k-points NKPTS = 4  NBANDS = 96\nWARNING: TOO FEW BANDS\n"
        diags = diagnose_vasp_errors(text_with_n)
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0]["fingerprint"], "TOO FEW BANDS")
        self.assertEqual(diags[0]["incars_suggestions"]["NBANDS"], 116)
        updates, skipped = collect_updates_from_diagnostics(diags)
        self.assertEqual(updates["NBANDS"], 116)
        self.assertEqual(skipped, {})

        # 2. OutcarSummary parsed from OUTCAR preserves nbands for diagnose_vasp_errors
        with tempfile.TemporaryDirectory(prefix="matcalc_nbands_") as tmp:
            outcar = Path(tmp) / "OUTCAR"
            outcar.write_text("number of bands NBANDS= 75\nWARNING: TOO FEW BANDS\n", encoding="utf-8", newline="\n")
            summary = parse_outcar(outcar)
            self.assertEqual(summary.nbands, 75)
            diags_summary = diagnose_vasp_errors(summary)
            self.assertEqual(diags_summary[0]["incars_suggestions"]["NBANDS"], 90)

        # 3. Fallback when NBANDS integer is absent
        diags_fallback = diagnose_vasp_errors("WARNING: TOO FEW BANDS")
        self.assertEqual(diags_fallback[0]["incars_suggestions"]["NBANDS"], "increase_by_20_percent")
        updates_fb, skipped_fb = collect_updates_from_diagnostics(diags_fallback)
        self.assertNotIn("NBANDS", updates_fb)
        self.assertEqual(skipped_fb["NBANDS"], "increase_by_20_percent")

    def test_demo_workflow_end_to_end_offline(self) -> None:
        with tempfile.TemporaryDirectory(prefix="matcalc_m4_demo_") as tmp:
            summary = run_demo(output_dir=tmp)
            base = Path(summary["output_dir"])

            self.assertTrue((base / "01_relax" / "INCAR").is_file())
            self.assertTrue((base / "02_scf" / "INCAR").is_file())
            self.assertTrue((base / "03_dos" / "INCAR").is_file())
            self.assertTrue((base / "run_all.sh").is_file())
            self.assertNotIn(b"\r\n", (base / "run_all.sh").read_bytes())

            self.assertIn("BRMIX", summary["diagnostics_fingerprints"])
            self.assertIn("ZBRENT", summary["diagnostics_fingerprints"])
            self.assertIn("TOO FEW BANDS", summary["diagnostics_fingerprints"])

            self.assertFalse(summary["patch_preview"]["applied"])
            self.assertTrue(summary["patch_preview"]["requires_confirmation"])
            self.assertTrue(summary["patch_applied"]["applied"])

            patched_incar = Path(summary["patch_applied"]["output_path"])
            self.assertTrue(patched_incar.is_file())
            self.assertNotIn(b"\r\n", patched_incar.read_bytes())
            self.assertIn("NBANDS = 116", patched_incar.read_text(encoding="utf-8"))

            plot_info = summary["plot"]
            self.assertIn(plot_info["status"], {"rendered", "degraded_missing_plot_deps"})
            if plot_info["status"] == "rendered":
                self.assertTrue(Path(plot_info["output_path"]).is_file())

    def test_repo_pure_lf_and_no_sensitive_paths(self) -> None:
        import re

        checked_suffixes = {".py", ".md", ".json", ".toml", ".txt"}
        sensitive_patterns = [
            re.compile(r"[A-Za-z]:\\Users\\"),
            re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
            re.compile(r"~/\d{8,}/"),
        ]
        crlf_files: list[str] = []
        sensitive_hits: list[tuple[str, str]] = []

        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in {"__pycache__", ".git", ".venv", "demo_output"} for part in path.parts):
                continue
            if path.suffix not in checked_suffixes and path.name != ".gitignore":
                continue

            raw = path.read_bytes()
            rel = str(path.relative_to(REPO_ROOT))
            if b"\r\n" in raw:
                crlf_files.append(rel)

            text = raw.decode("utf-8", errors="ignore")
            for pat in sensitive_patterns:
                if pat.search(text):
                    sensitive_hits.append((rel, pat.pattern))

        self.assertEqual(crlf_files, [], msg=f"Files with CRLF detected: {crlf_files}")
        self.assertEqual(sensitive_hits, [], msg=f"Sensitive path/ID patterns found: {sensitive_hits}")


if __name__ == "__main__":
    unittest.main()
