"""Tests for M3 VASP diagnostics KB, read-only diff preview, confirmation-gated INCAR patching, CLI, and MCP.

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
    DIAGNOSTICS_KB,
    apply_incar_patch,
    build_incar_patch,
    diagnose_vasp_errors,
    search_diagnostics_kb,
)
from matcalc_m1.cli import main as cli_main
from mcp_server import call_tool, list_tools
from tests.test_m1_smoke import SAMPLE_OUTCAR

SAMPLE_INCAR = """SYSTEM = HE-MOF-Relax
ENCUT = 520
ALGO = Fast
EDIFF = 1.0E-05
IBRION = 2
ISPIN = 2
LREAL = Auto
"""


class TestM3DiagnosticsKB(unittest.TestCase):
    def test_kb_covers_six_fingerprints_and_he_mof_guidance(self) -> None:
        self.assertGreaterEqual(len(DIAGNOSTICS_KB), 10)
        for fp in ("ZBRENT", "EDDDAV", "Sub-Space-Matrix", "BRMIX", "SGRCON", "TOO FEW BANDS"):
            hits = search_diagnostics_kb("", fingerprint=fp, top_k=2)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0]["fingerprint"], fp)
            for req_key in ("id", "fingerprint", "summary", "recommended_incar", "cautions", "score"):
                self.assertIn(req_key, hits[0])

        # Keyword search for High-Entropy MOF / 3d spin guidance
        mof_hits = search_diagnostics_kb("high-entropy MOF 3d LMAXMIX LASPH spin", top_k=3)
        self.assertGreaterEqual(len(mof_hits), 1)
        self.assertEqual(mof_hits[0]["id"], "kb_he_mof_spin_lmaxmix")
        self.assertGreater(mof_hits[0]["score"], 0)
        # Verify descending score order
        scores = [h["score"] for h in mof_hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_diagnose_vasp_errors_attaches_kb_matches_compatibly(self) -> None:
        raw = SAMPLE_OUTCAR + "\nBRMIX: very serious problems\nZBRENT: fatal error in bracketing\n"
        findings = diagnose_vasp_errors(raw)
        self.assertEqual([f["fingerprint"] for f in findings], ["ZBRENT", "BRMIX"])
        for item in findings:
            self.assertIn("severity", item)
            self.assertIn("incars_suggestions", item)
            self.assertIn("rationale", item)
            self.assertIn("kb_matches", item)
            self.assertGreaterEqual(len(item["kb_matches"]), 1)
            self.assertEqual(item["kb_matches"][0]["fingerprint"], item["fingerprint"])


class TestM3IncarPatcher(unittest.TestCase):
    def test_build_incar_patch_is_strictly_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            incar_path = Path(tmp) / "INCAR"
            incar_path.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            before_bytes = incar_path.read_bytes()
            before_mtime = incar_path.stat().st_mtime_ns

            preview = build_incar_patch(
                incar_path,
                {"ALGO": "Normal", "ISPIN": 2, "AMIX": 0.1, "LREAL": False},
            )
            self.assertEqual(incar_path.read_bytes(), before_bytes)
            self.assertEqual(incar_path.stat().st_mtime_ns, before_mtime)
            self.assertEqual(preview["changed_keys"], ["ALGO", "LREAL"])
            self.assertEqual(preview["added_keys"], ["AMIX"])
            self.assertEqual(preview["unchanged_keys"], ["ISPIN"])
            self.assertIn("-ALGO = Fast", preview["diff"])
            self.assertIn("+ALGO = Normal", preview["diff"])
            self.assertIn("+AMIX = 0.1", preview["diff"])

    def test_apply_incar_patch_confirmation_gate_output_dir_and_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            incar_path = tmp_dir / "INCAR"
            incar_path.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            orig_bytes = incar_path.read_bytes()

            # 1. confirmed=False must raise PermissionError and never write
            with self.assertRaises(PermissionError):
                apply_incar_patch(incar_path, {"ALGO": "Normal"}, confirmed=False)
            self.assertEqual(incar_path.read_bytes(), orig_bytes)

            # 2. Separate output_dir with overwrite protection
            out_dir = tmp_dir / "patched_run"
            res_out = apply_incar_patch(
                incar_path,
                {"ALGO": "Normal", "AMIX": 0.1},
                output_dir=out_dir,
                confirmed=True,
                overwrite=False,
            )
            self.assertTrue(res_out["applied"])
            self.assertIsNone(res_out["backup_path"])
            patched_file = Path(res_out["output_path"])
            self.assertTrue(patched_file.exists())
            self.assertNotIn(b"\r\n", patched_file.read_bytes())
            self.assertIn("ALGO = Normal", patched_file.read_text(encoding="utf-8"))
            # Source INCAR untouched
            self.assertEqual(incar_path.read_bytes(), orig_bytes)

            # Conflict on output_dir/INCAR when overwrite=False
            with self.assertRaises(FileExistsError):
                apply_incar_patch(
                    incar_path,
                    {"ALGO": "All"},
                    output_dir=out_dir,
                    confirmed=True,
                    overwrite=False,
                )

            # 3. In-place update with backup=False and overwrite=False must fail
            with self.assertRaises(FileExistsError):
                apply_incar_patch(
                    incar_path,
                    {"ALGO": "Normal"},
                    output_dir=None,
                    backup=False,
                    confirmed=True,
                    overwrite=False,
                )

            # 4. In-place update with backup=True creates unique .bak files and LF INCAR
            res_inplace_1 = apply_incar_patch(
                incar_path,
                {"ALGO": "Normal"},
                output_dir=None,
                backup=True,
                confirmed=True,
            )
            self.assertIsNotNone(res_inplace_1["backup_path"])
            bak1 = Path(res_inplace_1["backup_path"])
            self.assertTrue(bak1.exists())
            self.assertEqual(bak1.read_bytes(), orig_bytes)
            self.assertNotIn(b"\r\n", incar_path.read_bytes())

            res_inplace_2 = apply_incar_patch(
                incar_path,
                {"ALGO": "All"},
                output_dir=None,
                backup=True,
                confirmed=True,
            )
            bak2 = Path(res_inplace_2["backup_path"])
            self.assertTrue(bak2.exists())
            self.assertNotEqual(bak1, bak2)


class TestM3CliAndMcpPatchTool(unittest.TestCase):
    def test_cli_diagnose_and_patch_incar_preview_vs_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            calc_dir = tmp_dir / "01_relax"
            calc_dir.mkdir()
            incar_path = calc_dir / "INCAR"
            outcar_path = calc_dir / "OUTCAR"
            incar_path.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            outcar_path.write_text(
                SAMPLE_OUTCAR + "\nBRMIX: very serious problems\nTOO FEW BANDS\n",
                encoding="utf-8",
                newline="\n",
            )
            orig_incar = incar_path.read_bytes()

            # 1. CLI diagnose (--outcar + --query)
            buf_diag = io.StringIO()
            with redirect_stdout(buf_diag):
                rc_diag = cli_main(
                    ["diagnose", "--outcar", str(calc_dir), "--query", "BRMIX", "--top-k", "2", "--json"]
                )
            self.assertEqual(rc_diag, 0)
            diag_data = json.loads(buf_diag.getvalue())
            self.assertEqual([d["fingerprint"] for d in diag_data["diagnostics"]], ["BRMIX", "TOO FEW BANDS"])
            self.assertGreaterEqual(len(diag_data["kb_results"]), 1)

            # 2. CLI patch-incar preview only (no --apply/--confirm -> exit 0, no disk write)
            buf_prev = io.StringIO()
            with redirect_stdout(buf_prev):
                rc_prev = cli_main(
                    ["patch-incar", "--incar", str(incar_path), "--from-diag", str(calc_dir), "--json"]
                )
            self.assertEqual(rc_prev, 0)
            prev_data = json.loads(buf_prev.getvalue())
            self.assertFalse(prev_data["applied"])
            self.assertTrue(prev_data["requires_confirmation"])
            self.assertIn("NBANDS", prev_data["skipped_suggestions"])
            self.assertEqual(incar_path.read_bytes(), orig_incar)

            # 3. CLI patch-incar with --apply ONLY (missing --confirm -> still preview only, no disk write)
            buf_half = io.StringIO()
            with redirect_stdout(buf_half):
                rc_half = cli_main(
                    ["patch-incar", "--incar", str(incar_path), "--set", "ALGO=Normal", "--apply", "--json"]
                )
            self.assertEqual(rc_half, 0)
            self.assertFalse(json.loads(buf_half.getvalue())["applied"])
            self.assertEqual(incar_path.read_bytes(), orig_incar)

            # 4. CLI patch-incar with BOTH --apply and --confirm writes to output_dir
            out_dir = tmp_dir / "01_relax_fix"
            buf_apply = io.StringIO()
            with redirect_stdout(buf_apply):
                rc_apply = cli_main(
                    [
                        "patch-incar",
                        "--incar",
                        str(incar_path),
                        "--from-diag",
                        str(outcar_path),
                        "--set",
                        "ALGO=Normal",
                        "--output-dir",
                        str(out_dir),
                        "--apply",
                        "--confirm",
                        "--json",
                    ]
                )
            self.assertEqual(rc_apply, 0)
            apply_data = json.loads(buf_apply.getvalue())
            self.assertTrue(apply_data["applied"])
            self.assertFalse(apply_data["requires_confirmation"])
            written = Path(apply_data["output_path"])
            self.assertTrue(written.exists())
            self.assertNotIn(b"\r\n", written.read_bytes())
            self.assertIn("ALGO = Normal", written.read_text(encoding="utf-8"))
            self.assertIn("AMIX = 0.1", written.read_text(encoding="utf-8"))

    def test_mcp_propose_incar_patch_preview_and_confirmed_apply(self) -> None:
        tool_names = [t["name"] for t in list_tools()]
        self.assertIn("propose_incar_patch", tool_names)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            incar_path = tmp_dir / "INCAR"
            incar_path.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            orig_bytes = incar_path.read_bytes()

            # Default call (confirmed=False) must only preview and not write
            preview = call_tool(
                "propose_incar_patch",
                {
                    "incar_path": str(incar_path),
                    "updates": {"ALGO": "Normal", "LMAXMIX": 4, "LASPH": True},
                },
            )
            self.assertFalse(preview["applied"])
            self.assertTrue(preview["requires_confirmation"])
            self.assertIn("+LMAXMIX = 4", preview["diff"])
            self.assertEqual(incar_path.read_bytes(), orig_bytes)

            # Confirmed call writes to separate output_dir with LF endings
            out_dir = tmp_dir / "mcp_patched"
            applied = call_tool(
                "propose_incar_patch",
                {
                    "incar_path": str(incar_path),
                    "updates": {"ALGO": "Normal", "LMAXMIX": 4, "LASPH": True},
                    "output_dir": str(out_dir),
                    "confirmed": True,
                },
            )
            self.assertTrue(applied["applied"])
            self.assertFalse(applied["requires_confirmation"])
            out_file = Path(applied["output_path"])
            self.assertTrue(out_file.exists())
            self.assertNotIn(b"\r\n", out_file.read_bytes())
            self.assertIn("LASPH = .TRUE.", out_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
