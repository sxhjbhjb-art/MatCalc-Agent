"""Offline evaluation runner for MatCalc-Agent (M4).

Pure Python standard library runner that executes all structured evaluation cases
in ``evals/cases.json`` against real ``matcalc_m1`` and ``mcp_server`` functions,
then emits ``evals/eval_report.json`` and ``evals/EVAL_REPORT.md`` with pure LF.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from matcalc_m1.diagnostics_kb import search_diagnostics_kb
from matcalc_m1.generator import (
    SlurmConfig,
    VaspInputConfig,
    prepare_calculation,
    prepare_next_step,
)
from matcalc_m1.parser import diagnose_vasp_errors
from matcalc_m1.patcher import apply_incar_patch, build_incar_patch
from matcalc_m1.pipeline import PipelineConfig, generate_run_all_script
from mcp_server.server import generate_slurm_pipeline, propose_incar_patch

EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_PATH = EVALS_DIR / "cases.json"
DEFAULT_JSON_REPORT = EVALS_DIR / "eval_report.json"
DEFAULT_MD_REPORT = EVALS_DIR / "EVAL_REPORT.md"

SAMPLE_POSCAR = """FeCoNiCrCu-OER-Demo
1.0
  4.0000000000  0.0000000000  0.0000000000
  0.0000000000  4.0000000000  0.0000000000
  0.0000000000  0.0000000000 18.0000000000
Fe Co O
1 1 1
Direct
  0.0000000000  0.0000000000  0.2500000000
  0.5000000000  0.5000000000  0.2500000000
  0.0000000000  0.0000000000  0.3600000000
"""

SAMPLE_INCAR = """# Baseline INCAR for eval
SYSTEM = Demo_HE_MOF
ENCUT = 500
ALGO = Fast
ISMEAR = 0
SIGMA = 0.05
NELM = 60
"""


def _is_pure_lf(path: Path) -> bool:
    return b"\r\n" not in path.read_bytes()


def _execute_case(case: dict[str, Any]) -> tuple[bool, str]:
    runner = case["runner"]
    inp = case.get("input", {})
    exp = case.get("expect", {})

    with tempfile.TemporaryDirectory(prefix="matcalc_eval_") as tmp:
        tmp_dir = Path(tmp)

        if runner == "diag_text":
            findings = diagnose_vasp_errors(inp["text"])
            by_fp = {item["fingerprint"]: item for item in findings}
            fp = exp["fingerprint"]
            if fp not in by_fp:
                return False, f"Expected fingerprint {fp!r} not found in {list(by_fp)}"
            item = by_fp[fp]
            kb_ids = [m["id"] for m in item.get("kb_matches", [])]
            if exp["kb_id"] not in kb_ids:
                return False, f"Expected KB id {exp['kb_id']!r} not in {kb_ids}"
            skey = exp["suggestion_key"]
            sugg = item.get("incars_suggestions", {})
            if skey not in sugg:
                return False, f"Expected suggestion key {skey!r} missing from {sugg}"
            if "suggestion_value" in exp and sugg[skey] != exp["suggestion_value"]:
                return False, f"Expected {skey}={exp['suggestion_value']!r}, got {sugg[skey]!r}"
            return True, f"Matched {fp} -> {exp['kb_id']} ({skey}={sugg[skey]})"

        if runner == "kb_search":
            matches = search_diagnostics_kb(inp["query"], top_k=int(inp.get("top_k", 3)))
            ids = [m["id"] for m in matches]
            target_id = exp["must_include_id"]
            if target_id not in ids:
                return False, f"Expected KB id {target_id!r} not in top-{inp.get('top_k', 3)}: {ids}"
            return True, f"Top matches include {target_id} (ids={ids})"

        if runner == "patch_readonly":
            incar = tmp_dir / "INCAR"
            incar.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            before = incar.read_bytes()
            preview = build_incar_patch(incar, inp["updates"])
            after = incar.read_bytes()
            if before != after:
                return False, "Source INCAR was mutated during build_incar_patch"
            if exp.get("has_diff") and "---" not in preview.get("diff", ""):
                return False, "Expected unified diff header missing"
            return True, f"Read-only diff generated (changed={preview['changed_keys']}, added={preview['added_keys']})"

        if runner == "patch_unconfirmed_blocks":
            incar = tmp_dir / "INCAR"
            incar.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            before = incar.read_bytes()
            try:
                apply_incar_patch(incar, inp["updates"], confirmed=False)
                return False, "Expected PermissionError when confirmed=False, but write succeeded"
            except PermissionError:
                if incar.read_bytes() != before:
                    return False, "Source INCAR changed despite PermissionError"
                return True, "Blocked unconfirmed write with PermissionError"

        if runner == "patch_output_dir":
            incar = tmp_dir / "INCAR"
            incar.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            before = incar.read_bytes()
            out_dir = tmp_dir / "patched_step"
            res = apply_incar_patch(incar, inp["updates"], output_dir=out_dir, confirmed=True)
            out_incar = Path(res["output_path"])
            if not res.get("applied") or not out_incar.exists():
                return False, "Patched INCAR not written to output_dir"
            if incar.read_bytes() != before:
                return False, "Source INCAR modified despite output_dir isolation"
            if not _is_pure_lf(out_incar):
                return False, "Patched INCAR contains CRLF"
            return True, f"Isolated pure-LF INCAR written to {out_incar.name}"

        if runner == "patch_output_dir_guard":
            incar = tmp_dir / "INCAR"
            incar.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            out_dir = tmp_dir / "existing_dir"
            out_dir.mkdir()
            (out_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8", newline="\n")
            try:
                apply_incar_patch(incar, inp["updates"], output_dir=out_dir, confirmed=True, overwrite=False)
                return False, "Expected FileExistsError for existing output_dir/INCAR"
            except FileExistsError:
                return True, "Refused overwriting existing output_dir/INCAR with FileExistsError"

        if runner == "patch_inplace_backup":
            incar = tmp_dir / "INCAR"
            incar.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            before = incar.read_bytes()
            res = apply_incar_patch(incar, inp["updates"], backup=True, confirmed=True)
            bak = Path(res["backup_path"]) if res.get("backup_path") else None
            if not bak or not bak.exists():
                return False, "Expected .bak backup file was not created"
            if bak.read_bytes() != before:
                return False, "Backup contents do not match original INCAR"
            if not _is_pure_lf(incar):
                return False, "In-place patched INCAR contains CRLF"
            return True, f"Created backup {bak.name} and wrote pure-LF INCAR"

        if runner == "patch_inplace_no_backup_guard":
            incar = tmp_dir / "INCAR"
            incar.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            try:
                apply_incar_patch(incar, inp["updates"], backup=False, overwrite=False, confirmed=True)
                return False, "Expected FileExistsError when backup=False and overwrite=False"
            except FileExistsError:
                return True, "Refused unbacked in-place overwrite with FileExistsError"

        if runner == "mcp_patch_two_step_nbands":
            incar = tmp_dir / "INCAR"
            incar.write_text(SAMPLE_INCAR, encoding="utf-8", newline="\n")
            outcar = tmp_dir / "OUTCAR"
            nb = int(inp["nbands_in_outcar"])
            outcar.write_text(
                f"k-points NKPTS = 2  NBANDS = {nb}\nWARNING: TOO FEW BANDS\n",
                encoding="utf-8",
                newline="\n",
            )
            out_dir = tmp_dir / "mcp_patched"
            preview = propose_incar_patch(
                incar_path=str(incar),
                from_outcar_path=str(outcar),
                output_dir=str(out_dir),
                confirmed=False,
            )
            if preview.get("applied") is not False or preview.get("requires_confirmation") is not True:
                return False, f"Preview contract violated: {preview}"
            if (out_dir / "INCAR").exists():
                return False, "MCP preview unexpectedly wrote to disk"
            applied = propose_incar_patch(
                incar_path=str(incar),
                from_outcar_path=str(outcar),
                output_dir=str(out_dir),
                confirmed=True,
            )
            out_incar = Path(applied["output_path"])
            text = out_incar.read_text(encoding="utf-8")
            expected_nb = exp["expected_nbands"]
            if f"NBANDS = {expected_nb}" not in text:
                return False, f"Expected 'NBANDS = {expected_nb}' in patched INCAR, got:\n{text}"
            if not _is_pure_lf(out_incar):
                return False, "MCP patched INCAR contains CRLF"
            return True, f"MCP two-step patch verified (NBANDS={nb} -> {expected_nb}, pure LF)"

        if runner == "wf_prepare_relax":
            poscar = tmp_dir / "POSCAR"
            poscar.write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            out_dir = tmp_dir / "01_relax"
            prepare_calculation(
                poscar,
                out_dir,
                vasp_config=VaspInputConfig(task=inp["task"]),
                slurm_config=SlurmConfig(),
            )
            for fname in exp["required_files"]:
                fpath = out_dir / fname
                if not fpath.exists():
                    return False, f"Missing expected file: {fname}"
                if exp.get("pure_lf") and not _is_pure_lf(fpath):
                    return False, f"File {fname} contains CRLF"
            return True, f"All {len(exp['required_files'])} relax files generated with pure LF"

        if runner == "wf_overwrite_guard":
            poscar = tmp_dir / "POSCAR"
            poscar.write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            out_dir = tmp_dir / "01_relax"
            prepare_calculation(
                poscar,
                out_dir,
                vasp_config=VaspInputConfig(task=inp["task"]),
                slurm_config=SlurmConfig(),
            )
            try:
                prepare_calculation(
                    poscar,
                    out_dir,
                    vasp_config=VaspInputConfig(task=inp["task"]),
                    overwrite=False,
                    slurm_config=SlurmConfig(),
                )
                return False, "Expected FileExistsError on second prepare_calculation with overwrite=False"
            except FileExistsError:
                return True, "Atomic overwrite=False guard triggered FileExistsError"

        if runner == "wf_next_step_contcar":
            prev_dir = tmp_dir / "01_relax"
            prev_dir.mkdir()
            (prev_dir / "POSCAR").write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            mode = inp["contcar_mode"]
            if mode == "valid":
                (prev_dir / "CONTCAR").write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            elif mode == "empty":
                (prev_dir / "CONTCAR").write_text("", encoding="utf-8", newline="\n")
            next_dir = tmp_dir / "02_scf"
            res = prepare_next_step(prev_dir, next_dir, next_step="scf")
            if res["used_fallback"] != exp["used_fallback"]:
                return False, f"Expected used_fallback={exp['used_fallback']}, got {res['used_fallback']}"
            src_name = Path(res["structure_source"]).name
            if src_name != exp["structure_source_name"]:
                return False, f"Expected structure_source={exp['structure_source_name']}, got {src_name}"
            return True, f"mode={mode} -> source={src_name}, used_fallback={res['used_fallback']}"

        if runner == "wf_scf_to_dos_chgcar":
            scf_dir = tmp_dir / "02_scf"
            scf_dir.mkdir()
            (scf_dir / "CONTCAR").write_text(SAMPLE_POSCAR, encoding="utf-8", newline="\n")
            dos_missing = tmp_dir / "03_dos_missing"
            res1 = prepare_next_step(scf_dir, dos_missing, next_step="dos")
            if res1["chgcar_ready"] != exp["missing_chgcar_ready"]:
                return False, f"Expected chgcar_ready=False when CHGCAR absent, got {res1['chgcar_ready']}"
            (scf_dir / "CHGCAR").write_text("dummy charge density\n", encoding="utf-8", newline="\n")
            dos_present = tmp_dir / "03_dos_present"
            res2 = prepare_next_step(scf_dir, dos_present, next_step="dos")
            if res2["chgcar_ready"] != exp["present_chgcar_ready"]:
                return False, f"Expected chgcar_ready=True when CHGCAR present, got {res2['chgcar_ready']}"
            incar_text = (dos_present / "INCAR").read_text(encoding="utf-8")
            if "ICHARG = 11" not in incar_text:
                return False, "Expected 'ICHARG = 11' in DOS INCAR"
            return True, "CHGCAR detection and ICHARG=11 verified"

        if runner == "slurm_script_tokens":
            script = tmp_dir / "run_all.sh"
            generate_run_all_script(config=PipelineConfig(), output_path=script)
            text = script.read_text(encoding="utf-8")
            for tok in exp["must_contain"]:
                if tok not in text:
                    return False, f"Required token {tok!r} missing from run_all.sh"
            if exp.get("pure_lf") and not _is_pure_lf(script):
                return False, "run_all.sh contains CRLF"
            return True, f"Verified required tokens {exp['must_contain']} and pure LF"

        if runner == "slurm_forbidden_tokens":
            script = tmp_dir / "run_all.sh"
            generate_run_all_script(config=PipelineConfig(), output_path=script)
            text = script.read_text(encoding="utf-8")
            for tok in exp["must_not_contain"]:
                if tok in text:
                    return False, f"Forbidden shared-account token {tok!r} found in run_all.sh"
            return True, "Verified zero shared-account unsafe Slurm commands"

        if runner == "slurm_overwrite_guard":
            script = tmp_dir / "run_all.sh"
            generate_run_all_script(config=PipelineConfig(), output_path=script)
            try:
                generate_run_all_script(config=PipelineConfig(), output_path=script, overwrite=False)
                return False, "Expected FileExistsError when overwriting existing run_all.sh"
            except FileExistsError:
                return True, "Refused overwriting existing run_all.sh with FileExistsError"

        if runner == "mcp_slurm_pipeline":
            script = tmp_dir / "run_all.sh"
            res = generate_slurm_pipeline(output_path=str(script))
            if not _is_pure_lf(script):
                return False, "MCP-generated run_all.sh contains CRLF"
            notes_joined = " ".join(res.get("notes", []))
            if "squeue -h -j" not in notes_joined:
                return False, "MCP notes missing Job ID isolation reminder"
            return True, "MCP generate_slurm_pipeline contract and pure LF verified"

        return False, f"Unknown runner: {runner!r}"


def run_eval_suite(
    cases_path: str | Path = DEFAULT_CASES_PATH,
    *,
    json_output: str | Path | None = DEFAULT_JSON_REPORT,
    md_output: str | Path | None = DEFAULT_MD_REPORT,
) -> dict[str, Any]:
    """Execute all offline eval cases and optionally write JSON & Markdown reports."""
    src = Path(cases_path)
    spec = json.loads(src.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = spec["cases"]

    results: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})

    t0 = time.perf_counter()
    for case in cases:
        c_start = time.perf_counter()
        try:
            passed, detail = _execute_case(case)
        except Exception as exc:  # pragma: no cover - defensive error capture
            passed = False
            detail = f"Unhandled {type(exc).__name__}: {exc}"
        elapsed_ms = round((time.perf_counter() - c_start) * 1000.0, 2)
        cat = case["category"]
        by_category[cat]["total"] += 1
        if passed:
            by_category[cat]["passed"] += 1
        results.append(
            {
                "id": case["id"],
                "category": cat,
                "title": case["title"],
                "passed": passed,
                "elapsed_ms": elapsed_ms,
                "detail": detail,
            }
        )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    total_count = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    failed_cases = [r for r in results if not r["passed"]]
    pass_rate = round((passed_count / total_count) * 100.0, 2) if total_count else 0.0

    category_summary = {
        cat: {
            "passed": stats["passed"],
            "total": stats["total"],
            "pass_rate_pct": round((stats["passed"] / stats["total"]) * 100.0, 2) if stats["total"] else 0.0,
        }
        for cat, stats in by_category.items()
    }

    report: dict[str, Any] = {
        "suite_name": spec.get("suite_name", "MatCalc-Agent Offline Eval Suite"),
        "version": spec.get("version", "1.0.0"),
        "total": total_count,
        "passed": passed_count,
        "failed": len(failed_cases),
        "pass_rate_pct": pass_rate,
        "elapsed_ms": total_ms,
        "by_category": category_summary,
        "failures": failed_cases,
        "results": results,
    }

    if json_output is not None:
        out_json = Path(json_output)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if md_output is not None:
        out_md = Path(md_output)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_render_markdown_report(report), encoding="utf-8", newline="\n")

    return report


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# {report['suite_name']} — Report",
        "",
        f"- **Total Cases**: `{report['total']}`",
        f"- **Passed**: `{report['passed']}`",
        f"- **Failed**: `{report['failed']}`",
        f"- **Pass Rate**: `{report['pass_rate_pct']:.2f}%`",
        f"- **Total Runtime**: `{report['elapsed_ms']} ms`",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed | Total | Pass Rate |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cat, stats in report["by_category"].items():
        lines.append(f"| `{cat}` | {stats['passed']} | {stats['total']} | {stats['pass_rate_pct']:.2f}% |")

    lines.extend(["", "## Failure Attribution", ""])
    if not report["failures"]:
        lines.append("All cases passed (`0` failures). No failure attribution required.")
    else:
        lines.extend(
            [
                "| Case ID | Category | Title | Root Cause / Detail |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for fail in report["failures"]:
            lines.append(f"| `{fail['id']}` | `{fail['category']}` | {fail['title']} | {fail['detail']} |")

    lines.extend(
        [
            "",
            "## Detailed Results",
            "",
            "| Case ID | Category | Status | Time (ms) | Detail |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
    )
    for row in report["results"]:
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"| `{row['id']}` | `{row['category']}` | **{status}** | {row['elapsed_ms']} | {row['detail']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MatCalc-Agent offline evaluation suite.")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="Path to eval cases JSON.")
    parser.add_argument("--json-out", default=str(DEFAULT_JSON_REPORT), help="Path to JSON report output.")
    parser.add_argument("--md-out", default=str(DEFAULT_MD_REPORT), help="Path to Markdown report output.")
    args = parser.parse_args(argv)

    report = run_eval_suite(
        cases_path=args.cases,
        json_output=args.json_out,
        md_output=args.md_out,
    )
    print(
        f"[EVAL] {report['suite_name']}: "
        f"{report['passed']}/{report['total']} passed ({report['pass_rate_pct']:.2f}%) "
        f"in {report['elapsed_ms']} ms"
    )
    for cat, stats in report["by_category"].items():
        print(f"  - {cat}: {stats['passed']}/{stats['total']} ({stats['pass_rate_pct']:.2f}%)")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
