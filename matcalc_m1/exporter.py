"""Lightweight ML feature exporter for parsed VASP calculation results (v0.2.1).

Pure Python standard library implementation supporting JSONL and CSV exports
with overwrite=False safety and strict Linux LF (``\\n``) line endings.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .generator import _check_overwrite_conflicts
from .parser import CalculationReport, OutcarSummary, VASP_ERROR_PATTERNS

FEATURE_COLUMNS: tuple[str, ...] = (
    "label",
    "converged",
    "energy_ev",
    "efermi_ev",
    "tot_mag",
    "max_force",
    "band_gap_ev",
    "d_band_center_ev",
    "error_fingerprints",
)


def _extract_fingerprints(errors: Iterable[str], diagnostics: Iterable[Mapping[str, Any]]) -> list[str]:
    fps: list[str] = []
    for diag in diagnostics:
        fp = diag.get("fingerprint")
        if fp and str(fp) not in fps:
            fps.append(str(fp))
    joined_errors = "\n".join(str(e) for e in errors)
    for code, _ in VASP_ERROR_PATTERNS:
        if code in joined_errors and code not in fps:
            fps.append(code)
    return fps


def normalize_calc_feature_row(item: CalculationReport | OutcarSummary | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a parsed VASP result (report, OUTCAR summary, or dict) into a flat ML feature row."""
    if isinstance(item, CalculationReport):
        data: Mapping[str, Any] = item.to_dict()
    elif isinstance(item, OutcarSummary):
        data = {"outcar": item.to_dict()}
    elif isinstance(item, Mapping):
        data = item
    else:
        raise TypeError(f"Unsupported parsed result type: {type(item).__name__}")

    outcar = data.get("outcar") if isinstance(data.get("outcar"), Mapping) else {}
    dos = data.get("dos") if isinstance(data.get("dos"), Mapping) else {}
    diagnostics = data.get("diagnostics") if isinstance(data.get("diagnostics"), list) else []

    raw_label = data.get("label") or data.get("directory") or outcar.get("source_path") or dos.get("source_path")
    label = Path(str(raw_label)).name if raw_label else "unknown"

    if "converged" in data and data["converged"] is not None:
        converged: bool | None = bool(data["converged"])
    elif outcar:
        converged = bool(outcar.get("converged_ionic") or (outcar.get("converged_electronic") and outcar.get("completed")))
    else:
        converged = None

    energy_ev = data.get("energy_ev")
    if energy_ev is None:
        energy_ev = outcar.get("energy_sigma0_ev") if outcar.get("energy_sigma0_ev") is not None else outcar.get("total_energy_ev")

    efermi_ev = data.get("efermi_ev")
    if efermi_ev is None:
        efermi_ev = outcar.get("efermi_ev") if outcar.get("efermi_ev") is not None else dos.get("efermi_ev")

    tot_mag = data.get("tot_mag") if data.get("tot_mag") is not None else outcar.get("total_magnetization")
    max_force = data.get("max_force") if data.get("max_force") is not None else outcar.get("max_force_ev_a")
    band_gap_ev = data.get("band_gap_ev") if data.get("band_gap_ev") is not None else dos.get("band_gap_ev")
    d_band_center_ev = data.get("d_band_center_ev")

    if isinstance(data.get("error_fingerprints"), list):
        error_fingerprints = [str(x) for x in data["error_fingerprints"]]
    else:
        raw_errors = outcar.get("errors") if isinstance(outcar.get("errors"), list) else []
        error_fingerprints = _extract_fingerprints(raw_errors, diagnostics)

    return {
        "label": label,
        "converged": converged,
        "energy_ev": energy_ev,
        "efermi_ev": efermi_ev,
        "tot_mag": tot_mag,
        "max_force": max_force,
        "band_gap_ev": band_gap_ev,
        "d_band_center_ev": d_band_center_ev,
        "error_fingerprints": error_fingerprints,
    }


def export_calc_features(
    parsed_results: CalculationReport | OutcarSummary | Mapping[str, Any] | Iterable[Any],
    output_path: str | Path,
    fmt: str = "jsonl",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export one or more parsed VASP calculation results to JSONL or CSV with pure LF endings."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in ("jsonl", "csv"):
        raise ValueError(f"Unsupported export format {fmt!r}; expected 'jsonl' or 'csv'.")

    out_path = Path(output_path)
    _check_overwrite_conflicts([out_path], overwrite=overwrite)

    if isinstance(parsed_results, (CalculationReport, OutcarSummary, Mapping)):
        items: list[Any] = [parsed_results]
    else:
        items = list(parsed_results)

    rows = [normalize_calc_feature_row(item) for item in items]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if norm_fmt == "jsonl":
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        out_path.write_text(text, encoding="utf-8", newline="\n")
    else:
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(FEATURE_COLUMNS), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                csv_row = {
                    k: (";".join(row[k]) if k == "error_fingerprints" else ("" if row[k] is None else row[k]))
                    for k in FEATURE_COLUMNS
                }
                writer.writerow(csv_row)

    return {
        "output_path": str(out_path),
        "format": norm_fmt,
        "count": len(rows),
        "columns": list(FEATURE_COLUMNS),
    }


def summarize_feature_dataset(
    rows: Iterable[CalculationReport | OutcarSummary | Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize a batch of parsed/exported calculation rows for downstream ML curation.

    Returns total sample count, convergence rate, mean band gap & magnetization (over
    non-null entries), per-field missing counts, error fingerprint distribution, and
    per-label/group breakdown.
    """
    normalized = [normalize_calc_feature_row(r) for r in rows]
    total = len(normalized)
    converged_count = sum(1 for r in normalized if r["converged"] is True)
    convergence_rate = round((converged_count / total) * 100.0, 2) if total else 0.0

    band_gaps = [float(r["band_gap_ev"]) for r in normalized if r["band_gap_ev"] is not None]
    mags = [float(r["tot_mag"]) for r in normalized if r["tot_mag"] is not None]

    missing_counts = {
        col: sum(1 for r in normalized if r[col] is None or (col == "label" and r[col] == "unknown"))
        for col in FEATURE_COLUMNS
        if col != "error_fingerprints"
    }

    fp_counts: dict[str, int] = {}
    groups: dict[str, dict[str, Any]] = {}
    for r in normalized:
        for fp in r["error_fingerprints"]:
            fp_counts[fp] = fp_counts.get(fp, 0) + 1
        group_key = str(r["label"]).split("_")[0] if r["label"] else "unknown"
        grp = groups.setdefault(group_key, {"count": 0, "converged": 0})
        grp["count"] += 1
        if r["converged"] is True:
            grp["converged"] += 1

    return {
        "total_samples": total,
        "converged_count": converged_count,
        "convergence_rate_pct": convergence_rate,
        "mean_band_gap_ev": round(sum(band_gaps) / len(band_gaps), 6) if band_gaps else None,
        "mean_tot_mag": round(sum(mags) / len(mags), 6) if mags else None,
        "missing_field_counts": missing_counts,
        "error_fingerprint_counts": dict(sorted(fp_counts.items())),
        "groups": groups,
    }
