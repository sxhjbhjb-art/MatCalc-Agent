"""Offline end-to-end demo for MatCalc-Agent (M4).

Demonstrates the complete safe workflow on a synthetic High-Entropy MOF / OER
slab model without requiring HPC login or external network access:
1. prepare_vasp_step (01_relax -> 02_scf -> 03_dos)
2. generate_slurm_pipeline (shared-account-safe run_all.sh)
3. parse_vasp_calc + diagnose_vasp_errors (BRMIX + ZBRENT + TOO FEW BANDS with NBANDS)
4. propose_incar_patch (read-only Diff preview -> explicit confirmed write to isolated dir)
5. plot_vasp_dos (publication-grade TDOS/PDOS PNG, with graceful fallback if matplotlib absent)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow running directly via `python examples/demo_he_mof_workflow.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matcalc_m1.parser import diagnose_vasp_errors
from mcp_server.server import (
    generate_slurm_pipeline,
    parse_vasp_calc,
    plot_vasp_dos,
    prepare_vasp_step,
    propose_incar_patch,
)

DEMO_POSCAR = """Synthetic_HE_MOF_OER_Slab
1.0
  6.0000000000  0.0000000000  0.0000000000
  0.0000000000  6.0000000000  0.0000000000
  0.0000000000  0.0000000000 20.0000000000
Fe Co Ni O
1 1 1 2
Direct
  0.0000000000  0.0000000000  0.2500000000
  0.5000000000  0.0000000000  0.2500000000
  0.0000000000  0.5000000000  0.2500000000
  0.2500000000  0.2500000000  0.3400000000
  0.0000000000  0.0000000000  0.3800000000
"""

DEMO_OUTCAR_WITH_ERRORS = """ running on   64 total cores
 k-points           NKPTS =      4   k-points in BZ     NKDIM =      4   number of bands    NBANDS=     96
 free  energy   TOTEN  =       -42.18543210 eV
 energy(sigma->0) =       -42.18120000
 E-fermi :   2.4150
 number of electron      48.0000000 magnetization       6.2500000
 ZBRENT: fatal error in bracketing
 BRMIX: very serious problems
 WARNING: TOO FEW BANDS
"""


def _write_synthetic_vaspkit_dos(dos_dir: Path) -> None:
    """Write lightweight synthetic VASPKIT TDOS.dat and PDOS_*.dat for offline plotting."""
    n_pts = 161
    energies = [-8.0 + i * (14.0 / (n_pts - 1)) for i in range(n_pts)]

    def gauss(e: float, center: float, width: float, amp: float) -> float:
        return amp * math.exp(-0.5 * ((e - center) / width) ** 2)

    tdos_lines = ["#Energy    TDOS-UP    TDOS-DOWN"]
    fe_lines = ["#Energy    s_up    s_dn    p_up    p_dn    d_up    d_dn    tot_up    tot_dn"]
    co_lines = ["#Energy    s_up    s_dn    p_up    p_dn    d_up    d_dn    tot_up    tot_dn"]
    o_lines = ["#Energy    s_up    s_dn    p_up    p_dn    d_up    d_dn    tot_up    tot_dn"]

    for e in energies:
        fe_d_up = gauss(e, -1.6, 0.7, 3.2) + gauss(e, 1.4, 0.6, 1.4)
        fe_d_dn = -(gauss(e, -1.1, 0.7, 2.5) + gauss(e, 1.8, 0.6, 1.7))
        co_d_up = gauss(e, -2.2, 0.75, 2.8) + gauss(e, 1.1, 0.65, 1.1)
        co_d_dn = -(gauss(e, -1.7, 0.75, 2.3) + gauss(e, 1.6, 0.65, 1.3))
        o_p_up = gauss(e, -3.5, 1.1, 2.6) + gauss(e, 2.4, 0.8, 0.9)
        o_p_dn = -(gauss(e, -3.5, 1.1, 2.6) + gauss(e, 2.4, 0.8, 0.9))

        tot_up = fe_d_up + co_d_up + o_p_up
        tot_dn = fe_d_dn + co_d_dn + o_p_dn

        tdos_lines.append(f"{e:10.4f} {tot_up:10.4f} {tot_dn:10.4f}")
        fe_lines.append(f"{e:10.4f} 0.05 -0.05 0.10 -0.10 {fe_d_up:10.4f} {fe_d_dn:10.4f} {fe_d_up + 0.15:10.4f} {fe_d_dn - 0.15:10.4f}")
        co_lines.append(f"{e:10.4f} 0.04 -0.04 0.08 -0.08 {co_d_up:10.4f} {co_d_dn:10.4f} {co_d_up + 0.12:10.4f} {co_d_dn - 0.12:10.4f}")
        o_lines.append(f"{e:10.4f} 0.05 -0.05 {o_p_up:10.4f} {o_p_dn:10.4f} 0.00 0.00 {o_p_up + 0.05:10.4f} {o_p_dn - 0.05:10.4f}")

    (dos_dir / "TDOS.dat").write_text("\n".join(tdos_lines) + "\n", encoding="utf-8", newline="\n")
    (dos_dir / "PDOS_Fe.dat").write_text("\n".join(fe_lines) + "\n", encoding="utf-8", newline="\n")
    (dos_dir / "PDOS_Co.dat").write_text("\n".join(co_lines) + "\n", encoding="utf-8", newline="\n")
    (dos_dir / "PDOS_O.dat").write_text("\n".join(o_lines) + "\n", encoding="utf-8", newline="\n")


def run_demo(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run the full offline MatCalc-Agent demo workflow into output_dir (or a temp dir)."""
    if output_dir is None:
        base_dir = Path(tempfile.mkdtemp(prefix="matcalc_demo_"))
    else:
        base_dir = Path(output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare 3-step workflow: 01_relax -> 02_scf -> 03_dos
    poscar_src = base_dir / "initial_POSCAR"
    poscar_src.write_text(DEMO_POSCAR, encoding="utf-8", newline="\n")

    relax_dir = base_dir / "01_relax"
    scf_dir = base_dir / "02_scf"
    dos_dir = base_dir / "03_dos"

    step1 = prepare_vasp_step(
        output_dir=str(relax_dir),
        structure_path=str(poscar_src),
        task="oer_slab",
        overwrite=True,
    )
    # Simulate converged CONTCAR from relax step
    (relax_dir / "CONTCAR").write_text(DEMO_POSCAR, encoding="utf-8", newline="\n")

    step2 = prepare_vasp_step(
        output_dir=str(scf_dir),
        prev_dir=str(relax_dir),
        next_step="scf",
        overwrite=True,
    )
    # Simulate converged CONTCAR and CHGCAR from scf step
    (scf_dir / "CONTCAR").write_text(DEMO_POSCAR, encoding="utf-8", newline="\n")
    (scf_dir / "CHGCAR").write_text("Synthetic CHGCAR placeholder\n", encoding="utf-8", newline="\n")

    step3 = prepare_vasp_step(
        output_dir=str(dos_dir),
        prev_dir=str(scf_dir),
        next_step="dos",
        overwrite=True,
    )

    # 2. Generate shared-account-safe Slurm 3-step master script
    run_all_path = base_dir / "run_all.sh"
    pipeline_res = generate_slurm_pipeline(
        output_path=str(run_all_path),
        relax_dir="01_relax",
        scf_dir="02_scf",
        dos_dir="03_dos",
        overwrite=True,
    )

    # 3. Simulate OUTCAR error log and run read-only parse + KB diagnostics
    outcar_path = scf_dir / "OUTCAR"
    outcar_path.write_text(DEMO_OUTCAR_WITH_ERRORS, encoding="utf-8", newline="\n")
    parsed_scf = parse_vasp_calc(target_path=str(scf_dir))
    diagnostics = diagnose_vasp_errors(outcar_path)

    # 4. Two-step safe INCAR patching: preview diff first, then confirmed apply to isolated dir
    patched_dir = base_dir / "02_scf_patched"
    preview_res = propose_incar_patch(
        incar_path=str(scf_dir / "INCAR"),
        from_outcar_path=str(outcar_path),
        output_dir=str(patched_dir),
        confirmed=False,
    )
    applied_res = propose_incar_patch(
        incar_path=str(scf_dir / "INCAR"),
        from_outcar_path=str(outcar_path),
        output_dir=str(patched_dir),
        confirmed=True,
        overwrite=True,
    )

    # 5. Synthetic VASPKIT DOS plotting (graceful fallback if matplotlib/numpy unavailable)
    _write_synthetic_vaspkit_dos(dos_dir)
    dos_png = base_dir / "dos_demo.png"
    plot_status: dict[str, Any]
    try:
        plot_res = plot_vasp_dos(
            source_path=str(dos_dir),
            output_path=str(dos_png),
            elements=["Fe", "Co", "O"],
            orbital="d",
            show_d_band_center=True,
            d_band_element="Fe",
            title="Synthetic HE-MOF OER Slab TDOS / PDOS (Demo)",
        )
        plot_status = {"status": "rendered", **plot_res}
    except ImportError as exc:
        plot_status = {
            "status": "degraded_missing_plot_deps",
            "reason": f"Skipped PNG rendering because optional plotting dependencies are unavailable: {exc}",
            "output_path": None,
        }

    summary = {
        "output_dir": str(base_dir),
        "steps": {
            "01_relax": step1["files"],
            "02_scf": step2["files"],
            "03_dos": step3["files"],
        },
        "pipeline_script": pipeline_res["output_path"],
        "diagnostics_fingerprints": [d["fingerprint"] for d in diagnostics],
        "parsed_errors_count": len((parsed_scf.get("outcar") or {}).get("errors", [])),
        "patch_preview": {
            "applied": preview_res["applied"],
            "requires_confirmation": preview_res["requires_confirmation"],
            "changed_keys": preview_res["changed_keys"],
            "added_keys": preview_res["added_keys"],
        },
        "patch_applied": {
            "applied": applied_res["applied"],
            "output_path": applied_res["output_path"],
        },
        "plot": plot_status,
    }
    summary_path = base_dir / "demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline MatCalc-Agent end-to-end workflow demo.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional target directory for demo outputs (defaults to a fresh temporary directory).",
    )
    args = parser.parse_args(argv)
    summary = run_demo(output_dir=args.output_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
