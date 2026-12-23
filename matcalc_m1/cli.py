"""Unified CLI entry point for MatCalc-Agent M1 (`prepare`, `next-step`, `pipeline`, `parse`, `plot-dos`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .diagnostics_kb import search_diagnostics_kb
from .exporter import export_calc_features
from .generator import (
    PRESET_INCAR,
    SlurmConfig,
    VaspInputConfig,
    _check_overwrite_conflicts,
    prepare_calculation,
    prepare_next_step,
)
from .oer_energetics import compute_oer_free_energies, format_oer_summary_markdown
from .parser import (
    DosData,
    diagnose_vasp_errors,
    parse_calculation_dir,
    parse_outcar,
    parse_vaspkit_dos,
    parse_vasprun,
)
from .patcher import apply_incar_patch, build_incar_patch, collect_updates_from_diagnostics
from .pipeline import PipelineConfig, generate_run_all_script
from .plotter import PlotConfig, plot_dos


def _parse_incar_scalar(raw: str) -> Any:
    val = raw.strip()
    lower = val.lower()
    if lower in ("true", ".true."):
        return True
    if lower in ("false", ".false."):
        return False
    try:
        if any(ch in val for ch in (".", "e", "E")):
            return float(val)
        return int(val)
    except ValueError:
        return val


def _parse_incar_overrides(
    kv_list: Sequence[str] | None,
    json_str: str | None,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if json_str:
        loaded = json.loads(json_str)
        if not isinstance(loaded, dict):
            raise ValueError("--incar-json must be a JSON object mapping INCAR keys to values.")
        overrides.update(loaded)
    if kv_list:
        for item in kv_list:
            if "=" not in item:
                raise ValueError(f"Invalid --incar entry '{item}'. Expected KEY=VALUE format.")
            key, raw_val = item.split("=", 1)
            key = key.strip()
            if not key:
                raise ValueError(f"Empty INCAR key in --incar entry '{item}'.")
            overrides[key] = _parse_incar_scalar(raw_val)
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matcalc-m1",
        description="MatCalc-Agent M1 CLI: VASP/Slurm preparation, multi-step workflow, pipeline, parsing, and DOS plotting.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. prepare
    p_prep = subparsers.add_parser("prepare", help="Generate VASP input files and Slurm script.")
    p_prep.add_argument("--structure", "-s", required=True, help="Input structure file (CIF, POSCAR, etc.).")
    p_prep.add_argument("--output", "-o", required=True, help="Output directory for VASP inputs & sub.sh.")
    p_prep.add_argument(
        "--task",
        default="relax",
        choices=sorted(PRESET_INCAR.keys()),
        help="Calculation preset (default: relax).",
    )
    p_prep.add_argument("--encut", type=int, default=None, help="Override ENCUT (eV).")
    p_prep.add_argument("--kpoints", type=int, nargs=3, metavar=("KX", "KY", "KZ"), help="Explicit k-mesh.")
    p_prep.add_argument("--kspacing", type=float, default=0.25, help="Automatic k-spacing in Angstrom^-1.")
    p_prep.add_argument("--vdw-d3", action="store_true", help="Enable DFT-D3(BJ) dispersion (IVDW=12).")
    p_prep.add_argument("--no-spin", action="store_true", help="Disable spin polarization (ISPIN=1).")
    p_prep.add_argument("--job-name", default="vasp_job", help="Slurm job name.")
    p_prep.add_argument("--partition", default="amd_256", help="Slurm partition.")
    p_prep.add_argument("--nodes", type=int, default=1, help="Number of Slurm nodes.")
    p_prep.add_argument("--ntasks-per-node", type=int, default=64, help="MPI ranks per node.")
    p_prep.add_argument("--walltime", default="24:00:00", help="Slurm walltime limit.")
    p_prep.add_argument("--vasp-cmd", default="mpirun -np $SLURM_NTASKS vasp_std", help="VASP launch command.")
    p_prep.add_argument("--overwrite", action="store_true", help="Overwrite existing target files if present.")
    p_prep.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")

    # 2. next-step
    p_next = subparsers.add_parser(
        "next-step",
        help="Prepare the next VASP step (e.g. relax -> scf, scf -> dos) with CONTCAR-first fallback.",
    )
    p_next.add_argument("--prev-dir", required=True, help="Previous calculation directory (contains CONTCAR/POSCAR).")
    p_next.add_argument("--output", "-o", required=True, help="Destination directory for the next step.")
    p_next.add_argument(
        "--target-step",
        "--next-step",
        dest="target_step",
        required=True,
        help="Target step name (e.g. scf, dos, oer_slab, relax, or 'relax -> scf').",
    )
    p_next.add_argument("--encut", type=int, default=None, help="Override ENCUT (eV).")
    p_next.add_argument("--kpoints", type=int, nargs=3, metavar=("KX", "KY", "KZ"), help="Explicit k-mesh.")
    p_next.add_argument("--kspacing", type=float, default=None, help="Automatic k-spacing in Angstrom^-1.")
    p_next.add_argument("--vdw-d3", action="store_true", help="Enable DFT-D3(BJ) dispersion (IVDW=12).")
    p_next.add_argument("--no-spin", action="store_true", help="Disable spin polarization (ISPIN=1).")
    p_next.add_argument(
        "--incar",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Custom INCAR override (repeatable, e.g. --incar NEDOS=4001 --incar ISMEAR=0).",
    )
    p_next.add_argument(
        "--incar-json",
        default=None,
        help='JSON object of INCAR overrides (e.g. \'{"NEDOS": 4001, "ISMEAR": 0}\').',
    )
    p_next.add_argument("--job-name", default=None, help="Slurm job name (defaults to vasp_<step>).")
    p_next.add_argument("--partition", default="amd_256", help="Slurm partition.")
    p_next.add_argument("--nodes", type=int, default=1, help="Number of Slurm nodes.")
    p_next.add_argument("--ntasks-per-node", type=int, default=64, help="MPI ranks per node.")
    p_next.add_argument("--walltime", default="24:00:00", help="Slurm walltime limit.")
    p_next.add_argument("--vasp-cmd", default="mpirun -np $SLURM_NTASKS vasp_std", help="VASP launch command.")
    p_next.add_argument("--overwrite", action="store_true", help="Overwrite existing target files if present.")
    p_next.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")

    # 3. pipeline (alias: run-all)
    p_pipe = subparsers.add_parser(
        "pipeline",
        aliases=["run-all"],
        help="Generate a shared-account-safe 3-step Slurm master script (run_all.sh).",
    )
    p_pipe.add_argument("--output", "-o", default="run_all.sh", help="Output path for run_all.sh (default: run_all.sh).")
    p_pipe.add_argument("--relax-dir", default="01_relax", help="Relaxation step directory (default: 01_relax).")
    p_pipe.add_argument("--scf-dir", default="02_scf", help="SCF step directory (default: 02_scf).")
    p_pipe.add_argument("--dos-dir", default="03_dos", help="DOS step directory (default: 03_dos).")
    p_pipe.add_argument("--poll-interval", type=int, default=30, help="Job-ID polling interval in seconds (default: 30).")
    p_pipe.add_argument("--timeout", type=int, default=86400, help="Per-step wait timeout in seconds (default: 86400).")
    p_pipe.add_argument("--run-vaspkit", action="store_true", help="Enable optional VASPKIT TDOS/PDOS export after DOS.")
    p_pipe.add_argument(
        "--fallback-poscar",
        action="store_true",
        help="Fall back to POSCAR with a warning if CONTCAR is empty instead of aborting.",
    )
    p_pipe.add_argument("--overwrite", action="store_true", help="Overwrite existing run_all.sh if present.")
    p_pipe.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")

    # 4. parse
    p_parse = subparsers.add_parser("parse", help="Parse OUTCAR, vasprun.xml, or a calculation directory.")
    p_parse.add_argument("target", help="Path to OUTCAR, vasprun.xml, or calculation directory.")
    p_parse.add_argument("--output-json", default=None, help="Optional path to save parsed JSON.")
    p_parse.add_argument("--json", action="store_true", dest="as_json", help="Print JSON to stdout.")
    p_parse.add_argument("--no-pymatgen", action="store_true", help="Force stdlib XML parser for vasprun.xml.")

    # 5. plot-dos
    p_plot = subparsers.add_parser("plot-dos", help="Render publication-grade TDOS/PDOS plot.")
    p_plot.add_argument(
        "source",
        help="Path to vasprun.xml, VASPKIT directory (with TDOS.dat), or parsed DOS JSON file.",
    )
    p_plot.add_argument("--output", "-o", required=True, help="Output image path (e.g. dos.png or dos.pdf).")
    p_plot.add_argument("--elements", nargs="*", default=None, help="Elements to plot in PDOS.")
    p_plot.add_argument("--orbital", default="tot", choices=["tot", "s", "p", "d", "f"], help="Orbital channel.")
    p_plot.add_argument("--xlim", type=float, nargs=2, default=[-8.0, 6.0], metavar=("EMIN", "EMAX"))
    p_plot.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"))
    p_plot.add_argument("--sigma", type=float, default=0.0, help="Gaussian broadening sigma (eV).")
    p_plot.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    p_plot.add_argument("--title", default=None, help="Optional plot title.")
    p_plot.add_argument("--no-tdos", action="store_true", help="Hide Total DOS curve.")
    p_plot.add_argument("--d-band-center", action="store_true", help="Annotate d-band center.")
    p_plot.add_argument("--d-band-element", default=None, help="Element for d-band center calculation.")

    # 6. diagnose
    p_diag = subparsers.add_parser(
        "diagnose",
        help="Read-only VASP error diagnostics and local knowledge base search.",
    )
    p_diag.add_argument("--outcar", default=None, help="Path to OUTCAR file or calculation directory.")
    p_diag.add_argument("--text", default=None, help="Raw OUTCAR error snippet text.")
    p_diag.add_argument("--query", default=None, help="Keyword/symptom query to search the diagnostics KB.")
    p_diag.add_argument("--top-k", type=int, default=3, help="Maximum KB results to return (default: 3).")
    p_diag.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")

    # 7. patch-incar
    p_patch = subparsers.add_parser(
        "patch-incar",
        help="Preview unified diff for INCAR updates; writes only when BOTH --apply and --confirm are passed.",
    )
    p_patch.add_argument("--incar", required=True, help="Path to source INCAR file.")
    p_patch.add_argument(
        "--set",
        dest="set_items",
        action="append",
        default=None,
        metavar="KEY=VAL",
        help="INCAR parameter update (repeatable, e.g. --set ALGO=Normal --set AMIX=0.1).",
    )
    p_patch.add_argument(
        "--from-diag",
        default=None,
        help="Path to OUTCAR file or calculation directory to auto-collect concrete diagnostic INCAR suggestions.",
    )
    p_patch.add_argument(
        "--output-dir",
        default=None,
        help="Optional separate output directory for patched INCAR (preferred over in-place edits).",
    )
    p_patch.add_argument("--apply", action="store_true", help="Request writing the patched INCAR (must pair with --confirm).")
    p_patch.add_argument("--confirm", action="store_true", help="Explicit confirmation gate required alongside --apply.")
    p_patch.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output_dir/INCAR (or in-place with --no-backup).")
    p_patch.add_argument("--no-backup", action="store_true", help="Disable automatic .bak backup during in-place update.")
    p_patch.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")

    # 8. export-features
    p_exp = subparsers.add_parser(
        "export-features",
        help="Export parsed VASP calculation results to JSONL or CSV for downstream ML/GNN pipelines.",
    )
    p_exp.add_argument(
        "--input",
        required=True,
        dest="input_path",
        help="Path to a parsed JSON file (object/list) or a VASP calculation/root directory.",
    )
    p_exp.add_argument("--output", required=True, help="Output path for exported JSONL or CSV file.")
    p_exp.add_argument(
        "--format",
        default="jsonl",
        choices=("jsonl", "csv"),
        dest="fmt",
        help="Export format: jsonl (default) or csv.",
    )
    p_exp.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file.")
    p_exp.add_argument("--json", action="store_true", dest="as_json", help="Print JSON summary.")

    # 9. oer-summary
    p_oer = subparsers.add_parser(
        "oer-summary",
        help="Compute 4-step OER free energies (dG1-dG4) and theoretical overpotential from JSON.",
    )
    p_oer.add_argument("--input", required=True, dest="input_path", help="Path to OER energies JSON file.")
    p_oer.add_argument("--u-electrode", type=float, default=None, help="Override applied electrode potential U (V).")
    p_oer.add_argument("--ph", type=float, default=None, help="Override solution pH.")
    p_oer.add_argument("--output", default=None, help="Optional Markdown summary output file path.")
    p_oer.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing --output file.")
    p_oer.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")

    return parser


def _cmd_prepare(args: argparse.Namespace) -> int:
    vasp_cfg = VaspInputConfig(
        task=args.task,
        encut=args.encut,
        kpoints=tuple(args.kpoints) if args.kpoints else None,
        kspacing=args.kspacing,
        vdw_d3=args.vdw_d3,
        spin_polarized=not args.no_spin,
    )
    slurm_cfg = SlurmConfig(
        job_name=args.job_name,
        partition=args.partition,
        nodes=args.nodes,
        ntasks_per_node=args.ntasks_per_node,
        walltime=args.walltime,
        vasp_cmd=args.vasp_cmd,
    )
    try:
        generated = prepare_calculation(
            structure_path=args.structure,
            output_dir=args.output,
            vasp_config=vasp_cfg,
            slurm_config=slurm_cfg,
            overwrite=args.overwrite,
        )
    except FileExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {k: str(v) for k, v in generated.items()}
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Prepared VASP ({args.task}) inputs in {args.output}:")
        for name, path in payload.items():
            print(f"  - {name}: {path}")
    return 0


def _cmd_next_step(args: argparse.Namespace) -> int:
    try:
        user_incar = _parse_incar_overrides(args.incar, args.incar_json)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    step_label = args.target_step.split("->")[-1].strip().lower()
    slurm_cfg = SlurmConfig(
        job_name=args.job_name or f"vasp_{step_label}",
        partition=args.partition,
        nodes=args.nodes,
        ntasks_per_node=args.ntasks_per_node,
        walltime=args.walltime,
        vasp_cmd=args.vasp_cmd,
    )

    try:
        result = prepare_next_step(
            prev_dir=args.prev_dir,
            next_dir=args.output,
            next_step=args.target_step,
            overwrite=args.overwrite,
            slurm_config=slurm_cfg,
            user_incar_settings=user_incar if user_incar else None,
            encut=args.encut,
            kpoints=tuple(args.kpoints) if args.kpoints else None,
            kspacing=args.kspacing,
            vdw_d3=True if args.vdw_d3 else None,
            spin_polarized=False if args.no_spin else None,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Prepared next VASP step ({result['next_step']}) in {result['next_dir']}:")
        print(f"  - structure_source: {result['structure_source']}")
        print(f"  - used_fallback: {result['used_fallback']}")
        print(f"  - chgcar_ready: {result['chgcar_ready']}")
        for name, path in result["files"].items():
            print(f"  - {name}: {path}")
        if result["notes"]:
            print("  Notes:")
            for note in result["notes"]:
                print(f"    * {note}")
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        relax_dir=args.relax_dir,
        scf_dir=args.scf_dir,
        dos_dir=args.dos_dir,
        poll_interval_s=args.poll_interval,
        timeout_s=args.timeout,
        run_vaspkit=args.run_vaspkit,
        fallback_poscar_on_empty_contcar=args.fallback_poscar,
    )
    out_path = Path(args.output)
    try:
        generate_run_all_script(config=cfg, output_path=out_path, overwrite=args.overwrite)
    except (FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {
        "output_path": str(out_path),
        "relax_dir": cfg.relax_dir,
        "scf_dir": cfg.scf_dir,
        "dos_dir": cfg.dos_dir,
        "poll_interval_s": cfg.poll_interval_s,
        "timeout_s": cfg.timeout_s,
        "run_vaspkit": cfg.run_vaspkit,
        "fallback_poscar_on_empty_contcar": cfg.fallback_poscar_on_empty_contcar,
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Generated shared-account-safe Slurm pipeline script: {out_path}")
        print(
            f"  steps: {cfg.relax_dir} -> {cfg.scf_dir} -> {cfg.dos_dir} "
            f"(poll={cfg.poll_interval_s}s, timeout={cfg.timeout_s}s, run_vaspkit={cfg.run_vaspkit})"
        )
    return 0


def _cmd_parse(args: argparse.Namespace) -> int:
    target = Path(args.target)
    use_pmg = not args.no_pymatgen

    if target.is_dir():
        data = parse_calculation_dir(target, use_pymatgen=use_pmg).to_dict()
    elif target.name.endswith(".xml"):
        data = parse_vasprun(target, use_pymatgen=use_pmg).to_dict()
    else:
        data = parse_outcar(target).to_dict()

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    if args.as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(f"Parsed target: {target}")
        if "outcar" in data and data["outcar"]:
            o = data["outcar"]
            print(
                f"  OUTCAR: completed={o['completed']}, ionic_conv={o['converged_ionic']}, "
                f"TOTEN={o['total_energy_ev']} eV, E_F={o['efermi_ev']} eV, max_F={o['max_force_ev_a']} eV/A"
            )
        elif "converged_ionic" in data:
            print(
                f"  OUTCAR: completed={data['completed']}, ionic_conv={data['converged_ionic']}, "
                f"TOTEN={data['total_energy_ev']} eV, E_F={data['efermi_ev']} eV, max_F={data['max_force_ev_a']} eV/A"
            )
        dos_dict = data.get("dos") if "dos" in data else (data if "energies_ev" in data else None)
        if dos_dict:
            elems = list(dos_dict.get("pdos", {}).keys())
            print(
                f"  DOS: points={len(dos_dict['energies_ev'])}, spin={dos_dict['is_spin_polarized']}, "
                f"E_F={dos_dict['efermi_ev']} eV, gap={dos_dict['band_gap_ev']} eV, elements={elems}"
            )
    return 0


def _load_dos_source(source: Path) -> DosData:
    if source.is_dir():
        if (source / "vasprun.xml").exists():
            return parse_vasprun(source / "vasprun.xml")
        return parse_vaspkit_dos(source)
    if source.suffix.lower() == ".json":
        raw = json.loads(source.read_text(encoding="utf-8"))
        dos_raw = raw["dos"] if "dos" in raw and raw["dos"] is not None else raw
        return DosData(**dos_raw)
    return parse_vasprun(source)


def _cmd_plot_dos(args: argparse.Namespace) -> int:
    dos_data = _load_dos_source(Path(args.source))
    cfg = PlotConfig(
        xlim=(args.xlim[0], args.xlim[1]),
        ylim=(args.ylim[0], args.ylim[1]) if args.ylim else None,
        dpi=args.dpi,
        sigma=args.sigma,
        show_tdos=not args.no_tdos,
        elements=args.elements,
        orbital=args.orbital,
        show_d_band_center=args.d_band_center,
        d_band_element=args.d_band_element,
        title=args.title,
    )
    saved = plot_dos(dos_data, args.output, config=cfg)
    print(f"Saved DOS figure to: {saved}")
    return 0


def _resolve_outcar_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_dir():
        return p / "OUTCAR"
    return p


def _cmd_diagnose(args: argparse.Namespace) -> int:
    if not args.outcar and not args.text and not args.query:
        print("Error: Provide at least one of --outcar, --text, or --query.", file=sys.stderr)
        return 2

    diagnostics: list[dict[str, Any]] = []
    kb_results: list[dict[str, Any]] = []

    try:
        if args.outcar:
            outcar_file = _resolve_outcar_path(args.outcar)
            summary = parse_outcar(outcar_file)
            diagnostics.extend(diagnose_vasp_errors(summary))
        if args.text:
            diagnostics.extend(diagnose_vasp_errors(args.text))
        if args.query:
            kb_results = search_diagnostics_kb(args.query, top_k=args.top_k)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {
        "diagnostics": diagnostics,
        "kb_results": kb_results,
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if diagnostics:
            print(f"Detected {len(diagnostics)} VASP error fingerprint(s):")
            for item in diagnostics:
                print(f"  - [{item['severity'].upper()}] {item['fingerprint']}: {item['incars_suggestions']}")
                print(f"    rationale: {item['rationale']}")
        elif args.outcar or args.text:
            print("No known VASP error fingerprints detected.")
        if kb_results:
            print(f"Knowledge base top-{len(kb_results)} matches:")
            for kb in kb_results:
                print(f"  - {kb['id']} ({kb['fingerprint']}, score={kb['score']}): {kb['summary']}")
                print(f"    recommended_incar: {kb['recommended_incar']}")
    return 0


def _cmd_patch_incar(args: argparse.Namespace) -> int:
    updates: dict[str, Any] = {}
    skipped_suggestions: dict[str, str] = {}

    try:
        if args.from_diag:
            outcar_file = _resolve_outcar_path(args.from_diag)
            summary = parse_outcar(outcar_file)
            diags = diagnose_vasp_errors(summary)
            diag_updates, skipped_suggestions = collect_updates_from_diagnostics(diags)
            updates.update(diag_updates)

        cli_updates = _parse_incar_overrides(args.set_items, None)
        updates.update(cli_updates)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not updates:
        print("Error: No concrete INCAR updates specified (use --set KEY=VAL or --from-diag).", file=sys.stderr)
        return 2

    should_apply = bool(args.apply and args.confirm)

    try:
        if not should_apply:
            preview = build_incar_patch(args.incar, updates, allow_overwrite=args.overwrite)
            payload: dict[str, Any] = {
                "applied": False,
                "requires_confirmation": True,
                "incar_path": preview["incar_path"],
                "output_dir": args.output_dir,
                "changed_keys": preview["changed_keys"],
                "added_keys": preview["added_keys"],
                "unchanged_keys": preview["unchanged_keys"],
                "diff": preview["diff"],
                "skipped_suggestions": skipped_suggestions,
                "message": "Preview only (not written to disk). Pass both --apply and --confirm to write.",
            }
            if args.as_json:
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                print("INCAR Patch Preview (NOT written to disk; pass BOTH --apply and --confirm to apply):")
                if preview["diff"]:
                    print(preview["diff"], end="" if preview["diff"].endswith("\n") else "\n")
                else:
                    print("  (No changes required; INCAR already matches requested parameters.)")
                if skipped_suggestions:
                    print(f"  Skipped non-concrete suggestions (set manually): {skipped_suggestions}")
            return 0

        applied_res = apply_incar_patch(
            args.incar,
            updates,
            output_dir=args.output_dir,
            backup=not args.no_backup,
            confirmed=True,
            overwrite=args.overwrite,
        )
        applied_res["requires_confirmation"] = False
        applied_res["skipped_suggestions"] = skipped_suggestions
        if args.as_json:
            print(json.dumps(applied_res, indent=2, ensure_ascii=False))
        else:
            print(f"Applied INCAR patch -> {applied_res['output_path']}")
            if applied_res["backup_path"]:
                print(f"  backup: {applied_res['backup_path']}")
            print(f"  changed_keys: {applied_res['changed_keys']}, added_keys: {applied_res['added_keys']}")
            if skipped_suggestions:
                print(f"  Skipped non-concrete suggestions (set manually): {skipped_suggestions}")
        return 0
    except (FileNotFoundError, FileExistsError, PermissionError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _collect_export_inputs(input_path: Path) -> list[Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    if input_path.is_file():
        data = json.loads(input_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]

    marker_names = ("OUTCAR", "vasprun.xml", "TDOS.dat")
    if any((input_path / m).is_file() for m in marker_names):
        return [parse_calculation_dir(input_path, use_pymatgen=False)]

    calc_dirs = sorted(
        {
            p.parent
            for m in marker_names
            for p in input_path.rglob(m)
            if p.is_file()
        }
    )
    if not calc_dirs:
        raise ValueError(f"No VASP calculation directories found under: {input_path}")
    return [parse_calculation_dir(d, use_pymatgen=False) for d in calc_dirs]


def _cmd_export_features(args: argparse.Namespace) -> int:
    try:
        parsed_items = _collect_export_inputs(Path(args.input_path))
        result = export_calc_features(
            parsed_items,
            output_path=args.output,
            fmt=args.fmt,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Exported {result['count']} record(s) ({result['format']}) -> {result['output_path']}")
    return 0


def _cmd_oer_summary(args: argparse.Namespace) -> int:
    in_path = Path(args.input_path)
    try:
        if not in_path.is_file():
            raise FileNotFoundError(f"OER input JSON not found: {in_path}")
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("OER input JSON must be an object.")

        energies = payload.get("energies_ev", payload)
        zpe_corr = payload.get("zpe_tds_corr") if "zpe_tds_corr" in payload else None
        u_val = args.u_electrode if args.u_electrode is not None else float(payload.get("u_electrode_v", 0.0))
        ph_val = args.ph if args.ph is not None else float(payload.get("ph", 0.0))
        label = str(payload.get("label") or in_path.stem)

        result = compute_oer_free_energies(
            energies,
            zpe_tds_corr=zpe_corr,
            u_electrode_v=u_val,
            ph=ph_val,
        )
        md_text = format_oer_summary_markdown(result, label=label)

        if args.output:
            out_path = Path(args.output)
            _check_overwrite_conflicts([out_path], overwrite=args.overwrite)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md_text, encoding="utf-8", newline="\n")
            result["output_path"] = str(out_path)
    except (FileNotFoundError, FileExistsError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(md_text, end="" if md_text.endswith("\n") else "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return _cmd_prepare(args)
    if args.command == "next-step":
        return _cmd_next_step(args)
    if args.command in ("pipeline", "run-all"):
        return _cmd_pipeline(args)
    if args.command == "parse":
        return _cmd_parse(args)
    if args.command == "plot-dos":
        return _cmd_plot_dos(args)
    if args.command == "diagnose":
        return _cmd_diagnose(args)
    if args.command == "patch-incar":
        return _cmd_patch_incar(args)
    if args.command == "export-features":
        return _cmd_export_features(args)
    if args.command == "oer-summary":
        return _cmd_oer_summary(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
