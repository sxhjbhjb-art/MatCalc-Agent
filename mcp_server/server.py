"""MatCalc-Agent M2 MCP Server MVP (stdio transport + dependency-free tool registry).

Exposes three core tools built directly on top of ``matcalc_m1`` pure functions:
1. ``prepare_vasp_step``: Initial VASP/Slurm preparation or multi-step transition (``prepare_next_step``).
2. ``parse_vasp_calc``: Parse calculation directory, ``OUTCAR``, ``vasprun.xml``, or VASPKIT DOS folder.
3. ``plot_vasp_dos``: Render publication-grade TDOS/PDOS figures with optional d-band center metadata.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from matcalc_m1.generator import (
    PRESET_INCAR,
    SlurmConfig,
    VaspInputConfig,
    prepare_calculation,
    prepare_next_step,
)
from matcalc_m1.oer_energetics import compute_oer_free_energies, format_oer_summary_markdown
from matcalc_m1.parser import (
    DosData,
    diagnose_vasp_errors,
    parse_calculation_dir,
    parse_outcar,
    parse_vaspkit_dos,
    parse_vasprun,
)
from matcalc_m1.patcher import (
    apply_incar_patch,
    build_incar_patch,
    collect_updates_from_diagnostics,
)
from matcalc_m1.pipeline import PipelineConfig, generate_run_all_script
from matcalc_m1.plotter import PlotConfig, compute_d_band_center, plot_dos

FastMCP: Any = None
MCP_BACKEND: str | None = None

try:  # pragma: no cover - environment dependent
    from mcp.server.fastmcp import FastMCP as _StdFastMCP

    FastMCP = _StdFastMCP
    MCP_BACKEND = "mcp.server.fastmcp"
except ImportError:  # pragma: no cover - environment dependent
    try:
        from fastmcp import FastMCP as _AltFastMCP

        FastMCP = _AltFastMCP
        MCP_BACKEND = "fastmcp"
    except ImportError:
        FastMCP = None
        MCP_BACKEND = None

HAS_MCP = FastMCP is not None


def _build_slurm_config(
    *,
    default_job_name: str,
    job_name: str | None = None,
    partition: str = "amd_256",
    nodes: int = 1,
    ntasks_per_node: int = 64,
    walltime: str = "24:00:00",
    vasp_cmd: str = "mpirun -np $SLURM_NTASKS vasp_std",
    modules: Sequence[str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    post_commands: Sequence[str] | None = None,
) -> SlurmConfig:
    cfg = SlurmConfig(
        job_name=job_name or default_job_name,
        partition=partition,
        nodes=int(nodes),
        ntasks_per_node=int(ntasks_per_node),
        walltime=walltime,
        vasp_cmd=vasp_cmd,
    )
    if modules is not None:
        cfg.modules = [str(m) for m in modules]
    if extra_env is not None:
        cfg.extra_env = {str(k): str(v) for k, v in extra_env.items()}
    if post_commands is not None:
        cfg.post_commands = [str(cmd) for cmd in post_commands]
    return cfg


def prepare_vasp_step(
    output_dir: str,
    structure_path: str | None = None,
    prev_dir: str | None = None,
    task: str | None = None,
    next_step: str | None = None,
    overwrite: bool = False,
    encut: int | None = None,
    kpoints: Sequence[int] | None = None,
    kspacing: float = 0.25,
    kpoint_style: str = "Gamma",
    vdw_d3: bool = False,
    spin_polarized: bool = True,
    user_incar_settings: Mapping[str, Any] | None = None,
    job_name: str | None = None,
    partition: str = "amd_256",
    nodes: int = 1,
    ntasks_per_node: int = 64,
    walltime: str = "24:00:00",
    vasp_cmd: str = "mpirun -np $SLURM_NTASKS vasp_std",
    modules: Sequence[str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    post_commands: Sequence[str] | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Prepare either an initial VASP calculation or the next workflow step.

    - Pass ``prev_dir`` (with ``next_step`` or ``task``) to transition from a
      previous step via ``prepare_next_step`` (prefers ``CONTCAR``, falls back
      to ``POSCAR``, checks ``CHGCAR`` for DOS).
    - Pass ``structure_path`` (with ``task``, default ``"relax"``) to create a
      new calculation directory via ``prepare_calculation``.
    """
    if prev_dir is None and structure_path is None:
        raise ValueError("Provide either `structure_path` (initial step) or `prev_dir` (next step).")

    kp_tuple: tuple[int, int, int] | None = None
    if kpoints is not None:
        if len(kpoints) != 3:
            raise ValueError("`kpoints` must be a 3-element integer sequence [kx, ky, kz].")
        kp_tuple = (int(kpoints[0]), int(kpoints[1]), int(kpoints[2]))

    if prev_dir is not None:
        step_name = next_step or task
        if not step_name:
            raise ValueError("When `prev_dir` is provided, specify `next_step` (or `task`).")
        slurm_cfg = _build_slurm_config(
            default_job_name=f"vasp_{step_name.split('->')[-1].strip().lower()}",
            job_name=job_name,
            partition=partition,
            nodes=nodes,
            ntasks_per_node=ntasks_per_node,
            walltime=walltime,
            vasp_cmd=vasp_cmd,
            modules=modules,
            extra_env=extra_env,
            post_commands=post_commands,
        )
        result = prepare_next_step(
            prev_dir=prev_dir,
            next_dir=output_dir,
            next_step=step_name,
            overwrite=overwrite,
            slurm_config=slurm_cfg,
            user_incar_settings=dict(user_incar_settings) if user_incar_settings else None,
            encut=encut,
            kpoints=kp_tuple,
            kspacing=kspacing,
            kpoint_style=kpoint_style,
            vdw_d3=vdw_d3,
            spin_polarized=spin_polarized,
            backend=backend,
        )
        result["mode"] = "next_step"
        return result

    # Initial step preparation
    assert structure_path is not None
    step_name = (task or next_step or "relax").strip().lower()
    vasp_cfg = VaspInputConfig(
        task=step_name,
        encut=encut,
        kpoints=kp_tuple,
        kspacing=kspacing,
        kpoint_style=kpoint_style,
        vdw_d3=vdw_d3,
        spin_polarized=spin_polarized,
        incar_overrides=dict(user_incar_settings) if user_incar_settings else {},
    )
    slurm_cfg = _build_slurm_config(
        default_job_name=f"vasp_{step_name}",
        job_name=job_name,
        partition=partition,
        nodes=nodes,
        ntasks_per_node=ntasks_per_node,
        walltime=walltime,
        vasp_cmd=vasp_cmd,
        modules=modules,
        extra_env=extra_env,
        post_commands=post_commands,
    )
    generated = prepare_calculation(
        structure_path=structure_path,
        output_dir=output_dir,
        vasp_config=vasp_cfg,
        slurm_config=slurm_cfg,
        backend=backend,
        overwrite=overwrite,
    )
    return {
        "mode": "initial",
        "task": step_name,
        "structure_source": str(Path(structure_path)),
        "output_dir": str(Path(output_dir)),
        "files": {name: str(path) for name, path in generated.items()},
        "notes": [
            f"Prepared initial VASP ({step_name}) inputs and Linux-LF Slurm script in {output_dir}."
        ],
    }


def parse_vasp_calc(
    target_path: str,
    use_pymatgen: bool = True,
    output_json: str | None = None,
) -> dict[str, Any]:
    """Parse a VASP calculation directory, ``OUTCAR``, ``vasprun.xml``, or VASPKIT DOS output."""
    target = Path(target_path)
    if not target.exists():
        raise FileNotFoundError(f"Target path not found: {target}")

    payload: dict[str, Any]
    if target.is_dir():
        report = parse_calculation_dir(target, use_pymatgen=use_pymatgen)
        payload = {
            "target_path": str(target),
            "target_type": "directory",
            **report.to_dict(),
        }
        if report.outcar is not None:
            payload["diagnostics"] = diagnose_vasp_errors(report.outcar)
    elif target.suffix.lower() == ".xml":
        dos = parse_vasprun(target, use_pymatgen=use_pymatgen)
        payload = {
            "target_path": str(target),
            "target_type": "vasprun",
            "dos": dos.to_dict(),
        }
    elif target.name.upper() == "TDOS.DAT":
        dos = parse_vaspkit_dos(target.parent)
        payload = {
            "target_path": str(target),
            "target_type": "vaspkit_dos",
            "dos": dos.to_dict(),
        }
    else:
        outcar = parse_outcar(target)
        payload = {
            "target_path": str(target),
            "target_type": "outcar",
            "outcar": outcar.to_dict(),
            "diagnostics": diagnose_vasp_errors(outcar),
        }

    if output_json:
        out_json = Path(output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        payload["output_json"] = str(out_json)

    return payload


def _load_dos_data(source: Path, use_pymatgen: bool = True) -> DosData:
    if not source.exists():
        raise FileNotFoundError(f"DOS source not found: {source}")
    if source.is_dir():
        if (source / "vasprun.xml").exists():
            return parse_vasprun(source / "vasprun.xml", use_pymatgen=use_pymatgen)
        return parse_vaspkit_dos(source)
    if source.suffix.lower() == ".json":
        raw = json.loads(source.read_text(encoding="utf-8"))
        dos_raw = raw["dos"] if isinstance(raw, dict) and raw.get("dos") is not None else raw
        return DosData(**dos_raw)
    if source.name.upper() == "TDOS.DAT":
        return parse_vaspkit_dos(source.parent)
    return parse_vasprun(source, use_pymatgen=use_pymatgen)


def plot_vasp_dos(
    source_path: str,
    output_path: str,
    elements: Sequence[str] | None = None,
    orbital: str = "tot",
    xlim: Sequence[float] = (-8.0, 6.0),
    ylim: Sequence[float] | None = None,
    sigma: float = 0.0,
    dpi: int = 300,
    show_tdos: bool = True,
    show_d_band_center: bool = False,
    d_band_element: str | None = None,
    d_band_window: Sequence[float] = (-10.0, 2.0),
    title: str | None = None,
    use_pymatgen: bool = True,
) -> dict[str, Any]:
    """Plot TDOS/PDOS from ``vasprun.xml``, VASPKIT directory, or parsed JSON and return metadata."""
    src = Path(source_path)
    dos_data = _load_dos_data(src, use_pymatgen=use_pymatgen)

    if len(xlim) != 2:
        raise ValueError("`xlim` must contain exactly 2 numbers [emin, emax].")
    if ylim is not None and len(ylim) != 2:
        raise ValueError("`ylim` must contain exactly 2 numbers [ymin, ymax].")
    if len(d_band_window) != 2:
        raise ValueError("`d_band_window` must contain exactly 2 numbers [emin, emax].")

    selected_elements = list(elements) if elements is not None else list(dos_data.pdos.keys())
    cfg = PlotConfig(
        xlim=(float(xlim[0]), float(xlim[1])),
        ylim=(float(ylim[0]), float(ylim[1])) if ylim is not None else None,
        dpi=int(dpi),
        sigma=float(sigma),
        show_tdos=bool(show_tdos),
        elements=list(elements) if elements is not None else None,
        orbital=orbital.lower(),
        show_d_band_center=bool(show_d_band_center),
        d_band_element=d_band_element,
        d_band_window=(float(d_band_window[0]), float(d_band_window[1])),
        title=title,
    )

    saved_path = plot_dos(dos_data, output_path, config=cfg)

    resolved_d_elem: str | None = None
    d_band_center_ev: float | None = None
    if cfg.show_d_band_center:
        resolved_d_elem = cfg.d_band_element or (selected_elements[0] if selected_elements else None)
        if resolved_d_elem and resolved_d_elem in dos_data.pdos:
            ch = dos_data.pdos[resolved_d_elem]
            d_key = "d_up" if "d_up" in ch else "tot_up"
            if d_key in ch:
                combined = np.abs(np.asarray(ch[d_key], dtype=float))
                dn_key = d_key.replace("_up", "_down")
                if dos_data.is_spin_polarized and dn_key in ch:
                    combined = combined + np.abs(np.asarray(ch[dn_key], dtype=float))
                d_band_center_ev = compute_d_band_center(
                    dos_data.energies_ev,
                    combined,
                    energy_window=cfg.d_band_window,
                )

    return {
        "output_path": str(saved_path),
        "source_path": str(src),
        "efermi_ev": dos_data.efermi_ev,
        "band_gap_ev": dos_data.band_gap_ev,
        "is_spin_polarized": dos_data.is_spin_polarized,
        "elements_available": list(dos_data.pdos.keys()),
        "elements_plotted": [el for el in selected_elements if el in dos_data.pdos],
        "orbital": cfg.orbital,
        "d_band_element": resolved_d_elem,
        "d_band_center_ev": d_band_center_ev,
    }


def generate_slurm_pipeline(
    output_path: str = "run_all.sh",
    relax_dir: str = "01_relax",
    scf_dir: str = "02_scf",
    dos_dir: str = "03_dos",
    submit_script: str = "sub.sh",
    poll_interval_s: int = 30,
    timeout_s: int = 86400,
    run_vaspkit: bool = False,
    vaspkit_cmd: str = "vaspkit",
    fallback_poscar_on_empty_contcar: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate a shared-account-safe 3-step Slurm pipeline script (``run_all.sh``).

    Strictly polls by submitted Job ID (``squeue -h -j "$JOB_ID"``) without
    ever querying or affecting other users' jobs on shared HPC accounts.
    """
    cfg = PipelineConfig(
        relax_dir=relax_dir,
        scf_dir=scf_dir,
        dos_dir=dos_dir,
        submit_script=submit_script,
        poll_interval_s=int(poll_interval_s),
        timeout_s=int(timeout_s),
        run_vaspkit=bool(run_vaspkit),
        vaspkit_cmd=vaspkit_cmd,
        fallback_poscar_on_empty_contcar=bool(fallback_poscar_on_empty_contcar),
    )
    out = Path(output_path)
    generate_run_all_script(config=cfg, output_path=out, overwrite=overwrite)
    return {
        "output_path": str(out),
        "relax_dir": cfg.relax_dir,
        "scf_dir": cfg.scf_dir,
        "dos_dir": cfg.dos_dir,
        "submit_script": cfg.submit_script,
        "poll_interval_s": cfg.poll_interval_s,
        "timeout_s": cfg.timeout_s,
        "run_vaspkit": cfg.run_vaspkit,
        "fallback_poscar_on_empty_contcar": cfg.fallback_poscar_on_empty_contcar,
        "notes": [
            "Generated Linux-LF shared-account-safe run_all.sh (uses `squeue -h -j \"$JOB_ID\"` only).",
            "Verify POTCAR against POTCAR.spec in all step directories before executing on HPC.",
            "Do not run VASP compute jobs directly on HPC login nodes.",
        ],
    }


def propose_incar_patch(
    incar_path: str,
    updates: Mapping[str, Any] | None = None,
    from_outcar_path: str | None = None,
    output_dir: str | None = None,
    confirmed: bool = False,
    backup: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Preview an INCAR unified diff (default) or apply it when explicitly confirmed.

    Safety contract:
    - When ``confirmed=False`` (default), performs a strictly read-only diff preview
      and returns ``applied=False, requires_confirmation=True`` without writing to disk.
    - Only writes when ``confirmed=True`` (preferring ``output_dir`` or in-place ``backup=True``).
    """
    merged_updates: dict[str, Any] = {}
    skipped_suggestions: dict[str, str] = {}

    if from_outcar_path:
        src_out = Path(from_outcar_path)
        outcar_file = src_out / "OUTCAR" if src_out.is_dir() else src_out
        summary = parse_outcar(outcar_file)
        diags = diagnose_vasp_errors(summary)
        diag_updates, skipped_suggestions = collect_updates_from_diagnostics(diags)
        merged_updates.update(diag_updates)

    if updates:
        merged_updates.update(dict(updates))

    if not merged_updates:
        raise ValueError("No concrete INCAR updates provided (pass `updates` and/or `from_outcar_path`).")

    if not confirmed:
        preview = build_incar_patch(incar_path, merged_updates, allow_overwrite=overwrite)
        notes = [
            "Preview only: no file was written to disk.",
            "Review `diff` and re-invoke `propose_incar_patch` with `confirmed=True` (and preferably `output_dir`) to apply.",
        ]
        if skipped_suggestions:
            notes.append(
                f"Skipped non-concrete diagnostic suggestions requiring manual values: {skipped_suggestions}"
            )
        return {
            "applied": False,
            "requires_confirmation": True,
            "incar_path": preview["incar_path"],
            "output_dir": output_dir,
            "changed_keys": preview["changed_keys"],
            "added_keys": preview["added_keys"],
            "unchanged_keys": preview["unchanged_keys"],
            "diff": preview["diff"],
            "skipped_suggestions": skipped_suggestions,
            "notes": notes,
        }

    result = apply_incar_patch(
        incar_path,
        merged_updates,
        output_dir=output_dir,
        backup=backup,
        confirmed=True,
        overwrite=overwrite,
    )
    result["requires_confirmation"] = False
    result["skipped_suggestions"] = skipped_suggestions
    return result


def compute_oer_overpotential(
    energies_ev: Mapping[str, Any],
    zpe_tds_corr: Mapping[str, Any] | None = None,
    u_electrode_v: float = 0.0,
    ph: float = 0.0,
    label: str = "OER Catalyst System",
    include_markdown: bool = False,
) -> dict[str, Any]:
    """Pure read-only 4-step OER free-energy and theoretical overpotential calculator.

    Never writes to disk; computes dG1-dG4, PDS bottleneck step, and overpotential
    ``eta = max(dG_i^0)/e - 1.23 V`` under the Computational Hydrogen Electrode model.
    """
    res = compute_oer_free_energies(
        energies_ev,
        zpe_tds_corr=zpe_tds_corr,
        u_electrode_v=u_electrode_v,
        ph=ph,
    )
    if include_markdown:
        res["markdown"] = format_oer_summary_markdown(res, label=label)
    return res


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "prepare_vasp_step",
        "description": (
            "Generate VASP input files (POSCAR, INCAR, KPOINTS, POTCAR.spec) and Linux-LF Slurm sub.sh. "
            "Supports initial setup via `structure_path` or multi-step workflow transition via `prev_dir` "
            "(relax -> scf -> dos) with CONTCAR-first fallback, CHGCAR check, and overwrite=False safety."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "output_dir": {"type": "string", "description": "Destination directory for generated files."},
                "structure_path": {"type": "string", "description": "Structure file path for an initial step."},
                "prev_dir": {"type": "string", "description": "Previous step directory for prepare_next_step."},
                "task": {
                    "type": "string",
                    "enum": sorted(PRESET_INCAR.keys()),
                    "description": "Calculation preset for initial setup or fallback for next_step.",
                },
                "next_step": {
                    "type": "string",
                    "description": "Target step when transitioning from prev_dir (e.g. 'scf', 'dos', 'relax -> scf').",
                },
                "overwrite": {"type": "boolean", "default": False},
                "encut": {"type": "integer"},
                "kpoints": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "kspacing": {"type": "number", "default": 0.25},
                "vdw_d3": {"type": "boolean", "default": False},
                "spin_polarized": {"type": "boolean", "default": True},
                "user_incar_settings": {"type": "object", "description": "Custom INCAR key-value overrides."},
                "job_name": {"type": "string"},
                "partition": {"type": "string", "default": "amd_256"},
                "nodes": {"type": "integer", "default": 1},
                "ntasks_per_node": {"type": "integer", "default": 64},
                "walltime": {"type": "string", "default": "24:00:00"},
                "vasp_cmd": {"type": "string", "default": "mpirun -np $SLURM_NTASKS vasp_std"},
            },
            "required": ["output_dir"],
        },
    },
    {
        "name": "parse_vasp_calc",
        "description": (
            "Parse a VASP calculation directory, OUTCAR, vasprun.xml, or VASPKIT TDOS/PDOS directory "
            "into a JSON-serializable summary containing convergence, energies, forces, errors, and DOS."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target_path": {"type": "string", "description": "Path to calc dir, OUTCAR, vasprun.xml, or TDOS.dat."},
                "use_pymatgen": {"type": "boolean", "default": True},
                "output_json": {"type": "string", "description": "Optional path to save parsed JSON."},
            },
            "required": ["target_path"],
        },
    },
    {
        "name": "plot_vasp_dos",
        "description": (
            "Render publication-grade TDOS/PDOS figures from vasprun.xml, VASPKIT directory, or parsed JSON, "
            "returning image path, Fermi level, band gap, and optional d-band center metadata."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "source_path": {"type": "string", "description": "Path to vasprun.xml, VASPKIT dir, or parsed JSON."},
                "output_path": {"type": "string", "description": "Output figure path (e.g. dos.png or dos.pdf)."},
                "elements": {"type": "array", "items": {"type": "string"}},
                "orbital": {"type": "string", "enum": ["tot", "s", "p", "d", "f"], "default": "tot"},
                "xlim": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "default": [-8.0, 6.0],
                },
                "ylim": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "sigma": {"type": "number", "default": 0.0},
                "dpi": {"type": "integer", "default": 300},
                "show_tdos": {"type": "boolean", "default": True},
                "show_d_band_center": {"type": "boolean", "default": False},
                "d_band_element": {"type": "string"},
                "d_band_window": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "default": [-10.0, 2.0],
                },
                "title": {"type": "string"},
                "use_pymatgen": {"type": "boolean", "default": True},
            },
            "required": ["source_path", "output_path"],
        },
    },
    {
        "name": "generate_slurm_pipeline",
        "description": (
            "Generate a Linux-LF shared-account-safe 3-step Slurm master script (run_all.sh) "
            "for relax -> scf -> dos. Strictly polls by Job ID (`squeue -h -j`), checks CONTCAR/CHGCAR "
            "between steps, reminds users to verify POTCAR.spec, and enforces overwrite=False safety."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "output_path": {"type": "string", "default": "run_all.sh"},
                "relax_dir": {"type": "string", "default": "01_relax"},
                "scf_dir": {"type": "string", "default": "02_scf"},
                "dos_dir": {"type": "string", "default": "03_dos"},
                "submit_script": {"type": "string", "default": "sub.sh"},
                "poll_interval_s": {"type": "integer", "default": 30},
                "timeout_s": {"type": "integer", "default": 86400},
                "run_vaspkit": {"type": "boolean", "default": False},
                "vaspkit_cmd": {"type": "string", "default": "vaspkit"},
                "fallback_poscar_on_empty_contcar": {"type": "boolean", "default": False},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": [],
        },
    },
    {
        "name": "propose_incar_patch",
        "description": (
            "Preview unified diff for INCAR parameter updates (read-only by default with confirmed=False, "
            "returning applied=False and requires_confirmation=True). Only writes a Linux-LF INCAR when "
            "confirmed=True is explicitly passed, supporting output_dir isolation and automatic .bak backup."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "incar_path": {"type": "string", "description": "Path to existing source INCAR file."},
                "updates": {
                    "type": "object",
                    "description": "Explicit INCAR key-value updates to merge.",
                },
                "from_outcar_path": {
                    "type": "string",
                    "description": "Optional OUTCAR file or calc dir to auto-collect concrete diagnostic fixes.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Preferred separate output directory for patched INCAR.",
                },
                "confirmed": {
                    "type": "boolean",
                    "default": False,
                    "description": "Explicit confirmation gate; must be True to write to disk.",
                },
                "backup": {"type": "boolean", "default": True},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["incar_path"],
        },
    },
    {
        "name": "compute_oer_overpotential",
        "description": (
            "Strictly read-only 4-step OER free-energy (* -> *OH -> *O -> *OOH -> O2) and "
            "theoretical overpotential calculator under the CHE model. Never writes to disk."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "energies_ev": {
                    "type": "object",
                    "description": "DFT electronic energies (eV) with keys: slab, oh, o, ooh, h2o, h2.",
                },
                "zpe_tds_corr": {
                    "type": "object",
                    "description": "Optional per-species (ZPE - T*S) corrections in eV.",
                },
                "u_electrode_v": {"type": "number", "default": 0.0},
                "ph": {"type": "number", "default": 0.0},
                "label": {"type": "string", "default": "OER Catalyst System"},
                "include_markdown": {"type": "boolean", "default": False},
            },
            "required": ["energies_ev"],
        },
    },
]

_TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "prepare_vasp_step": prepare_vasp_step,
    "parse_vasp_calc": parse_vasp_calc,
    "plot_vasp_dos": plot_vasp_dos,
    "generate_slurm_pipeline": generate_slurm_pipeline,
    "propose_incar_patch": propose_incar_patch,
    "compute_oer_overpotential": compute_oer_overpotential,
}


def list_tools() -> list[dict[str, Any]]:
    """Return a JSON-serializable list of registered MCP tool specifications."""
    return copy.deepcopy(TOOL_SPECS)


def call_tool(name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Invoke a registered tool by name with keyword arguments (dependency-free)."""
    if name not in _TOOL_REGISTRY:
        valid = ", ".join(sorted(_TOOL_REGISTRY.keys()))
        raise ValueError(f"Unknown MCP tool '{name}'. Available tools: {valid}")
    fn = _TOOL_REGISTRY[name]
    kwargs = dict(arguments) if arguments is not None else {}
    return fn(**kwargs)


def create_mcp_server(name: str = "matcalc-agent") -> Any:
    """Create a FastMCP server instance with the 3 core MatCalc-Agent tools registered."""
    if not HAS_MCP or FastMCP is None:
        raise ImportError(
            "MCP SDK is not installed. Install it with `pip install mcp` "
            "or `pip install -e \".[mcp]\"` to run the stdio MCP server."
        )

    server = FastMCP(name)
    server.tool()(prepare_vasp_step)
    server.tool()(parse_vasp_calc)
    server.tool()(plot_vasp_dos)
    server.tool()(generate_slurm_pipeline)
    server.tool()(propose_incar_patch)
    server.tool()(compute_oer_overpotential)
    return server


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matcalc-mcp",
        description="MatCalc-Agent M2 MCP Server (stdio transport + local self-check).",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print registered MCP tool definitions as JSON and exit (works without `mcp`).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print environment and MCP SDK readiness diagnostics as JSON and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.list_tools:
        print(json.dumps({"tools": list_tools()}, indent=2, ensure_ascii=False))
        return 0

    if args.check:
        status = {
            "server_name": "matcalc-agent",
            "mcp_installed": HAS_MCP,
            "mcp_backend": MCP_BACKEND,
            "tools": [spec["name"] for spec in TOOL_SPECS],
            "install_hint": None if HAS_MCP else "pip install mcp",
        }
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0

    if not HAS_MCP:
        print(
            "MatCalc-Agent MCP Server requires the `mcp` (or `fastmcp`) package to run over stdio.\n"
            "Install it with:\n"
            "  pip install mcp\n"
            "Or install optional project extras:\n"
            "  pip install -e \".[mcp]\"\n"
            "You can still inspect tools offline with: python -m mcp_server.server --list-tools",
            file=sys.stderr,
        )
        return 1

    server = create_mcp_server()
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
