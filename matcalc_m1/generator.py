"""Structure loading, VASP input generation, and Slurm script generation.

Design principles:
- Uses `pymatgen` and `ase` natively when installed.
- Provides a lightweight pure-Python `SimpleStructure` fallback for POSCAR/CONTCAR
  so core workflows and tests remain runnable in minimal Python environments.
- Always writes Linux LF (`\\n`) line endings for VASP inputs and Slurm scripts
  to avoid `\\r` issues on HPC clusters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from pymatgen.core import Structure as PmgStructure
    from pymatgen.io.vasp import Incar as PmgIncar
    from pymatgen.io.vasp import Kpoints as PmgKpoints
    from pymatgen.io.vasp import Poscar as PmgPoscar

    HAS_PYMATGEN = True
except ImportError:  # pragma: no cover - environment dependent
    PmgStructure = None  # type: ignore[assignment]
    PmgIncar = None  # type: ignore[assignment]
    PmgKpoints = None  # type: ignore[assignment]
    PmgPoscar = None  # type: ignore[assignment]
    HAS_PYMATGEN = False

try:
    from ase.io import read as ase_read
    from ase.io import write as ase_write

    HAS_ASE = True
except ImportError:  # pragma: no cover - environment dependent
    ase_read = None  # type: ignore[assignment]
    ase_write = None  # type: ignore[assignment]
    HAS_ASE = False


RECOMMENDED_POTCAR_PBE: dict[str, str] = {
    "H": "H",
    "C": "C",
    "N": "N",
    "O": "O",
    "S": "S",
    "Al": "Al",
    "Ti": "Ti_pv",
    "V": "V_pv",
    "Cr": "Cr_pv",
    "Mn": "Mn_pv",
    "Fe": "Fe_pv",
    "Co": "Co",
    "Ni": "Ni_pv",
    "Cu": "Cu",
    "Zn": "Zn",
    "Ru": "Ru_pv",
    "Ir": "Ir",
    "Pt": "Pt",
}

PRESET_INCAR: dict[str, dict[str, Any]] = {
    "relax": {
        "SYSTEM": "MatCalc-Relax",
        "ISTART": 0,
        "ICHARG": 2,
        "PREC": "Accurate",
        "ENCUT": 520,
        "ALGO": "Fast",
        "EDIFF": 1e-5,
        "NELM": 120,
        "IBRION": 2,
        "ISIF": 3,
        "NSW": 150,
        "EDIFFG": -0.02,
        "ISMEAR": 0,
        "SIGMA": 0.05,
        "ISPIN": 2,
        "LREAL": "Auto",
        "LWAVE": False,
        "LCHARG": False,
    },
    "scf": {
        "SYSTEM": "MatCalc-SCF",
        "ISTART": 0,
        "ICHARG": 2,
        "PREC": "Accurate",
        "ENCUT": 520,
        "ALGO": "Fast",
        "EDIFF": 1e-6,
        "NELM": 150,
        "IBRION": -1,
        "NSW": 0,
        "ISMEAR": 0,
        "SIGMA": 0.05,
        "ISPIN": 2,
        "LREAL": False,
        "LWAVE": False,
        "LCHARG": True,
    },
    "dos": {
        "SYSTEM": "MatCalc-DOS",
        "ISTART": 0,
        "ICHARG": 11,
        "PREC": "Accurate",
        "ENCUT": 520,
        "ALGO": "Normal",
        "EDIFF": 1e-6,
        "NELM": 120,
        "IBRION": -1,
        "NSW": 0,
        "ISMEAR": -5,
        "SIGMA": 0.05,
        "LORBIT": 11,
        "NEDOS": 3001,
        "ISPIN": 2,
        "LREAL": False,
        "LWAVE": False,
        "LCHARG": False,
    },
    "oer_slab": {
        "SYSTEM": "MatCalc-OER-Slab",
        "ISTART": 0,
        "ICHARG": 2,
        "PREC": "Accurate",
        "ENCUT": 500,
        "ALGO": "Fast",
        "EDIFF": 1e-5,
        "NELM": 150,
        "IBRION": 2,
        "ISIF": 2,
        "NSW": 200,
        "EDIFFG": -0.02,
        "ISMEAR": 0,
        "SIGMA": 0.05,
        "ISPIN": 2,
        "IVDW": 12,
        "IDIPOL": 3,
        "LDIPOL": True,
        "LREAL": "Auto",
        "LWAVE": False,
        "LCHARG": False,
    },
}


@dataclass
class SimpleStructure:
    """Lightweight POSCAR-compatible crystal structure representation."""

    comment: str
    scale: float
    lattice: list[list[float]]
    species: list[str]
    counts: list[int]
    coord_type: str
    coords: list[list[float]]
    selective_dynamics: list[list[str]] | None = None

    @property
    def num_sites(self) -> int:
        return sum(self.counts)

    @property
    def unique_species(self) -> list[str]:
        seen: list[str] = []
        for sp in self.species:
            if sp not in seen:
                seen.append(sp)
        return seen

    @property
    def lattice_lengths(self) -> tuple[float, float, float]:
        lengths = []
        for vec in self.lattice:
            norm = math.sqrt(sum((v * self.scale) ** 2 for v in vec))
            lengths.append(norm)
        return (lengths[0], lengths[1], lengths[2])

    @classmethod
    def from_poscar_str(cls, text: str) -> "SimpleStructure":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 8:
            raise ValueError("Invalid POSCAR content: fewer than 8 non-empty lines.")

        comment = lines[0]
        scale = float(lines[1].split()[0])
        lattice = [[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)]

        tokens_5 = lines[5].split()
        if all(tok.lstrip("+-").isdigit() for tok in tokens_5):
            raise ValueError("VASP 4 POSCAR without element symbols is not supported in SimpleStructure.")

        species = tokens_5
        counts = [int(x) for x in lines[6].split()]
        if len(species) != len(counts):
            raise ValueError("Mismatch between species symbols and atom counts in POSCAR.")

        idx = 7
        has_selective = lines[idx][0].lower() == "s"
        if has_selective:
            idx += 1

        coord_type = lines[idx]
        idx += 1

        total_atoms = sum(counts)
        coords: list[list[float]] = []
        selective: list[list[str]] | None = [] if has_selective else None

        for atom_line in lines[idx : idx + total_atoms]:
            parts = atom_line.split()
            coords.append([float(parts[0]), float(parts[1]), float(parts[2])])
            if has_selective and selective is not None:
                selective.append(parts[3:6] if len(parts) >= 6 else ["T", "T", "T"])

        if len(coords) != total_atoms:
            raise ValueError(
                f"POSCAR atom coordinate count mismatch: expected {total_atoms}, got {len(coords)}."
            )

        return cls(
            comment=comment,
            scale=scale,
            lattice=lattice,
            species=species,
            counts=counts,
            coord_type=coord_type,
            coords=coords,
            selective_dynamics=selective,
        )

    def to_poscar_str(self) -> str:
        lines = [self.comment, f"  {self.scale:.10f}"]
        for vec in self.lattice:
            lines.append(f"  {vec[0]:16.10f} {vec[1]:16.10f} {vec[2]:16.10f}")
        lines.append("  " + "  ".join(self.species))
        lines.append("  " + "  ".join(str(c) for c in self.counts))
        if self.selective_dynamics is not None:
            lines.append("Selective dynamics")
        lines.append(self.coord_type)
        for i, coord in enumerate(self.coords):
            base = f"  {coord[0]:16.10f} {coord[1]:16.10f} {coord[2]:16.10f}"
            if self.selective_dynamics is not None:
                flags = " ".join(self.selective_dynamics[i])
                base += f"  {flags}"
            lines.append(base)
        return "\n".join(lines) + "\n"


@dataclass
class VaspInputConfig:
    """Configuration for generating VASP input files."""

    task: str = "relax"
    encut: int | None = None
    kpoints: tuple[int, int, int] | None = None
    kspacing: float = 0.25  # in Angstrom^-1 (2*pi / (a * kspacing))
    kpoint_style: str = "Gamma"
    vdw_d3: bool = False
    spin_polarized: bool = True
    incar_overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class SlurmConfig:
    """Configuration for generating a Slurm submission script (`sub.sh`)."""

    job_name: str = "vasp_job"
    partition: str = "amd_256"
    nodes: int = 1
    ntasks_per_node: int = 64
    walltime: str = "24:00:00"
    vasp_cmd: str = "mpirun -np $SLURM_NTASKS vasp_std"
    modules: list[str] = field(default_factory=lambda: ["intel/2021", "vasp/6.3.2"])
    extra_env: dict[str, str] = field(default_factory=lambda: {"OMP_NUM_THREADS": "1"})
    post_commands: list[str] = field(default_factory=list)


def read_structure(path: str | Path, backend: str = "auto") -> Any:
    """Read a crystal structure using pymatgen, ASE, or the built-in POSCAR parser.

    Args:
        path: Path to CIF, POSCAR, CONTCAR, XYZ, or other structure file.
        backend: One of ``"auto"``, ``"pymatgen"``, ``"ase"``, or ``"simple"``.

    Returns:
        A ``pymatgen.core.Structure`` (preferred when pymatgen is installed) or
        a ``SimpleStructure`` instance.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Structure file not found: {file_path}")

    if backend in ("auto", "pymatgen") and HAS_PYMATGEN:
        return PmgStructure.from_file(str(file_path))
    if backend == "pymatgen" and not HAS_PYMATGEN:
        raise ImportError("pymatgen is not installed. Run `pip install pymatgen`.")

    if backend in ("auto", "ase") and HAS_ASE:
        atoms = ase_read(str(file_path))
        return _ase_atoms_to_simple_structure(atoms, comment=file_path.stem)
    if backend == "ase" and not HAS_ASE:
        raise ImportError("ase is not installed. Run `pip install ase`.")

    # Fallback: built-in POSCAR / CONTCAR reader
    name_upper = file_path.name.upper()
    if (
        backend == "simple"
        or file_path.suffix.lower() in (".vasp", ".poscar")
        or "POSCAR" in name_upper
        or "CONTCAR" in name_upper
    ):
        return SimpleStructure.from_poscar_str(file_path.read_text(encoding="utf-8"))

    raise ImportError(
        f"Reading '{file_path.suffix or file_path.name}' requires `pymatgen` or `ase`. "
        "Install them with `pip install pymatgen ase`."
    )


def _ase_atoms_to_simple_structure(atoms: Any, comment: str = "ASE-Structure") -> SimpleStructure:
    """Convert an ASE Atoms object into a SimpleStructure (grouped by species)."""
    symbols = list(atoms.get_chemical_symbols())
    scaled = atoms.get_scaled_positions()
    cell = atoms.get_cell().array.tolist()

    grouped_species: list[str] = []
    grouped_counts: list[int] = []
    grouped_coords: list[list[float]] = []

    unique_order: list[str] = []
    for sym in symbols:
        if sym not in unique_order:
            unique_order.append(sym)

    for sym in unique_order:
        indices = [i for i, s in enumerate(symbols) if s == sym]
        grouped_species.append(sym)
        grouped_counts.append(len(indices))
        for idx in indices:
            grouped_coords.append([float(x) for x in scaled[idx]])

    return SimpleStructure(
        comment=comment,
        scale=1.0,
        lattice=[[float(v) for v in row] for row in cell],
        species=grouped_species,
        counts=grouped_counts,
        coord_type="Direct",
        coords=grouped_coords,
    )


def convert_structure_with_ase(input_path: str | Path, output_path: str | Path) -> Path:
    """Convert between structure formats (e.g. CIF -> POSCAR) using ASE."""
    if not HAS_ASE:
        raise ImportError("ASE is required for format conversion. Run `pip install ase`.")
    atoms = ase_read(str(input_path))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ase_write(str(out), atoms)
    return out


def _get_lattice_lengths(structure: Any) -> tuple[float, float, float]:
    if isinstance(structure, SimpleStructure):
        return structure.lattice_lengths
    if HAS_PYMATGEN and isinstance(structure, PmgStructure):
        abc = structure.lattice.abc
        return (float(abc[0]), float(abc[1]), float(abc[2]))
    if hasattr(structure, "lattice_lengths"):
        return tuple(float(x) for x in structure.lattice_lengths)  # type: ignore[return-value]
    if hasattr(structure, "lattice") and hasattr(structure.lattice, "abc"):
        abc = structure.lattice.abc
        return (float(abc[0]), float(abc[1]), float(abc[2]))
    raise TypeError(f"Unsupported structure object type: {type(structure).__name__}")


def _get_unique_species(structure: Any) -> list[str]:
    if isinstance(structure, SimpleStructure):
        return structure.unique_species
    if HAS_PYMATGEN and isinstance(structure, PmgStructure):
        seen: list[str] = []
        for site in structure.sites:
            sym = site.specie.symbol
            if sym not in seen:
                seen.append(sym)
        return seen
    if hasattr(structure, "unique_species"):
        return list(structure.unique_species)
    raise TypeError(f"Cannot extract species from structure type: {type(structure).__name__}")


def compute_kmesh(
    lattice_lengths: Sequence[float],
    kspacing: float = 0.25,
    slab_z_single: bool = False,
) -> tuple[int, int, int]:
    """Compute a Gamma-centered Monkhorst-Pack k-point mesh from lattice lengths.

    Uses $N_i = \\max(1, \\lceil 2\\pi / (|a_i| \\cdot \\text{kspacing}) \\rceil)$,
    where ``kspacing`` is in $\\text{\\AA}^{-1}$ (0.25 $\\text{\\AA}^{-1}$ is a standard
    SCF/relax density; ~0.15 $\\text{\\AA}^{-1}$ is recommended for dense DOS meshes).
    """
    if kspacing <= 0:
        raise ValueError("kspacing must be positive.")
    mesh = [max(1, int(math.ceil((2.0 * math.pi) / (float(length) * kspacing)))) for length in lattice_lengths[:3]]
    if slab_z_single:
        mesh[2] = 1
    return (mesh[0], mesh[1], mesh[2])


def _format_incar_value(val: Any) -> str:
    if isinstance(val, bool):
        return ".TRUE." if val else ".FALSE."
    if isinstance(val, float):
        if abs(val) > 0 and (abs(val) < 1e-3 or abs(val) >= 1e5):
            return f"{val:.1E}"
        return str(val)
    if isinstance(val, (list, tuple)):
        return " ".join(str(x) for x in val)
    return str(val)


def _render_incar(params: Mapping[str, Any]) -> str:
    if HAS_PYMATGEN and PmgIncar is not None:
        return PmgIncar(dict(params)).get_str()
    lines = [f"{key} = {_format_incar_value(val)}" for key, val in params.items()]
    return "\n".join(lines) + "\n"


def _render_kpoints(mesh: tuple[int, int, int], style: str = "Gamma") -> str:
    if HAS_PYMATGEN and PmgKpoints is not None:
        if style.lower().startswith("g"):
            kp = PmgKpoints.gamma_automatic(kpts=mesh)
        else:
            kp = PmgKpoints.monkhorst_automatic(kpts=mesh)
        return kp.get_str()
    return (
        f"Automatic k-mesh generated by MatCalc-Agent\n"
        f"0\n"
        f"{style}\n"
        f"  {mesh[0]}  {mesh[1]}  {mesh[2]}\n"
        f"  0  0  0\n"
    )


def _render_poscar(structure: Any) -> str:
    if isinstance(structure, SimpleStructure):
        return structure.to_poscar_str()
    if HAS_PYMATGEN and isinstance(structure, PmgStructure) and PmgPoscar is not None:
        return PmgPoscar(structure).get_str()
    if hasattr(structure, "to_poscar_str"):
        return str(structure.to_poscar_str())
    raise TypeError(f"Unsupported structure type for POSCAR serialization: {type(structure).__name__}")


def _check_overwrite_conflicts(paths: Sequence[Path], overwrite: bool) -> None:
    """Raise ``FileExistsError`` before writing if any target file exists and ``overwrite`` is False."""
    if overwrite:
        return
    conflicts = [p for p in paths if p.exists()]
    if conflicts:
        conflict_list = ", ".join(str(p) for p in conflicts)
        raise FileExistsError(
            f"Refusing to overwrite existing file(s): {conflict_list}. "
            "Pass overwrite=True to replace them."
        )


def _vasp_input_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "POSCAR": output_dir / "POSCAR",
        "INCAR": output_dir / "INCAR",
        "KPOINTS": output_dir / "KPOINTS",
        "POTCAR.spec": output_dir / "POTCAR.spec",
    }


def _normalize_step_name(step: str) -> str:
    raw = step.strip().lower()
    if "->" in raw:
        raw = raw.split("->")[-1].strip()
    if raw not in PRESET_INCAR:
        valid = ", ".join(sorted(PRESET_INCAR))
        raise ValueError(f"Unknown task preset '{step}'. Expected one of: {valid}")
    return raw


def generate_vasp_inputs(
    structure: Any,
    output_dir: str | Path,
    config: VaspInputConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Generate `POSCAR`, `INCAR`, `KPOINTS`, and `POTCAR.spec` in `output_dir`."""
    cfg = config or VaspInputConfig()
    task_key = _normalize_step_name(cfg.task)

    out_dir = Path(output_dir)
    target_map = _vasp_input_paths(out_dir)
    _check_overwrite_conflicts(list(target_map.values()), overwrite=overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)

    incar_params = dict(PRESET_INCAR[task_key])
    if cfg.encut is not None:
        incar_params["ENCUT"] = cfg.encut
    if cfg.vdw_d3:
        incar_params["IVDW"] = 12
    incar_params["ISPIN"] = 2 if cfg.spin_polarized else 1
    incar_params.update(cfg.incar_overrides)

    lengths = _get_lattice_lengths(structure)
    if cfg.kpoints is not None:
        mesh = (int(cfg.kpoints[0]), int(cfg.kpoints[1]), int(cfg.kpoints[2]))
    else:
        effective_kspacing = cfg.kspacing * 0.65 if task_key == "dos" else cfg.kspacing
        mesh = compute_kmesh(
            lengths,
            kspacing=effective_kspacing,
            slab_z_single=(task_key == "oer_slab"),
        )

    poscar_path = target_map["POSCAR"]
    incar_path = target_map["INCAR"]
    kpoints_path = target_map["KPOINTS"]
    potcar_spec_path = target_map["POTCAR.spec"]

    poscar_path.write_text(_render_poscar(structure), encoding="utf-8", newline="\n")
    incar_path.write_text(_render_incar(incar_params), encoding="utf-8", newline="\n")
    kpoints_path.write_text(_render_kpoints(mesh, style=cfg.kpoint_style), encoding="utf-8", newline="\n")

    species = _get_unique_species(structure)
    potcar_lines = [
        "# Recommended PBE PAW POTCAR sequence (concatenate in this exact order)",
        *[RECOMMENDED_POTCAR_PBE.get(sp, sp) for sp in species],
    ]
    potcar_spec_path.write_text("\n".join(potcar_lines) + "\n", encoding="utf-8", newline="\n")

    return target_map


def generate_slurm_script(
    config: SlurmConfig | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
) -> str:
    """Render (and optionally write) a Linux-LF Slurm submission script (`sub.sh`)."""
    cfg = config or SlurmConfig()
    if output_path is not None:
        _check_overwrite_conflicts([Path(output_path)], overwrite=overwrite)

    lines = [
        "#!/bin/bash",
        f"#SBATCH -J {cfg.job_name}",
        f"#SBATCH -p {cfg.partition}",
        f"#SBATCH -N {cfg.nodes}",
        f"#SBATCH --ntasks-per-node={cfg.ntasks_per_node}",
        f"#SBATCH -t {cfg.walltime}",
        "#SBATCH -o slurm-%j.out",
        "#SBATCH -e slurm-%j.err",
        "",
        "set -euo pipefail",
        "",
    ]
    for mod in cfg.modules:
        lines.append(f"module load {mod}")
    if cfg.modules:
        lines.append("")
    for key, val in cfg.extra_env.items():
        lines.append(f"export {key}={val}")
    if cfg.extra_env:
        lines.append("")

    lines.append('echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"')
    lines.append(cfg.vasp_cmd)
    for cmd in cfg.post_commands:
        lines.append(cmd)
    lines.append('echo "Job $SLURM_JOB_ID finished at $(date)"')

    script = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(script, encoding="utf-8", newline="\n")
    return script


def prepare_calculation(
    structure_path: str | Path,
    output_dir: str | Path,
    vasp_config: VaspInputConfig | None = None,
    slurm_config: SlurmConfig | None = None,
    backend: str = "auto",
    overwrite: bool = False,
) -> dict[str, Path]:
    """End-to-end helper: read structure, write VASP inputs, and generate `sub.sh`."""
    out_dir = Path(output_dir)
    sub_path = out_dir / "sub.sh"
    _check_overwrite_conflicts(
        [*_vasp_input_paths(out_dir).values(), sub_path],
        overwrite=overwrite,
    )
    structure = read_structure(structure_path, backend=backend)
    generated = generate_vasp_inputs(structure, out_dir, config=vasp_config, overwrite=overwrite)
    generate_slurm_script(config=slurm_config, output_path=sub_path, overwrite=overwrite)
    generated["sub.sh"] = sub_path
    return generated


def prepare_next_step(
    prev_dir: str | Path,
    next_dir: str | Path,
    next_step: str,
    overwrite: bool = False,
    *,
    vasp_config: VaspInputConfig | None = None,
    slurm_config: SlurmConfig | None = None,
    user_incar_settings: Mapping[str, Any] | None = None,
    incar_overrides: Mapping[str, Any] | None = None,
    encut: int | None = None,
    kpoints: tuple[int, int, int] | None = None,
    kspacing: float | None = None,
    kpoint_style: str | None = None,
    vdw_d3: bool | None = None,
    spin_polarized: bool | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Prepare the next VASP workflow step (e.g. ``relax -> scf`` or ``scf -> dos``).

    Structure selection policy:
    1. Prefer ``prev_dir/CONTCAR`` when it exists, is non-empty, and parses cleanly.
    2. Otherwise automatically fall back to ``prev_dir/POSCAR`` and record
       ``used_fallback=True`` along with the reason in ``notes``.
    """
    prev_path = Path(prev_dir)
    if not prev_path.exists():
        raise FileNotFoundError(f"Previous calculation directory not found: {prev_path}")

    step_key = _normalize_step_name(next_step)
    next_path = Path(next_dir)
    sub_path = next_path / "sub.sh"

    # Fail fast before writing any file if conflicts exist
    _check_overwrite_conflicts(
        [*_vasp_input_paths(next_path).values(), sub_path],
        overwrite=overwrite,
    )

    notes: list[str] = []
    contcar_path = prev_path / "CONTCAR"
    poscar_path = prev_path / "POSCAR"

    structure: Any = None
    structure_source = ""
    used_fallback = False
    fallback_reason: str | None = None

    if contcar_path.exists():
        raw_contcar = contcar_path.read_text(encoding="utf-8", errors="ignore")
        if raw_contcar.strip():
            try:
                structure = read_structure(contcar_path, backend=backend)
                structure_source = str(contcar_path)
                notes.append(f"Loaded structure from CONTCAR: {contcar_path}")
            except Exception as exc:
                fallback_reason = f"Failed to parse CONTCAR ({exc}); fell back to POSCAR."
        else:
            fallback_reason = "CONTCAR exists but is empty; fell back to POSCAR."
    else:
        fallback_reason = "CONTCAR not found in prev_dir; fell back to POSCAR."

    if structure is None:
        if not poscar_path.exists():
            raise FileNotFoundError(
                f"Neither a valid CONTCAR nor POSCAR was found in {prev_path} "
                f"(CONTCAR status: {fallback_reason})"
            )
        structure = read_structure(poscar_path, backend=backend)
        structure_source = str(poscar_path)
        used_fallback = True
        if fallback_reason:
            notes.append(fallback_reason)

    # Check CHGCAR availability (especially critical for non-self-consistent DOS)
    chgcar_path = prev_path / "CHGCAR"
    chgcar_ready = chgcar_path.exists() and chgcar_path.stat().st_size > 0
    if step_key == "dos":
        if chgcar_ready:
            notes.append(
                f"Detected non-empty CHGCAR in {prev_path}. Before submitting the DOS job on HPC, "
                f"copy it to the DOS directory (e.g. `cp {chgcar_path} {next_path / 'CHGCAR'}`)."
            )
        else:
            notes.append(
                f"WARNING: Non-empty CHGCAR not found in {prev_path}. Ensure the preceding SCF "
                "completed with LCHARG = .TRUE. and copy CHGCAR into next_dir before running ICHARG=11 DOS."
            )

    # Merge VaspInputConfig and INCAR overrides
    base_cfg = vasp_config
    merged_overrides: dict[str, Any] = {}
    if step_key == "dos":
        merged_overrides.update({"ICHARG": 11, "LORBIT": 11, "NEDOS": 3001})
    if base_cfg is not None:
        merged_overrides.update(base_cfg.incar_overrides)
    if incar_overrides:
        merged_overrides.update(incar_overrides)
    if user_incar_settings:
        merged_overrides.update(user_incar_settings)

    effective_vasp_cfg = VaspInputConfig(
        task=step_key,
        encut=encut if encut is not None else (base_cfg.encut if base_cfg else None),
        kpoints=kpoints if kpoints is not None else (base_cfg.kpoints if base_cfg else None),
        kspacing=kspacing if kspacing is not None else (base_cfg.kspacing if base_cfg else 0.25),
        kpoint_style=kpoint_style if kpoint_style is not None else (base_cfg.kpoint_style if base_cfg else "Gamma"),
        vdw_d3=vdw_d3 if vdw_d3 is not None else (base_cfg.vdw_d3 if base_cfg else False),
        spin_polarized=(
            spin_polarized
            if spin_polarized is not None
            else (base_cfg.spin_polarized if base_cfg else True)
        ),
        incar_overrides=merged_overrides,
    )

    effective_slurm_cfg = slurm_config or SlurmConfig(job_name=f"vasp_{step_key}")

    generated = generate_vasp_inputs(
        structure,
        next_path,
        config=effective_vasp_cfg,
        overwrite=overwrite,
    )
    generate_slurm_script(
        config=effective_slurm_cfg,
        output_path=sub_path,
        overwrite=overwrite,
    )
    generated["sub.sh"] = sub_path

    return {
        "prev_dir": str(prev_path),
        "next_dir": str(next_path),
        "next_step": step_key,
        "structure_source": structure_source,
        "used_fallback": used_fallback,
        "chgcar_ready": chgcar_ready,
        "files": {name: str(path) for name, path in generated.items()},
        "notes": notes,
    }
