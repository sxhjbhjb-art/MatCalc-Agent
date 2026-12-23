"""Parsers for VASP `OUTCAR`, `vasprun.xml`, and VASPKIT `TDOS.dat`/`PDOS_*.dat`.

Design principles:
- Pure functions returning JSON-serializable dataclasses (ready for CLI & MCP tools).
- Uses `pymatgen.io.vasp.outputs.Vasprun` when available, with a complete stdlib
  `xml.etree.ElementTree` fallback so `vasprun.xml` parsing works everywhere.
- Captures common VASP convergence/error signatures for downstream RAG diagnostics.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .diagnostics_kb import search_diagnostics_kb

try:
    from pymatgen.electronic_structure.core import Spin as PmgSpin
    from pymatgen.io.vasp.outputs import Vasprun as PmgVasprun

    HAS_PYMATGEN = True
except ImportError:  # pragma: no cover - environment dependent
    PmgSpin = None  # type: ignore[assignment]
    PmgVasprun = None  # type: ignore[assignment]
    HAS_PYMATGEN = False


VASP_ERROR_PATTERNS: list[tuple[str, str]] = [
    ("ZBRENT", "ZBRENT: fatal error in bracketing (ionic relaxation line-search failure)"),
    ("EDDDAV", "EDDDAV: Call to ZHEGV failed (electronic diagonalization instability)"),
    ("Sub-Space-Matrix", "Sub-Space-Matrix is not hermitian in DAV"),
    ("BRMIX", "BRMIX: very serious problems (charge density mixing instability)"),
    ("SGRCON", "SGRCON: symmetry detection error"),
    ("TOO FEW BANDS", "TOO FEW BANDS: increase NBANDS in INCAR"),
]

VASP_ERROR_DIAGNOSTICS: dict[str, dict[str, Any]] = {
    "ZBRENT": {
        "fingerprint": "ZBRENT",
        "severity": "error",
        "incars_suggestions": {
            "IBRION": 1,
            "POTIM": 0.2,
            "EDIFF": 1e-6,
            "ADDGRID": True,
        },
        "rationale": (
            "Ionic relaxation line-search bracketing failed (often due to overly large ionic steps "
            "or force noise). Tighten EDIFF, reduce POTIM, switch to IBRION=1 (RMM-DIIS), and "
            "restart from CONTCAR."
        ),
    },
    "EDDDAV": {
        "fingerprint": "EDDDAV",
        "severity": "error",
        "incars_suggestions": {
            "ALGO": "Normal",
            "NELM": 150,
            "AMIX": 0.2,
            "BMIX": 0.0001,
        },
        "rationale": (
            "Electronic Davidson diagonalization (ZHEGV) became numerically unstable, commonly "
            "triggered by ALGO=Fast/VeryFast or charge sloshing. Switch to ALGO=Normal (or All) "
            "and use conservative charge mixing."
        ),
    },
    "Sub-Space-Matrix": {
        "fingerprint": "Sub-Space-Matrix",
        "severity": "error",
        "incars_suggestions": {
            "ALGO": "Normal",
            "LREAL": False,
            "PREC": "Accurate",
        },
        "rationale": (
            "Sub-space Hamiltonian matrix lost Hermiticity in DAV, often caused by real-space "
            "projection inaccuracies (LREAL=Auto) or aggressive ALGO. Switch to reciprocal-space "
            "projection (LREAL=.FALSE.) with ALGO=Normal."
        ),
    },
    "BRMIX": {
        "fingerprint": "BRMIX",
        "severity": "error",
        "incars_suggestions": {
            "IMIX": 4,
            "AMIX": 0.1,
            "BMIX": 0.0001,
            "AMIX_MAG": 0.4,
            "BMIX_MAG": 0.0001,
            "ISYM": 0,
        },
        "rationale": (
            "Broyden charge-density mixing diverged (common in spin-polarized 3d transition-metal "
            "or High-Entropy MOF systems). Lower AMIX/BMIX (and magnetic mixing tags) and disable "
            "symmetry (ISYM=0) to stabilize SCF convergence."
        ),
    },
    "SGRCON": {
        "fingerprint": "SGRCON",
        "severity": "error",
        "incars_suggestions": {
            "ISYM": 0,
            "SYMPREC": 1e-6,
        },
        "rationale": (
            "Space-group symmetry detection failed due to slight structural distortions or mixed "
            "occupancy in supercells/slabs. Disable symmetry with ISYM=0 (or adjust SYMPREC)."
        ),
    },
    "TOO FEW BANDS": {
        "fingerprint": "TOO FEW BANDS",
        "severity": "error",
        "incars_suggestions": {
            "NBANDS": "increase_by_20_percent",
        },
        "rationale": (
            "Insufficient empty Kohn-Sham bands were allocated for the valence electron count. "
            "Increase NBANDS in INCAR by 20%-30% (ideally a multiple of total MPI ranks)."
        ),
    },
}


@dataclass
class OutcarSummary:
    """Structured summary parsed from a VASP `OUTCAR` file."""

    source_path: str
    converged_ionic: bool = False
    converged_electronic: bool = False
    completed: bool = False
    total_energy_ev: float | None = None
    energy_sigma0_ev: float | None = None
    efermi_ev: float | None = None
    total_magnetization: float | None = None
    max_force_ev_a: float | None = None
    elapsed_time_s: float | None = None
    nbands: int | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DosData:
    """Normalized TDOS and element/orbital-resolved PDOS referenced to E_F = 0 eV."""

    source_path: str
    efermi_ev: float
    is_spin_polarized: bool
    energies_ev: list[float]
    tdos_up: list[float]
    tdos_down: list[float] | None = None
    pdos: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    band_gap_ev: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalculationReport:
    """Unified parse report for a VASP calculation directory."""

    directory: str
    outcar: OutcarSummary | None = None
    dos: DosData | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "outcar": self.outcar.to_dict() if self.outcar else None,
            "dos": self.dos.to_dict() if self.dos else None,
        }


def parse_outcar(path: str | Path) -> OutcarSummary:
    """Parse key convergence, energy, Fermi level, force, and error fields from `OUTCAR`."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"OUTCAR not found: {file_path}")

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    summary = OutcarSummary(source_path=str(file_path))

    summary.converged_ionic = "reached required accuracy - stopping structural energy minimisation" in text
    summary.converged_electronic = (
        "aborting loop because EDIFF is reached" in text
        or "General timing and accounting informations for this job" in text
    )
    summary.completed = "General timing and accounting informations for this job" in text

    toten_matches = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([+-]?\d+\.\d+(?:[eEdD][+-]?\d+)?)", text)
    if toten_matches:
        summary.total_energy_ev = float(toten_matches[-1].replace("D", "E"))

    sigma0_matches = re.findall(r"energy\(sigma->0\)\s*=\s*([+-]?\d+\.\d+(?:[eEdD][+-]?\d+)?)", text)
    if sigma0_matches:
        summary.energy_sigma0_ev = float(sigma0_matches[-1].replace("D", "E"))

    efermi_matches = re.findall(r"E-fermi\s*:\s*([+-]?\d+\.\d+(?:[eEdD][+-]?\d+)?)", text)
    if efermi_matches:
        summary.efermi_ev = float(efermi_matches[-1].replace("D", "E"))

    mag_matches = re.findall(
        r"number of electron\s+[+-]?\d+\.\d+\s+magnetization\s+([+-]?\d+\.\d+)",
        text,
    )
    if mag_matches:
        summary.total_magnetization = float(mag_matches[-1])

    elapsed_matches = re.findall(r"Elapsed time \(sec\):\s*([+-]?\d+\.\d+)", text)
    if elapsed_matches:
        summary.elapsed_time_s = float(elapsed_matches[-1])

    nbands_matches = re.findall(r"\bNBANDS\s*=\s*(\d+)", text, flags=re.IGNORECASE)
    if nbands_matches:
        parsed_nbands = int(nbands_matches[-1])
        if parsed_nbands > 0:
            summary.nbands = parsed_nbands

    # Extract maximum atomic force from the final TOTAL-FORCE block if present
    force_blocks = list(re.finditer(r"POSITION\s+TOTAL-FORCE \(eV/Angst\)\s*\n\s*-+\s*\n(.*?)\n\s*-+", text, re.S))
    if force_blocks:
        last_block = force_blocks[-1].group(1)
        max_f = 0.0
        found_force = False
        for line in last_block.splitlines():
            parts = line.split()
            if len(parts) >= 6:
                try:
                    fx, fy, fz = float(parts[3]), float(parts[4]), float(parts[5])
                    norm = (fx * fx + fy * fy + fz * fz) ** 0.5
                    max_f = max(max_f, norm)
                    found_force = True
                except ValueError:
                    continue
        if found_force:
            summary.max_force_ev_a = round(max_f, 6)

    for code, message in VASP_ERROR_PATTERNS:
        if code in text:
            summary.errors.append(message)

    if not summary.completed:
        summary.warnings.append("OUTCAR does not contain final timing footer (job may still be running or killed).")
    if "NELM" in text and not summary.converged_electronic:
        summary.warnings.append("Electronic loop convergence marker not found.")

    return summary


def estimate_band_gap_from_dos(
    energies_ev: list[float],
    tdos_up: list[float],
    tdos_down: list[float] | None = None,
    threshold: float = 1e-3,
) -> float | None:
    """Estimate band gap (eV) around E - E_F = 0 from total DOS."""
    if not energies_ev or len(energies_ev) != len(tdos_up):
        return None
    total = [
        abs(u) + (abs(tdos_down[i]) if tdos_down is not None else 0.0)
        for i, u in enumerate(tdos_up)
    ]

    # Find index closest to E = 0
    zero_idx = min(range(len(energies_ev)), key=lambda i: abs(energies_ev[i]))
    if total[zero_idx] > threshold:
        return 0.0

    vbm_idx = zero_idx
    while vbm_idx > 0 and total[vbm_idx] <= threshold:
        vbm_idx -= 1

    cbm_idx = zero_idx
    while cbm_idx < len(energies_ev) - 1 and total[cbm_idx] <= threshold:
        cbm_idx += 1

    if total[vbm_idx] <= threshold or total[cbm_idx] <= threshold:
        return None
    return round(max(0.0, energies_ev[cbm_idx] - energies_ev[vbm_idx]), 4)


def parse_vasprun(path: str | Path, use_pymatgen: bool = True) -> DosData:
    """Parse Fermi level, TDOS, and element/orbital PDOS from `vasprun.xml`."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"vasprun.xml not found: {file_path}")

    if use_pymatgen and HAS_PYMATGEN and PmgVasprun is not None and PmgSpin is not None:
        return _parse_vasprun_pymatgen(file_path)
    return _parse_vasprun_xml(file_path)


def _parse_vasprun_pymatgen(file_path: Path) -> DosData:
    vr = PmgVasprun(str(file_path), parse_dos=True, parse_eigen=False)
    cdos = vr.complete_dos
    efermi = float(cdos.efermi)
    energies = [float(e - efermi) for e in cdos.energies]

    is_spin = PmgSpin.down in cdos.densities
    tdos_up = [float(x) for x in cdos.densities[PmgSpin.up]]
    tdos_down = [float(x) for x in cdos.densities[PmgSpin.down]] if is_spin else None

    pdos: dict[str, dict[str, list[float]]] = {}
    elem_dos = cdos.get_element_dos()
    for elem, edos in elem_dos.items():
        sym = elem.symbol
        pdos[sym] = {}
        pdos[sym]["tot_up"] = [float(x) for x in edos.densities[PmgSpin.up]]
        if is_spin and PmgSpin.down in edos.densities:
            pdos[sym]["tot_down"] = [float(x) for x in edos.densities[PmgSpin.down]]

        spd = cdos.get_element_spd_dos(elem)
        for orb, odos in spd.items():
            orb_name = str(orb.name).lower()
            pdos[sym][f"{orb_name}_up"] = [float(x) for x in odos.densities[PmgSpin.up]]
            if is_spin and PmgSpin.down in odos.densities:
                pdos[sym][f"{orb_name}_down"] = [float(x) for x in odos.densities[PmgSpin.down]]

    gap = estimate_band_gap_from_dos(energies, tdos_up, tdos_down)
    return DosData(
        source_path=str(file_path),
        efermi_ev=efermi,
        is_spin_polarized=is_spin,
        energies_ev=energies,
        tdos_up=tdos_up,
        tdos_down=tdos_down,
        pdos=pdos,
        band_gap_ev=gap,
    )


def _collapse_orbital_channel(field_name: str) -> str | None:
    name = field_name.strip().lower()
    if name == "s":
        return "s"
    if name in ("p", "px", "py", "pz"):
        return "p"
    if name in ("d", "dxy", "dyz", "dz2", "dxz", "dx2", "x2-y2", "dx2-y2"):
        return "d"
    if name.startswith("f"):
        return "f"
    return None


def _parse_vasprun_xml(file_path: Path) -> DosData:
    tree = ET.parse(file_path)
    root = tree.getroot()

    dos_node = root.find(".//dos")
    if dos_node is None:
        raise ValueError(f"No <dos> block found in {file_path}")

    efermi_node = dos_node.find("./i[@name='efermi']")
    efermi = float(efermi_node.text.strip()) if (efermi_node is not None and efermi_node.text) else 0.0

    # Parse total DOS
    total_array = dos_node.find("./total/array")
    if total_array is None:
        raise ValueError(f"No <total><array> block found inside <dos> in {file_path}")

    spin_sets = total_array.findall("./set/set")
    if not spin_sets:
        raise ValueError(f"No spin datasets found in total DOS of {file_path}")

    energies: list[float] = []
    tdos_up: list[float] = []
    for r in spin_sets[0].findall("./r"):
        vals = [float(x) for x in (r.text or "").split()]
        if len(vals) >= 2:
            energies.append(vals[0] - efermi)
            tdos_up.append(vals[1])

    is_spin = len(spin_sets) >= 2
    tdos_down: list[float] | None = None
    if is_spin:
        tdos_down = []
        for r in spin_sets[1].findall("./r"):
            vals = [float(x) for x in (r.text or "").split()]
            if len(vals) >= 2:
                tdos_down.append(vals[1])

    # Parse element order from <atominfo>
    atom_elements: list[str] = []
    atoms_array = root.find(".//atominfo/array[@name='atoms']")
    if atoms_array is not None:
        for rc in atoms_array.findall("./set/rc"):
            c_nodes = rc.findall("./c")
            if c_nodes and c_nodes[0].text:
                atom_elements.append(c_nodes[0].text.strip())

    # Parse partial DOS if present
    pdos: dict[str, dict[str, list[float]]] = {}
    partial_array = dos_node.find("./partial/array")
    if partial_array is not None and energies:
        fields = [f.text.strip() for f in partial_array.findall("./field") if f.text]
        ion_sets = partial_array.findall("./set/set")
        n_pts = len(energies)

        for ion_idx, ion_set in enumerate(ion_sets):
            elem = atom_elements[ion_idx] if ion_idx < len(atom_elements) else f"Ion{ion_idx + 1}"
            if elem not in pdos:
                pdos[elem] = {"tot_up": [0.0] * n_pts}
                if is_spin:
                    pdos[elem]["tot_down"] = [0.0] * n_pts

            ion_spins = ion_set.findall("./set")
            for spin_idx, spin_node in enumerate(ion_spins[:2]):
                suffix = "up" if spin_idx == 0 else "down"
                rows = spin_node.findall("./r")
                for e_idx, r in enumerate(rows[:n_pts]):
                    vals = [float(x) for x in (r.text or "").split()]
                    row_total = 0.0
                    for col_idx, field_name in enumerate(fields):
                        if col_idx == 0 or col_idx >= len(vals):
                            continue
                        orb_group = _collapse_orbital_channel(field_name)
                        if orb_group is None:
                            continue
                        key = f"{orb_group}_{suffix}"
                        if key not in pdos[elem]:
                            pdos[elem][key] = [0.0] * n_pts
                        pdos[elem][key][e_idx] += vals[col_idx]
                        row_total += vals[col_idx]
                    pdos[elem][f"tot_{suffix}"][e_idx] += row_total

    gap = estimate_band_gap_from_dos(energies, tdos_up, tdos_down)
    return DosData(
        source_path=str(file_path),
        efermi_ev=efermi,
        is_spin_polarized=is_spin,
        energies_ev=energies,
        tdos_up=tdos_up,
        tdos_down=tdos_down,
        pdos=pdos,
        band_gap_ev=gap,
    )


def _read_vaspkit_table(path: Path) -> tuple[list[str], list[list[float]]]:
    headers: list[str] = []
    rows: list[list[float]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            headers = line.lstrip("#").split()
            continue
        parts = line.split()
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            continue
    return headers, rows


def parse_vaspkit_dos(directory: str | Path) -> DosData:
    """Parse VASPKIT-exported `TDOS.dat` and `PDOS_<Element>[_UP|_DW].dat` files."""
    dir_path = Path(directory)
    tdos_path = dir_path / "TDOS.dat"
    if not tdos_path.exists():
        raise FileNotFoundError(f"TDOS.dat not found in {dir_path}")

    _, tdos_rows = _read_vaspkit_table(tdos_path)
    if not tdos_rows:
        raise ValueError(f"TDOS.dat is empty: {tdos_path}")

    energies = [row[0] for row in tdos_rows]
    is_spin = len(tdos_rows[0]) >= 3
    tdos_up = [row[1] for row in tdos_rows]
    tdos_down = [abs(row[2]) for row in tdos_rows] if is_spin else None

    pdos: dict[str, dict[str, list[float]]] = {}
    for pfile in sorted(dir_path.glob("PDOS_*.dat")):
        stem = pfile.stem  # e.g. PDOS_Fe_UP, PDOS_Fe_DW, PDOS_Al
        if stem.startswith("IPDOS"):
            continue
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        elem = parts[1]
        spin_tag = parts[2].upper() if len(parts) >= 3 else "UP"
        suffix = "down" if spin_tag in ("DW", "DN", "DOWN") else "up"

        headers, rows = _read_vaspkit_table(pfile)
        if not rows:
            continue
        pdos.setdefault(elem, {})

        # Last column is typically 'tot' in VASPKIT PDOS files
        if headers and "tot" in [h.lower() for h in headers]:
            tot_idx = [h.lower() for h in headers].index("tot")
        else:
            tot_idx = len(rows[0]) - 1
        pdos[elem][f"tot_{suffix}"] = [abs(row[tot_idx]) for row in rows]

        # Also extract s/p/d groups if header columns are present
        if headers:
            n_pts = len(rows)
            for col_idx, h in enumerate(headers):
                if col_idx == 0 or col_idx >= len(rows[0]):
                    continue
                orb = _collapse_orbital_channel(h)
                if orb is None:
                    continue
                key = f"{orb}_{suffix}"
                if key not in pdos[elem]:
                    pdos[elem][key] = [0.0] * n_pts
                for i, row in enumerate(rows):
                    pdos[elem][key][i] += abs(row[col_idx])

    gap = estimate_band_gap_from_dos(energies, tdos_up, tdos_down)
    return DosData(
        source_path=str(tdos_path),
        efermi_ev=0.0,  # VASPKIT shifts E_F to 0 eV by default
        is_spin_polarized=is_spin,
        energies_ev=energies,
        tdos_up=tdos_up,
        tdos_down=tdos_down,
        pdos=pdos,
        band_gap_ev=gap,
    )


def parse_calculation_dir(directory: str | Path, use_pymatgen: bool = True) -> CalculationReport:
    """Auto-discover and parse `OUTCAR`, `vasprun.xml`, or VASPKIT DOS files in a folder."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Calculation directory not found: {dir_path}")

    outcar_summary: OutcarSummary | None = None
    dos_data: DosData | None = None

    outcar_path = dir_path / "OUTCAR"
    if outcar_path.exists():
        outcar_summary = parse_outcar(outcar_path)

    vasprun_path = dir_path / "vasprun.xml"
    tdos_path = dir_path / "TDOS.dat"
    if vasprun_path.exists():
        dos_data = parse_vasprun(vasprun_path, use_pymatgen=use_pymatgen)
    elif tdos_path.exists():
        dos_data = parse_vaspkit_dos(dir_path)

    return CalculationReport(
        directory=str(dir_path),
        outcar=outcar_summary,
        dos=dos_data,
    )


def diagnose_vasp_errors(
    outcar_summary_or_text: OutcarSummary | str | Path,
) -> list[dict[str, Any]]:
    """Return read-only INCAR patch suggestions for detected VASP error fingerprints.

    Accepts an ``OutcarSummary``, raw ``OUTCAR`` text, or a path to an ``OUTCAR`` file.
    Strictly separates diagnostics from file mutation: never modifies any file on disk.
    """
    detected_nbands: int | None = None
    if isinstance(outcar_summary_or_text, OutcarSummary):
        searchable_text = "\n".join(
            [*outcar_summary_or_text.errors, *outcar_summary_or_text.warnings]
        )
        detected_nbands = outcar_summary_or_text.nbands
    elif isinstance(outcar_summary_or_text, Path):
        if not outcar_summary_or_text.exists():
            raise FileNotFoundError(f"OUTCAR file not found: {outcar_summary_or_text}")
        searchable_text = outcar_summary_or_text.read_text(encoding="utf-8", errors="ignore")
    elif isinstance(outcar_summary_or_text, str):
        # Treat single-line existing file paths as OUTCAR paths; otherwise treat as raw text
        if "\n" not in outcar_summary_or_text and "\r" not in outcar_summary_or_text:
            maybe_path = Path(outcar_summary_or_text)
            if maybe_path.is_file():
                searchable_text = maybe_path.read_text(encoding="utf-8", errors="ignore")
            else:
                searchable_text = outcar_summary_or_text
        else:
            searchable_text = outcar_summary_or_text
    else:
        raise TypeError(
            "diagnose_vasp_errors expects OutcarSummary, str, or Path; "
            f"got {type(outcar_summary_or_text).__name__}."
        )

    if detected_nbands is None:
        nbands_matches = re.findall(r"\bNBANDS\s*=\s*(\d+)", searchable_text, flags=re.IGNORECASE)
        if nbands_matches:
            parsed_nbands = int(nbands_matches[-1])
            if parsed_nbands > 0:
                detected_nbands = parsed_nbands

    findings: list[dict[str, Any]] = []
    for code, _ in VASP_ERROR_PATTERNS:
        if code in searchable_text:
            template = VASP_ERROR_DIAGNOSTICS[code]
            suggestions = dict(template["incars_suggestions"])
            rationale = template["rationale"]
            if code == "TOO FEW BANDS" and detected_nbands is not None:
                suggested_nbands = max(detected_nbands + 1, math.ceil(detected_nbands * 1.2))
                suggestions["NBANDS"] = suggested_nbands
                rationale = (
                    f"{rationale} Detected NBANDS={detected_nbands}; "
                    f"computed concrete suggestion NBANDS={suggested_nbands} (ceil(N * 1.2))."
                )
            findings.append(
                {
                    "fingerprint": template["fingerprint"],
                    "severity": template["severity"],
                    "incars_suggestions": suggestions,
                    "rationale": rationale,
                    "kb_matches": search_diagnostics_kb(code, fingerprint=code, top_k=2),
                }
            )
    return findings
