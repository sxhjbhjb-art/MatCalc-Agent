"""Local pure-Python VASP diagnostics knowledge base (M3).

Covers the 6 core VASP error fingerprints (ZBRENT, EDDDAV, Sub-Space-Matrix,
BRMIX, SGRCON, TOO FEW BANDS) plus domain-specific convergence and spin-state
guidance for High-Entropy MOFs, 3d transition metals, and OER slab systems.
"""

from __future__ import annotations

import re
from typing import Any

DIAGNOSTICS_KB: list[dict[str, Any]] = [
    {
        "id": "kb_zbrent",
        "fingerprint": "ZBRENT",
        "keywords": [
            "zbrent",
            "bracketing",
            "line-search",
            "ionic",
            "relaxation",
            "ibrion",
            "potim",
            "ediff",
            "force",
        ],
        "summary": (
            "ZBRENT ionic line-search bracketing failure during structural relaxation, "
            "usually caused by excessive ionic step size or noisy forces."
        ),
        "recommended_incar": {
            "IBRION": 1,
            "POTIM": 0.2,
            "EDIFF": 1e-6,
            "ADDGRID": True,
        },
        "cautions": [
            "Copy CONTCAR to POSCAR before restarting so previous relaxation progress is preserved.",
            "If geometry is still far from equilibrium, run 10-20 steps with IBRION=2 and small POTIM=0.1 before switching to IBRION=1.",
        ],
    },
    {
        "id": "kb_edddav",
        "fingerprint": "EDDDAV",
        "keywords": [
            "edddav",
            "zhegv",
            "diagonalization",
            "dav",
            "algo",
            "electronic",
            "instability",
        ],
        "summary": (
            "EDDDAV (ZHEGV) electronic subspace diagonalization instability, frequently "
            "triggered by ALGO=Fast/VeryFast or poor initial charge density."
        ),
        "recommended_incar": {
            "ALGO": "Normal",
            "NELM": 150,
            "AMIX": 0.2,
            "BMIX": 0.0001,
        },
        "cautions": [
            "If ALGO=Normal still fails on open-shell 3d transition metals or MOFs, escalate to ALGO=All with TIME=0.2.",
            "Check POSCAR for overlapping or unphysically close atoms (< 0.8 Angstrom).",
        ],
    },
    {
        "id": "kb_sub_space_matrix",
        "fingerprint": "Sub-Space-Matrix",
        "keywords": [
            "sub-space-matrix",
            "hermitian",
            "dav",
            "lreal",
            "projection",
            "prec",
            "algo",
        ],
        "summary": (
            "Sub-Space-Matrix is not hermitian in DAV, commonly caused by real-space "
            "projection inaccuracy (LREAL=Auto) or aggressive electronic algorithms."
        ),
        "recommended_incar": {
            "ALGO": "Normal",
            "LREAL": False,
            "PREC": "Accurate",
        },
        "cautions": [
            "Setting LREAL=.FALSE. increases memory/compute cost slightly on large cells but eliminates projection noise.",
            "Verify POTCAR order strictly matches POSCAR species order.",
        ],
    },
    {
        "id": "kb_brmix",
        "fingerprint": "BRMIX",
        "keywords": [
            "brmix",
            "broyden",
            "mixing",
            "charge",
            "sloshing",
            "amix",
            "bmix",
            "magnetic",
            "spin",
            "mof",
        ],
        "summary": (
            "BRMIX charge-density mixing instability, very common in spin-polarized 3d "
            "transition-metal oxides, slabs, and High-Entropy MOFs."
        ),
        "recommended_incar": {
            "IMIX": 4,
            "AMIX": 0.1,
            "BMIX": 0.0001,
            "AMIX_MAG": 0.4,
            "BMIX_MAG": 0.0001,
            "ISYM": 0,
        },
        "cautions": [
            "For elongated OER slabs with large vacuum (>15 Angstrom), linear mixing (BMIX=0.0001) is critical to damp charge sloshing.",
            "If oscillation persists, remove stale WAVECAR/CHGCAR and restart with ISTART=0, ICHARG=2.",
        ],
    },
    {
        "id": "kb_sgrcon",
        "fingerprint": "SGRCON",
        "keywords": [
            "sgrcon",
            "symmetry",
            "space-group",
            "isym",
            "symprec",
            "distortion",
            "supercell",
        ],
        "summary": (
            "SGRCON space-group symmetry detection error, often appearing in slightly "
            "distorted slabs, defective cells, or multi-element High-Entropy supercells."
        ),
        "recommended_incar": {
            "ISYM": 0,
            "SYMPREC": 1e-6,
        },
        "cautions": [
            "ISYM=0 disables symmetry reduction and increases irreducible k-points slightly, but guarantees robustness for disordered High-Entropy systems.",
        ],
    },
    {
        "id": "kb_too_few_bands",
        "fingerprint": "TOO FEW BANDS",
        "keywords": [
            "too few bands",
            "nbands",
            "bands",
            "occupancy",
            "valence",
            "dos",
        ],
        "summary": (
            "TOO FEW BANDS indicates insufficient empty Kohn-Sham states for the valence "
            "electron count, especially when using _pv/_sv semi-core POTCARs."
        ),
        "recommended_incar": {
            "NBANDS": "increase_by_20_percent",
        },
        "cautions": [
            "Replace the placeholder with an explicit integer ~20%-30% higher than the current NBANDS in OUTCAR.",
            "Choose NBANDS as a multiple of total MPI ranks (or NPAR/NCORE) to avoid load imbalance.",
        ],
    },
    {
        "id": "kb_nelm_nonconvergence",
        "fingerprint": "NELM_NONCONVERGENCE",
        "keywords": [
            "nelm",
            "electronic",
            "not converged",
            "scf",
            "convergence",
            "ediff",
            "algo",
            "damped",
        ],
        "summary": (
            "Electronic SCF loop hits NELM without reaching EDIFF, common in metallic "
            "or narrow-gap transition-metal MOFs and OER intermediates (*O, *OH, *OOH)."
        ),
        "recommended_incar": {
            "NELM": 200,
            "ALGO": "All",
            "AMIX": 0.1,
            "BMIX": 0.0001,
            "SIGMA": 0.05,
        },
        "cautions": [
            "Check OSZICAR dE trend: if oscillating, prefer ALGO=All or Damped with TIME=0.2-0.4.",
            "Keep ISMEAR=0 (Gaussian smearing) with SIGMA=0.05 eV for semiconductors/MOFs; avoid ISMEAR=1 on insulating frameworks.",
        ],
    },
    {
        "id": "kb_he_mof_spin_lmaxmix",
        "fingerprint": "HE_MOF_3D_SPIN",
        "keywords": [
            "he-mof",
            "mof",
            "high-entropy",
            "3d",
            "fe",
            "co",
            "ni",
            "cr",
            "cu",
            "lmaxmix",
            "lasph",
            "dft+u",
            "spin",
        ],
        "summary": (
            "Recommended PAW and spin-polarization settings for 3d transition-metal "
            "High-Entropy MOFs (Fe/Co/Ni/Cr/Cu) to improve d-orbital charge mixing and energetics."
        ),
        "recommended_incar": {
            "ISPIN": 2,
            "LMAXMIX": 4,
            "LASPH": True,
        },
        "cautions": [
            "Set LMAXMIX=4 for d-elements (and LMAXMIX=6 if f-elements are present), especially when using DFT+U or meta-GGA.",
            "Keep LASPH=.TRUE. consistent across all reference states when computing OER adsorption free energies.",
        ],
    },
    {
        "id": "kb_magnetic_init_magmom",
        "fingerprint": "MAGMOM_INIT",
        "keywords": [
            "magmom",
            "magnetization",
            "magnetic",
            "spin",
            "high-spin",
            "antiferromagnetic",
            "voskown",
            "amix_mag",
        ],
        "summary": (
            "Spin-state initialization and magnetic charge-mixing guidance for 3d "
            "transition-metal centers to avoid convergence into non-magnetic local minima."
        ),
        "recommended_incar": {
            "ISPIN": 2,
            "VOSKOWN": 1,
            "AMIX_MAG": 0.4,
            "BMIX_MAG": 0.0001,
        },
        "cautions": [
            "Initialize MAGMOM explicitly per site according to POSCAR order (e.g. 4-5 uB for Fe/Cr, 3 for Co, 2 for Ni, 1 for Cu, 0 for C/H/O/S).",
            "Check final magnetization in OUTCAR to verify the spin state did not collapse.",
        ],
    },
    {
        "id": "kb_oer_slab_dipole_vdw",
        "fingerprint": "OER_SLAB_CONVERGENCE",
        "keywords": [
            "oer",
            "slab",
            "adsorption",
            "dipole",
            "ldipol",
            "idipol",
            "vdw",
            "ivdw",
            "vacuum",
        ],
        "summary": (
            "Surface slab and OER intermediate (*OH/*O/*OOH) convergence guidance with "
            "DFT-D3(BJ) dispersion and z-axis dipole correction."
        ),
        "recommended_incar": {
            "ISIF": 2,
            "IVDW": 12,
            "IDIPOL": 3,
            "LDIPOL": True,
        },
        "cautions": [
            "Enable LDIPOL=.TRUE. after initial wavefunctions stabilize if asymmetric slab dipole correction slows early SCF steps.",
            "Ensure at least 15 Angstrom of vacuum along z and keep k_z = 1 in KPOINTS.",
        ],
    },
]


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9_+.-]+", text.lower()) if len(tok) >= 2}


def search_diagnostics_kb(
    query: str = "",
    *,
    fingerprint: str | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Search the local VASP diagnostics knowledge base using deterministic scoring.

    Args:
        query: Free-text error snippet, keyword, or symptom description.
        fingerprint: Optional exact fingerprint tag (e.g. ``"BRMIX"``).
        top_k: Maximum number of entries to return.

    Returns:
        List of structured KB entry dicts with ``id``, ``fingerprint``, ``summary``,
        ``recommended_incar``, ``cautions``, and ``score``.
    """
    if top_k <= 0:
        return []

    q_raw = (query or "").strip()
    q_lower = q_raw.lower()
    q_tokens = _tokenize(q_raw)
    fp_lower = fingerprint.strip().lower() if fingerprint else None

    if not q_raw and not fp_lower:
        return [
            {
                "id": entry["id"],
                "fingerprint": entry["fingerprint"],
                "summary": entry["summary"],
                "recommended_incar": dict(entry["recommended_incar"]),
                "cautions": list(entry["cautions"]),
                "score": 0.0,
            }
            for entry in DIAGNOSTICS_KB[:top_k]
        ]

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, entry in enumerate(DIAGNOSTICS_KB):
        score = 0.0
        entry_fp = entry["fingerprint"].lower()

        if fp_lower and entry_fp == fp_lower:
            score += 10.0
        elif fp_lower and fp_lower in entry_fp:
            score += 6.0

        if q_lower:
            if entry_fp in q_lower:
                score += 8.0
            for kw in entry["keywords"]:
                kw_l = kw.lower()
                if kw_l in q_lower or kw_l in q_tokens:
                    score += 2.0

            summary_tokens = _tokenize(entry["summary"])
            caution_tokens = _tokenize(" ".join(entry["cautions"]))
            incar_keys = {k.lower() for k in entry["recommended_incar"].keys()}
            score += 1.0 * len(q_tokens & incar_keys)
            score += 0.5 * len(q_tokens & summary_tokens)
            score += 0.25 * len(q_tokens & caution_tokens)

        if score > 0.0:
            scored.append((score, idx, entry))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: list[dict[str, Any]] = []
    for score, _, entry in scored[:top_k]:
        results.append(
            {
                "id": entry["id"],
                "fingerprint": entry["fingerprint"],
                "summary": entry["summary"],
                "recommended_incar": dict(entry["recommended_incar"]),
                "cautions": list(entry["cautions"]),
                "score": round(score, 2),
            }
        )
    return results
