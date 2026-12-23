"""OER 4-electron free-energy diagram and theoretical overpotential calculator (v0.3.0).

Pure Python standard library implementation of the Computational Hydrogen Electrode (CHE)
model for acidic/alkaline Oxygen Evolution Reaction (OER):
    Step 1: * + H2O -> *OH + (H+ + e-)
    Step 2: *OH -> *O + (H+ + e-)
    Step 3: *O + H2O -> *OOH + (H+ + e-)
    Step 4: *OOH -> * + O2 + (H+ + e-)

Uses the experimental overall OER reaction free energy (4 * 1.23 = 4.92 eV) to avoid
DFT triplet O2 overbinding errors.
"""

from __future__ import annotations

from typing import Any, Mapping

EQUILIBRIUM_POTENTIAL_V = 1.23
TOTAL_OER_FREE_ENERGY_EV = 4.92
PH_SLOPE_EV_298K = 0.05916

REQUIRED_ENERGY_KEYS: tuple[str, ...] = ("slab", "oh", "o", "ooh", "h2o", "h2")

# Default 298.15 K (ZPE - T*S) corrections (eV) commonly used in OER slab DFT benchmarks.
# Pass zpe_tds_corr={} to disable corrections or override individual species explicitly.
DEFAULT_ZPE_TDS_CORR: dict[str, float] = {
    "slab": 0.0,
    "oh": 0.35,
    "o": 0.05,
    "ooh": 0.40,
    "h2o": 0.0,
    "h2": 0.0,
}

_KEY_ALIASES: dict[str, str] = {
    "slab": "slab",
    "*": "slab",
    "clean": "slab",
    "oh": "oh",
    "*oh": "oh",
    "slab_oh": "oh",
    "o": "o",
    "*o": "o",
    "slab_o": "o",
    "ooh": "ooh",
    "*ooh": "ooh",
    "slab_ooh": "ooh",
    "h2o": "h2o",
    "h2": "h2",
}

_STEP_DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("dG1", "* + H2O -> *OH + (H+ + e-)"),
    ("dG2", "*OH -> *O + (H+ + e-)"),
    ("dG3", "*O + H2O -> *OOH + (H+ + e-)"),
    ("dG4", "*OOH -> * + O2 + (H+ + e-)"),
)


def _normalize_energy_map(raw: Mapping[str, Any]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for k, v in raw.items():
        canon = _KEY_ALIASES.get(str(k).strip().lower())
        if canon is None:
            continue
        try:
            normalized[canon] = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Energy value for '{k}' must be numeric, got {v!r}.") from exc
    return normalized


def compute_oer_free_energies(
    energies_ev: Mapping[str, Any],
    *,
    zpe_tds_corr: Mapping[str, Any] | None = None,
    u_electrode_v: float = 0.0,
    ph: float = 0.0,
) -> dict[str, Any]:
    """Compute 4-step OER free energies (dG1-dG4), RDS/PDS, and theoretical overpotential.

    Args:
        energies_ev: DFT electronic energies (eV) containing keys
            ``slab``, ``oh``, ``o``, ``ooh``, ``h2o``, ``h2`` (aliases like ``*OH`` accepted).
        zpe_tds_corr: Optional per-species ``(ZPE - T*S)`` correction mapping in eV.
            When ``None``, ``DEFAULT_ZPE_TDS_CORR`` is applied. Pass ``{}`` for zero corrections.
        u_electrode_v: Applied electrode potential vs RHE/SHE in Volts (default ``0.0``).
        ph: Solution pH value (default ``0.0``).

    Returns:
        JSON-serializable dict with adsorption free energies, step free energies (at U=0, pH=0
        and at the requested U, pH), potential-determining step, ``delta_g_max_ev``, and
        ``overpotential_v`` (``max(dG_i^0)/e - 1.23``).
    """
    if not isinstance(energies_ev, Mapping):
        raise TypeError(f"energies_ev must be a mapping, got {type(energies_ev).__name__}.")

    e_map = _normalize_energy_map(energies_ev)
    missing = [k for k in REQUIRED_ENERGY_KEYS if k not in e_map]
    if missing:
        raise ValueError(
            f"Missing required OER energy key(s): {', '.join(missing)}. "
            f"Expected all of: {', '.join(REQUIRED_ENERGY_KEYS)}."
        )

    if zpe_tds_corr is None:
        corr = dict(DEFAULT_ZPE_TDS_CORR)
    else:
        raw_corr = _normalize_energy_map(zpe_tds_corr)
        corr = {k: float(raw_corr.get(k, 0.0)) for k in REQUIRED_ENERGY_KEYS}

    g = {k: e_map[k] + corr[k] for k in REQUIRED_ENERGY_KEYS}

    # Standard adsorption free energies at U = 0 V, pH = 0
    dg_oh = g["oh"] - g["slab"] - g["h2o"] + 0.5 * g["h2"]
    dg_o = g["o"] - g["slab"] - g["h2o"] + g["h2"]
    dg_ooh = g["ooh"] - g["slab"] - 2.0 * g["h2o"] + 1.5 * g["h2"]

    std_steps = [
        dg_oh,
        dg_o - dg_oh,
        dg_ooh - dg_o,
        TOTAL_OER_FREE_ENERGY_EV - dg_ooh,
    ]

    che_shift = -float(u_electrode_v) - PH_SLOPE_EV_298K * float(ph)
    applied_steps = [val + che_shift for val in std_steps]

    rds_idx = max(range(4), key=lambda i: std_steps[i])
    dg_max_std = std_steps[rds_idx]
    overpotential_v = dg_max_std - EQUILIBRIUM_POTENTIAL_V

    return {
        "u_electrode_v": float(u_electrode_v),
        "ph": float(ph),
        "che_shift_ev": round(che_shift, 6),
        "zpe_tds_corr_used": corr,
        "adsorption_free_energies_ev": {
            "dG_OH": round(dg_oh, 6),
            "dG_O": round(dg_o, 6),
            "dG_OOH": round(dg_ooh, 6),
        },
        "steps_standard_ev": {
            "dG1": round(std_steps[0], 6),
            "dG2": round(std_steps[1], 6),
            "dG3": round(std_steps[2], 6),
            "dG4": round(std_steps[3], 6),
        },
        "steps_applied_ev": {
            "dG1": round(applied_steps[0], 6),
            "dG2": round(applied_steps[1], 6),
            "dG3": round(applied_steps[2], 6),
            "dG4": round(applied_steps[3], 6),
        },
        "delta_g_max_ev": round(dg_max_std, 6),
        "delta_g_max_applied_ev": round(max(applied_steps), 6),
        "limiting_potential_v": round(dg_max_std, 6),
        "overpotential_v": round(overpotential_v, 6),
        "pds_step": _STEP_DEFINITIONS[rds_idx][0],
        "pds_reaction": _STEP_DEFINITIONS[rds_idx][1],
    }


def format_oer_summary_markdown(
    result: Mapping[str, Any],
    *,
    label: str = "OER Catalyst System",
) -> str:
    """Format an OER free-energy result dictionary into a concise Markdown report."""
    std = result["steps_standard_ev"]
    app = result["steps_applied_ev"]
    ads = result["adsorption_free_energies_ev"]
    pds_step = result["pds_step"]

    lines = [
        f"# OER Free-Energy Summary: {label}",
        "",
        f"- **Applied Potential ($U$)**: `{result['u_electrode_v']:.2f} V` | **pH**: `{result['ph']:.2f}`",
        f"- **Max Standard Step ($\\Delta G_{{\\max}}$)**: `{result['delta_g_max_ev']:.4f} eV` (`{pds_step}`: `{result['pds_reaction']}`)",
        f"- **Theoretical Overpotential ($\\eta$)**: `{result['overpotential_v']:.4f} V` ($\\eta = \\Delta G_{{\\max}}/e - 1.23\\ \\text{{V}}$)",
        "",
        "## Four-Step Reaction Free Energies",
        "",
        "| Step | Reaction | $\\Delta G^0$ (U=0, pH=0) [eV] | $\\Delta G(U, \\text{pH})$ [eV] | Bottleneck |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for step_key, rxn in _STEP_DEFINITIONS:
        flag = "**PDS**" if step_key == pds_step else "-"
        lines.append(
            f"| `{step_key}` | `{rxn}` | {std[step_key]:.4f} | {app[step_key]:.4f} | {flag} |"
        )

    lines.extend(
        [
            "",
            "## Intermediate Adsorption Free Energies (U=0 V, pH=0)",
            "",
            f"- `$\\Delta G_{{*\\text{{OH}}}}$`: `{ads['dG_OH']:.4f} eV`",
            f"- `$\\Delta G_{{*\\text{{O}}}}$`: `{ads['dG_O']:.4f} eV`",
            f"- `$\\Delta G_{{*\\text{{OOH}}}}$`: `{ads['dG_OOH']:.4f} eV`",
            "",
            f"> **Bottleneck Hint**: `{pds_step}` (`{result['pds_reaction']}`) is the potential-determining step. "
            "Tuning active-site $d$-band center or local coordination to optimize intermediate binding strength can lower $\\eta$.",
            "",
        ]
    )
    return "\n".join(lines)
