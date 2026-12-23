"""Publication-grade TDOS and PDOS plotting utilities for DFT / electrocatalysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from .parser import DosData

# Colorblind-friendly palette suited for multi-element High-Entropy MOFs (Fe, Co, Ni, Cr, Cu, O, C, S)
DEFAULT_PALETTE: list[str] = [
    "#0072B2",  # Blue (e.g. Fe)
    "#D55E00",  # Vermilion (e.g. Co)
    "#009E73",  # Bluish green (e.g. Ni)
    "#CC79A7",  # Reddish purple (e.g. Cr)
    "#E69F00",  # Orange (e.g. Cu)
    "#56B4E9",  # Sky blue (e.g. O)
    "#6A51A3",  # Muted violet (e.g. S)
    "#7F7F7F",  # Neutral gray (e.g. C)
]


@dataclass
class PlotConfig:
    """Visual and physical configuration for TDOS/PDOS plots."""

    xlim: tuple[float, float] = (-8.0, 6.0)
    ylim: tuple[float, float] | None = None
    figsize: tuple[float, float] = (6.8, 4.4)
    dpi: int = 300
    sigma: float = 0.0
    show_tdos: bool = True
    elements: list[str] | None = None
    orbital: str = "tot"  # "tot", "s", "p", "d", "f"
    fill_alpha: float = 0.16
    show_d_band_center: bool = False
    d_band_element: str | None = None
    d_band_window: tuple[float, float] = (-10.0, 2.0)
    title: str | None = None
    palette: list[str] | None = None


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trapz_fn = getattr(np, "trapezoid", None)
    if trapz_fn is not None:
        return float(trapz_fn(y, x))
    return float(np.trapz(y, x))  # type: ignore[attr-defined]


def apply_gaussian_broadening(
    energies: Sequence[float],
    values: Sequence[float],
    sigma: float,
) -> np.ndarray:
    """Apply Gaussian broadening (eV) to a DOS array on a uniform or near-uniform grid."""
    arr = np.asarray(values, dtype=float)
    if sigma <= 0.0 or len(arr) < 3:
        return arr

    e_arr = np.asarray(energies, dtype=float)
    de = float(np.median(np.diff(e_arr)))
    if de <= 0:
        return arr

    sigma_pts = sigma / de
    radius = max(1, int(round(4.0 * sigma_pts)))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma_pts) ** 2)
    kernel /= kernel.sum()
    return np.convolve(arr, kernel, mode="same")


def compute_d_band_center(
    energies: Sequence[float],
    dos_values: Sequence[float],
    energy_window: tuple[float, float] = (-10.0, 2.0),
) -> float | None:
    """Compute d-band center $\\varepsilon_d = \\frac{\\int E\\,\\rho(E)\\,dE}{\\int \\rho(E)\\,dE}$ (eV)."""
    e_arr = np.asarray(energies, dtype=float)
    rho = np.abs(np.asarray(dos_values, dtype=float))
    mask = (e_arr >= energy_window[0]) & (e_arr <= energy_window[1])
    if np.count_nonzero(mask) < 2:
        return None
    e_win = e_arr[mask]
    rho_win = rho[mask]
    denom = _trapezoid(rho_win, e_win)
    if denom <= 1e-12:
        return None
    numer = _trapezoid(e_win * rho_win, e_win)
    return round(numer / denom, 4)


def plot_dos(
    dos_data: DosData,
    output_path: str | Path,
    config: PlotConfig | None = None,
) -> Path:
    """Render a publication-grade TDOS / PDOS figure and save it to `output_path`."""
    cfg = config or PlotConfig()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    energies = np.asarray(dos_data.energies_ev, dtype=float)
    tdos_up = apply_gaussian_broadening(energies, dos_data.tdos_up, cfg.sigma)
    tdos_down = (
        apply_gaussian_broadening(energies, dos_data.tdos_down, cfg.sigma)
        if dos_data.is_spin_polarized and dos_data.tdos_down is not None
        else None
    )

    rc_overrides = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 10.5,
        "axes.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 0.7,
        "ytick.minor.width": 0.7,
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
    }

    with plt.rc_context(rc_overrides):
        fig, ax = plt.subplots(figsize=cfg.figsize, dpi=cfg.dpi)

        if cfg.show_tdos:
            ax.plot(energies, tdos_up, color="#1F2937", lw=1.35, label="Total DOS", zorder=3)
            ax.fill_between(energies, 0.0, tdos_up, color="#9CA3AF", alpha=0.14, zorder=1)
            if tdos_down is not None:
                ax.plot(energies, -np.abs(tdos_down), color="#1F2937", lw=1.35, zorder=3)
                ax.fill_between(energies, 0.0, -np.abs(tdos_down), color="#9CA3AF", alpha=0.14, zorder=1)

        palette = cfg.palette or DEFAULT_PALETTE
        selected_elements = cfg.elements if cfg.elements is not None else list(dos_data.pdos.keys())
        orb = cfg.orbital.lower()

        for idx, elem in enumerate(selected_elements):
            elem_channels = dos_data.pdos.get(elem)
            if not elem_channels:
                continue
            up_key = f"{orb}_up" if f"{orb}_up" in elem_channels else "tot_up"
            down_key = f"{orb}_down" if f"{orb}_down" in elem_channels else "tot_down"
            if up_key not in elem_channels:
                continue

            color = palette[idx % len(palette)]
            label = f"{elem}" if up_key.startswith("tot") else f"{elem}-{orb}"
            y_up = apply_gaussian_broadening(energies, elem_channels[up_key], cfg.sigma)
            ax.plot(energies, y_up, color=color, lw=1.25, label=label, zorder=4)
            if cfg.fill_alpha > 0:
                ax.fill_between(energies, 0.0, y_up, color=color, alpha=cfg.fill_alpha, zorder=2)

            if dos_data.is_spin_polarized and down_key in elem_channels:
                y_dn = apply_gaussian_broadening(energies, elem_channels[down_key], cfg.sigma)
                ax.plot(energies, -np.abs(y_dn), color=color, lw=1.25, zorder=4)
                if cfg.fill_alpha > 0:
                    ax.fill_between(energies, 0.0, -np.abs(y_dn), color=color, alpha=cfg.fill_alpha, zorder=2)

        # Fermi level reference line and spin baseline
        ax.axvline(0.0, color="#DC2626", linestyle="--", lw=1.0, alpha=0.85, zorder=5)
        ax.axhline(0.0, color="#374151", lw=0.8, zorder=2)

        # Optional d-band center annotation (important for OER / electrocatalysis descriptors)
        if cfg.show_d_band_center:
            target_elem = cfg.d_band_element or (selected_elements[0] if selected_elements else None)
            if target_elem and target_elem in dos_data.pdos:
                ch = dos_data.pdos[target_elem]
                d_key = "d_up" if "d_up" in ch else "tot_up"
                if d_key in ch:
                    combined = np.abs(np.asarray(ch[d_key], dtype=float))
                    dn_key = d_key.replace("_up", "_down")
                    if dos_data.is_spin_polarized and dn_key in ch:
                        combined = combined + np.abs(np.asarray(ch[dn_key], dtype=float))
                    eps_d = compute_d_band_center(energies, combined, energy_window=cfg.d_band_window)
                    if eps_d is not None:
                        ax.axvline(eps_d, color="#2563EB", linestyle=":", lw=1.1, zorder=5)
                        ax.text(
                            eps_d,
                            0.94,
                            f"{target_elem} $\\varepsilon_d$ = {eps_d:.2f} eV",
                            transform=ax.get_xaxis_transform(),
                            ha="right" if eps_d < 0 else "left",
                            va="top",
                            fontsize=8.5,
                            color="#1D4ED8",
                        )

        ax.set_xlim(cfg.xlim)
        if cfg.ylim is not None:
            ax.set_ylim(cfg.ylim)
        elif not dos_data.is_spin_polarized:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(0.0, max(ymax, 1e-3))

        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel(r"$E - E_{\mathrm{F}}$ (eV)")
        ax.set_ylabel("DOS (states / eV)")
        if cfg.title:
            ax.set_title(cfg.title, pad=8)

        ax.legend(loc="upper right", ncol=2 if len(selected_elements) >= 4 else 1, fontsize=9.0)
        fig.tight_layout()
        fig.savefig(out_path, dpi=cfg.dpi, bbox_inches="tight")
        plt.close(fig)

    return out_path
