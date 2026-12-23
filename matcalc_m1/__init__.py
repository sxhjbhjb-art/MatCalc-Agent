"""MatCalc-Agent M1: VASP/Slurm automation, parsing, and publication-grade DOS plotting."""

from .diagnostics_kb import DIAGNOSTICS_KB, search_diagnostics_kb
from .exporter import (
    FEATURE_COLUMNS,
    export_calc_features,
    normalize_calc_feature_row,
    summarize_feature_dataset,
)
from .oer_energetics import (
    DEFAULT_ZPE_TDS_CORR,
    compute_oer_free_energies,
    format_oer_summary_markdown,
)
from .generator import (
    PRESET_INCAR,
    RECOMMENDED_POTCAR_PBE,
    SimpleStructure,
    SlurmConfig,
    VaspInputConfig,
    compute_kmesh,
    generate_slurm_script,
    generate_vasp_inputs,
    prepare_calculation,
    prepare_next_step,
    read_structure,
)
from .parser import (
    CalculationReport,
    DosData,
    OutcarSummary,
    diagnose_vasp_errors,
    parse_calculation_dir,
    parse_outcar,
    parse_vaspkit_dos,
    parse_vasprun,
)
from .patcher import apply_incar_patch, build_incar_patch
from .pipeline import PipelineConfig, generate_run_all_script
from .plotter import (
    PlotConfig,
    apply_gaussian_broadening,
    compute_d_band_center,
    plot_dos,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "DIAGNOSTICS_KB",
    "search_diagnostics_kb",
    "FEATURE_COLUMNS",
    "export_calc_features",
    "normalize_calc_feature_row",
    "summarize_feature_dataset",
    "DEFAULT_ZPE_TDS_CORR",
    "compute_oer_free_energies",
    "format_oer_summary_markdown",
    "PRESET_INCAR",
    "RECOMMENDED_POTCAR_PBE",
    "SimpleStructure",
    "SlurmConfig",
    "VaspInputConfig",
    "compute_kmesh",
    "generate_slurm_script",
    "generate_vasp_inputs",
    "prepare_calculation",
    "prepare_next_step",
    "read_structure",
    "CalculationReport",
    "DosData",
    "OutcarSummary",
    "diagnose_vasp_errors",
    "parse_calculation_dir",
    "parse_outcar",
    "parse_vaspkit_dos",
    "parse_vasprun",
    "apply_incar_patch",
    "build_incar_patch",
    "PipelineConfig",
    "generate_run_all_script",
    "PlotConfig",
    "apply_gaussian_broadening",
    "compute_d_band_center",
    "plot_dos",
]
