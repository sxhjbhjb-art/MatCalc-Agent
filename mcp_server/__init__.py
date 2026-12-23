"""MatCalc-Agent M2 MCP Server package (lazy exports to keep `python -m mcp_server.server` warning-free)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "HAS_MCP",
    "MCP_BACKEND",
    "TOOL_SPECS",
    "call_tool",
    "compute_oer_overpotential",
    "create_mcp_server",
    "generate_slurm_pipeline",
    "list_tools",
    "main",
    "parse_vasp_calc",
    "plot_vasp_dos",
    "prepare_vasp_step",
    "propose_incar_patch",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = import_module(".server", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
