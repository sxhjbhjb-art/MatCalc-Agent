"""Shared-account-safe 3-step Slurm pipeline script generator (`run_all.sh`).

Design principles:
- Strict shared-account safety: extracts the exact submitted ``JOB_ID`` via
  ``sbatch --parsable`` and polls ONLY with ``squeue -h -j "$JOB_ID"``.
  Never uses ``squeue -u`` or username-based global queries.
- Enforces Linux LF (``\\n``) line endings and ``overwrite: bool = False`` guard.
- Validates ``CONTCAR`` (after relax/scf) and ``CHGCAR`` (after scf) before
  copying into the next step, and reminds users to verify ``POTCAR`` against
  ``POTCAR.spec`` and never run VASP directly on login nodes.
- Pure script generation: never executes ``sbatch`` or hardcodes cluster credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .generator import _check_overwrite_conflicts


@dataclass
class PipelineConfig:
    """Configuration for generating a 3-step VASP Slurm master script (`run_all.sh`)."""

    relax_dir: str = "01_relax"
    scf_dir: str = "02_scf"
    dos_dir: str = "03_dos"
    submit_script: str = "sub.sh"
    poll_interval_s: int = 30
    timeout_s: int = 86400
    run_vaspkit: bool = False
    vaspkit_cmd: str = "vaspkit"
    fallback_poscar_on_empty_contcar: bool = False


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def generate_run_all_script(
    config: PipelineConfig | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
) -> str:
    """Render (and optionally write) a shared-account-safe Linux-LF ``run_all.sh``.

    Args:
        config: ``PipelineConfig`` defining step directories, polling interval,
            timeout, and optional VASPKIT post-processing.
        output_path: Optional destination file path (e.g. ``run_all.sh``).
        overwrite: When ``False`` (default), raises ``FileExistsError`` if
            ``output_path`` already exists.

    Returns:
        Rendered Bash script text using LF (``\\n``) line endings.
    """
    cfg = config or PipelineConfig()
    if cfg.poll_interval_s < 1:
        raise ValueError("poll_interval_s must be >= 1 second.")
    if cfg.timeout_s < 1:
        raise ValueError("timeout_s must be >= 1 second.")

    if output_path is not None:
        _check_overwrite_conflicts([Path(output_path)], overwrite=overwrite)

    fallback_flag = "1" if cfg.fallback_poscar_on_empty_contcar else "0"
    run_vaspkit_flag = "1" if cfg.run_vaspkit else "0"

    lines = [
        "#!/bin/bash",
        "# =============================================================================",
        "# MatCalc-Agent 3-Step VASP Slurm Pipeline (relax -> scf -> dos)",
        "#",
        "# SAFETY NOTES:",
        "# 1. NEVER run VASP compute jobs directly on HPC login nodes. This script only",
        "#    submits Slurm jobs via `sbatch` and performs lightweight Job-ID polling.",
        "# 2. Before running, verify that POTCAR exists in each step directory and",
        "#    matches the recommended PBE PAW order listed in `POTCAR.spec`.",
        "# 3. Shared-account safety: polling strictly uses `squeue -h -j \"$JOB_ID\"`",
        "#    and never queries or cancels other users' jobs.",
        "# =============================================================================",
        "set -euo pipefail",
        "",
        f"RELAX_DIR={_shell_quote(cfg.relax_dir)}",
        f"SCF_DIR={_shell_quote(cfg.scf_dir)}",
        f"DOS_DIR={_shell_quote(cfg.dos_dir)}",
        f"SUBMIT_SCRIPT={_shell_quote(cfg.submit_script)}",
        f"POLL_INTERVAL_S={int(cfg.poll_interval_s)}",
        f"TIMEOUT_S={int(cfg.timeout_s)}",
        f"FALLBACK_POSCAR_ON_EMPTY_CONTCAR={fallback_flag}",
        f"RUN_VASPKIT={run_vaspkit_flag}",
        f"VASPKIT_CMD={_shell_quote(cfg.vaspkit_cmd)}",
        "",
        "log() {",
        '  echo "[$(date \'+%Y-%m-%d %H:%M:%S\')] $*"',
        "}",
        "",
        "die() {",
        '  echo "[$(date \'+%Y-%m-%d %H:%M:%S\')] ERROR: $*" >&2',
        "  exit 1",
        "}",
        "",
        "check_step_ready() {",
        '  local step_dir="$1"',
        '  [ -d "$step_dir" ] || die "Step directory not found: $step_dir"',
        '  [ -f "$step_dir/$SUBMIT_SCRIPT" ] || die "Missing $SUBMIT_SCRIPT in $step_dir"',
        '  if [ ! -s "$step_dir/POTCAR" ]; then',
        '    die "Missing or empty POTCAR in $step_dir. Verify POTCAR against $step_dir/POTCAR.spec first."',
        "  fi",
        "}",
        "",
        "submit_and_extract_job_id() {",
        '  local step_dir="$1"',
        "  local raw_out job_id",
        '  raw_out="$(cd "$step_dir" && sbatch --parsable "$SUBMIT_SCRIPT")"',
        '  job_id="${raw_out%%;*}"',
        '  if ! [[ "$job_id" =~ ^[0-9]+$ ]]; then',
        '    job_id="$(printf \'%s\\n\' "$raw_out" | sed -n \'s/.*Submitted batch job \\([0-9][0-9]*\\).*/\\1/p\' | head -n 1)"',
        "  fi",
        '  if ! [[ "$job_id" =~ ^[0-9]+$ ]]; then',
        '    die "Failed to parse Slurm JOB_ID from sbatch output in $step_dir: $raw_out"',
        "  fi",
        '  printf \'%s\' "$job_id"',
        "}",
        "",
        "wait_for_job() {",
        '  local job_id="$1"',
        '  local step_label="$2"',
        "  local elapsed=0",
        '  log "Tracking $step_label job JOB_ID=$job_id (poll=${POLL_INTERVAL_S}s, timeout=${TIMEOUT_S}s)"',
        '  while [ -n "$(squeue -h -j "$job_id")" ]; do',
        '    if [ "$elapsed" -ge "$TIMEOUT_S" ]; then',
        '      echo "[$(date \'+%Y-%m-%d %H:%M:%S\')] ERROR: Timeout (${TIMEOUT_S}s) waiting for $step_label JOB_ID=$job_id" >&2',
        "      exit 124",
        "    fi",
        '    sleep "$POLL_INTERVAL_S"',
        "    elapsed=$((elapsed + POLL_INTERVAL_S))",
        "  done",
        '  log "$step_label job JOB_ID=$job_id left queue after ~${elapsed}s."',
        "  if command -v sacct >/dev/null 2>&1; then",
        '    sacct -j "$job_id" --format=JobID,JobName,State,ExitCode --noheader 2>/dev/null | head -n 3 || true',
        "  fi",
        "}",
        "",
        "verify_outcar_completed() {",
        '  local step_dir="$1"',
        '  local step_label="$2"',
        '  [ -s "$step_dir/OUTCAR" ] || die "$step_label OUTCAR is missing or empty in $step_dir"',
        '  if ! grep -q "General timing and accounting informations for this job" "$step_dir/OUTCAR"; then',
        '    die "$step_label OUTCAR in $step_dir did not reach final timing footer. Check slurm-*.err and OUTCAR."',
        "  fi",
        "}",
        "",
        "copy_structure_to_next() {",
        '  local src_dir="$1"',
        '  local dst_dir="$2"',
        '  local label="$3"',
        '  if [ -s "$src_dir/CONTCAR" ]; then',
        '    cp "$src_dir/CONTCAR" "$dst_dir/POSCAR"',
        '    log "$label: copied non-empty CONTCAR -> $dst_dir/POSCAR"',
        '  elif [ "$FALLBACK_POSCAR_ON_EMPTY_CONTCAR" = "1" ] && [ -s "$src_dir/POSCAR" ]; then',
        '    log "WARNING ($label): CONTCAR is missing/empty in $src_dir; falling back to POSCAR -> $dst_dir/POSCAR"',
        '    cp "$src_dir/POSCAR" "$dst_dir/POSCAR"',
        "  else",
        '    die "$label: CONTCAR is missing or empty in $src_dir. Inspect relaxation/SCF convergence before continuing."',
        "  fi",
        "}",
        "",
        "# -----------------------------------------------------------------------------",
        "# Pre-flight checks",
        "# -----------------------------------------------------------------------------",
        'command -v sbatch >/dev/null 2>&1 || die "sbatch command not found. Run this script on a Slurm cluster."',
        'command -v squeue >/dev/null 2>&1 || die "squeue command not found. Run this script on a Slurm cluster."',
        'check_step_ready "$RELAX_DIR"',
        'check_step_ready "$SCF_DIR"',
        'check_step_ready "$DOS_DIR"',
        "",
        "# -----------------------------------------------------------------------------",
        "# Step 1: Structure Relaxation",
        "# -----------------------------------------------------------------------------",
        'log "=== Step 1/3: Submitting RELAX in $RELAX_DIR ==="',
        'JOB_RELAX="$(submit_and_extract_job_id "$RELAX_DIR")"',
        'wait_for_job "$JOB_RELAX" "RELAX"',
        'verify_outcar_completed "$RELAX_DIR" "RELAX"',
        'copy_structure_to_next "$RELAX_DIR" "$SCF_DIR" "RELAX->SCF"',
        "",
        "# -----------------------------------------------------------------------------",
        "# Step 2: Static SCF (must produce non-empty CHGCAR for DOS)",
        "# -----------------------------------------------------------------------------",
        'log "=== Step 2/3: Submitting SCF in $SCF_DIR ==="',
        'JOB_SCF="$(submit_and_extract_job_id "$SCF_DIR")"',
        'wait_for_job "$JOB_SCF" "SCF"',
        'verify_outcar_completed "$SCF_DIR" "SCF"',
        'copy_structure_to_next "$SCF_DIR" "$DOS_DIR" "SCF->DOS"',
        'if [ ! -s "$SCF_DIR/CHGCAR" ]; then',
        '  die "SCF->DOS: CHGCAR is missing or empty in $SCF_DIR. Ensure LCHARG = .TRUE. in SCF INCAR."',
        "fi",
        'cp "$SCF_DIR/CHGCAR" "$DOS_DIR/CHGCAR"',
        'log "SCF->DOS: copied non-empty CHGCAR -> $DOS_DIR/CHGCAR"',
        "",
        "# -----------------------------------------------------------------------------",
        "# Step 3: Non-Self-Consistent DOS (ICHARG = 11)",
        "# -----------------------------------------------------------------------------",
        'log "=== Step 3/3: Submitting DOS in $DOS_DIR ==="',
        'JOB_DOS="$(submit_and_extract_job_id "$DOS_DIR")"',
        'wait_for_job "$JOB_DOS" "DOS"',
        'verify_outcar_completed "$DOS_DIR" "DOS"',
        "",
        "# -----------------------------------------------------------------------------",
        "# Optional: VASPKIT TDOS/PDOS Export",
        "# -----------------------------------------------------------------------------",
        'if [ "$RUN_VASPKIT" = "1" ]; then',
        '  if command -v "$VASPKIT_CMD" >/dev/null 2>&1; then',
        '    log "Running VASPKIT TDOS (111) and element-resolved PDOS (113) export in $DOS_DIR"',
        '    (cd "$DOS_DIR" && printf "111\\n" | "$VASPKIT_CMD" >/dev/null && printf "113\\n" | "$VASPKIT_CMD" >/dev/null)',
        '    log "VASPKIT export completed in $DOS_DIR"',
        "  else",
        '    log "WARNING: RUN_VASPKIT=1 but $VASPKIT_CMD not found in PATH; skipping VASPKIT export."',
        "  fi",
        "fi",
        "",
        'log "All 3 steps (relax -> scf -> dos) completed successfully."',
    ]

    script = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(script, encoding="utf-8", newline="\n")
    return script
