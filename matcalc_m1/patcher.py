"""Safe INCAR diff preview and explicit-confirmation patching utilities (M3).

Safety contract:
- ``build_incar_patch`` is strictly read-only: it parses an existing ``INCAR``,
  merges requested updates, computes a unified diff preview, and never mutates
  any file on disk.
- ``apply_incar_patch`` enforces an explicit confirmation gate: calling it with
  ``confirmed=False`` immediately raises ``PermissionError`` without writing.
- All written ``INCAR`` files strictly use UTF-8 encoding and Linux LF (``\\n``).
"""

from __future__ import annotations

import difflib
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from .generator import _check_overwrite_conflicts, _format_incar_value


def _split_incar_line(line: str) -> tuple[str, str]:
    """Split a raw INCAR line into (code_part, trailing_comment)."""
    for idx, ch in enumerate(line):
        if ch in ("#", "!"):
            return line[:idx], line[idx:]
    return line, ""


def _parse_incar_entries(text: str) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Parse INCAR key=value pairs in order (preserving normalized uppercase keys)."""
    ordered: list[tuple[str, str]] = []
    seen: dict[str, str] = {}
    for raw_line in text.splitlines():
        code, _ = _split_incar_line(raw_line)
        code = code.strip()
        if not code:
            continue
        for segment in code.split(";"):
            seg = segment.strip()
            if not seg or "=" not in seg:
                continue
            key_raw, val_raw = seg.split("=", 1)
            key = key_raw.strip().upper()
            val = val_raw.strip()
            if not key:
                continue
            if key not in seen:
                ordered.append((key, val))
            else:
                ordered = [(k, val if k == key else v) for k, v in ordered]
            seen[key] = val
    return ordered, seen


def _canonical_value_eq(old_raw: str, new_formatted: str) -> bool:
    o = old_raw.strip()
    n = new_formatted.strip()
    if o.upper() == n.upper():
        return True
    try:
        return abs(float(o.replace("D", "E")) - float(n.replace("D", "E"))) <= 1e-12
    except ValueError:
        return False


def _render_patched_incar(original_text: str, normalized_updates: Mapping[str, str]) -> str:
    """Apply updates to original INCAR lines while preserving comments and formatting."""
    remaining = dict(normalized_updates)
    out_lines: list[str] = []

    for raw_line in original_text.splitlines():
        code, comment = _split_incar_line(raw_line)
        stripped = code.strip()
        if not stripped or "=" not in stripped:
            out_lines.append(raw_line)
            continue

        # Handle single or semicolon-separated key=value segments
        segments = code.split(";")
        new_segments: list[str] = []
        modified_line = False
        for seg in segments:
            if "=" not in seg:
                new_segments.append(seg)
                continue
            key_raw, _ = seg.split("=", 1)
            key = key_raw.strip().upper()
            if key in remaining:
                new_val = remaining.pop(key)
                new_segments.append(f"{key} = {new_val}")
                modified_line = True
            else:
                new_segments.append(seg.strip())

        if modified_line:
            joined = "; ".join(s.strip() for s in new_segments if s.strip())
            if comment:
                out_lines.append(f"{joined}  {comment.strip()}")
            else:
                out_lines.append(joined)
        else:
            out_lines.append(raw_line)

    for key, new_val in remaining.items():
        out_lines.append(f"{key} = {new_val}")

    return "\n".join(out_lines) + "\n"


def _make_unique_backup_path(incar_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = incar_path.parent / f"{incar_path.name}.{stamp}.bak"
    if not candidate.exists():
        return candidate
    seq = 1
    while True:
        candidate = incar_path.parent / f"{incar_path.name}.{stamp}.{seq}.bak"
        if not candidate.exists():
            return candidate
        seq += 1


def build_incar_patch(
    incar_path: str | Path,
    updates: Mapping[str, Any],
    *,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Read-only INCAR patch preview: computes merged content and unified diff without writing."""
    src_path = Path(incar_path)
    if not src_path.exists():
        raise FileNotFoundError(f"INCAR file not found: {src_path}")

    original_text = src_path.read_text(encoding="utf-8", errors="ignore")
    _, existing_map = _parse_incar_entries(original_text)

    normalized_updates: dict[str, str] = {}
    changed_keys: list[str] = []
    added_keys: list[str] = []
    unchanged_keys: list[str] = []

    for raw_key, raw_val in updates.items():
        key = str(raw_key).strip().upper()
        if not key:
            raise ValueError("INCAR update key must not be empty.")
        formatted = _format_incar_value(raw_val)
        if key not in existing_map:
            added_keys.append(key)
            normalized_updates[key] = formatted
        elif _canonical_value_eq(existing_map[key], formatted):
            unchanged_keys.append(key)
        else:
            changed_keys.append(key)
            normalized_updates[key] = formatted

    new_content = _render_patched_incar(original_text, normalized_updates)

    old_lines = [line + "\n" for line in original_text.splitlines()]
    new_lines = [line + "\n" for line in new_content.splitlines()]
    diff_text = "".join(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=str(src_path),
            tofile=f"{src_path} (patched)",
        )
    )

    return {
        "incar_path": str(src_path),
        "changed_keys": changed_keys,
        "added_keys": added_keys,
        "unchanged_keys": unchanged_keys,
        "diff": diff_text,
        "new_content": new_content,
        "allow_overwrite": bool(allow_overwrite),
    }


def apply_incar_patch(
    incar_path: str | Path,
    updates: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    backup: bool = True,
    confirmed: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Apply an INCAR patch after explicit confirmation, preserving backups and LF endings.

    Raises:
        PermissionError: If ``confirmed`` is ``False``.
        FileExistsError: If ``output_dir/INCAR`` exists with ``overwrite=False``, or if
            in-place update is requested with ``backup=False`` and ``overwrite=False``.
    """
    if not confirmed:
        raise PermissionError(
            "Refusing to apply INCAR patch because confirmed=False. "
            "Inspect the unified diff first via build_incar_patch(...) and pass confirmed=True."
        )

    src_path = Path(incar_path)
    preview = build_incar_patch(src_path, updates, allow_overwrite=overwrite)
    new_content: str = preview["new_content"]

    backup_path: Path | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        target_path = out_dir / "INCAR"
        _check_overwrite_conflicts([target_path], overwrite=overwrite)
        out_dir.mkdir(parents=True, exist_ok=True)
        target_path.write_text(new_content, encoding="utf-8", newline="\n")
    else:
        target_path = src_path
        if backup:
            backup_path = _make_unique_backup_path(src_path)
            backup_path.write_bytes(src_path.read_bytes())
        elif not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {src_path} in-place without backup (backup=False, overwrite=False). "
                "Enable backup=True, pass overwrite=True, or specify output_dir."
            )
        target_path.write_text(new_content, encoding="utf-8", newline="\n")

    return {
        "applied": True,
        "diff": preview["diff"],
        "backup_path": str(backup_path) if backup_path is not None else None,
        "output_path": str(target_path),
        "changed_keys": preview["changed_keys"],
        "added_keys": preview["added_keys"],
        "unchanged_keys": preview["unchanged_keys"],
    }


def collect_updates_from_diagnostics(
    diagnostics: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Aggregate concrete INCAR updates from ``diagnose_vasp_errors`` output.

    Non-concrete placeholder hints (such as ``"increase_by_20_percent"`` for ``NBANDS``)
    are returned in ``skipped`` so callers can prompt the user for an explicit value.
    """
    updates: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for item in diagnostics:
        suggestions = item.get("incars_suggestions") or {}
        for key, val in suggestions.items():
            if isinstance(val, str) and "increase_by" in val.lower():
                skipped[str(key).upper()] = val
            else:
                updates[str(key).upper()] = val
    return updates, skipped
