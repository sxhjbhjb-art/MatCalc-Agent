"""M5 release hygiene tests: LICENSE, CI workflow, demo PNG asset, LF endings & secret scan."""

from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class TestM5ReleaseHygiene(unittest.TestCase):
    def test_license_and_pyproject_metadata(self) -> None:
        license_path = REPO_ROOT / "LICENSE"
        self.assertTrue(license_path.is_file(), "Root LICENSE file is missing")
        license_text = license_path.read_text(encoding="utf-8")
        self.assertIn("MIT License", license_text)
        self.assertIn("Permission is hereby granted, free of charge", license_text)

        pyproject_path = REPO_ROOT / "pyproject.toml"
        pyproject_text = pyproject_path.read_text(encoding="utf-8")
        self.assertIn('version = "0.3.0"', pyproject_text)
        self.assertIn('license = { file = "LICENSE" }', pyproject_text)
        self.assertIn('requires-python = ">=3.10"', pyproject_text)
        self.assertIn('matcalc-m1 = "matcalc_m1.cli:main"', pyproject_text)
        self.assertIn('matcalc-mcp = "mcp_server.server:main"', pyproject_text)

    def test_github_actions_ci_workflow(self) -> None:
        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file(), "GitHub Actions CI file .github/workflows/ci.yml is missing")
        ci_text = ci_path.read_text(encoding="utf-8")
        for expected in (
            "ubuntu-latest",
            '"3.11"',
            '"3.13"',
            "python -m unittest discover -s tests -v",
            "python -m evals.run_eval",
            "python -m mcp_server.server --check",
            "python examples/demo_he_mof_workflow.py --output-dir /tmp/matcalc_ci_demo",
        ):
            self.assertIn(expected, ci_text)

    def test_demo_png_asset_and_readme_embedding(self) -> None:
        png_path = REPO_ROOT / "docs" / "assets" / "dos_demo.png"
        self.assertTrue(png_path.is_file(), "Demo PNG asset docs/assets/dos_demo.png is missing")
        raw = png_path.read_bytes()
        self.assertGreater(len(raw), 1024, "Demo PNG asset is unexpectedly small")
        self.assertTrue(raw.startswith(PNG_MAGIC), "docs/assets/dos_demo.png does not have a valid PNG header")

        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("docs/assets/dos_demo.png", readme_text)
        self.assertIn("License-MIT", readme_text)

    def test_repo_text_pure_lf_and_zero_sensitive_leaks(self) -> None:
        import re

        text_suffixes = {".py", ".md", ".json", ".toml", ".txt", ".yml", ".yaml"}
        text_names = {"LICENSE", ".gitignore"}
        skip_dirs = {"__pycache__", ".git", ".venv", "demo_output"}
        forbidden_patterns = [
            re.compile(r"[A-Za-z]:\\Users\\"),
            re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
            re.compile(r"~/\d{8,}/"),
            re.compile(r"\bsk-(?:or-v1-|ant-)[A-Za-z0-9_-]{8,}"),
            re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        ]

        crlf_files: list[str] = []
        leak_hits: list[tuple[str, str]] = []

        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in skip_dirs for part in path.parts):
                continue
            if path.suffix.lower() not in text_suffixes and path.name not in text_names:
                continue

            raw = path.read_bytes()
            rel = str(path.relative_to(REPO_ROOT))
            if b"\r\n" in raw:
                crlf_files.append(rel)

            text = raw.decode("utf-8", errors="ignore")
            for pat in forbidden_patterns:
                if pat.search(text):
                    leak_hits.append((rel, pat.pattern))

        self.assertEqual(crlf_files, [], msg=f"CRLF detected in text files: {crlf_files}")
        self.assertEqual(leak_hits, [], msg=f"Sensitive patterns found: {leak_hits}")


if __name__ == "__main__":
    unittest.main()
