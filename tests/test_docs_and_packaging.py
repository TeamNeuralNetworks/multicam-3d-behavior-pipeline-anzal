"""
Regression tests for documentation links, programmatic UI screenshot integrity,
`avialsync` reference conventions, and `pip` vs. Git-clone packaging boundaries.
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from setuptools import find_packages

REPO_ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"(!?\[[^\]]*\])\(([^)]+)\)")


def _load_screenshot_module():
    script_path = REPO_ROOT / "scripts" / "generate_ui_screenshots.py"
    assert script_path.is_file(), f"Missing programmatic screenshot generator: {script_path}"
    spec = importlib.util.spec_from_file_location("generate_ui_screenshots", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["generate_ui_screenshots"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_all_markdown_links_and_images_work_locally_and_on_github() -> None:
    md_files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").rglob("*.md"))
    broken: list[str] = []

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue

            for match in LINK_RE.finditer(line):
                label, raw_target = match.group(1), match.group(2).strip()
                is_img = label.startswith("!")
                if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                    if is_img:
                        broken.append(
                            f"{md_path.relative_to(REPO_ROOT)}:{lineno}: image uses external URL instead of repo-relative path -> {raw_target}"
                        )
                    continue

                if raw_target.startswith("/"):
                    broken.append(
                        f"{md_path.relative_to(REPO_ROOT)}:{lineno}: root-leading path '{raw_target}' breaks local Markdown previewers"
                    )
                    continue

                if "\\" in raw_target:
                    broken.append(
                        f"{md_path.relative_to(REPO_ROOT)}:{lineno}: backslash in path '{raw_target}' breaks GitHub links"
                    )
                    continue

                rel_file = raw_target.split("#", 1)[0]
                resolved = (md_path.parent / rel_file).resolve()
                try:
                    resolved.relative_to(REPO_ROOT.resolve())
                except ValueError:
                    broken.append(
                        f"{md_path.relative_to(REPO_ROOT)}:{lineno}: target '{raw_target}' escapes repository root"
                    )
                    continue

                if not resolved.exists():
                    broken.append(
                        f"{md_path.relative_to(REPO_ROOT)}:{lineno}: target '{raw_target}' does not exist ({resolved})"
                    )

    assert not broken, "Broken or non-portable Markdown links:\n" + "\n".join(broken)


def test_numbered_controls_are_below_their_screenshot_in_the_guide() -> None:
    mod = _load_screenshot_module()
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    guide = mod.UI_GUIDE.read_text(encoding="utf-8")
    placeholders = (
        "Choose this action in the current view.",
        "Choose a value for this setting.",
        "Set this value or toggle this option.",
    )
    assert not any(placeholder in guide for placeholder in placeholders)
    readme_screenshots = re.findall(r"!\[[^\]]*\]\((?:\./)?docs/images/(ui_\w+\.png)\)", readme)
    assert set(readme_screenshots) == set(mod.README_PREVIEWS.values())
    guide_screenshots = re.findall(r"!\[[^\]]*\]\(images/(ui_\w+\.png)\)", guide)
    sections = list(mod.GUIDE_SCREENSHOT.finditer(guide))
    assert [section["name"] for section in sections] == guide_screenshots
    assert sorted(guide_screenshots) == sorted(mod.EXPECTED_SCREENSHOTS)
    for section in sections:
        name = section["name"]
        rows = re.findall(r"^\| (\d+) \| (.+?) \| (.+?) \|$", section["controls"], re.MULTILINE)
        assert rows, name
        assert [int(number) for number, _, _ in rows] == list(range(1, len(rows) + 1)), name


def test_ui_screenshots_crc_and_not_gitignored() -> None:
    mod = _load_screenshot_module()
    images_dir = REPO_ROOT / "docs" / "images"
    mod.verify_screenshots(images_dir)

    git_check = subprocess.run(
        ["git", "check-ignore", *[f"docs/images/{name}" for name in mod.SCREENSHOT_FILES]],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    # git check-ignore exits 1 when NO files are ignored
    assert git_check.returncode == 1, f"Screenshots ignored by .gitignore:\n{git_check.stdout}"


def test_avialsync_references_use_plain_name_and_readthedocs() -> None:
    md_files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").rglob("*.md"))
    combined = ""
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        combined += text + "\n"
        assert "TeamNeuralNetworks/avialsync" not in text, (
            f"Found deprecated GitHub reference 'TeamNeuralNetworks/avialsync' in {md_path.relative_to(REPO_ROOT)}"
        )
    assert "https://avialsync.readthedocs.io/en/stable/index.html" in combined


def test_pip_packaging_excludes_repo_scripts_and_docs_while_git_clone_keeps_them() -> None:
    # 1. Wheel package discovery includes strictly behavior_pipeline under src/
    discovered = find_packages(where=str(REPO_ROOT / "src"))
    assert "behavior_pipeline" in discovered
    assert not any(pkg.startswith(("scripts", "docs", "tests")) for pkg in discovered)

    # 2. MANIFEST.in prunes scripts, docs, and tests from source distributions
    manifest_path = REPO_ROOT / "MANIFEST.in"
    assert manifest_path.is_file()
    manifest_txt = manifest_path.read_text(encoding="utf-8")
    for directive in ("prune scripts", "prune docs", "prune tests"):
        assert directive in manifest_txt

    # The wheel uses the same starter config as a source checkout.
    packaged_template = REPO_ROOT / "src" / "behavior_pipeline" / "config_template.yml"
    assert packaged_template.read_text(encoding="utf-8") == (REPO_ROOT / "config_template.yml").read_text(encoding="utf-8")
    assert "include src/behavior_pipeline/config_template.yml" in manifest_txt

    # 3. Git clone workspace retains programmatic screenshot generator and HPC helpers
    assert (REPO_ROOT / "scripts" / "generate_ui_screenshots.py").is_file()
    assert (REPO_ROOT / "scripts" / "patch_dali_wsl2.py").is_file()


def test_docs_enforce_wsl2_linux_only_and_conda_forge_ffmpeg() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    envs_doc = (REPO_ROOT / "docs" / "environments.md").read_text(encoding="utf-8")
    ui_guide = (REPO_ROOT / "docs" / "07_web_ui_and_hpc_sessions.md").read_text(encoding="utf-8")
    known_doc = (REPO_ROOT / "docs" / "known_issues.md").read_text(encoding="utf-8")

    assert "-c conda-forge" in readme and "ffmpeg" in readme
    assert "--branch fix/web-hpc-workflow" not in readme
    # WSL2 Step 0 setup and Windows drive mapping must appear BEFORE the first git clone block
    assert readme.index("wsl --install -d Ubuntu") < readme.index("git clone ")
    assert readme.index("/mnt/c/") < readme.index("git clone ")
    assert "Miniforge3-Linux-x86_64.sh" in readme
    assert "libgl1-mesa-glx" not in envs_doc
    assert "libglib2.0-0t64" in envs_doc
    assert "-c conda-forge" in envs_doc
    assert "uses Windows for local jobs" not in ui_guide
    assert "Native Windows execution is unsupported" in ui_guide
    assert ui_guide.index("Native Windows execution is unsupported") < ui_guide.index("behavior-pipeline ui --host")
    assert "ffprobe" in known_doc and "conda-forge" in known_doc
