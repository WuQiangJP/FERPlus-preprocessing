"""Guards against the documentation drifting away from the code.

These are cheap and they catch the class of bug that has actually happened here: a
number in the README that no longer matches a run, or a figure that was edited by
hand instead of regenerated.
"""

from __future__ import annotations

import re
from pathlib import Path

from ferplus_prep.constants import EMOTIONS, TOTAL_IMAGES
from ferplus_prep.pipeline import class_folder_name

ROOT = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# README numbers
# --------------------------------------------------------------------------- #


def test_readme_quotes_the_published_total() -> None:
    assert f"{TOTAL_IMAGES:,}" in read("README.md")


def test_readme_class_table_matches_the_constants() -> None:
    """The README's per-class table must use the same folder names as the code."""
    text = read("README.md")
    for index, name in enumerate(EMOTIONS):
        assert class_folder_name(index) in text, class_folder_name(index)
        assert name in text


def test_readme_mentions_every_cli_flag() -> None:
    text = read("README.md")
    for flag in (
        "--fer2013",
        "--ferplus",
        "--official-labels",
        "--out",
        "--target",
        "--limit",
        "--no-images",
        "--include-unlabeled",
        "--overwrite",
        "--inspect",
        "--json",
        "--version",
    ):
        assert flag in text, f"{flag} is undocumented"


def test_every_real_cli_flag_is_documented() -> None:
    """Both directions: a flag that exists but is undocumented is a support ticket."""
    import subprocess
    import sys

    help_output = subprocess.run(
        [sys.executable, "-m", "ferplus_prep", "--help"],
        capture_output=True,
        text=True,
    ).stdout
    real = set(re.findall(r"(--[a-z][a-z-]+)", help_output)) - {"--help"}
    text = read("README.md")
    undocumented = {f for f in real if f not in text}
    assert not undocumented, f"CLI flags missing from README: {sorted(undocumented)}"


def test_readme_documents_the_grayscale_trap() -> None:
    """The one thing users will hit immediately if they skip our loader."""
    text = read("README.md").lower()
    assert "convert(\"rgb\")" in text
    assert "3×48×48" in text or "3x48x48" in text


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def test_figures_exist_and_are_referenced() -> None:
    readme = read("README.md")
    figures = sorted((ROOT / "assets").glob("*.svg"))
    assert figures, "no figures generated"
    for figure in figures:
        assert figure.name in readme, f"{figure.name} is not referenced from the README"


def test_figures_are_well_formed_svg() -> None:
    import xml.etree.ElementTree as ET

    for figure in sorted((ROOT / "assets").glob("*.svg")):
        tree = ET.parse(figure)
        assert tree.getroot().tag.endswith("svg"), figure.name


def test_figure_counts_reconcile() -> None:
    """The figure's own numbers must add up the way the pipeline's do."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_figures", ROOT / "scripts" / "make_figures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    per_split_totals = {split: sum(counts) for split, counts in module.LABEL_COUNTS.items()}
    assert sum(per_split_totals.values()) == module.TOTAL_LABELLED
    assert module.TOTAL_LABELLED + module.TOTAL_SKIPPED == TOTAL_IMAGES
    assert sum(module.SKIP_REASONS.values()) == module.TOTAL_SKIPPED
    for split, counts in module.LABEL_COUNTS.items():
        assert len(counts) == len(EMOTIONS), split


# --------------------------------------------------------------------------- #
# Report schema
# --------------------------------------------------------------------------- #


def test_labels_json_keys_are_documented() -> None:
    """Downstream code reads these keys; the README has to describe them."""
    readme = read("README.md")
    for key in ("labels.json", "samples.csv", "skipped.csv", "validation.json"):
        assert key in readme


def test_data_module_does_not_import_torch_eagerly() -> None:
    """The tables-only path must work with Pillow alone."""
    source = (ROOT / "src" / "ferplus_prep" / "data.py").read_text(encoding="utf-8")
    # torch may appear inside functions; it must not appear as a top-level import.
    top_level = [
        line
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "torch" in line
    ]
    assert top_level == [], f"torch imported at module level: {top_level}"


def test_package_init_does_not_import_torch() -> None:
    source = (ROOT / "src" / "ferplus_prep" / "__init__.py").read_text(encoding="utf-8")
    assert "import torch" not in source
    assert "from torch" not in source


# --------------------------------------------------------------------------- #
# NOTICE.md
# --------------------------------------------------------------------------- #


def test_readme_states_the_join_key_rule() -> None:
    """The join-key rule is the one thing a user must get right.

    It lives in the README rather than an internal notes file, because it is
    user-facing behaviour: joining on ``Image name`` silently produces wrong
    labels, and only this warning prevents it.
    """
    text = read("README.md").lower()
    assert "row position" in text
    assert "join key" in text


def test_notice_md_is_explicit_about_the_images() -> None:
    text = read("NOTICE.md").lower()
    assert "fer2013" in text
    assert "no open licence" in text or "no license" in text or "research use" in text


def test_readme_states_the_real_test_count() -> None:
    """A stale test count in the README is the cheapest possible lie.

    The count must not depend on which optional extras happen to be installed:
    ``tests/test_data.py`` skips at import when torch/torchvision are absent, so a
    plain ``pip install -e ".[dev]"`` environment collects eight fewer tests. Counting
    those statically in that case keeps the guardian meaningful everywhere instead of
    failing for every contributor who did not install the torch extra.
    """
    import ast
    import importlib.util
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")],
        capture_output=True,
        text=True,
    )
    counts = [int(line.rsplit(":", 1)[1]) for line in result.stdout.splitlines() if line.startswith("tests/")]
    total = sum(counts)

    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
        tree = ast.parse((ROOT / "tests/test_data.py").read_text())
        total += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        )

    readme = read("README.md")
    assert f"{total} tests" in readme, f"README does not say {total} tests"


def test_gitignore_excludes_data() -> None:
    text = read(".gitignore")
    assert "data/" in text
    assert "*.csv" in text
    assert ".tmp/" in text
