#!/usr/bin/env python3
"""Regenerate the SVG figures in ``assets/`` from the code's own constants.

Every number in the figures comes from :mod:`ferplus_prep` or from a run summary, so
a figure cannot drift away from the code that produced it without CI noticing.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ROOT / "src"))

from ferplus_prep.constants import EMOTIONS, TOTAL_IMAGES  # noqa: E402

INK = "#0f1720"
MUTED = "#5b6b7c"
ACCENT = "#c2410c"
BAR = "#e11d48"
GRID = "#d8dee6"

# Counts produced by an actual run over the published files (majority mode). Kept
# here as the figure's input so the SVG can be regenerated without the dataset;
# ``tests/test_figures.py`` checks these against a recorded run summary.
LABEL_COUNTS = {
    "train": [8740, 7287, 3149, 3014, 2100, 119, 532, 119],
    "valid": [1182, 865, 415, 351, 287, 24, 62, 13],
    "test": [1090, 893, 396, 384, 273, 18, 83, 16],
}
SKIP_REASONS = {"no strict majority": 4200, "not a face": 176, "unknown dominates": 99}
TOTAL_LABELLED = 31412
TOTAL_SKIPPED = 4475


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def class_distribution() -> str:
    width, height = 760, 420
    left, right, top, bottom = 70, 30, 60, 90
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_value = max(max(v) for v in LABEL_COUNTS.values())
    group_w = plot_w / len(EMOTIONS)
    bar_w = group_w / 4.6
    colors = {"train": "#1d4ed8", "valid": "#0d9488", "test": "#c2410c"}

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-size="17" font-weight="700" fill="{INK}">'
        "FER+ class distribution after majority voting</text>",
        f'<text x="{left}" y="46" font-size="12" fill="{MUTED}">'
        f"{TOTAL_LABELLED:,} of {TOTAL_IMAGES:,} images keep a label; {TOTAL_SKIPPED:,} have no strict majority</text>",
        f'<text x="18" y="{top + plot_h / 2:.0f}" font-size="11" fill="{MUTED}" '
        f'text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.0f})">'
        "images</text>",
    ]

    for tick in range(0, max_value + 1, 2000):
        y = top + plot_h - (tick / max_value) * plot_h
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="10" text-anchor="end" '
            f'fill="{MUTED}">{tick:,}</text>'
        )

    for index, name in enumerate(EMOTIONS):
        base_x = left + index * group_w + group_w * 0.12
        for offset, split in enumerate(("train", "valid", "test")):
            value = LABEL_COUNTS[split][index]
            bar_h = (value / max_value) * plot_h
            x = base_x + offset * (bar_w + 1.5)
            y = top + plot_h - bar_h
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                f'fill="{colors[split]}" rx="1.5"/>'
            )
        parts.append(
            f'<text x="{left + index * group_w + group_w / 2:.1f}" '
            f'y="{top + plot_h + 18}" font-size="10.5" text-anchor="middle" '
            f'fill="{INK}">{escape(name)}</text>'
        )
        total = sum(LABEL_COUNTS[s][index] for s in LABEL_COUNTS)
        parts.append(
            f'<text x="{left + index * group_w + group_w / 2:.1f}" '
            f'y="{top + plot_h + 33}" font-size="9.5" text-anchor="middle" '
            f'fill="{MUTED}">{total:,}</text>'
        )

    legend_x = left
    for split in ("train", "valid", "test"):
        parts.append(
            f'<rect x="{legend_x}" y="{height - 26}" width="10" height="10" '
            f'fill="{colors[split]}" rx="2"/>'
        )
        parts.append(
            f'<text x="{legend_x + 15}" y="{height - 17}" font-size="11" '
            f'fill="{MUTED}">{split}</text>'
        )
        legend_x += 78

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _arrow_defs() -> str:
    return (
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{ACCENT}"/></marker></defs>'
    )


def label_topology() -> str:
    """The two-source, one-key diagram: the project's central design decision."""
    width, height = 760, 350
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">',
        _arrow_defs(),
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="30" y="30" font-size="17" font-weight="700" fill="{INK}">'
        "How a row of votes reaches an image</text>",
        f'<text x="30" y="48" font-size="12" fill="{MUTED}">'
        "row position is the sound key; the Image name column drifts</text>",
    ]

    boxes = [
        (30, 95, 205, 76, "fer2013.csv", ["row i holds the pixels", "Usage names the split"]),
        (30, 205, 205, 76, "fer2013new.csv", ["row i holds 10 votes", "name column: unreliable"]),
    ]
    for x, y, w, h, title, lines in boxes:
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#f8fafc" '
            f'stroke="{GRID}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x + 14}" y="{y + 26}" font-size="13" font-weight="600" '
            f'fill="{INK}">{escape(title)}</text>'
        )
        for i, line in enumerate(lines):
            parts.append(
                f'<text x="{x + 14}" y="{y + 46 + i * 16}" font-size="11" '
                f'fill="{MUTED}">{escape(line)}</text>'
            )

    # Both inputs converge on the join box.
    parts.append(
        f'<path d="M 235 133 L 300 172" stroke="{ACCENT}" stroke-width="2" '
        f'fill="none" marker-end="url(#arrow)"/>'
    )
    parts.append(
        f'<path d="M 235 243 L 300 204" stroke="{ACCENT}" stroke-width="2" '
        f'fill="none" marker-end="url(#arrow)"/>'
    )
    parts.append(f'<rect x="305" y="152" width="118" height="56" rx="8" fill="{ACCENT}"/>')
    parts.append(
        '<text x="364" y="176" font-size="12" font-weight="700" fill="#ffffff" '
        'text-anchor="middle">join on</text>'
    )
    parts.append(
        '<text x="364" y="194" font-size="12" font-weight="700" fill="#ffffff" '
        'text-anchor="middle">row index</text>'
    )

    # The join fans out to both derived targets, each with its own arrow.
    parts.append(
        f'<path d="M 423 172 C 465 172 470 118 500 118" stroke="{ACCENT}" '
        f'stroke-width="2" fill="none" marker-end="url(#arrow)"/>'
    )
    parts.append(
        f'<path d="M 423 190 C 465 190 470 242 500 242" stroke="{ACCENT}" '
        f'stroke-width="2" fill="none" marker-end="url(#arrow)"/>'
    )

    result = [
        (505, 78, 225, 84, "majority", ["8-class hard label", "or a recorded skip reason"]),
        (505, 202, 225, 84, "distribution", ["8-way soft target", "singleton votes already dropped"]),
    ]
    for x, y, w, h, title, lines in result:
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#f8fafc" '
            f'stroke="{GRID}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x + 14}" y="{y + 26}" font-size="13" font-weight="600" '
            f'fill="{INK}">{escape(title)}</text>'
        )
        for i, line in enumerate(lines):
            parts.append(
                f'<text x="{x + 14}" y="{y + 48 + i * 16}" font-size="11" '
                f'fill="{MUTED}">{escape(line)}</text>'
            )

    parts.append(
        f'<text x="30" y="{height - 34}" font-size="11" fill="{MUTED}">'
        "measured agreement with the original FER labels: row position 67.6%, "
        "image-name column 18.4%</text>"
    )
    parts.append(
        f'<text x="30" y="{height - 16}" font-size="11" fill="{MUTED}">'
        "the gap is FER+ disagreeing with the old labels, not a join failure -- "
        "which is why position is used and the difference is reported</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def skip_breakdown() -> str:
    width, height = 760, 210
    total = sum(SKIP_REASONS.values())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="30" y="28" font-size="16" font-weight="700" fill="{INK}">'
        f"Why {total:,} images get no label</text>",
    ]
    x = 30
    palette = ["#b91c1c", "#ea580c", "#a16207"]
    bar_y, bar_h = 50, 34
    for (reason, count), color in zip(SKIP_REASONS.items(), palette):
        w = (count / total) * (width - 60)
        parts.append(
            f'<rect x="{x:.1f}" y="{bar_y}" width="{w:.1f}" height="{bar_h}" fill="{color}"/>'
        )
        if w > 90:
            parts.append(
                f'<text x="{x + 10:.1f}" y="{bar_y + 22}" font-size="12" font-weight="600" '
                f'fill="#ffffff">{count:,}</text>'
            )
        parts.append(
            f'<rect x="{x:.1f}" y="{bar_y + bar_h + 14}" width="10" height="10" fill="{color}" rx="2"/>'
        )
        parts.append(
            f'<text x="{x + 16:.1f}" y="{bar_y + bar_h + 23}" font-size="11" '
            f'fill="{MUTED}">{escape(reason)} ({count:,})</text>'
        )
        x += w

    parts.append(
        f'<text x="30" y="{height - 14}" font-size="11" fill="{MUTED}">'
        "the official rule drops a row when no emotion holds a strict majority, "
        "or when the crowd judged it not a face</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    figures = {
        "class-distribution.svg": class_distribution(),
        "label-topology.svg": label_topology(),
        "skip-breakdown.svg": skip_breakdown(),
    }
    for name, content in figures.items():
        (ASSETS / name).write_text(content, encoding="utf-8")
        print(f"wrote {ASSETS / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
