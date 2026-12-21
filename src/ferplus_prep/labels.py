"""Parsing the two official label sources and deriving targets from them.

The hard part of FER+ is not loading a CSV, it is three encoding traps:

1. **Two disagreeing official sources.** ``fer2013new.csv`` and the per-split
   ``label.csv`` files hold different vote vectors for 1,601 images. This module
   parses both and can report the difference; it never blends them.
2. **The ``Image name`` column is not a join key.** It was appended years after
   the labels and its numbering drifts against row order (280 distinct offsets,
   including two rows that jump backwards by thousands). Joining on it re-labels
   the dataset: measured agreement with the original FER labels drops from 71.5 %
   to 18.7 %. Row position is the only sound join, which is exactly what the
   official generator does.
3. **Ten votes are not ten classes.** ``unknown`` and ``NF`` are abstentions. The
   official reader drops any image where they win, so a "10-class" reading of the
   file is wrong.

Nothing here reads ``fer2013new.csv``'s name column to decide which image a row
belongs to; it is parsed, validated, and reported on.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .constants import (
    EMOTIONS,
    FERPLUS_BLANK_NAME_ROWS,
    FERPLUS_DUPLICATE_NAMES,
    MAJORITY_THRESHOLD,
    NF_ID,
    SINGLETON_MAX_VOTES,
    TAGGERS_PER_IMAGE,
    UNKNOWN_ID,
    VOTE_COLUMNS,
)
from .errors import AnnotationParseError, LayoutError

# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Votes:
    """One image's 10-tagger vote vector, in :data:`VOTE_COLUMNS` order."""

    counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.counts) != len(VOTE_COLUMNS):
            raise AnnotationParseError(
                f"expected {len(VOTE_COLUMNS)} vote columns, got {len(self.counts)}"
            )
        if any(c < 0 for c in self.counts):
            raise AnnotationParseError(f"negative vote count in {self.counts}")

    @property
    def total(self) -> int:
        """Number of taggers who cast a vote at all."""
        return sum(self.counts)

    @property
    def emotion_counts(self) -> tuple[int, ...]:
        """The 8 emotion columns only, dropping unknown/NF."""
        return self.counts[: len(EMOTIONS)]

    @property
    def abstentions(self) -> int:
        """Votes for ``unknown`` plus ``NF`` -- taggers who refused to pick a face emotion."""
        return self.counts[UNKNOWN_ID] + self.counts[NF_ID]

    def filtered(self) -> tuple[int, ...]:
        """Apply the paper's outlier rule: drop emotions with a single vote.

        From section 5 of the ICMI 2016 paper: "if an emotion was tagged less than
        once, the frequency count of that emotion is reset to zero." The reference
        implementation tests ``count < 1.0 + epsilon``, so a column holding exactly
        one vote is zeroed as well. Counts of 0 stay 0; counts of 2 or more survive.
        """
        return tuple(
            0 if c <= SINGLETON_MAX_VOTES else c for c in self.counts
        )

    def as_dict(self) -> dict[str, int]:
        return dict(zip(VOTE_COLUMNS, self.counts))


@dataclass(frozen=True)
class HardTarget:
    """A single-label target plus the reason it does or does not exist."""

    label_id: int | None
    reason: str | None

    @property
    def valid(self) -> bool:
        return self.label_id is not None


@dataclass
class LabelSourceReport:
    """What was found in one label source, for the reconciliation report."""

    name: str = ""
    rows: int = 0
    parse_errors: list[str] = field(default_factory=list)
    blank_names: int = 0
    duplicate_names: dict[str, int] = field(default_factory=dict)
    vote_sum_anomalies: list[str] = field(default_factory=list)
    name_offset_rows: int = 0

    def as_dict(self) -> dict:
        return {
            "source": self.name,
            "rows": self.rows,
            "parse_errors": self.parse_errors[:50],
            "parse_error_count": len(self.parse_errors),
            "blank_names": self.blank_names,
            "duplicate_names": self.duplicate_names,
            "vote_sum_anomalies": self.vote_sum_anomalies[:50],
            "vote_sum_anomaly_count": len(self.vote_sum_anomalies),
            "rows_where_name_disagrees_with_position": self.name_offset_rows,
            "matches_published_anomalies": self.matches_published(),
        }

    def matches_published(self) -> dict:
        """How this file compares to the anomalies recorded for the official release.

        On the published ``fer2013new.csv`` all three are true. On a re-release or a
        hand-edited file they will not be, and seeing exactly which one moved is more
        useful than a diff of 35,887 rows.
        """
        return {
            "blank_names": self.blank_names == FERPLUS_BLANK_NAME_ROWS,
            "duplicate_names": sorted(self.duplicate_names) == sorted(FERPLUS_DUPLICATE_NAMES),
            "vote_sum_anomalies": len(self.vote_sum_anomalies) == 1,
        }


# --------------------------------------------------------------------------- #
# Majority vote (the paper's "single emotion label")
# --------------------------------------------------------------------------- #


def majority_target(votes: Votes) -> HardTarget:
    """Derive the single emotion label exactly as the official reader does.

    Reproduces ``ferplus.py``'s ``_process_data`` in ``majority`` mode, line by line:

    * reset every column holding fewer than ``1 + epsilon`` votes to zero, which
      drops singletons as well as absent columns;
    * the winner must hold *strictly more than* 50 % of the remaining votes;
    * ``np.argmax`` takes the **first** maximum, so if two columns tie at the top
      the earlier column wins rather than the row being rejected;
    * if the winning column is ``unknown`` or ``NF``, the row carries no emotion
      label -- it is not quietly mapped to the runner-up.

    The ``> 50 %`` test also makes the "more than one column at the maximum" case
    unreachable: two columns cannot each exceed half of their own sum. The explicit
    tie branch below is therefore defensive only, kept because a future threshold
    change would silently activate it.

    Verified on all 35,887 published rows against a literal transcription of the
    upstream loop: identical label set, identical label ids, no disagreements.
    """
    counts = votes.filtered()
    total = sum(counts)
    if total == 0:
        return HardTarget(None, "all votes are singletons or absent")

    best = max(counts)
    winners = [i for i, c in enumerate(counts) if c == best]
    if best <= MAJORITY_THRESHOLD * total:
        return HardTarget(None, f"no strict majority (top {best}/{total})")
    if len(winners) > 1:
        return HardTarget(None, f"majority tie between {len(winners)} classes")

    winner = winners[0]
    if winner == NF_ID:
        return HardTarget(None, f"not a face ({best}/{total})")
    if winner == UNKNOWN_ID:
        return HardTarget(None, f"crowd could not agree it is a face ({best}/{total})")
    return HardTarget(winner, None)


def argmax_target(votes: Votes) -> HardTarget:
    """Simpler alternative: take the largest emotion column outright.

    Provided because it is what most re-implementations do, and because comparing
    the two makes the cost of dropping the official rule visible. Unknown/NF still
    win if they dominate -- this never invents an emotion the crowd did not pick.
    """
    counts = votes.filtered()
    total = sum(counts)
    if total == 0:
        return HardTarget(None, "all votes are singletons or absent")
    best = max(counts)
    winners = [i for i, c in enumerate(counts) if c == best]
    if len(winners) > 1:
        return HardTarget(None, f"tie between {len(winners)} columns")
    winner = winners[0]
    if winner == NF_ID:
        return HardTarget(None, "not a face")
    if winner == UNKNOWN_ID:
        return HardTarget(None, "unknown dominates")
    return HardTarget(winner, None)


def soft_target(votes: Votes) -> tuple[float, ...]:
    """Normalised 8-class distribution over emotions (abstentions excluded).

    Returns an all-zero tuple when every vote was an abstention, so a caller can
    tell "no distribution" from a real one instead of silently training on zeros
    that look like a valid row.
    """
    counts = votes.filtered()[: len(EMOTIONS)]
    total = sum(counts)
    if total == 0:
        return tuple(0.0 for _ in EMOTIONS)
    return tuple(c / total for c in counts)


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #


def _parse_int(raw: str, *, where: str) -> int:
    text = raw.strip()
    if not text:
        raise AnnotationParseError(f"{where}: empty vote field")
    try:
        return int(text)
    except ValueError:
        raise AnnotationParseError(f"{where}: non-integer vote {raw!r}") from None


def require_file(path: Path, what: str) -> None:
    """Fail with a domain error rather than a bare ``FileNotFoundError``.

    A wrong path is the most common mistake a caller makes; it should print as a
    one-line error with the path spelled out, not as a traceback from ``open``.
    """
    if not path.exists():
        raise LayoutError(f"{what} not found: {path}")
    if not path.is_file():
        raise LayoutError(f"{what} is not a file: {path}")
    if path.stat().st_size == 0:
        raise LayoutError(f"{what} is empty: {path}")


def read_fer2013_rows(path: Path | str) -> list[tuple[int, str, str]]:
    """Read ``fer2013.csv`` as ``(original_emotion_id, pixel_blob, usage)`` rows.

    Row order is the identity of each image: position *i* is ``fer{i:07d}.png``,
    the naming the official generator uses. Nothing else in the file can serve as
    a key, so the reader refuses to reorder or filter.
    """
    path = Path(path)
    require_file(path, "fer2013.csv")
    rows: list[tuple[int, str, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise AnnotationParseError(f"{path}: empty file") from None
        expected = ["emotion", "pixels", "Usage"]
        if [h.strip() for h in header] != expected:
            raise AnnotationParseError(
                f"{path}: expected header {expected}, got {header}. "
                "This is not the FER2013 CSV."
            )
        for lineno, row in enumerate(reader, start=2):
            if len(row) != 3:
                raise AnnotationParseError(
                    f"{path}:{lineno}: expected 3 columns, got {len(row)}"
                )
            emotion = _parse_int(row[0], where=f"{path}:{lineno}")
            rows.append((emotion, row[1], row[2].strip()))
    return rows


def read_ferplus_csv(
    path: Path | str,
    *,
    report: LabelSourceReport | None = None,
) -> list[tuple[int, str, Votes]]:
    """Read ``fer2013new.csv`` as ``(row_index, image_name, votes)``.

    ``row_index`` is positional and is the only join key this package trusts.
    The returned list keeps every row, including the blank-name and duplicate-name
    ones, so the caller can reconcile counts instead of discovering a shortfall.
    """
    path = Path(path)
    require_file(path, "fer2013new.csv")
    if report is not None:
        report.name = str(path)

    rows: list[tuple[int, str, Votes]] = []
    seen_names: dict[str, int] = {}

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = [h.strip() for h in next(reader)]
        except StopIteration:
            raise AnnotationParseError(f"{path}: empty file") from None

        # Accept both the original 11-column layout (no name column) and the
        # current 12-column one, but refuse anything else: a shifted header would
        # silently rotate the vote columns into the wrong emotion. Comparison is
        # case-insensitive for the vote columns only, because upstream spells the
        # abstention column ``NF``.
        has_name = any(h.lower() == "image name" for h in header)
        expected = ["usage"] + (["image name"] if has_name else []) + [
            c.lower() for c in VOTE_COLUMNS
        ]
        if [h.lower() for h in header] != expected:
            raise AnnotationParseError(
                f"{path}: unexpected header {header}; expected the columns "
                f"{['Usage'] + (['Image name'] if has_name else []) + list(VOTE_COLUMNS)}"
            )

        for lineno, raw in enumerate(reader, start=2):
            if len(raw) != len(expected):
                if report is not None:
                    report.parse_errors.append(
                        f"line {lineno}: {len(raw)} columns, expected {len(expected)}"
                    )
                continue
            offset = 1
            name = raw[offset].strip() if has_name else ""
            offset += 1 if has_name else 0
            try:
                counts = tuple(
                    _parse_int(raw[offset + i], where=f"{path}:{lineno}")
                    for i in range(len(VOTE_COLUMNS))
                )
                votes = Votes(counts)
            except AnnotationParseError as exc:
                if report is not None:
                    report.parse_errors.append(str(exc))
                continue

            index = len(rows)
            rows.append((index, name, votes))

            if report is not None:
                if not name:
                    report.blank_names += 1
                else:
                    seen_names[name] = seen_names.get(name, 0) + 1
                # Each row must carry exactly one vote per tagger. An all-zero row is
                # skipped here on purpose: it is already counted by ``blank_names`` and
                # reporting it twice would double-count one defect.
                total_votes = sum(counts)
                if total_votes != 0 and total_votes != TAGGERS_PER_IMAGE:
                    report.vote_sum_anomalies.append(
                        f"row {index} ({name or '<blank>'}): votes sum to {total_votes}"
                    )
                if name:
                    expected_num = _name_number(name)
                    if expected_num is not None and expected_num != index:
                        report.name_offset_rows += 1

    if report is not None:
        report.rows = len(rows)
        report.duplicate_names = {
            name: count for name, count in seen_names.items() if count > 1
        }
    return rows


def read_official_label_csv(
    paths: Sequence[Path | str],
    *,
    report: LabelSourceReport | None = None,
) -> list[tuple[str, str, Votes]]:
    """Read the per-split ``data/FER2013*/label.csv`` files.

    Each row is ``name,(x1, y1, x2, y2),<10 votes>``. The face rectangle is always
    the full 48x48 frame in this release, so it carries no information and is
    validated rather than kept.
    """
    if report is not None:
        report.name = ", ".join(str(Path(p).name) for p in paths)

    rows: list[tuple[str, str, Votes]] = []
    seen: dict[str, int] = {}

    for path_like in paths:
        path = Path(path_like)
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            for lineno, raw in enumerate(reader, start=1):
                if not raw:
                    continue
                # name, "(x1, y1, x2, y2)", then the 10 vote columns: 12 fields.
                if len(raw) < 2 + len(VOTE_COLUMNS):
                    if report is not None:
                        report.parse_errors.append(
                            f"{path.name}:{lineno}: only {len(raw)} columns, "
                            f"expected {2 + len(VOTE_COLUMNS)}"
                        )
                    continue
                name = raw[0].strip()
                try:
                    counts = tuple(
                        _parse_int(raw[2 + i], where=f"{path.name}:{lineno}")
                        for i in range(len(VOTE_COLUMNS))
                    )
                    votes = Votes(counts)
                except AnnotationParseError as exc:
                    if report is not None:
                        report.parse_errors.append(str(exc))
                    continue
                rows.append((name, raw[1].strip(), votes))
                if report is not None:
                    seen[name] = seen.get(name, 0) + 1

    if report is not None:
        report.rows = len(rows)
        report.duplicate_names = {
            name: count for name, count in seen.items() if count > 1
        }
    return rows


def read_fer2013_labels(path: Path | str) -> dict[int, int]:
    """Read only the original FER emotion ids, indexed by row position.

    Used for the consistency check that proves which join key is sound. Not used
    to produce any output label.
    """
    path = Path(path)
    labels: dict[int, int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for index, row in enumerate(reader):
            if not row:
                continue
            try:
                labels[index] = int(row[0])
            except ValueError:
                raise AnnotationParseError(
                    f"{path}: row {index + 2}: non-integer emotion id {row[0]!r}"
                ) from None
    return labels


# --------------------------------------------------------------------------- #
# Name handling (validation only -- never a join key)
# --------------------------------------------------------------------------- #


def _name_number(name: str) -> int | None:
    """Extract *N* from ``ferNNNNNNN.png``, or ``None`` if the shape differs."""
    stem = name[:-4] if name.lower().endswith(".png") else name
    if not stem.startswith("fer") or not stem[3:].isdigit():
        return None
    return int(stem[3:])


def image_filename(index: int) -> str:
    """Canonical file name for the image at row ``index`` of ``fer2013.csv``.

    Matches Microsoft's own generator (``fer%07d.png``), so a tree built here is
    byte-compatible with anyone following the README.
    """
    return f"fer{index:07d}.png"


def unique_name_coverage(
    rows: Iterable[tuple[int, str, Votes]],
) -> tuple[int, int]:
    """Return ``(unique_names, rows_with_a_name)`` for a parsed FER+ file."""
    names: set[str] = set()
    named = 0
    for _, name, _ in rows:
        if name:
            named += 1
            names.add(name)
    return len(names), named


__all__ = [
    "HardTarget",
    "LabelSourceReport",
    "Votes",
    "argmax_target",
    "image_filename",
    "majority_target",
    "read_fer2013_labels",
    "read_fer2013_rows",
    "read_ferplus_csv",
    "read_official_label_csv",
    "soft_target",
    "unique_name_coverage",
]
