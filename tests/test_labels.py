"""Tests for vote parsing and target derivation.

The reference behaviour is transcribed twice: once as the production
implementation, once as a literal port of ``ferplus.py``'s accumulating loop. Any
divergence between them is a bug, and the tests assert they agree on every vote
vector in a generated corpus.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

from ferplus_prep.constants import EMOTIONS, VOTE_COLUMNS
from ferplus_prep.errors import AnnotationParseError
from ferplus_prep.labels import (
    Votes,
    argmax_target,
    image_filename,
    majority_target,
    soft_target,
)


def votes(**kwargs: int) -> Votes:
    counts = {name: 0 for name in VOTE_COLUMNS}
    for key, value in kwargs.items():
        counts[key] = value
    return Votes(tuple(counts[name] for name in VOTE_COLUMNS))


# --------------------------------------------------------------------------- #
# Votes
# --------------------------------------------------------------------------- #


def test_votes_rejects_wrong_width():
    with pytest.raises(AnnotationParseError):
        Votes((1, 2, 3))


def test_votes_rejects_negative():
    with pytest.raises(AnnotationParseError):
        Votes((1,) * 9 + (-1,))


def test_emotion_counts_drops_abstentions():
    v = votes(neutral=3, unknown=2, NF=1)
    assert sum(v.emotion_counts) == 3
    assert v.abstentions == 3
    assert v.total == 6


def test_singleton_rule_zeroes_exactly_one_vote():
    """The paper's outlier rule zeroes a column tagged once, not twice."""
    v = votes(neutral=1, happiness=2)
    filtered = v.filtered()
    assert filtered[EMOTIONS.index("neutral")] == 0
    assert filtered[EMOTIONS.index("happiness")] == 2


def test_singleton_rule_keeps_zero_and_two():
    v = votes(happiness=2, sadness=0)
    filtered = v.filtered()
    assert filtered[EMOTIONS.index("happiness")] == 2
    assert filtered[EMOTIONS.index("sadness")] == 0


# --------------------------------------------------------------------------- #
# Majority target
# --------------------------------------------------------------------------- #


def test_majority_simple_win():
    target = majority_target(votes(happiness=8, neutral=2))
    assert target.valid
    assert EMOTIONS[target.label_id] == "happiness"


def test_majority_requires_strictly_more_than_half():
    # Exactly half is not a majority.
    target = majority_target(votes(happiness=5, sadness=5))
    assert not target.valid
    assert "no strict majority" in target.reason


def test_majority_tie_after_filtering_is_rejected():
    # 4 vs 4 after two singletons are dropped -> 4/8 is not > 50%.
    target = majority_target(votes(happiness=4, sadness=4, neutral=1, anger=1))
    assert not target.valid


def test_majority_singletons_can_create_a_winner():
    """Dropping a singleton can promote a plurality into a true majority."""
    # Raw: happiness 4, sadness 4, neutral 2 of 10 -> top 4 <= 5, no majority.
    # Filtered: 4 / 8 = exactly 50% -> still not > 50%.
    assert not majority_target(votes(happiness=4, sadness=4, neutral=2)).valid

    # Raw: happiness 4, sadness 3, and three singletons -> total 10, top 4 <= 5.
    # Filtered: 4 + 3 = 7, and 4/7 > 50% -> a genuine majority appears.
    promoted = votes(happiness=4, sadness=3, neutral=1, anger=1, disgust=1)
    assert promoted.filtered()[EMOTIONS.index("happiness")] == 4
    target = majority_target(promoted)
    assert target.valid
    assert EMOTIONS[target.label_id] == "happiness"


def test_majority_nf_winner_has_no_emotion():
    target = majority_target(votes(NF=9, happiness=1))
    assert not target.valid
    assert "not a face" in target.reason


def test_majority_unknown_winner_has_no_emotion():
    target = majority_target(votes(unknown=8, happiness=2))
    assert not target.valid
    assert "crowd could not agree" in target.reason


def test_majority_all_singletons_has_no_target():
    target = majority_target(votes(neutral=1, happiness=1, sadness=1))
    assert not target.valid
    assert "singletons" in target.reason


def test_majority_never_maps_nf_to_an_emotion():
    """An NF winner must never fall through to the runner-up emotion."""
    target = majority_target(votes(NF=6, neutral=4))
    assert target.label_id is None


# --------------------------------------------------------------------------- #
# Equivalence with a literal port of ferplus.py
# --------------------------------------------------------------------------- #


def upstream_majority(emotion_raw: list[float], emotion_count: int = 8) -> list[float]:
    """Verbatim port of ``FERPlusReader._process_data`` in majority mode.

    Copied from microsoft/FERPlus ``src/ferplus.py`` so the production
    implementation can be checked against the original control flow rather than
    against my reading of it.
    """
    size = len(emotion_raw)
    emotion_unknown = [0.0] * size
    emotion_unknown[-2] = 1.0

    emotion_raw = list(emotion_raw)
    for i in range(size):
        if emotion_raw[i] < 1.0 + sys.float_info.epsilon:
            emotion_raw[i] = 0.0

    sum_list = sum(emotion_raw)
    emotion = [0.0] * size

    maxval = max(emotion_raw)
    if maxval > 0.5 * sum_list:
        emotion[emotion_raw.index(maxval)] = maxval
    else:
        emotion = emotion_unknown

    total = sum(emotion)
    return [float(i) / total for i in emotion] if total else emotion


def _upstream_label(raw: list[float]) -> int | None:
    """Reduce the upstream distribution to the label it implies."""
    dist = upstream_majority(raw)
    best = max(dist)
    if best == 0:
        return None
    index = dist.index(best)
    return index if index < 8 else None


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_majority_agrees_with_upstream_on_random_vote_vectors(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(400):
        # Generate 10 votes spread over 10 slots, the shape the real file has.
        raw = [0] * 10
        for _ in range(10):
            raw[rng.randrange(10)] += 1
        expected = _upstream_label([float(x) for x in raw])
        got = majority_target(Votes(tuple(raw))).label_id
        assert got == expected, f"raw={raw} expected={expected} got={got}"


def test_majority_agrees_with_upstream_on_exhaustive_shapes() -> None:
    """Every 3-way split of 10 votes across neutral/happiness/sadness."""
    for a in range(11):
        for b in range(11 - a):
            c = 10 - a - b
            raw = [a, b, c] + [0] * 7
            expected = _upstream_label([float(x) for x in raw])
            got = majority_target(Votes(tuple(raw))).label_id
            assert got == expected, f"raw={raw} expected={expected} got={got}"


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data/raw/fer2013new.csv").is_file(),
    reason="published fer2013new.csv not downloaded",
)
def test_majority_matches_upstream_on_every_published_row() -> None:
    """The strongest available check: all 35,887 real vote vectors, both rules.

    Synthesised vectors only explore the shapes a generator happens to produce. This
    runs the upstream transcription against every row Microsoft actually published,
    so a divergence on an unusual real-world vector cannot slip through.
    """
    from ferplus_prep.labels import read_ferplus_csv

    source = Path(__file__).resolve().parents[1] / "data/raw/fer2013new.csv"
    rows = read_ferplus_csv(source)
    assert len(rows) == 35887

    labelled = 0
    for index, name, votes in rows:
        expected = _upstream_label([float(x) for x in votes.counts])
        got = majority_target(votes)
        got_id = got.label_id if got.valid else None
        assert got_id == expected, f"row {index} ({name}): upstream={expected} got={got_id}"
        labelled += expected is not None
    assert labelled == 31412, f"expected 31,412 labelled rows, got {labelled}"


# --------------------------------------------------------------------------- #
# Argmax target
# --------------------------------------------------------------------------- #


def test_argmax_labelling_more_permissive_than_majority():
    raw = votes(happiness=4, sadness=3, neutral=2, anger=1)
    assert majority_target(raw).valid is False
    # 4 vs 3 vs 2 after filtering -> argmax picks happiness outright.
    assert argmax_target(raw).valid is True


def test_argmax_never_picks_abstention_as_emotion():
    assert argmax_target(votes(NF=10)).label_id is None
    assert argmax_target(votes(unknown=10)).label_id is None


def test_argmax_tie_is_rejected():
    target = argmax_target(votes(happiness=5, sadness=5))
    assert not target.valid
    assert "tie" in target.reason


# --------------------------------------------------------------------------- #
# Soft target
# --------------------------------------------------------------------------- #


def test_soft_target_normalises_over_emotions_only():
    dist = soft_target(votes(happiness=6, sadness=2, unknown=2))
    assert dist[EMOTIONS.index("happiness")] == pytest.approx(0.75)
    assert dist[EMOTIONS.index("sadness")] == pytest.approx(0.25)
    assert sum(dist) == pytest.approx(1.0)


def test_soft_target_all_abstention_is_all_zero():
    dist = soft_target(votes(NF=10))
    assert sum(dist) == 0.0
    assert all(p == 0.0 for p in dist)


def test_soft_target_applies_the_singleton_rule():
    dist = soft_target(votes(happiness=9, sadness=1))
    assert dist[EMOTIONS.index("sadness")] == 0.0
    assert dist[EMOTIONS.index("happiness")] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Image naming
# --------------------------------------------------------------------------- #


def test_image_filename_matches_upstream_format():
    assert image_filename(0) == "fer0000000.png"
    assert image_filename(1) == "fer0000001.png"
    assert image_filename(35886) == "fer0035886.png"


def test_image_filename_is_zero_padded_to_seven_digits():
    assert image_filename(123) == "fer0000123.png"
    assert len(image_filename(123)) == len("fer") + 7 + len(".png")
