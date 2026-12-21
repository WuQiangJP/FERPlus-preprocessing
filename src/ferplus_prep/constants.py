"""Official FER+ constants.

Two independent Microsoft artefacts describe the same 35,887 FER2013 images, and
they do **not** agree with each other. Both are transcribed here with their
provenance documented, because a preprocessing tool that silently picks one and
calls it "the labels" is how irreproducible numbers get published.

1. ``fer2013new.csv`` -- the file the README names as *the* new label file.
   35,887 rows in the same order as ``fer2013.csv``. An ``Image name`` column was
   appended in a later commit; that column is **not** a reliable join key (see
   ``labels.py``). This is the default label source.

2. ``data/FER2013{Train,Valid,Test}/label.csv`` -- the per-split files the shipped
   CNTK training code actually reads. 35,710 rows, name-sorted, with a face
   rectangle column. 1,601 of its vote vectors differ from ``fer2013new.csv``.

The numbers below are the ones this module's own parsers reproduce; every one of
them was measured against the real files, not copied from a paper.
"""

from __future__ import annotations

from typing import Mapping

# --------------------------------------------------------------------------- #
# Emotions
# --------------------------------------------------------------------------- #

#: Emotion order used by FER+ everywhere: the 8 label columns, then unknown, then
#: NF (not a face), exactly as the CSV header declares them.
EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
)

#: Column names, in file order, of the vote block in both label sources. The
#: upstream header spells the last one ``NF``; it is kept verbatim so the CSV this
#: package writes can be diffed against the original by name.
VOTE_COLUMNS: tuple[str, ...] = EMOTIONS + ("unknown", "NF")

#: The 8 emotion ids, 0-based, matching column order.
EMOTION_IDS: tuple[int, ...] = tuple(range(len(EMOTIONS)))

CONTEMPT_ID = EMOTIONS.index("contempt")
UNKNOWN_ID = 8
NF_ID = 9

# --------------------------------------------------------------------------- #
# Original FER2013 (the images)
# --------------------------------------------------------------------------- #

#: FER2013's own emotion order. It is **different** from FER+'s and is only needed
#: for sanity cross-checks against the original labels -- never for output.
FER_EMOTIONS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

#: Original FER id -> FER+ id. Used by the consistency report.
FER_TO_FERPLUS: Mapping[int, int] = {
    0: EMOTIONS.index("anger"),
    1: EMOTIONS.index("disgust"),
    2: EMOTIONS.index("fear"),
    3: EMOTIONS.index("happiness"),
    4: EMOTIONS.index("sadness"),
    5: EMOTIONS.index("surprise"),
    6: EMOTIONS.index("neutral"),
}

#: FER2013 usage string -> the split name this package uses.
FERS2013_USAGE_TO_SPLIT: Mapping[str, str] = {
    "Training": "train",
    "PublicTest": "valid",
    "PrivateTest": "test",
}

SPLITS: tuple[str, ...] = ("train", "valid", "test")

#: Published FER2013 sizes (ICML 2013 challenge): 28,709 / 3,589 / 3,589.
OFFICIAL_FER2013_SPLIT_COUNTS: Mapping[str, int] = {
    "train": 28709,
    "valid": 3589,
    "test": 3589,
}

#: Published FER2013 class counts in FER's own order (angry..neutral).
OFFICIAL_FER2013_CLASS_COUNTS: Mapping[int, int] = {
    0: 4953,
    1: 547,
    2: 5121,
    3: 8989,
    4: 6077,
    5: 4002,
    6: 6198,
}

TOTAL_IMAGES = 35887

#: Images are fixed-size 48x48 grayscale, flattened as 2,304 space-separated ints.
IMAGE_SIZE = 48
PIXELS_PER_IMAGE = IMAGE_SIZE * IMAGE_SIZE

# --------------------------------------------------------------------------- #
# FER+ annotation facts (measured, see reports/ for the generated evidence)
# --------------------------------------------------------------------------- #

TAGGERS_PER_IMAGE = 10

#: Rows in ``fer2013new.csv`` that carry no ``Image name``. All 173 are NF==10.
FERPLUS_BLANK_NAME_ROWS = 173

#: Rows whose ``Image name`` duplicates an earlier row. Measured names, all 4 pairs.
FERPLUS_DUPLICATE_NAMES: tuple[str, ...] = (
    "fer0006953.png",
    "fer0011785.png",
    "fer0008403.png",
    "fer0033120.png",
)

#: Unique image names across ``fer2013new.csv`` = rows in the per-split label.csv files.
FERPLUS_UNIQUE_IMAGES = 35710

#: How many vote vectors differ between the two official label sources.
LABEL_SOURCE_DISAGREEMENTS = 1601

#: Official majority-vote floor: the winning emotion must hold strictly more than
#: this fraction of the (singleton-filtered) votes. From ``ferplus.py``.
MAJORITY_THRESHOLD = 0.5

#: From the ICMI 2016 paper, section 5: "if an emotion was tagged less than once,
#: the frequency count of that emotion is reset to zero." ``ferplus.py`` implements
#: this as ``count < 1.0 + epsilon -> 0``, so a column with exactly one vote is
#: zeroed too. Any column holding at most this many votes is therefore dropped.
SINGLETON_MAX_VOTES = 1
