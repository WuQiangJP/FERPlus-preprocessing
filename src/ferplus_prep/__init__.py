"""FER+ preprocessing toolkit.

Prepares the FER+ crowd-sourced relabelling of FER2013 for training: validated
tables, a lossless image tree, and reports that make the annotation's known traps
visible instead of silent.

Two facts this package is built around:

* The FER+ annotations ship as **two disagreeing official files**. Both are
  parsed; only one is used as the target source, and the difference is reported.
* The ``Image name`` column in ``fer2013new.csv`` **is not a usable join key**.
  Row position is, which is what the official generator uses.

The dataset itself is not included. See ``README.md`` and ``NOTICE.md``.
"""

from __future__ import annotations

from .constants import (
    EMOTIONS,
    EMOTION_IDS,
    OFFICIAL_FER2013_SPLIT_COUNTS,
    SPLITS,
    TOTAL_IMAGES,
    VOTE_COLUMNS,
)
from .errors import (
    AnnotationParseError,
    FerPlusError,
    ImageDecodeError,
    LayoutError,
    ValidationError,
)
from .labels import (
    HardTarget,
    Votes,
    argmax_target,
    image_filename,
    majority_target,
    read_fer2013_rows,
    read_ferplus_csv,
    soft_target,
)
from .pipeline import (
    PrepOptions,
    PrepStats,
    class_folder_name,
    parse_pixel_blob,
    run_preprocessing,
    write_gray_png,
)

__all__ = [
    "AnnotationParseError",
    "EMOTION_IDS",
    "EMOTIONS",
    "FerPlusError",
    "HardTarget",
    "ImageDecodeError",
    "LayoutError",
    "OFFICIAL_FER2013_SPLIT_COUNTS",
    "PrepOptions",
    "PrepStats",
    "SPLITS",
    "TOTAL_IMAGES",
    "VOTE_COLUMNS",
    "ValidationError",
    "Votes",
    "argmax_target",
    "class_folder_name",
    "image_filename",
    "majority_target",
    "parse_pixel_blob",
    "read_fer2013_rows",
    "read_ferplus_csv",
    "run_preprocessing",
    "soft_target",
    "write_gray_png",
]

__version__ = "0.1.0"
