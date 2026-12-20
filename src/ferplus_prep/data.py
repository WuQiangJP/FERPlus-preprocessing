"""Ready-made dataset classes so the output drops into a DataLoader unchanged.

Why this module exists
----------------------

``torchvision.datasets.ImageFolder`` works on the tree this package writes, but its
default loader calls ``PIL.Image.convert("RGB")``, so a FER+ image arrives as
``3x48x48`` even though the source has one channel. That triples the bytes moved per
batch and makes a ``Conv2d(1, ...)`` first layer fail. Two fixes are needed and both
are easy to get wrong:

* pass a loader that keeps ``L`` mode, and
* normalising ``mean=0.5`` as a 3-tuple silently broadcasts a 3-channel transform
  onto 1-channel data.

``make_imagefolder`` handles both. ``FERPlusDataset`` goes further and serves the
*label distribution*, which is the whole reason FER+ exists: a single hard label
throws away nine of the ten taggers' opinions.

Neither class imports torch at module import time -- the tables-only path of this
package must keep working with Pillow alone.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

from .constants import EMOTIONS, SPLITS

EMOTION_NAMES: tuple[str, ...] = EMOTIONS


def _require_torch():
    try:
        import torch
        from torch.utils.data import Dataset
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "This helper needs PyTorch. Install it with "
            "`pip install torch torchvision ` -- the preprocessing itself does not."
        ) from exc
    return torch, Dataset


def grayscale_loader(path: str | Path):
    """Load an image as a single-channel tensor-friendly PIL image.

    ``torchvision``'s default loader converts to RGB; this one does not, so a
    ``1x48x48`` batch stays one channel wide.
    """
    from PIL import Image

    image = Image.open(path)
    if image.mode != "L":
        image = image.convert("L")
    image.load()
    return image


def make_imagefolder(root: str | Path, split: str, transform: Callable | None = None):
    """``ImageFolder`` over ``<root>/images/<split>`` with a grayscale-safe loader."""
    from torchvision import datasets

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return datasets.ImageFolder(
        Path(root) / "images" / split,
        transform=transform,
        loader=grayscale_loader,
    )


class FERPlusDataset:
    """Dataset yielding ``(image, hard_label, distribution)`` per sample.

    ``distribution`` is the 8-way soft target after the paper's singleton rule, so
    cross-entropy, soft-target, and multi-label training all read from the same
    pass over the data. Images without a usable hard label are excluded by default;
    they are still on disk (and in ``samples.csv``) if you want them.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        transform: Callable | None = None,
        *,
        include_unlabeled: bool = False,
    ) -> None:
        torch, _ = _require_torch()
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

        self.root = Path(root)
        self.split = split
        self.transform = transform
        self._torch = torch

        table = self.root / "metadata" / "samples.csv"
        if not table.is_file():
            from .errors import LayoutError

            raise LayoutError(
                f"{table} not found. Run `ferplus-prep` first, or check the --out path."
            )

        self.records: list[dict] = []
        with table.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["split"] != split:
                    continue
                labelled = row["has_target"] == "True"
                if not labelled and not include_unlabeled:
                    continue
                self.records.append(row)

        self.classes: list[str] = [
            f"{i:02d}_{name}" for i, name in enumerate(EMOTION_NAMES)
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        row = self.records[index]
        relative = row["image_path"]
        if relative.startswith("unlabeled:"):
            relative = relative[len("unlabeled:") :]
            path = self.root / "images_unlabeled" / relative
        else:
            path = self.root / "images" / relative

        image = grayscale_loader(path)
        if self.transform is not None:
            image = self.transform(image)
        else:
            from torchvision import transforms

            image = transforms.ToTensor()(image)

        hard = int(row["label_id"]) if row["has_target"] == "True" else -1
        distribution = [float(row[f"p_{name}"]) for name in EMOTION_NAMES]
        return (
            image,
            self._torch.tensor(hard, dtype=self._torch.long),
            self._torch.tensor(distribution, dtype=self._torch.float32),
        )

    def metadata(self, index: int) -> dict:
        """The raw ``samples.csv`` row, for callers that need the votes or the path."""
        return dict(self.records[index])

    def class_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in self.classes}
        for row in self.records:
            if row["has_target"] == "True":
                counts[f"{int(row['label_id']):02d}_{row['label_name']}"] += 1
        return counts


__all__ = ["EMOTION_NAMES", "FERPlusDataset", "grayscale_loader", "make_imagefolder"]
