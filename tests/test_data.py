"""The image tree is only useful if a real DataLoader consumes it correctly."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from torch.utils.data import DataLoader  # noqa: E402
from torchvision import datasets, transforms  # noqa: E402

from ferplus_prep.constants import EMOTIONS  # noqa: E402
from ferplus_prep.data import (  # noqa: E402
    FERPlusDataset,
    grayscale_loader,
    make_imagefolder,
)
from ferplus_prep.pipeline import class_folder_name  # noqa: E402


EXPECTED_CLASSES = [class_folder_name(i) for i in range(len(EMOTIONS))]


def build(tmp_path: Path) -> Path:
    from conftest import gray_blob, write_fer2013, write_ferplus
    from ferplus_prep.pipeline import PrepOptions, run_preprocessing

    fer2013 = write_fer2013(
        tmp_path / "fer2013.csv",
        [(3 + i % 5, gray_blob(i * 7)) for i in range(24)],
        usages=["Training"] * 16 + ["PublicTest"] * 4 + ["PrivateTest"] * 4,
    )
    votes = []
    for i in range(24):
        row = [0] * 10
        row[i % 8] = 10
        votes.append(("Training", f"fer{i:07d}.png", row))
    ferplus = write_ferplus(tmp_path / "fer2013new.csv", votes)
    out = tmp_path / "out"
    run_preprocessing(fer2013, ferplus, PrepOptions(out_dir=out))
    return out


def test_imagefolder_keeps_grayscale_and_class_order(tmp_path: Path) -> None:
    out = build(tmp_path)
    dataset = make_imagefolder(out, "train", transform=transforms.ToTensor())
    assert dataset.classes == EXPECTED_CLASSES

    images, targets = next(iter(DataLoader(dataset, batch_size=8)))
    assert images.shape[1:] == (1, 48, 48), "ImageFolder must not widen to RGB"
    assert targets.dtype == torch.int64


def test_plain_imagefolder_widens_to_three_channels(tmp_path: Path) -> None:
    """Documents the reason this package ships its own loader."""
    out = build(tmp_path)
    plain = datasets.ImageFolder(out / "images" / "train", transform=transforms.ToTensor())
    images, _ = next(iter(DataLoader(plain, batch_size=4)))
    assert images.shape[1] == 3


def test_grayscale_loader_preserves_pixel_values(tmp_path: Path) -> None:
    out = build(tmp_path)
    sample = next((out / "images" / "train").rglob("*.png"))
    from PIL import Image

    via_pillow = list(Image.open(sample).tobytes())
    via_loader = list(grayscale_loader(sample).tobytes())
    assert via_pillow == via_loader


def test_loader_class_index_equals_label_id(tmp_path: Path) -> None:
    """A wrong class order would silently train on shuffled labels."""
    out = build(tmp_path)
    dataset = make_imagefolder(out, "train", transform=transforms.ToTensor())
    by_stem = {Path(p).stem: t for p, t in dataset.samples}

    with (out / "metadata" / "samples.csv").open(newline="") as handle:
        rows = [
            r
            for r in csv.DictReader(handle)
            if r["has_target"] == "True" and r["split"] == "train"
        ]

    assert rows
    for row in rows:
        stem = row["image_id"].removesuffix(".png")
        assert by_stem[stem] == int(row["label_id"])
        assert dataset.classes[by_stem[stem]].endswith(row["label_name"])


def test_ferplus_dataset_returns_image_label_and_distribution(tmp_path: Path) -> None:
    out = build(tmp_path)
    dataset = FERPlusDataset(out, "train", transform=transforms.ToTensor())
    assert len(dataset) > 0

    image, hard, distribution = dataset[0]
    assert image.shape == (1, 48, 48)
    assert hard.dtype == torch.int64
    assert distribution.shape == (len(EMOTIONS),)
    assert distribution.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.argmax(distribution).item() == hard.item()


def test_ferplus_dataset_batches(tmp_path: Path) -> None:
    out = build(tmp_path)
    dataset = FERPlusDataset(out, "train", transform=transforms.ToTensor())
    images, hard, distribution = next(iter(DataLoader(dataset, batch_size=4)))
    assert images.shape == (4, 1, 48, 48)
    assert hard.shape == (4,)
    assert distribution.shape == (4, len(EMOTIONS))


def test_class_counts_sum_to_the_dataset_length(tmp_path: Path) -> None:
    out = build(tmp_path)
    dataset = FERPlusDataset(out, "train", transform=transforms.ToTensor())
    counts = dataset.class_counts()
    assert sum(counts.values()) == len(dataset)
    assert set(counts) == set(EXPECTED_CLASSES)


def test_missing_split_raises_a_clear_error(tmp_path: Path) -> None:
    out = build(tmp_path)
    with pytest.raises(Exception) as caught:
        make_imagefolder(out, "valid", transform=transforms.ToTensor())
    assert "valid" in str(caught.value).lower() or "does not exist" in str(caught.value).lower()
