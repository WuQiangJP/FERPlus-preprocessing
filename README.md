# FER+ Preprocessing Toolkit

[![CI](https://github.com/WuQiangJP/FERPlus-preprocessing/actions/workflows/ci.yml/badge.svg)](https://github.com/WuQiangJP/FERPlus-preprocessing/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![Dataset: research use](https://img.shields.io/badge/dataset-research%20use-orange.svg)](NOTICE.md)

Turns the FER+ crowd-sourced annotations and the FER2013 images into a tree you can
point a `DataLoader` at, plus tables that let you check the labels instead of
trusting them.

Two things this dataset does are worth knowing before you run it:

- FER+ ships **two official label files that disagree on 1,601 vote vectors**. Both are parsed; one is used as the target source and the disagreement is reported, never blended.
- The `Image name` column in `fer2013new.csv` **is not a join key**. Joining on it produces labels that agree with the original FER labels 18.4% of the time; joining on row position gets 67.6%. Row position is what the official generator uses, so that is what this does.

![How a row of votes reaches an image](assets/label-topology.svg)

## Why this exists

FER2013 is a 48×48 grayscale face set with one crowd label per image. FER+ (Barsoum
et al., ICMI 2016) re-annotated the same 35,887 faces with 10 taggers each and
published the full vote distribution, which is more informative than a single label.
Reproducing that annotation faithfully takes care of four traps:

1. **Two sources, not one.** `fer2013new.csv` (35,887 rows) and `data/FER2013*/label.csv` (35,710 rows) are different annotation passes. They overlap on 35,710 names and disagree on 1,601 vote vectors.
2. **The name column drifts.** 35,657 of 35,887 rows have an `Image name` whose number is not the row's position. There are 88 distinct offsets.
3. **Singleton votes are dropped.** The paper resets an emotion's count to zero when it was tagged less than once, before deciding the majority. Skipping this step changes thousands of labels.
4. **A strict majority is required.** `> 50%`, unique maximum, else the image has no label. 4,200 rows lose their label this way; another 275 are rejected as "not a face".

The output is lossless: every one of the 35,887 images is accounted for as either
written or skipped-with-a-reason, and the totals are asserted before the run returns.

## Install

```bash
uv venv .venv --python 3.12
uv pip install -e ".[dev]"
```

The default install needs only Pillow. Load the image tree with torchvision; install
`" .[torch]"` if you want the bundled dataset class and the loader integration test.

## Get the data, then preprocess

```bash
# prints the licence terms and asks for confirmation before downloading
python scripts/download.py --dest data/raw --out data/processed
```

Or point it at files you already have:

```bash
# 1. inspect only -- writes nothing, prints counts and the input anomalies
ferplus-prep --fer2013 data/raw/fer2013.csv --ferplus data/raw/fer2013new.csv --inspect

# 2. full preprocessing
ferplus-prep \
  --fer2013 data/raw/fer2013.csv \
  --ferplus data/raw/fer2013new.csv \
  --official-labels data/raw \
  --out data/processed
```

`--official-labels` is optional. When given it locates `FER2013*/label.csv` (or flat
`FER2013*.label.csv`) and adds the disagreement report.

### Where the download comes from

| Artefact | Source | Licence |
|---|---|---|
| `fer2013new.csv` | `raw.githubusercontent.com/microsoft/FERPlus/master` | MIT |
| `FER2013{Train,Valid,Test}/label.csv` | same repository | MIT |
| `fer2013.csv` (the pixels) | Kaggle mirror `deadskull7/fer2013`, anonymous API | research use, no open grant |

`scripts/download.py` pins the sha256 of `fer2013.csv` and warns loudly if a later
download differs. See [NOTICE.md](NOTICE.md) before redistributing anything.

## Output layout

```
data/processed/
├── images/
│   ├── train/ 00_neutral/ 01_happiness/ ... 07_contempt/
│   ├── valid/ ...
│   └── test/  ...
├── images_unlabeled/          # only with --include-unlabeled
├── metadata/
│   ├── samples.csv            # one row per source image, with votes and targets
│   ├── label_distributions.csv
│   ├── labels.json            # run manifest: class names, counts, sources
│   └── skipped.csv            # every rejected image and why
└── reports/
    ├── validation.json        # counts, reconciliation, completeness
    ├── label_sources.json     # the two-source comparison and name-offset evidence
    └── consistency.json       # which join key agrees with the original labels
```

Class folders are prefixed `00_` … `07_` so that ImageFolder's alphabetical sort
equals the label index. `00` is `neutral`, matching the FER+ column order.

| index | folder | emotion |
|---|---|---|
| 0 | `00_neutral` | neutral |
| 1 | `01_happiness` | happiness |
| 2 | `02_surprise` | surprise |
| 3 | `03_sadness` | sadness |
| 4 | `04_anger` | anger |
| 5 | `05_disgust` | disgust |
| 6 | `06_fear` | fear |
| 7 | `07_contempt` | contempt |

`contempt` exists only in FER+ (FER2013 had no such class), which is why its counts
are small but non-zero.

## Load the result

```python
from torch.utils.data import DataLoader
from torchvision import transforms
from ferplus_prep.data import FERPlusDataset, make_imagefolder

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

# A) plain (image, label) pairs, ImageFolder-compatible
train = make_imagefolder("data/processed", "train", transform=transform)
for images, labels in DataLoader(train, batch_size=64, shuffle=True):
    ...  # images: (64, 1, 48, 48)  labels: (64,)  class index == FER+ emotion id

# B) image + hard label + 8-way soft target from the vote distribution
train = FERPlusDataset("data/processed", "train", transform=transform)
for images, hard, distribution in DataLoader(train, batch_size=64, shuffle=True):
    ...  # distribution: (64, 8), rows sum to 1 -- use with KLDiv or soft cross-entropy
```

**Use these, not `datasets.ImageFolder` directly.** torchvision's default loader
calls `convert("RGB")`, so a 48×48 grayscale PNG arrives as `3×48×48` and a
`Conv2d(1, ...)` first layer fails. `make_imagefolder` passes an `L`-preserving
loader. Both facts are asserted in `tests/test_data.py`.

## Class distribution

![Class distribution by split](assets/class-distribution.svg)

Counts from an actual run over the published files, `--target majority`:

| split | total | neutral | happiness | surprise | sadness | anger | disgust | fear | contempt |
|---|---|---|---|---|---|---|---|---|---|
| train | 25,060 | 8,740 | 7,287 | 3,149 | 3,014 | 2,100 | 119 | 532 | 119 |
| valid | 3,199 | 1,182 | 865 | 415 | 351 | 287 | 24 | 62 | 13 |
| test | 3,153 | 1,090 | 893 | 396 | 384 | 273 | 18 | 83 | 16 |
| **all** | **31,412** | 11,012 | 9,045 | 3,960 | 3,749 | 2,660 | 161 | 677 | 148 |

The split totals (25,060 + 3,199 + 3,153) reconcile exactly against the 31,412 rows
that kept a label; the remaining 4,475 are in `skipped.csv`.

![Why images get no label](assets/skip-breakdown.svg)

## Two things the data will tell you, if you look

**1. The name column is not a key.** `reports/label_sources.json` records 88 distinct
offsets between an `Image name`'s number and its row index, 173 blank names, and 4
duplicated names. `reports/consistency.json` measures the consequence: joining by
position reproduces the original FER label 67.55% of the time, joining by name
18.45%. The gap is not a join failure -- it is FER+ disagreeing with the old
labels, which is the entire reason FER+ exists. The point is that only one of the
two keys is even a candidate.

**2. The two official label files are independent passes.** `fer2013new.csv` and
`label.csv` share 35,710 names and differ on 1,601 vote vectors. Those vectors form
distinct multisets, so one is not a reordering of the other. The pipeline uses
`fer2013new.csv` and reports every difference; it never averages them.

## Target modes

| mode | rule | labelled |
|---|---|---|
| `majority` (default) | singletons zeroed, then a strict `> 50%` unique maximum | 31,412 |
| `argmax` | singletons zeroed, then the largest count wins | see `--inspect` |

`majority` is what the paper and the official `generate_training_data.py` do. `argmax`
keeps more images at the cost of admitting labels the crowd did not actually agree on.

## CLI reference

| flag | meaning |
|---|---|
| `--fer2013 PATH` | the images (`emotion,pixels,Usage`) |
| `--ferplus PATH` | the FER+ votes (`fer2013new.csv`) |
| `--official-labels DIR` | optional second label source for the disagreement report |
| `--out DIR` | output directory |
| `--target {majority,argmax}` | how 10 votes become one label |
| `--limit N` | process only the first N images |
| `--no-images` | tables and reports only, no PNGs |
| `--include-unlabeled` | also write rejected images under `images_unlabeled/` |
| `--overwrite` | replace an existing output directory |
| `--inspect` | report the inputs, write nothing |
| `--json` | print the validation report as JSON |
| `--version` | print the version and exit |

Exit codes: `0` success, `2` a domain error (bad input, row-count mismatch, refusing
to overwrite) with a one-line message.

## Tests

```bash
python -m pytest            # 106 tests, no network, no real dataset
```

The suite builds synthetic `fer2013.csv` / `fer2013new.csv` pairs in `tmp_path` and
covers:

- the join-key decision, including a fixture whose names deliberately do not track position
- singleton removal and the strict-majority rule, checked against a line-by-line port of the official `ferplus.py`
- every output file, and the invariant that `written + skipped == rows_seen`
- skipped images never appearing in the image tree
- class folder ordering, `label_id` == ImageFolder class index, grayscale channel count
- CLI exit codes, `--overwrite` refusal, and partial-output prevention on hard errors

## Repository contents

```
src/ferplus_prep/
  constants.py   emotion ids, vote columns, published counts
  labels.py      readers, Votes, the three target rules
  pipeline.py    the run: pixels -> PNGs, tables, reports
  data.py        FERPlusDataset / make_imagefolder / grayscale loader
  __main__.py    CLI
scripts/
  download.py    fetch + licence gate, then preprocess
  make_figures.py regenerates assets/*.svg from the code's own constants
tests/           pytest suite
assets/          generated SVG figures
```

## Data is not included

No images and no annotation tables are in this repository: `.gitignore` excludes
`data/`, `*.zip` and `*.csv`. The annotations are MIT and could be redistributed, but
the derived tables describe FER2013 images that this repository has no right to ship,
so the boundary is kept at "nothing at all". See [NOTICE.md](NOTICE.md).

## Citation

```bibtex
@inproceedings{barsoum2016ferplus,
  title     = {Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution},
  author    = {Barsoum, Emad and Zhang, Cha and Canton Ferrer, Cristian and Zhang, Zhengyou},
  booktitle = {ACM International Conference on Multimodal Interaction (ICMI)},
  year      = {2016},
  url       = {https://arxiv.org/abs/1608.01041}
}
```

FER2013 originates from the 2013 ICML workshop challenge
(*Challenges in Representation Learning*).

## Licence

MIT for this code. The data carries its own terms -- read [NOTICE.md](NOTICE.md).

## Keywords

`ferplus` `fer+` `fer2013` `facial-expression-recognition` `emotion-recognition`
`label-distribution` `crowd-sourcing` `dataset-preprocessing` `imagefolder` `pytorch`
