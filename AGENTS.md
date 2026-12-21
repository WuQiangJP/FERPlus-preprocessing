# AGENTS.md

Guidance for an AI agent (or a new contributor) working on this repository.

## What this project is

A preprocessing pipeline: FER2013 pixels + FER+ crowd votes in, a validated
ImageFolder tree, per-sample metadata tables, and reports out. The end product is
data a training loop can consume immediately, so correctness of the *labels* matters
more than anything else here.

The fail mode to guard against is silent misalignment: a class folder that disagrees
with `label_id`, a vote row paired with the wrong image, a soft target that does not
normalise. None of those raise an error on their own; they train a model on noise
that looks like a working pipeline.

## Non-negotiable invariants

1. **Row position is the join key.** `fer2013.csv` row *i* ↔ `fer{i:07d}.png` ↔
   `fer2013new.csv` row *i*. The `Image name` column is parsed, validated and
   reported -- never used for pairing. It has 88 distinct offsets from the row index;
   joining on it drops agreement with the original FER labels from 67.6% to 18.4%.
   `tests/test_pipeline.py::test_labels_are_joined_by_row_position_not_by_name`
   exists to catch a regression here.

2. **No silent data loss.** Every image is either written or recorded in
   `metadata/skipped.csv` with a reason. `written + skipped == rows_seen` is asserted
   before `run_preprocessing` returns. If you add a new rejection path, add it to
   `skip_reasons` and to that invariant.

3. **Do not blend the two label sources.** `fer2013new.csv` is the target source.
   `data/FER2013*/label.csv` is compared against it and reported. Averaging or
   preferring one row-by-row invents a dataset neither Microsoft nor the challenge
   published.

4. **The singleton rule runs before the majority rule.** An emotion tagged ≤ 1 time
   has its count reset to zero (paper §5, `ferplus.py`). Doing the majority first, or
   skipping the reset, silently changes thousands of labels. `tests/test_labels.py`
   compares against a line-by-line port of the official implementation.

5. **Class folder order == label order.** `00_neutral` … `07_contempt`. ImageFolder
   sorts alphabetically, so the zero-padded prefix is what makes class index equal
   `label_id`. Renaming or reordering a folder silently relabels every training
   sample.

6. **Never commit data.** `data/`, `*.zip`, `*.csv` are ignored. The boundary is in
   `NOTICE.md` and it is deliberate.

## Layout

| Path | Responsibility |
|---|---|
| `src/ferplus_prep/constants.py` | emotion ids, vote column names, published counts, thresholds |
| `src/ferplus_prep/labels.py` | file readers, `Votes`, the three target rules |
| `src/ferplus_prep/pipeline.py` | orchestration: pixels → PNGs, tables, reports |
| `src/ferplus_prep/data.py` | `FERPlusDataset`, `make_imagefolder`, `grayscale_loader` |
| `src/ferplus_prep/__main__.py` | CLI, input-layout discovery, exit codes |
| `scripts/download.py` | fetch with a licence gate, then invoke the pipeline |
| `scripts/make_figures.py` | regenerate `assets/*.svg` from the code's constants |
| `tests/` | pytest; synthetic fixtures, no network |

Reports written by a run (`validation.json`, `label_sources.json`,
`consistency.json`, `labels.json`) are the machine-readable contract. Downstream code
reads `labels.json` for class names and counts; keep those key names stable.

## Working on it

```bash
uv venv .venv --python 3.12
uv pip install -e ".[dev]"
python -m pytest                # 106 tests, a few seconds, no downloads
```

For a real run you need `data/raw/fer2013.csv` (301 MB) plus `fer2013new.csv`;
`scripts/download.py` fetches both.

```bash
python -m pytest tests/test_pipeline.py -q     # the join-key and loss invariants
python scripts/make_figures.py                 # after touching constants or counts
```

Verification that actually proves the output works, beyond unit tests:

- `make_imagefolder(...)` → batch shape must be `(N, 1, 48, 48)`, not `(N, 3, ...)`.
  torchvision's default loader calls `convert("RGB")`; `data.py` exists for that.
- For every row in `samples.csv` with a target, the ImageFolder class index must equal
  `label_id`. `tests/test_data.py` checks this; it is the single most valuable check
  in the suite.
- `skipped.csv` row count == `rows_seen - written` == the sum of `skip_reasons`.

## Conventions

- Python ≥ 3.10, `from __future__ import annotations`, no runtime dependency on torch
  outside `data.py` (Import lazily; the table path must work with Pillow alone).
- Raise `FerPlusError` subclasses, not bare `Exception`. The CLI turns them into a
  one-line message and exit code 2.
- A wrong input path is a `LayoutError` with the full path spelled out
  (`require_file`), never a `FileNotFoundError` traceback.
- Comments explain *why* a non-obvious decision was made, especially where the data
  is deceptive. Do not restate what the code does.
- Tests assert on values produced by a real run through the real code path. Do not
  hardcode a count you have not re-derived from the pipeline.

## Things that will mislead you

- `fer2013new.csv` has **173 rows with a blank `Image name`** and **4 duplicated
  names**. Neither affects correctness (the join is positional) but both look like
  bugs in a diff.
- **One row's votes sum to 9**, not 10 (row 10435, `fer0010406.png`). Upstream data
  quirk; reported, not "fixed".
- `fer2013new.csv` and `label.csv` disagree on **1,601 vote vectors** by design. It is
  not a parsing bug.
- The `NF` column is upper case upstream while the emotion columns are lower case.
  Header comparison is case-insensitive for this reason.
- `image_filename` already includes `.png`. Appending another suffix produces
  `fer0000000.png.png` -- a real bug this project shipped once.
- Published FER2013 per-class counts (angry 4,953 / happy 8,989 / …) describe the
  **original** 7-class labels and will never match FER+ majority counts. Do not
  "reconcile" them.
- `bytes(int(tok) ...)` raises the same `ValueError` for `"abc"` and for `256`, so a
  naive wrapper reports an out-of-range pixel as a syntax error. `parse_pixel_blob`
  separates the two on the failure path for this reason.
- `votes.emotion_counts` is always an 8-tuple, so `if votes.emotion_counts` is always
  true. It guards nothing; do not use it as a "has votes" test.
- Two columns cannot both hold `> 50%` of their sum, so the tie branch in
  `majority_target` is unreachable under the current threshold. It is deliberate
  defensive code, not dead logic to delete -- a threshold change would activate it.
- A docstring that says "both files are pinned" is a claim like any other. Audit
  those too: `download.py` once pinned only the image CSV while claiming more.
