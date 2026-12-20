# NOTICE

This repository contains **code only**. No dataset, image, or annotation table is
distributed with it.

## Code

MIT. See [LICENSE](LICENSE).

## FER+ annotations

`fer2013new.csv` and the `data/FER2013*/label.csv` files come from
[microsoft/FERPlus](https://github.com/microsoft/FERPlus), which is MIT licensed:

> The MIT License (MIT)
> Copyright (c) Microsoft Corporation

They are downloaded at run time by `scripts/download.py` and are never committed
here.

The annotations are the work described in:

> Barsoum, E., Zhang, C., Canton Ferrer, C., Zhang, Z.
> *Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label
> Distribution.* ACM ICMI 2016. <https://arxiv.org/abs/1608.01041>

## FER2013 images

The images originate from the 2013 ICML workshop challenge *Challenges in
Representation Learning: Facial Expression Recognition Challenge*
(<https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge>).

**The challenge released these images for research use and published no open licence
grant of its own.** They are not public domain and this repository does not
redistribute them, nor the derived image tree, nor the metadata tables that describe
them per image. Treat them as you would any other research dataset with unclear
provenance: usable for your own research, not redistributable without checking with
the original providers.

That is why `.gitignore` excludes `data/`, `*.zip` and `*.csv` outright. It is a
deliberate boundary, not an oversight.

## What the tool derives, and why it stays local

`metadata/samples.csv` and `images/` are derived works: they pair FER2013 pixels with
FER+ votes. Even though the votes alone are MIT, the pairing is not something this
repository can publish, because half of each row is an image this project has no
right to redistribute. Run the pipeline locally and keep the output local.

## Referencing the numbers in this repository's README

The counts in the README (25,060 / 3,199 / 3,153, the per-class table, and the 4,475
skipped images) were produced by running this code on the published input files.
They are reproducible from the code plus the two upstream downloads; they are not
shipped as data.

## Third-party dependencies

| Package | Licence | Role |
|---|---|---|
| [Pillow](https://python-pillow.org/) | HPND | decoding and writing PNGs |
| [pytest](https://pytest.org/) | MIT | test suite only |
| [torch](https://pytorch.org/) / [torchvision](https://pytorch.org/vision/) | BSD-3-Clause | optional; the dataset class and loader test |

None of these are vendored.
