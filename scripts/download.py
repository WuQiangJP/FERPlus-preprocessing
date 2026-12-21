#!/usr/bin/env python3
"""Fetch FER2013 + the FER+ annotations, then preprocess them in one command.

Licence gate
------------
The FER+ *annotations* are MIT (Microsoft). The FER2013 *images* come from the 2013
ICML challenge and have no explicit licence grant of their own; treat them as
research data you may not redistribute. This script prints both terms and requires
an explicit ``--yes`` before downloading anything non-interactively, so an automated
run cannot silently re-fetch the data.

Sources
-------
* annotations: ``microsoft/FERPlus`` on GitHub (raw files, no login)
* images: ``fer2013.csv`` from a Kaggle mirror of the challenge data (anonymous API)

Both are pinned by sha256 once fetched so a later re-download that changed content is
detectable rather than invisible.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

FERPLUS_RAW = "https://raw.githubusercontent.com/microsoft/FERPlus/master"
FERPLUS_FILES = {
    "fer2013new.csv": f"{FERPLUS_RAW}/fer2013new.csv",
    "FER2013Train.label.csv": f"{FERPLUS_RAW}/data/FER2013Train/label.csv",
    "FER2013Valid.label.csv": f"{FERPLUS_RAW}/data/FER2013Valid/label.csv",
    "FER2013Test.label.csv": f"{FERPLUS_RAW}/data/FER2013Test/label.csv",
}

#: Kaggle mirror of the challenge CSV. Anonymous download, no account needed.
FER2013_KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/deadskull7/fer2013"

#: sha256 of every file this script downloads, as validated during development. A
#: mismatch means the upstream artefact changed, which the caller needs to know
#: before trusting any published number computed from it. The annotations are pinned
#: too, not just the big image CSV: a silent relabelling upstream is exactly the
#: failure this project exists to make visible.
KNOWN_SHA256 = {
    "fer2013.csv": "3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b",
    "fer2013new.csv": "9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c",
    "FER2013Train.label.csv": "a82c40c825505cd30e139195c246bc38f8ac39de0e8968cbf15e1dab7837658c",
    "FER2013Valid.label.csv": "aad6298bed23cad816550362c2c00ae49b99513c7cae7d49651f347afd9ab860",
    "FER2013Test.label.csv": "425142295cc23872651271be9f45a99dac11af426f948d1b60967c8845b7bdf2",
}

LICENCE_NOTICE = """
================================ FER+ / FER2013 ================================
ANNOTATIONS (microsoft/FERPlus)   MIT licence. Safe to use and redistribute.
IMAGES (FER2013, ICML 2013)       Released for research use; the challenge page
                                  carries no open licence grant. Do NOT redistribute
                                  the images or a derived image tree. See NOTICE.md.
==============================================================================
"""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"  cached: {destination}")
        return
    print(f"  fetching {url}")
    result = subprocess.run(
        ["curl", "-fsSL", "--max-time", "1800", "-o", str(destination), url],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"download failed: {url}\n{result.stderr.strip()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=Path("data/raw"), help="raw download dir")
    parser.add_argument("--out", type=Path, default=Path("data/processed"), help="output dir")
    parser.add_argument("--yes", action="store_true", help="accept the licence terms non-interactively")
    parser.add_argument("--target", default="majority", choices=("majority", "argmax"))
    parser.add_argument("--skip-preprocess", action="store_true", help="download only")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output")
    args = parser.parse_args(argv)

    print(LICENCE_NOTICE)
    if not args.yes:
        if not sys.stdin.isatty():
            print("Refusing to download without --yes in a non-interactive run.", file=sys.stderr)
            return 2
        answer = input("Type 'yes' to accept and continue: ").strip().lower()
        if answer != "yes":
            print("Aborted.")
            return 2

    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)

    print("annotations:")
    for name, url in FERPLUS_FILES.items():
        download(url, dest / name)

    archive = dest / "fer2013.zip"
    print("images:")
    download(FER2013_KAGGLE, archive)

    csv_path = dest / "fer2013.csv"
    if not csv_path.exists():
        print("  extracting fer2013.csv")
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if m.endswith(".csv")]
            if not members:
                raise SystemExit(f"{archive} contains no CSV")
            member = members[0]
            with zf.open(member) as src, csv_path.open("wb") as dst:
                dst.write(src.read())

    # Verify every pinned artefact, not just the largest one.
    print("integrity:")
    mismatched: list[str] = []
    for name, expected in KNOWN_SHA256.items():
        path = dest / name
        if not path.is_file():
            print(f"  MISSING {name}", file=sys.stderr)
            mismatched.append(name)
            continue
        digest = sha256_of(path)
        if digest != expected:
            print(
                f"  WARNING {name}: sha256 {digest} != pinned {expected}. "
                "The upstream file changed; re-validate before trusting published numbers.",
                file=sys.stderr,
            )
            mismatched.append(name)
        else:
            print(f"  ok {name} ({digest[:16]}...)")

    if mismatched:
        print(
            f"\n{len(mismatched)} file(s) differ from the pinned release: {mismatched}\n"
            "Refusing to preprocess automatically. Re-run with the files you trust, or "
            "`--skip-preprocess` if you only wanted the download.",
            file=sys.stderr,
        )
        return 3

    if args.skip_preprocess:
        print("\ndownload only; run `ferplus-prep` to preprocess.")
        return 0

    print("\npreprocessing:")
    command = [
        sys.executable,
        "-m",
        "ferplus_prep",
        "--fer2013",
        str(csv_path),
        "--ferplus",
        str(dest / "fer2013new.csv"),
        "--official-labels",
        str(dest),
        "--out",
        str(args.out),
        "--target",
        args.target,
    ]
    if args.overwrite:
        command.append("--overwrite")
    result = subprocess.run(command)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
