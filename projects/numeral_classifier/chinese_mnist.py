"""Build the dataset: Chinese-MNIST, 15 numeral classes.

Why this dataset
----------------
It is the actual "MNIST, but Chinese numerals": 15 classes
(零一二三四五六七八九十百千万亿), 100 images each in this mirror and 1,000 each
in the original release, 64x64 grayscale, white glyph on black.

The obvious-looking alternative, STUSTEECS_Chinese_MNIST, is not usable here:
it covers 13,065 different characters at ~41 samples each, so the ten numerals
we want amount to 410 images in the whole corpus. That was measured, not
guessed, and it is why this file downloads a different dataset.

Source: https://huggingface.co/datasets/mengfanlei/chinese-mnist
The JPEGs live in git-lfs, so clone with lfs installed:

    nix shell nixpkgs#git-lfs -c sh -c '
      git lfs install --local &&
      git clone https://huggingface.co/datasets/mengfanlei/chinese-mnist /tmp/chmnist15 &&
      cd /tmp/chmnist15 && git lfs pull'

Then:

    nix develop -c python projects/numeral_classifier/chinese_mnist.py --build

The 980 KB output is committed on purpose: it is the data contract, and it
keeps the experiment reproducible without the 1.5 GB download.

Two measured details
--------------------
* These images are **white-on-black**, so ink is `pixel/255` and NOT
  `1 - pixel/255`. Getting this backwards renders every glyph as a solid
  block.
* Resolution barely matters: nearest centroid holds at 76-80% from 16x16 to
  28x28. 20x20 with per-image max normalisation measured best, so that is the
  default and it is cheap.
"""

import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import preprocess as P  # noqa: E402

OUT = HERE / "data" / "chinese_mnist.npz"
TARGET = 20
CLASSES = ["一", "七", "万", "三", "九", "二", "五", "亿", "八", "六",
           "十", "千", "四", "百", "零"]  # folder names, sorted as in the repo


def load_raw(root):
    """Read every JPEG as ink in [0,1]. White glyph on black background."""
    from PIL import Image

    root = pathlib.Path(root)
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    xs, ys, names = [], [], []
    for label, d in enumerate(dirs):
        files = sorted(d.glob("*.jpg"))
        if not files:
            raise RuntimeError(f"no images in {d} (lfs pointers not pulled?)")
        names.append(d.name)
        for f in files:
            xs.append(np.asarray(Image.open(f)).astype(np.float64) / 255.0)
            ys.append(label)
    return np.stack(xs), np.asarray(ys, dtype=np.int64), names


def build(root, target=TARGET):
    raw, y, names = load_raw(root)
    X = np.empty((len(raw), target, target), dtype=np.float32)
    for i in range(len(raw)):
        grid, ok = P.normalize(raw[i], out=target)
        if not ok:
            raise RuntimeError(f"empty glyph at index {i}")
        X[i] = grid / grid.max() if grid.max() > 0 else grid
    return X, y, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/chmnist15")
    args = ap.parse_args()

    X, y, names = build(args.root)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, X=X, y=y, classes=np.asarray(names),
                        target=np.asarray(TARGET))
    print(f"wrote {OUT.relative_to(HERE.parents[1])}  X={X.shape} {X.dtype} "
          f"{OUT.stat().st_size / 1024:.0f} KB")
    print(f"classes: {names}")
    print(f"samples per class: {np.bincount(y).tolist()}")


if __name__ == "__main__":
    main()
