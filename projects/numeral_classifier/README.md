# Chinese numerals with a plain MLP

Recognise the 15 Chinese numeral characters — 零一二三四五六七八九十百千万亿 — from
small grayscale images, using nothing but what this repo already gives you: a
scalar autograd engine and a fully connected network with two hidden layers.
No CNN, no batch norm, no dropout, no weight decay.

The interesting part is that the obvious baseline is hard to beat.

## The result

A **mean image per class** — nearest-centroid, no training, no parameters — is
a strong baseline on this data. It gets 80% on held-out images. A single small
MLP gets 79%, and so loses.

| method | inputs | test | vs baseline |
|---|---|---|---|
| nearest centroid, no learning | 400 | 80% | — |
| MLP, pixels | 400 | 75% | −5 |
| MLP, pixels + projection profiles | 440 | 79% | −1 |
| **5 MLPs, probabilities averaged** | 440 | **87%** | **+7** |

That is 450 held-out images out of 1,500 (15 classes, 100 each, chance 6.7%).
Averaging is doing real work here, not decorating a result: the five
individual models score 79 / 77 / 76 / 79 / 77 and **disagree on 29% of test
images**, because SGD lands them in genuinely different places. Averaging
cancels that variance. The honest single-network number is 79%.

## Why this is worth doing at all

Because the failure is legible. The centroid's mistakes are not random:

```
千 -> 十 : 7     三 -> 二 : 6     二 -> 三 : 5
二 -> 一 : 4     五 -> 三 : 4     万 -> 百 : 3
```

Every one is a stroke-count confusion, which is exactly what an image distance
is worst at: it compares *position*, not *structure*. Row and column
projection profiles count ink wherever it sits — a trick from before any of
this was called machine learning — and they are worth 4 points for 40 extra
inputs.

The other headline lesson is the loss function. The multiclass hinge, the one
`demo.ipynb` generalises, is worth **16 points less** than softmax
cross-entropy here (59% vs 75% with raw pixels). The bottleneck was never
capacity. Run `--loss hinge` to see it.

## Running it

Get the data once (the JPEGs are in git-lfs):

```bash
nix shell nixpkgs#git-lfs -c sh -c '
  git lfs install --local &&
  git clone https://huggingface.co/datasets/mengfanlei/chinese-mnist /tmp/chmnist15 &&
  cd /tmp/chmnist15 && git lfs pull'

nix develop -c python projects/numeral_classifier/chinese_mnist.py --build
```

Then the experiment itself, from the repo root:

```bash
nix develop -c python projects/numeral_classifier/experiments.py
```

It prints the table above and takes about 17 minutes (six trainings of 400
epochs). Cheaper runs: `--epochs 100 --ensemble 2` finishes in about two
minutes and is clearly undertrained — useful for checking the wiring, not for
a number.

The built dataset, `data/chinese_mnist.npz`, is committed (980 KB). That is
deliberate: it keeps the experiment runnable without the 1.5 GB download, and
it is small enough that the data contract can be inspected.

## The files

| file | what it is |
|---|---|
| `preprocess.py` | ink → normalized 20×20 grid. Cropping to the bbox is worth 48 points on its own (32% → 80% by centroid). |
| `chinese_mnist.py` | downloads and builds the dataset. |
| `fast_engine.py` | micrograd's engine, vectorised over a batch, plus cross-entropy. |
| `experiments.py` | the table above. |
| `test_preprocess.py`, `test_fast_engine.py` | 14 tests. |

`fast_engine.py` exists because the scalar engine costs ~96 ms per sample,
which is hours per run. It is the same mathematics with numpy arrays in place
of floats, and `test_fast_engine.py` holds it to the original: identical
weights, identical loss, gradients agreeing to 1e-9. Micrograd's own engine
stays scalar and readable, and stays the reference.

## What did not work

**Random-shift augmentation** (±2 px) made things clearly worse: 75% → 65%
with raw pixels, 79% → 60% with projections. On 1,050 training samples it
stops the model fitting rather than regularising it. The code is no longer
here; that is the finding, and it did not deserve to stay.

**A bigger net, more epochs, more data** were not the levers. Fifteen classes
with 100 examples each is small, and the wins came from the loss, the
features, and averaging — not from capacity.

## Caveats

* The dataset carries **no writer id**. A test image may come from the same
  person as a training image, so this split is easier than a writer-disjoint
  one and 87% is correspondingly optimistic. The right next experiment is
  collecting a few hundred of your own samples and testing on those.
* 450 test images means one image is 0.2 points. Differences under ~2 points
  here are noise.
* The 15 classes include the financial forms 百千万亿, which are not "the ten
  digits" — the dataset is what it is.

## Credit

Data: [Chinese-MNIST](https://huggingface.co/datasets/mengfanlei/chinese-mnist)
(`mengfanlei/chinese-mnist`), 64×64 grayscale, white glyph on black. The
mirror carries no licence tag, so treat it as research and learning use.
Everything else here is the MIT-licensed micrograd it is built on.
