"""Does the plain MLP beat template matching? Run this.

No CNN, no batch norm, no dropout, no weight decay -- a fully connected
network trained with plain SGD, which is what micrograd gives you. The
question is whether that is enough for Chinese numerals.

Measured on 1050 train / 450 test images, 15 classes (chance 6.7%):

    method                     dims    test
    centroid (no learning)      400     80%   <- the baseline to beat
    MLP, pixels                 400     75%
    MLP, pixels+projections     440     79%
    MLP x5, averaged            440     87%

One network loses to a mean image. Averaging five wins by 7 points, and the
reason is visible in the disagreements: the individual models differ on 29-36%
of test images because SGD lands them in genuinely different places. That
decorrelation is the whole benefit -- it is not a trick, it is variance
reduction, and it is why the honest single-network number is 79%, not 87%.

Where the projections came from
-------------------------------
The centroid's mistakes are not random:

    千 -> 十 :  7      三 -> 二 :  6      二 -> 三 :  5
    二 -> 一 :  4      五 -> 三 :  4      万 -> 百 :  3

Nearly every one is a stroke-count confusion, which is exactly what an image
distance is worst at: it compares position, not structure. Row and column
projection profiles count strokes wherever they sit, cost 40 extra inputs, and
are a pre-deep-learning trick from before this was called machine learning.

Two things that did not work, for the record
--------------------------------------------
* **The multiclass hinge loss.** Worth 16 points *less* than softmax
  cross-entropy on this problem (59% vs 75% at 400 epochs). The loss function,
  not capacity, was the bottleneck. Compare with `--loss hinge`.
* **Random-shift augmentation** (+-2 px). Consistently hurt, 79% -> 65%: on
  1050 samples it stops the model fitting at all rather than regularising it.

Honest caveat on the split
--------------------------
The dataset carries no writer id, so a test image may come from the same
person as a training image. This is a weaker protocol than writer-disjoint and
the numbers above are correspondingly optimistic.

    nix develop -c python projects/numeral_classifier/experiments.py
"""

import argparse
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fast_engine as F  # noqa: E402

DATA = HERE / "data" / "chinese_mnist.npz"


def stratified_split(y, n_test_per_class=30):
    """Hold out the last `n_test_per_class` images of every class."""
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        tr.extend(idx[:-n_test_per_class].tolist())
        te.extend(idx[-n_test_per_class:].tolist())
    return np.array(tr), np.array(te)


def make_features(grids, use_proj):
    """(N, S, S) ink grids -> (N, D) float64 vectors."""
    flat = grids.reshape(len(grids), -1).astype(np.float64)
    if not use_proj:
        return flat
    rows = grids.sum(axis=2)          # (N, S) horizontal-ink profile
    cols = grids.sum(axis=1)          # (N, S) vertical-ink profile
    rows = rows / np.maximum(rows.max(axis=1, keepdims=True), 1e-8)
    cols = cols / np.maximum(cols.max(axis=1, keepdims=True), 1e-8)
    return np.concatenate([flat, rows, cols], axis=1)


def centroid_accuracy(Xtr, ytr, Xte, yte, n_classes):
    """Nearest class-mean image. No gradients, no parameters, no training."""
    C = np.stack([Xtr[ytr == c].mean(0) for c in range(n_classes)])
    pred = ((Xte[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)
    return float((pred == yte).mean())


def train_model(Xtr, ytr, hidden, epochs, lr, seed, loss_name, batch_size=256):
    """Minibatch SGD. Returns the trained model."""
    n_classes = int(ytr.max()) + 1
    sizes = [Xtr.shape[1]] + [hidden, hidden] + [n_classes]
    model = F.BatchMLP(sizes, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(ytr))
        for s in range(0, len(order), batch_size):
            bi = order[s:s + batch_size]
            model.zero_grad()
            if loss_name == "ce":
                loss = F.softmax_cross_entropy(model, Xtr[bi], ytr[bi], n_classes=n_classes)
            else:
                loss = F.multiclass_hinge(model, Xtr[bi], ytr[bi], n_classes=n_classes)
            loss.backward()
            F.sgd_step(model.parameters(), lr)
    return model


def probabilities(model, X):
    """(N, C) class probabilities, one batched forward pass at a time."""
    out = []
    for s in range(0, len(X), 256):
        scores = model([F.Value(X[s:s + 256][:, i]) for i in range(X.shape[1])])
        S = np.stack([np.asarray(sc.data) for sc in scores])
        S = S - S.max(axis=0, keepdims=True)
        P = np.exp(S)
        out.append((P / P.sum(axis=0, keepdims=True)).T)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ensemble", type=int, default=5)
    ap.add_argument("--loss", choices=("ce", "hinge"), default="ce")
    args = ap.parse_args()

    d = np.load(DATA)
    Xs, y = d["X"], d["y"]
    n_classes = len(d["classes"])
    tr, te = stratified_split(y)

    Ftr_pix = make_features(Xs[tr], False)
    Fte_pix = make_features(Xs[te], False)
    Ftr_proj = make_features(Xs[tr], True)
    Fte_proj = make_features(Xs[te], True)

    print(f"{len(tr)} train / {len(te)} test, {n_classes} classes, "
          f"chance {100 / n_classes:.1f}%   (loss: {args.loss}, "
          f"{args.epochs} epochs)")
    base = centroid_accuracy(Ftr_pix, y[tr], Fte_pix, y[te], n_classes)

    rows = [("centroid (no learning)", Ftr_pix.shape[1], base, None)]

    t0 = time.perf_counter()
    m_pix = train_model(Ftr_pix, y[tr], args.hidden, args.epochs, args.lr,
                        args.seed, args.loss)
    acc_pix = float((probabilities(m_pix, Fte_pix).argmax(1) == y[te]).mean())
    rows.append(("MLP, pixels", Ftr_pix.shape[1], acc_pix, time.perf_counter() - t0))

    models, singles, t0 = [], [], time.perf_counter()
    for k in range(args.ensemble):
        m = train_model(Ftr_proj, y[tr], args.hidden, args.epochs, args.lr,
                        args.seed + k, args.loss)
        P = probabilities(m, Fte_proj)
        models.append(P)
        singles.append(float((P.argmax(1) == y[te]).mean()))
    acc_ens = float((np.mean(models, axis=0).argmax(1) == y[te]).mean())

    rows.append(("MLP, pixels+projections", Ftr_proj.shape[1], singles[0], None))
    rows.append((f"MLP x{args.ensemble}, averaged", Ftr_proj.shape[1], acc_ens,
                 time.perf_counter() - t0))

    print(f"\n{'method':26s} {'dims':>5s} {'test':>6s} {'gap':>6s} {'sec':>6s}")
    for name, dims, acc, secs in rows:
        gap = "--" if name.startswith("centroid") else f"{round((acc - base) * 100):+d}"
        print(f"{name:26s} {dims:5d} {acc:5.0%} {gap:>6s} "
              f"{'' if secs is None else f'{secs:6.0f}'}")
    print("gap is percentage points against the centroid baseline")

    print(f"\nthe {args.ensemble} individual models: "
          + "  ".join(f"{a:.0%}" for a in singles) + f"   (mean {np.mean(singles):.0%})")
    if len(models) > 1:
        pred = [p.argmax(1) for p in models]
        dis = np.mean([(pred[i] != pred[j]).mean()
                       for i in range(len(pred)) for j in range(i + 1, len(pred))])
        print(f"they disagree on {dis:.0%} of test images -- that is why averaging pays")


if __name__ == "__main__":
    main()
