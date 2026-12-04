"""Equivalence tests: the batched engine must agree with micrograd exactly.

This is the test that makes `fast_engine` trustworthy. A faster engine that
computes slightly different gradients would quietly invalidate every
measurement in the project, so the contract is: same weights, same data, same
loss, and gradients agreeing to floating-point noise.

`micrograd.engine` remains the reference implementation and stays scalar and
readable on purpose.
"""

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import fast_engine as F  # noqa: E402
from micrograd.engine import Value as ScalarValue  # noqa: E402
from micrograd.nn import MLP as ScalarMLP  # noqa: E402


def _scalar_hinge(model, X, y, n_classes):
    """The same loss written with micrograd's scalar Values.

    Defined here rather than imported so this test depends only on the scalar
    engine itself. If the reference lived in a shared module, a mistake in that
    module could drift together with the fast engine and the test would still
    pass.
    """
    per_sample = []
    for i in range(len(X)):
        s = model([ScalarValue(float(v)) for v in X[i]])
        total = None
        for j in range(n_classes):
            if j == y[i]:
                continue
            term = (s[j] - s[y[i]] + 1).relu()
            total = term if total is None else total + term
        per_sample.append(total * (1.0 / (n_classes - 1)))
    return sum(per_sample, ScalarValue(0)) * (1.0 / len(X))


def _matched_pair(sizes, seed=0):
    """A batched model and a scalar model holding identical weights."""
    fast = F.BatchMLP(sizes, seed=seed)
    slow = ScalarMLP(sizes[0], sizes[1:])
    assert len(fast.parameters()) == len(slow.parameters())
    for fast_p, slow_p in zip(fast.parameters(), slow.parameters()):
        assert np.shape(fast_p.data) == (), "weights must be 0-d to broadcast"
        slow_p.data = float(np.asarray(fast_p.data).ravel()[0])
    return fast, slow


def _random_batch(n, dim, n_classes, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (n, dim)), rng.integers(0, n_classes, n)


def test_gradients_match_the_scalar_engine():
    X, y = _random_batch(8, 256, 10)
    fast, slow = _matched_pair([256, 16, 16, 10], seed=3)

    fast_loss = F.multiclass_hinge(fast, X, y, n_classes=10)
    fast.zero_grad()
    fast_loss.backward()

    slow_loss = _scalar_hinge(slow, X, y, 10)
    slow.zero_grad()
    slow_loss.backward()

    assert abs(float(fast_loss.data) - slow_loss.data) < 1e-12

    fast_grads = np.array([float(np.sum(p.grad)) for p in fast.parameters()])
    slow_grads = np.array([p.grad for p in slow.parameters()])
    assert slow_grads.max() != 0.0
    worst = np.max(np.abs(fast_grads - slow_grads) / np.maximum(1e-12, np.abs(slow_grads)))
    assert worst < 1e-9, f"gradient mismatch: {worst:.2e}"


def test_batch_of_one_agrees_with_the_scalar_engine():
    """Batching must not change the answer at B=1."""
    X, y = _random_batch(1, 64, 5)
    fast, slow = _matched_pair([64, 8, 5], seed=5)
    fast_loss = F.multiclass_hinge(fast, X, y, n_classes=5)
    slow_loss = _scalar_hinge(slow, X, y, 5)
    assert abs(float(fast_loss.data) - slow_loss.data) < 1e-12


def test_pick_matches_manual_gather():
    scores = [F.Value(np.array([1.0, 2.0, 3.0])),
              F.Value(np.array([10.0, 20.0, 30.0]))]
    labels = np.array([1, 0, 1])
    out = F.pick(scores, labels)
    assert np.allclose(out.data, [10.0, 2.0, 30.0])
    out.backward()
    assert np.allclose(scores[0].grad, [0.0, 1.0, 0.0])
    assert np.allclose(scores[1].grad, [1.0, 0.0, 1.0])


def test_backward_survives_graphs_deeper_than_the_recursion_limit():
    """micrograd recurses once per edge; this engine must not care about depth."""
    x = F.Value(np.array([1.0]))
    z = x
    for _ in range(5000):
        z = z + 1.0
    z.backward()
    assert np.allclose(x.grad, [1.0])


def test_slot_weights_receive_summed_gradients():
    """A 0-d weight broadcast over the batch must accumulate B contributions."""
    x = F.Value(np.array([1.0, 2.0, 3.0]))
    w = F.Value(2.0)
    out = (w * x).mean()
    out.backward()
    assert np.shape(w.grad) == (3,), "grad should be per-sample before reduction"
    assert np.isclose(np.sum(w.grad), 2.0), "d/dw mean(w*x) = mean(x) = 2, not sum(x)"
    F.sgd_step([w], lr=0.1)
    assert abs(float(w.data) - (2.0 - 0.1 * 2.0)) < 1e-12


def test_train_epoch_minibatched_matches_full_batch_on_one_batch():
    X, y = _random_batch(16, 32, 4, seed=2)
    a = F.BatchMLP([32, 8, 4], seed=7)
    b = F.BatchMLP([32, 8, 4], seed=7)
    la = F.train_epoch(a, X, y, lr=0.0, batch_size=None, n_classes=4)
    lb = F.train_epoch(b, X, y, lr=0.0, batch_size=16, n_classes=4)
    assert abs(la - lb) < 1e-12


def test_pick_handles_more_than_sixty_four_classes():
    """np.choose caps at 64 arrays; the full corpus has 13,065 classes."""
    n_classes, batch = 200, 5
    scores = [F.Value(np.arange(batch, dtype=float) + 10.0 * j) for j in range(n_classes)]
    labels = np.array([0, 63, 64, 199, 100])
    out = F.pick(scores, labels)
    expected = np.arange(batch) + 10.0 * labels   # derive, don't hand-compute
    assert np.allclose(out.data, expected)


def test_hinge_runs_with_many_classes():
    X, y = _random_batch(4, 16, 100, seed=4)
    model = F.BatchMLP([16, 8, 100], seed=1)
    loss = F.multiclass_hinge(model, X, y, n_classes=100)
    model.zero_grad()
    loss.backward()
    assert np.isfinite(float(loss.data))


def test_softmax_cross_entropy_matches_numpy_reference():
    """Guards a real bug: exponentiating only the first class produces garbage."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (6, 8))
    y = rng.integers(0, 4, 6)
    model = F.BatchMLP([8, 5, 4], seed=1)

    x = X
    for W, B, nonlinear in model.layers:
        z = np.stack([sum(W[j][k].data * x[:, k] for k in range(x.shape[1])) + B[j].data
                      for j in range(len(W))], axis=1)
        x = np.maximum(z, 0) if nonlinear else z
    s = x - x.max(axis=1, keepdims=True)
    p = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
    reference = -np.log(p[np.arange(len(y)), y]).mean()

    loss = F.softmax_cross_entropy(model, X, y, n_classes=4)
    assert abs(float(loss.data) - reference) < 1e-12
