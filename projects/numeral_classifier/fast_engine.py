"""A batched counterpart to micrograd's engine, for datasets too large for scalars.

Why this file exists
--------------------
`micrograd/engine.py` builds one `Value` object per *scalar* operation, paying
~11 microseconds of Python overhead each. For a 256->16->16->10 MLP that is
~9,000 nodes per sample, i.e. ~0.1 s per sample per epoch: fine for 141 samples,
hopeless for 566,000.

The fix is not micro-optimisation, it is a change of granularity. Here a `Value`
holds a numpy array of shape (B,): one node processes all B samples in a single
C-level operation, so the per-node Python cost is amortised across the batch.
Measured on this machine (256->16->16->10, forward+backward+update):

    batch   us/sample    566k/epoch
      141        271       2.6 min
     4096         38       0.4 min
    scalar     96000      ~15 hours

Differences from micrograd/engine.py, all deliberate:

* `data`/`grad` are ndarrays; weights are 0-d so they broadcast over the batch.
  Weight gradients therefore come back shaped (B,) and must be summed on update
  -- that is what `sgd_step` does.
* `_prev` is a tuple, not a set. micrograd's set makes traversal order depend on
  memory addresses, so its `backward()` is not bit-reproducible.
* `backward()` is iterative. Graph *depth* no longer matters, so the recursion
  limit that constrains micrograd does not apply here -- which also means the
  loss may sum over thousands of classes as a plain chain.
* `__slots__` cuts per-node memory by roughly a third.

Only the ops this project needs are implemented. That is the point: this is not
a replacement engine, it is the smallest thing that makes the data reachable.
Gradients are verified against the scalar engine in `test_fast_engine.py`.
"""

import numpy as np

__all__ = ["Value", "pick", "BatchMLP", "multiclass_hinge", "sgd_step"]


class Value:
    __slots__ = ("data", "grad", "_prev", "_op", "_backward")

    def __init__(self, data, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._prev = _children
        self._op = _op
        self._backward = lambda: None

    # --- arithmetic -------------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad = self.grad + out.grad
            other.grad = other.grad + out.grad

        out._backward = _backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad = self.grad + other.data * out.grad
            other.grad = other.grad + self.data * out.grad

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    # --- nonlinearities and reductions -----------------------------------
    def relu(self):
        out = Value(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            self.grad = self.grad + (self.data > 0) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        out = Value(np.exp(self.data), (self,), "exp")

        def _backward():
            self.grad = self.grad + out.grad * out.data

        out._backward = _backward
        return out

    def log(self):
        out = Value(np.log(self.data), (self,), "log")

        def _backward():
            self.grad = self.grad + out.grad / self.data

        out._backward = _backward
        return out

    def mean(self):
        n = self.data.size
        out = Value(self.data.mean(), (self,), "mean")

        def _backward():
            self.grad = self.grad + out.grad / n

        out._backward = _backward
        return out

    # --- backprop --------------------------------------------------------
    def backward(self):
        topo, seen, stack = [], set(), [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                topo.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for child in node._prev:
                if id(child) not in seen:
                    stack.append((child, False))
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()

    def __repr__(self):
        return f"Value(shape={self.data.shape}, op={self._op!r})"


def pick(scores, labels):
    """Gather `scores[labels[i]][i]` per batch element.

    The loss needs each sample's own correct-class score, which is a gather
    rather than arithmetic. Forward takes one element per sample; backward
    scatters the upstream gradient back into whichever class column it came
    from.

    Implemented with a stacked lookup rather than `np.choose`: choose() rejects
    more than 64 choice arrays, which this project blows through (the full
    corpus has 13,065 classes).
    """
    stacked = np.stack([s.data for s in scores])          # (C, B)
    out = Value(stacked[labels, np.arange(len(labels))], tuple(scores), "pick")

    def _backward():
        for j, s in enumerate(scores):
            mask = labels == j
            if mask.any():
                s.grad = s.grad + np.where(mask, out.grad, 0.0)

    out._backward = _backward
    return out


class BatchMLP:
    """MLP over a batch. Parameters are ordered like micrograd's (w then b per
    neuron) so weights and gradients can be compared directly."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.layers = []
        for i in range(len(sizes) - 1):
            nin, nout = sizes[i], sizes[i + 1]
            weights = [[Value(rng.uniform(-1, 1)) for _ in range(nin)] for _ in range(nout)]
            biases = [Value(0.0) for _ in range(nout)]
            self.layers.append((weights, biases, i != len(sizes) - 2))

    def parameters(self):
        params = []
        for weights, biases, _ in self.layers:
            for w, b in zip(weights, biases):
                params.extend(w)
                params.append(b)
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)

    def __call__(self, x):
        for weights, biases, nonlinear in self.layers:
            outs = []
            for w, b in zip(weights, biases):
                act = b
                for wi, xi in zip(w, x):
                    act = act + wi * xi
                outs.append(act.relu() if nonlinear else act)
            x = outs
        return x


def multiclass_hinge(model, X, y, n_classes=10, alpha=0.0):
    """Multiclass hinge, the loss from demo.ipynb's binary version, generalised.

        L = mean_i sum_{j != y_i} max(0, s_j - s_yi + 1) / (C-1)

    The j == y term contributes a constant 1 with zero gradient, so it is
    included in the chain and subtracted once, which keeps the whole thing
    expressible as vector ops.
    """
    X = np.asarray(X, dtype=np.float64)
    xs = [Value(X[:, i]) for i in range(X.shape[1])]
    scores = model(xs)
    s_y = pick(scores, y)
    total = (scores[0] - s_y + 1.0).relu()
    for j in range(1, n_classes):
        total = total + (scores[j] - s_y + 1.0).relu()
    loss = (total - 1.0).mean() * (1.0 / (n_classes - 1))
    if alpha:
        reg = model.parameters()[0] * model.parameters()[0]
        for p in model.parameters()[1:]:
            reg = reg + p * p
        loss = loss + reg.mean() * alpha
    return loss


def softmax_cross_entropy(model, X, y, n_classes=10):
    """Mean softmax cross-entropy.

    Scores are shifted by a constant before exp. Softmax is shift-invariant, so
    this changes nothing mathematically and avoids overflow early in training
    when the scores are large. A constant shift has no effect on gradients.
    """
    X = np.asarray(X, dtype=np.float64)
    xs = [Value(X[:, i]) for i in range(X.shape[1])]
    scores = model(xs)
    shift = max(float(np.max(s.data)) for s in scores)
    shifted = [(s - shift) for s in scores]
    z = shifted[0].exp()
    for e in shifted[1:]:
        z = z + e.exp()
    log_z = z.log()
    s_y = pick(shifted, y)
    return (log_z - s_y).mean()


def sgd_step(params, lr):
    """Plain SGD. Weight gradients arrive shaped (B,) and are summed here."""
    for p in params:
        g = p.grad
        if np.shape(g) != np.shape(p.data):
            g = np.sum(g)
        p.data = p.data - lr * g


def train_epoch(model, X, y, lr, batch_size=None, n_classes=10, seed=0):
    """One pass over (X, y). Returns the mean loss over the epoch."""
    n = len(y)
    order = np.arange(n)
    if batch_size is None or batch_size >= n:
        model.zero_grad()
        loss = multiclass_hinge(model, X, y, n_classes=n_classes)
        loss.backward()
        sgd_step(model.parameters(), lr)
        return float(np.asarray(loss.data).ravel()[0])

    np.random.default_rng(seed).shuffle(order)
    losses = []
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        model.zero_grad()
        loss = multiclass_hinge(model, X[idx], y[idx], n_classes=n_classes)
        loss.backward()
        sgd_step(model.parameters(), lr)
        losses.append(float(np.asarray(loss.data).ravel()[0]))
    return float(np.mean(losses))
