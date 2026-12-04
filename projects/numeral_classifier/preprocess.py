"""Ink image -> normalized square grid. The only preprocessing in the project.

Every model input comes from `normalize()`, so training and inference cannot
drift apart. Three steps, each one measured rather than assumed:

1. **Crop to the ink bounding box.** Worth ~48 points by itself: nearest
   centroid on the same images without the crop scores 32%, and 80% with it.
   Until the frame is gone, a character written high and the same character
   written low are as different as two different characters.

2. **Resize to fit, preserving aspect ratio.** Squashing the bounding box to a
   square makes a vertical stroke and a horizontal stroke the same shape,
   which collapses `十` onto `一`.

3. **Move the centre of mass to the canvas centre**, the way MNIST is prepared.

The resampling is a plain area average, so it is short enough to reproduce
exactly in JavaScript once the model moves to a web frontend. numpy only.
"""

import numpy as np

INK_EPS = 0.02  # below this is antialiasing noise / background


def _area_weights(n_in, n_out):
    """(n_out, n_in) matrix of fractional pixel overlap. Exact area average."""
    edges_in = np.arange(n_in + 1, dtype=np.float64)
    edges_out = np.linspace(0.0, n_in, n_out + 1)
    w = np.zeros((n_out, n_in))
    for i in range(n_out):
        lo, hi = edges_out[i], edges_out[i + 1]
        span = hi - lo
        w[i] = np.clip(
            np.minimum(edges_in[1:], hi) - np.maximum(edges_in[:-1], lo), 0.0, None
        ) / span
    return w


def _resize(img, out_h, out_w):
    """Separable area-average resize. Accepts (H, W) or a stack of images."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        return np.stack([_resize(im, out_h, out_w) for im in img])
    if img.shape == (out_h, out_w):
        return img.copy()
    return _area_weights(img.shape[0], out_h) @ img @ _area_weights(img.shape[1], out_w).T


def normalize(ink, out=20, pad=1):
    """Crop to ink, preserve aspect ratio, centre by mass, resample to (out, out).

    Returns (grid, ok). `ok` is False when there was no ink to normalize: a
    silently blank grid with a correct label attached is the defect this
    signature exists to make impossible.
    """
    ink = np.clip(np.asarray(ink, dtype=np.float64), 0.0, 1.0)
    ys, xs = np.nonzero(ink > INK_EPS)
    if ys.size == 0:
        return np.zeros((out, out), dtype=np.float32), False

    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    avail = out - 2 * pad
    h, w = crop.shape
    scale = avail / max(h, w)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    resized = _resize(crop, nh, nw)

    canvas = np.zeros((out, out), dtype=np.float64)
    y0 = (out - nh) // 2
    x0 = (out - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized

    total = canvas.sum()
    if total > 0:
        gy = float((np.arange(out)[:, None] * canvas).sum() / total)
        gx = float((np.arange(out)[None, :] * canvas).sum() / total)
        dy = int(round((out - 1) / 2.0 - gy))
        dx = int(round((out - 1) / 2.0 - gx))
        canvas = np.roll(canvas, (dy, dx), axis=(0, 1))

    return np.clip(canvas, 0.0, 1.0).astype(np.float32), True
