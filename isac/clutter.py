"""Time-domain clutter cancellation (Extensive Cancellation Algorithm, ECA).

Projects the surveillance signal onto delayed copies of the reference and
subtracts the result, removing the direct path and every static echo up to
``max_delay``. Unlike the per-subcarrier mean in ``processing``, it also
removes the inter-symbol interference of clutter whose delay exceeds the
cyclic prefix, the main limiter of OFDM radar near mountains and high-rises.
Needs the full transmitted signal, so it applies to the integrated/TX-tap
and two-channel modes, not to CRS-only passive reception.

The correlations and the cancellation filter are computed block-wise
(batched overlap-save FFTs of a few x n_taps samples) rather than with one
FFT over the whole CPI: same result, a fraction of the work and memory, and
it maps directly onto batched cuFFT when the inputs are CuPy arrays.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_toeplitz

from .backend import array_module, fft_module, frames, is_gpu, next_pow2


def _solve_toeplitz(col, b, xp):
    """Solve T w = b, T Hermitian Toeplitz with first column ``col``."""
    if xp is np:
        return solve_toeplitz((col, np.conj(col)), b)
    i = xp.arange(len(col))
    d = i[:, None] - i[None, :]
    c = col[xp.abs(d)]
    return xp.linalg.solve(xp.where(d >= 0, c, xp.conj(c)), b)


def eca(ref, surv, n_taps: int, n_neg: int = 4, diag_load: float = 1e-6,
        block: int | None = None):
    """ref, surv: time-aligned (direct path near lag 0) equal-length arrays.
    Cancels delays -n_neg .. n_taps-n_neg-1 samples over the whole buffer
    (one batch = notch width ~ 1/duration around zero Doppler).
    numpy in -> numpy out, CuPy in -> CuPy out. ``block``: FFT length of the
    overlap-save blocks (power of two > n_taps; default ~8 x n_taps)."""
    xp = array_module(ref, surv)
    ref, surv = xp.asarray(ref), xp.asarray(surv)
    fft = fft_module(xp)
    n = min(len(ref), len(surv))
    K = int(n_taps)
    x = ref[:n].astype(xp.complex128)
    y = surv[:n].astype(xp.complex128)
    nb = block or max(next_pow2(8 * K), 1 << 14)
    if nb <= K:
        raise ValueError("block must exceed n_taps")
    per_chunk = max(1, (1 << (23 if is_gpu(xp) else 20)) // nb)   # frames per batched FFT

    # r(k) = sum_m x[m+k] x*[m],  c(d) = sum_m y[m+d] x*[m]   (k, d + n_neg = 0..K-1)
    B = nb - K
    n_blk = -(-n // B)
    s_r = xp.zeros(nb, xp.complex128)
    s_c = xp.zeros(nb, xp.complex128)
    for b0 in range(0, n_blk, per_chunk):
        m = min(per_chunk, n_blk - b0)
        fa = frames(xp, x, b0 * B, B, m, B + K, nb)
        fb = fa.copy()
        fb[:, B:] = 0
        Xb = xp.conj(fft.fft(fb, axis=1))
        s_r += xp.einsum("ij,ij->j", fft.fft(fa, axis=1), Xb)
        fy = frames(xp, y, b0 * B - n_neg, B, m, B + K, nb)
        s_c += xp.einsum("ij,ij->j", fft.fft(fy, axis=1), Xb)
    r = fft.ifft(s_r)[:K]
    b = fft.ifft(s_c)[:K]
    col = r.copy()
    col[0] *= 1 + diag_load
    w = _solve_toeplitz(col, b, xp)

    # z[i] = sum_j w[j] x[i + n_neg - j]   (overlap-save)
    W = fft.fft(w, n=nb)
    B = nb - K + 1
    n_blk = -(-n // B)
    z = xp.empty(n_blk * B, xp.complex128)
    for b0 in range(0, n_blk, per_chunk):
        m = min(per_chunk, n_blk - b0)
        f = frames(xp, x, b0 * B + n_neg - (K - 1), B, m, nb, nb)
        z[b0 * B:(b0 + m) * B] = fft.ifft(fft.fft(f, axis=1) * W, axis=1)[:, K - 1:].reshape(-1)
    out = surv.copy()
    out[:n] = (y - z[:n]).astype(surv.dtype)
    return out
