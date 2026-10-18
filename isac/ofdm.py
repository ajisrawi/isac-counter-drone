"""CP-OFDM modulation / demodulation on a resource grid (n_sc x n_sym)."""
from __future__ import annotations

import numpy as np

from .backend import array_module, fft_module
from .numerology import Numerology


def modulate(grid: np.ndarray, num: Numerology, l0: int = 0) -> np.ndarray:
    """Resource grid -> complex baseband samples. Unitary FFT scaling, so a
    resource element of power 1 carries energy 1."""
    n_sc, n_sym = grid.shape
    assert n_sc == num.n_sc
    freq = np.zeros((num.nfft, n_sym), dtype=np.complex64)
    freq[num.sc_bins, :] = grid
    td = np.fft.ifft(freq, axis=0) * np.sqrt(num.nfft)
    cps = num.cp_len(np.arange(l0, l0 + n_sym))
    out = np.empty(int(np.sum(cps)) + n_sym * num.nfft, dtype=np.complex64)
    pos = 0
    for l in range(n_sym):
        cp = int(cps[l])
        out[pos:pos + cp] = td[-cp:, l]
        out[pos + cp:pos + cp + num.nfft] = td[:, l]
        pos += cp + num.nfft
    return out


def demodulate(x, num: Numerology, n_sym: int, l0: int = 0,
               start: int = 0, backoff: int | None = None):
    """Samples -> resource grid (n_sc, n_sym), complex64.

    start   : sample index of the CP start of symbol l0 in ``x``.
    backoff : FFT window advance into the CP (samples). Makes the receiver
              tolerant to paths arriving slightly *before* the timing
              reference. The resulting linear phase is removed, so the grid is
              as if the window started exactly at the end of the CP.
    Runs on the GPU when ``x`` is a CuPy array (and returns a CuPy array).
    """
    xp = array_module(x)
    fft = fft_module(xp)
    if backoff is None:
        backoff = int(num.cp_len(1)) // 4
    starts = start + num.symbol_starts(n_sym, l0)
    cps = num.cp_len(np.arange(l0, l0 + n_sym))
    win0 = starts + cps - backoff
    if win0[-1] + num.nfft > len(x) or win0[0] < 0:
        raise ValueError("buffer too short for requested symbols")
    # Symbols P apart (P per 0.5 ms) are exactly one half-subframe apart, so
    # each CP class is a strided view of x: no per-sample index matrix.
    x = xp.ascontiguousarray(x)
    P = num.symbols_per_half_subframe
    hop = int(num.symbol_starts(P + 1, 0)[-1])
    st = x.strides[0]
    win = xp.empty((n_sym, num.nfft), dtype=x.dtype)
    for p in range(min(P, n_sym)):
        cnt = len(range(p, n_sym, P))
        win[p::P] = xp.lib.stride_tricks.as_strided(
            x[int(win0[p]):], shape=(cnt, num.nfft), strides=(hop * st, st))
    freq = fft.fft(win, axis=1)
    q = num.sc_freq_index
    corr = np.exp(2j * np.pi * q * backoff / num.nfft) / np.sqrt(num.nfft)
    grid = freq[:, xp.asarray(num.sc_bins)] * xp.asarray(corr.astype(np.complex64))[None, :]
    return xp.ascontiguousarray(grid.T).astype(xp.complex64, copy=False)


def symbols_in_buffer(num: Numerology, n_samples: int, start: int, l0: int = 0) -> int:
    """How many complete OFDM symbols fit into a buffer from ``start``."""
    n = 0
    pos = start
    while True:
        need = int(num.cp_len(l0 + n)) + num.nfft
        if pos + need > n_samples:
            return n
        pos += need
        n += 1
