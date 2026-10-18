"""Passive LTE acquisition: PSS timing, CFO, half-frame and PCI search.

The receiver does not decode anything; it only needs symbol/frame timing and
the cell identity so the CRS can be regenerated locally.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import lte
from .backend import array_module, fft_module, frames, is_gpu, next_pow2, to_numpy
from .numerology import Numerology
from .ofdm import demodulate


@dataclass
class SyncResult:
    n_id: int
    start: int          # sample index of a frame-aligned symbol boundary
    l0: int             # frame symbol index of the symbol starting at `start`
    cfo_hz: float
    pss_snr_db: float
    pci_confidence_db: float


def pss_template(num: Numerology, n_id2: int) -> np.ndarray:
    from .sequences import lte_pss
    buf = np.zeros(num.nfft, dtype=np.complex64)
    buf[num.sc_bins[lte.pss_k(num.n_rb)]] = lte_pss(n_id2)
    return (np.fft.ifft(buf) * np.sqrt(num.nfft)).astype(np.complex64)


def xcorr_power(x, templates, block: int | None = None):
    """|sum_m x[i+m] conj(t[m])|^2 for i = 0..len(x)-len(t), one row per
    template (same as fftconvolve(x, conj(t[::-1]), "valid")), by batched
    overlap-save FFTs that share the transform of x. numpy or CuPy."""
    xp = array_module(x)
    fft = fft_module(xp)
    x = xp.asarray(x).astype(xp.complex64, copy=False)
    L = max(len(t) for t in templates)
    n_out = len(x) - L + 1
    if n_out < 1:
        raise ValueError("buffer shorter than template")
    nb = block or max(next_pow2(4 * L), 1 << 12)
    B = nb - L + 1
    n_blk = -(-n_out // B)
    T = xp.conj(fft.fft(xp.asarray(np.stack([np.pad(t, (0, L - len(t))) for t in templates])
                                   .astype(np.complex64)), n=nb, axis=1))
    out = xp.empty((len(templates), n_blk * B), dtype=xp.float32)
    per_chunk = max(1, (1 << (23 if is_gpu(xp) else 20)) // nb)
    for b0 in range(0, n_blk, per_chunk):
        m = min(per_chunk, n_blk - b0)
        F = fft.fft(frames(xp, x, b0 * B, B, m, nb, nb), axis=1)
        for k in range(len(templates)):
            c = fft.ifft(F * T[k][None, :], axis=1)[:, :B]
            out[k, b0 * B:(b0 + m) * B] = (c.real ** 2 + c.imag ** 2).reshape(-1)
    return out[:, :n_out]


def find_pss(x, num: Numerology):
    """Fold PSS correlation power over 5 ms half-frames.
    Returns (n_id2, position in half-frame of the PSS FFT-window start, snr_db)."""
    L = num.samples_per_frame // 2
    p_all = xcorr_power(x, [pss_template(num, n_id2) for n_id2 in range(3)])
    n_half = p_all.shape[1] // L
    if n_half == 0:
        raise ValueError("need at least 5 ms of samples")
    folded = to_numpy(p_all[:, : n_half * L].reshape(3, n_half, L).sum(axis=1))
    best = None
    for n_id2 in range(3):
        f = folded[n_id2]
        i = int(np.argmax(f))
        snr = 10 * np.log10(f[i] / np.median(f))
        if best is None or snr > best[2]:
            best = (n_id2, i, snr)
    return best


def estimate_cfo(x, num: Numerology, start: int, max_sym: int = 280) -> float:
    """Fractional CFO from cyclic-prefix correlation (|cfo| < scs/2)."""
    xp = array_module(x)
    cps = num.cp_len(np.arange(max_sym)).astype(np.int64)
    pos = start + num.symbol_starts(max_sym, 0)
    keep = pos + cps + num.nfft <= len(x)
    if not keep.any():
        return 0.0
    a0 = (pos + cps // 4)[keep]                 # skip the ISI-affected CP head
    seg = (cps - cps // 4)[keep]
    ends = np.cumsum(seg)
    idx = np.arange(ends[-1]) + np.repeat(a0 - (ends - seg), seg)
    idx = xp.asarray(idx)
    z = complex(xp.vdot(x[idx], x[idx + num.nfft]))
    return float(np.angle(z) * num.scs_hz / (2 * np.pi))


def _pci_metric(Y: np.ndarray, num: Numerology, n_id: int, l0: int, chunk: int = 8) -> float:
    m = 0.0
    for j in range(Y.shape[1]):
        res = lte.crs_pilots(n_id, l0 + j, num.n_rb, 0)
        if res is None:
            continue
        k, xr = res
        z = Y[k, j] * np.conj(xr)
        n = (len(z) // chunk) * chunk
        m += float(np.sum(np.abs(z[:n].reshape(-1, chunk).sum(axis=1)) ** 2))
    return m


def acquire(x: np.ndarray, num: Numerology, n_id: int | None = None) -> SyncResult:
    """Full acquisition on a buffer of >= ~11 ms. If ``n_id`` is known only the
    half-frame ambiguity is resolved."""
    n_id2, p, snr = find_pss(x, num)
    L = num.samples_per_frame // 2
    pss_sym = lte.pss_symbols()[0]
    # CP start of the half-frame that contains this PSS
    b = p - int(num.cp_len(pss_sym)) - num.frame_symbol_start(pss_sym)
    b %= L
    cfo = estimate_cfo(x, num, b)
    xp = array_module(x)
    seg = int(num.symbol_starts(15, 0)[-1])            # 14 symbols from b
    n = b + np.arange(seg)
    xc = xp.asarray(x[b:b + seg]) * xp.asarray(np.exp(-2j * np.pi * cfo * n / num.fs).astype(np.complex64))
    Y = to_numpy(demodulate(xc, num, 14, l0=0, start=0))  # PCI search is tiny: host

    if n_id is not None:
        cand = [n_id]
        if n_id % 3 != n_id2:
            raise ValueError(f"PSS says N_ID2={n_id2}, configured PCI {n_id} disagrees")
    else:
        cand = [3 * n1 + n_id2 for n1 in range(168)]
    scores = []
    for cid in cand:
        for l0 in (0, 70):
            scores.append((_pci_metric(Y, num, cid, l0), cid, l0))
    scores.sort(reverse=True)
    best = scores[0]
    rest = np.median([s[0] for s in scores[1:]]) if len(scores) > 2 else scores[1][0]
    conf = 10 * np.log10(best[0] / max(rest, 1e-30))
    return SyncResult(n_id=best[1], start=int(b), l0=best[2], cfo_hz=cfo,
                      pss_snr_db=float(snr), pci_confidence_db=float(conf))
