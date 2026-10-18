"""OFDM-radar processing: resource grid -> range-Doppler map.

Works for any reference (sparse pilots or full grid) because everything is
done per resource element:

1. channel estimate     H[k,l] = Y[k,l] / X[k,l] on known REs
2. common-phase-error   per-symbol phase referenced to the static channel
   (removes residual CFO / phase noise, makes the direct path zero-Doppler)
3. clutter removal      subtract the per-subcarrier mean over the CPI
   (cancels direct path and all static clutter, the equivalent of ECA)
4. fast time            zero-filled IFFT over subcarriers -> delay profile
5. slow time            non-uniform DFT over the true symbol times -> Doppler
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backend import array_module, fft_module, to_numpy
from .numerology import C, Numerology


@dataclass
class SensingConfig:
    max_range_m: float = 4000.0         # max bistatic excess range processed
    neg_range_m: float = 150.0          # margin before the direct path
    range_oversample: int = 1
    max_range_rate_mps: float = 80.0    # +- bistatic range-rate span
    doppler_oversample: float = 2.0
    cpe_correction: bool = True
    clutter_removal: bool = True
    window: bool = True
    cfar_pfa: float = 1e-6
    cfar_guard: tuple = (3, 5)          # (range, doppler) cells; Hann main lobe + 2x Doppler oversampling
    cfar_train: tuple = (8, 10)
    min_snr_db: float = 13.0
    notch_mps: float = 1.0              # zero-Doppler exclusion (residual clutter)
    min_range_m: float = 20.0           # ignore detections hugging the direct path
    max_detections: int = 32
    range_reference: str = "direct_path"  # or "absolute" (needs baseline_m)
    baseline_m: float = 0.0
    # micro-Doppler (full-grid 5G/4G modes; see isac.microdoppler)
    micro_doppler: bool = True          # keep slow-time range profiles for rotor analysis
    md_body_hz: float = 60.0            # +- guard around the body Doppler line
    md_band_hz: tuple = (150.0, 3000.0)  # rotor sideband band, relative to the body line
    md_blade_db: float = -20.0          # weakest blade return still expected (gates "bird" verdicts)


@dataclass
class RDMap:
    power: np.ndarray            # (n_range, n_doppler) linear power
    excess_range_m: np.ndarray   # bistatic excess range axis
    doppler_hz: np.ndarray
    range_rate_mps: np.ndarray   # bistatic range rate = -lambda * f_D
    tau_direct_s: float
    direct_power: float
    n_symbols: int
    wavelength: float = 0.0
    slow: np.ndarray | None = None     # (n_range, n_sym) complex range profiles, clutter-removed
    t_slow: np.ndarray | None = None   # (n_sym,) symbol times relative to the CPI start


def _hann(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(max(n, 1))
    return 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)


def _static_profile(Hbar, bins, M, n_lo, n_hi, xp, fft):
    """Delay profile of the CPI-mean channel (Hbar on subcarrier FFT bins)."""
    buf = xp.zeros(M, dtype=xp.complex128)
    buf[xp.mod(bins, M)] = Hbar
    prof = fft.ifft(buf)
    taps = xp.mod(xp.arange(n_lo, n_hi + 1), M)
    return prof, taps


def _parabolic(y_m, y_0, y_p) -> float:
    den = y_m - 2 * y_0 + y_p
    return 0.0 if den == 0 else 0.5 * (y_m - y_p) / den


def range_doppler(Y, X, valid, times: np.ndarray,
                  num: Numerology, cfg: SensingConfig, timing_offset_s: float = 0.0) -> RDMap:
    """Y, X, valid: (n_sc, n_sym); times: (n_sym,) seconds.
    timing_offset_s: how much later the Rx FFT window was placed than the Tx
    one (only used for cfg.range_reference == "absolute").
    Runs on the GPU when Y is a CuPy array (X / valid may be either); the
    returned RDMap is always numpy."""
    xp = array_module(Y)
    fft = fft_module(xp)
    Y, X, valid = xp.asarray(Y), xp.asarray(X), xp.asarray(valid)
    times = to_numpy(times)
    use = to_numpy(valid.any(axis=0))
    if not use.all():
        cols = xp.asarray(np.nonzero(use)[0])
        Y, X, valid, times = Y[:, cols], X[:, cols], valid[:, cols], times[use]
    n_sc, n_s = Y.shape
    if n_s < 2:
        raise ValueError("need at least two symbols with known REs")

    invalid = ~valid
    if xp is np:
        H0 = np.zeros(Y.shape, dtype=np.complex64)
        np.divide(Y, X, out=H0, where=valid)
    else:
        H0 = (Y / xp.where(valid, X, 1)).astype(xp.complex64)
        H0[invalid] = 0
    cnt = valid.sum(axis=1)
    inv_cnt = xp.where(cnt > 0, 1.0 / xp.maximum(cnt, 1), 0).astype(xp.float32)
    q = num.sc_freq_index
    scs = num.scs_hz
    cp = int(num.cp_len(1))

    # --- static channel model + common phase error ------------------------
    # H = H0 * ph[None, :]: per-symbol phase that aligns every symbol with the
    # truncated-delay-profile model of the CPI-mean channel.
    M_s = num.nfft
    n_lo, n_hi = -cp // 2, cp
    ph = xp.ones(n_s, dtype=xp.complex64)
    if cfg.cpe_correction:
        bins_s = xp.asarray(np.mod(q, M_s))
        for _ in range(3):
            Hbar = (H0 @ ph) * inv_cnt
            prof, taps = _static_profile(Hbar, bins_s, M_s, n_lo, n_hi, xp, fft)
            trunc = xp.zeros(M_s, dtype=xp.complex128)
            trunc[taps] = prof[taps]
            Hm = fft.fft(trunc)[bins_s]          # model on every subcarrier
            z = xp.conj(Hm).astype(xp.complex64) @ H0
            ph = xp.exp(-1j * xp.angle(z)).astype(xp.complex64)

    Hbar = (H0 @ ph) * inv_cnt

    # --- direct path delay (sub-sample) ------------------------------------
    zp = 8
    Mz = num.nfft * zp
    prof, taps = _static_profile(Hbar, xp.asarray(q), Mz, n_lo * zp, n_hi * zp, xp, fft)
    mag_d = xp.abs(prof[taps])
    i = int(xp.argmax(mag_d))
    mag = to_numpy(mag_d[max(i - 1, 0):i + 2])
    j = i - max(i - 1, 0)
    frac = _parabolic(*mag[[j - 1, j, j + 1]]) if 0 < i < len(mag_d) - 1 else 0.0
    tau_d = (n_lo * zp + i + frac) / (Mz * scs)
    direct_power = float(mag[j] ** 2)

    # --- clutter removal ----------------------------------------------------
    G = H0 * ph[None, :]
    if cfg.clutter_removal:
        G -= Hbar[:, None]
        G[invalid] = 0

    # --- fast time ------------------------------------------------------------
    if cfg.window:
        G *= xp.asarray(_hann(n_sc), dtype=xp.float32)[:, None]
    M = num.nfft * cfg.range_oversample
    dr = C / (M * scs)
    ref_tau = tau_d if cfg.range_reference == "direct_path" else cfg.baseline_m / C - timing_offset_s
    n0 = int(np.floor(ref_tau * M * scs)) - int(np.ceil(cfg.neg_range_m / dr))
    n_r = int(np.ceil((cfg.max_range_m + cfg.neg_range_m) / dr)) + 1
    n_r = min(n_r, M)
    buf = xp.zeros((M, n_s), dtype=xp.complex64)
    buf[xp.asarray(np.mod(q, M)), :] = G
    rows = xp.asarray(np.mod(n0 + np.arange(n_r), M))
    r = fft.ifft(buf, axis=0)[rows, :]               # (n_r, n_s)
    excess = (n0 + np.arange(n_r)) * dr - C * ref_tau

    # --- slow time (non-uniform DFT) ---------------------------------------
    t = times - times[0]
    T = max(t[-1], 1e-9)
    lam = num.wavelength
    f_max = cfg.max_range_rate_mps / lam
    n_d = int(np.ceil(2 * f_max * T * cfg.doppler_oversample)) | 1
    f = np.linspace(-f_max, f_max, n_d)
    wt = _hann_cont(t / T) if cfg.window else np.ones(n_s)
    td, fd = xp.asarray(t), xp.asarray(f)
    E = (xp.asarray(wt)[None, :] * xp.exp(-2j * np.pi * fd[:, None] * td[None, :])).astype(xp.complex64)
    rd = r @ E.T                                      # (n_r, n_d)
    slow = to_numpy(r).astype(np.complex64) if cfg.micro_doppler else None
    return RDMap(power=to_numpy(xp.abs(rd) ** 2), excess_range_m=excess, doppler_hz=f,
                 range_rate_mps=-lam * f, tau_direct_s=tau_d,
                 direct_power=direct_power, n_symbols=n_s, wavelength=lam,
                 slow=slow, t_slow=t if cfg.micro_doppler else None)


def _hann_cont(x: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.clip(x, 0, 1))


def combine(maps: list[RDMap]) -> RDMap:
    """Non-coherent sum of maps with identical axes (e.g. antenna ports)."""
    out = maps[0]
    for m in maps[1:]:
        out = RDMap(out.power + m.power, out.excess_range_m, out.doppler_hz,
                    out.range_rate_mps, out.tau_direct_s,
                    out.direct_power + m.direct_power, out.n_symbols + m.n_symbols,
                    out.wavelength)
    return out
