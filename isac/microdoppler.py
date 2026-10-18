"""Micro-Doppler analysis: is this detection a multirotor drone?

Spinning rotor blades add weak, wide Doppler sidebands (hundreds of Hz to a
few kHz at 3.5 GHz) around the body line; a bird's wing beat only modulates
within ~±100 Hz of it. Seeing the blades needs a high slow-time sampling
rate, which is why this is a 5G (or 4G) *full-grid* feature:

    integrated 5G, 30 kHz SCS : ~28 000 symbols/s -> ±14 kHz unambiguous  ✓
    passive LTE CRS           :  ~4 000 samples/s -> rotor lines alias
    passive 5G SSB            :      50 samples/s -> no

Per detection, on the clutter-removed slow-time signal of its range bin:

1. fit and subtract the body line (sinusoid at the detected Doppler), so the
   body's window/gap sidelobes cannot masquerade as rotor energy;
2. measure residual energy in the body guard and in the rotor band;
3. compare with the same measurement on target-free range bins of the same
   CPI (robust median/MAD), giving a z-score for "extra sideband energy";
4. turn it into a log-likelihood ratio for drone vs not-drone (Gaussian
   mean-shift test). Negative evidence ("bird") only accrues when a
   weak-bladed drone would have been visible; the tracker sums the evidence
   over receivers and CPIs, because one CPI is rarely conclusive.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .processing import RDMap, SensingConfig


@dataclass
class MicroDoppler:
    body_doppler_hz: float
    body_snr_db: float          # body line vs per-bin noise of the reference bins
    sideband_ratio_db: float    # excess rotor-band energy relative to the body line
    sideband_z: float           # significance of the excess rotor-band energy
    expected_z: float           # z a drone with md_blade_db blades would reach here
    spread_hz: float            # 90 % extent of the excess sideband energy
    llr: float                  # log-likelihood ratio, >0 drone, <0 bird / no rotor
    label: str                  # "drone", "bird" or "unknown"

    def to_dict(self):
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _hann(x):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.clip(x, 0, 1))


def _spectra(rows: np.ndarray, t: np.ndarray, f: np.ndarray) -> np.ndarray:
    """|NUDFT|^2 of each row at frequencies f (Hann window over the CPI)."""
    T = max(t[-1] - t[0], 1e-9)
    w = _hann((t - t[0]) / T)
    E = (w[None, :] * np.exp(-2j * np.pi * f[:, None] * t[None, :])).astype(np.complex64)
    return np.abs(rows.astype(np.complex64) @ E.T) ** 2 / np.sum(w ** 2)


def _remove_body(x: np.ndarray, t: np.ndarray, fb: float, T: float) -> tuple[np.ndarray, float]:
    """Least-squares fit of the body line around fb (± 1 bin), subtracted."""
    best = (None, -1.0, fb)
    for f in fb + np.linspace(-0.5, 0.5, 11) / T:
        e = np.exp(2j * np.pi * f * t)
        a = np.vdot(e, x) / len(t)
        p = abs(a) ** 2
        if p > best[1]:
            best = (a * e, p, f)
    return x - best[0], best[2]


def analyze(rd: RDMap, excess_range_m: float, doppler_hz: float, cfg: SensingConfig,
            others: list[tuple[float, float]] | None = None) -> MicroDoppler | None:
    """``others``: (excess range, Doppler) of the other detections in this CPI.
    Their body lines are removed when they share nearby range bins, so a
    neighbouring target can never pass for rotor energy."""
    others = list(others or [])
    if rd.slow is None or rd.t_slow is None or rd.slow.shape[1] < 64:
        return None
    t = rd.t_slow.astype(np.float64)
    T = max(t[-1], 1e-9)
    prf = (len(t) - 1) / T
    lo, hi = cfg.md_band_hz
    hi = min(hi, 0.45 * prf - abs(doppler_hz))
    if hi <= lo:
        return None                                  # slow-time rate too low (e.g. SSB)
    rng_ax = rd.excess_range_m
    i0 = int(np.argmin(np.abs(rng_ax - excess_range_m)))
    cand = [i for i in (i0 - 1, i0, i0 + 1) if 0 <= i < len(rng_ax)]
    f_body = np.array([doppler_hz])
    i_t = max(cand, key=lambda i: float(_spectra(rd.slow[i:i + 1], t, f_body)[0, 0]))

    # reference rows: same CPI, away from every detection
    dr = rng_ax[1] - rng_ax[0]
    busy = [excess_range_m] + [o[0] for o in others]
    ref = [i for i in range(len(rng_ax))
           if all(abs(rng_ax[i] - b) > 6 * dr for b in busy) and rng_ax[i] > cfg.min_range_m]
    if len(ref) < 8:
        return None
    ref = ref[:: max(1, len(ref) // 24)][:24]

    df = 0.5 / T
    f = doppler_hz + np.arange(-hi, hi + df, df)
    d = np.abs(f - doppler_hz)
    m_body = d <= cfg.md_body_hz
    m_side = (d >= lo) & (d <= hi)

    x_full = rd.slow[i_t].astype(np.complex128)
    S_full = _spectra(x_full[None, :], t, f)[0]
    x_res, fb = _remove_body(x_full, t, doppler_hz, T)
    for o_rng, o_dop in others:
        if abs(o_rng - rng_ax[i_t]) <= 4 * dr and abs(o_dop - doppler_hz) > cfg.md_body_hz:
            x_res, _ = _remove_body(x_res, t, o_dop, T)
    S_t = _spectra(x_res[None, :], t, f)[0]
    S_ref = _spectra(rd.slow[ref], t, f)

    noise_bin = float(np.median(S_ref[:, m_side]))
    e_side_ref = S_ref[:, m_side].sum(axis=1)
    med = float(np.median(e_side_ref))
    mad = float(np.median(np.abs(e_side_ref - med))) * 1.4826 + 1e-30
    e_side = float(S_t[m_side].sum())
    excess = max(e_side - med, 0.0)
    z = (e_side - med) / mad

    body = float(S_full[m_body].max())
    body_snr_db = 10 * np.log10(max(body, 1e-30) / max(noise_bin, 1e-30))
    # body energy in the same units as the band sums (the Hann main lobe spans ~2/T)
    body_energy = max(float(S_full[m_body].sum()) - noise_bin * m_body.sum(), 1e-30)
    ratio_db = 10 * np.log10(max(excess, 1e-30) / body_energy)
    expected_z = body_energy * 10 ** (cfg.md_blade_db / 10) / mad

    spread = 0.0
    if excess > 0:
        ex = np.clip(S_t - noise_bin, 0, None) * m_side
        order = np.argsort(d)
        c = np.cumsum(ex[order])
        if c[-1] > 0:
            spread = float(d[order][np.searchsorted(c, 0.9 * c[-1])])

    # Gaussian mean-shift test: z ~ N(0,1) without rotors, ~ N(mu,1) with blades
    # at least md_blade_db strong. Very large z is drone evidence even when mu is
    # small (blades stronger than assumed). Clipped: one CPI never decides alone.
    mu = max(expected_z, 0.0)
    llr = float(np.clip(mu * z - mu * mu / 2, -2.0, 4.0))
    if z >= 5.0:
        llr = max(llr, min(1.0 + z / 4.0, 4.0))
    label = "drone" if llr >= 2.0 else ("bird" if llr <= -1.0 else "unknown")
    return MicroDoppler(float(fb), float(body_snr_db), float(ratio_db), float(z), float(expected_z),
                        spread, float(llr), label)


def annotate(rd: RDMap, detections: list, cfg: SensingConfig) -> None:
    """Attach micro-Doppler features and a drone log-likelihood to detections."""
    if not cfg.micro_doppler or rd.slow is None:
        return
    rd_pairs = [(d.excess_range_m, d.doppler_hz) for d in detections]
    for k, d in enumerate(detections):
        md = analyze(rd, d.excess_range_m, d.doppler_hz, cfg, rd_pairs[:k] + rd_pairs[k + 1:])
        if md is not None:
            d.md = md.to_dict()
            d.llr_drone = md.llr


def spectrogram(rd: RDMap, excess_range_m: float, win: int = 256, hop: int = 32,
                f_max: float = 3500.0, remove_body_hz: float | None = None):
    """Short-time Doppler spectrum of one range bin (for plots).
    ``remove_body_hz``: subtract the body line at this Doppler first, so the
    weak micro-motion becomes visible. Returns (t_centres, f_axis, power[f, t])."""
    t = rd.t_slow
    i = int(np.argmin(np.abs(rd.excess_range_m - excess_range_m)))
    x = rd.slow[i].astype(np.complex128)
    if remove_body_hz is not None:
        x, _ = _remove_body(x, t.astype(np.float64), remove_body_hz, max(t[-1], 1e-9))
    dt = float(np.median(np.diff(t)))
    nfft = 1024
    w = np.hanning(win)
    cols, tc = [], []
    for s in range(0, len(x) - win, hop):
        X = np.fft.fftshift(np.fft.fft(x[s:s + win] * w, nfft))
        cols.append(np.abs(X) ** 2)
        tc.append(t[s + win // 2])
    f = np.fft.fftshift(np.fft.fftfreq(nfft, dt))
    S = np.array(cols).T
    keep = np.abs(f) <= f_max
    return np.array(tc), f[keep], S[keep]
