"""Sensing nodes (one per Tx/Rx pair) and the fusion centre.

  SDR / RU samples ──► SensingNode ──► detections ──► FusionCenter ──► tracks
                      (sync, OFDM demod,          (multistatic fix,
                       reference, RD map, CFAR)    Kalman tracking)
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import fftconvolve

from .backend import get_xp, phasor, to_numpy
from .cfar import Detection, detect
from .clutter import eca
from .localize import MultistaticLocator, Pair
from .microdoppler import annotate
from .numerology import C, Numerology
from .ofdm import demodulate, symbols_in_buffer
from .processing import RDMap, SensingConfig, combine, range_doppler
from .reference import KnownGridReference, LteCrsReference
from .sync import SyncResult, acquire
from .tracker import Tracker


@dataclass
class CpiResult:
    pair_id: str
    t: float
    rd: RDMap
    detections: list[Detection]
    info: dict


def symbols_per_cpi(num: Numerology, cpi_s: float) -> int:
    return int(round(cpi_s * 1e3 * 14 * (2 ** num.mu)))


def cpi_samples(num: Numerology, n_sym: int, l0: int) -> int:
    """Samples spanned by symbols l0..l0+n_sym-1, from the CP start of l0."""
    return int(num.symbol_starts(n_sym, l0)[-1]) + int(num.cp_len(l0 + n_sym - 1)) + num.nfft


class LtePassiveNode:
    """Single-channel passive LTE receiver using the CRS of one eNB/cell.
    ``backend``: "numpy", "cupy" or "auto" (see ``isac.backend``).
    Detection only: CRS gives ~4 000 slow-time samples/s, too few for rotor
    micro-Doppler (use the integrated 5G/4G mode for drone-vs-bird)."""

    def __init__(self, pair_id: str, num: Numerology, cfg: SensingConfig,
                 n_id: int | None = None, ports=(0,), cpi_s: float = 0.05,
                 backend: str | None = None):
        self.pair_id, self.num, self.cfg = pair_id, num, replace(cfg, micro_doppler=False)
        self.n_id, self.ports, self.cpi_s = n_id, ports, cpi_s
        self.xp = get_xp(backend)
        self.last_sync: SyncResult | None = None
        self._ref_cache: dict = {}

    def acquire(self, x) -> SyncResult:
        s = acquire(self.xp.asarray(x), self.num, self.n_id)
        if self.n_id is None and s.pci_confidence_db > 6:
            self.n_id = s.n_id                     # lock the cell after first acquisition
        self.last_sync = s
        return s

    def process(self, x, t0: float = 0.0, max_cpis: int | None = None) -> list[CpiResult]:
        num = self.num
        x = self.xp.asarray(x)
        s = self.acquire(x)
        n_tot = symbols_in_buffer(num, len(x), s.start + 1, s.l0)  # +1: room for backoff
        n_cpi = symbols_per_cpi(num, self.cpi_s)
        starts = num.symbol_starts(max(n_tot, 1), s.l0)
        out = []
        for c, off in enumerate(range(0, n_tot - n_cpi // 2, n_cpi)):
            if max_cpis is not None and c >= max_cpis:
                break
            n_sym = min(n_cpi, n_tot - off)
            st = s.start + int(starts[off])
            l0 = s.l0 + off
            seg = x[st:st + cpi_samples(num, n_sym, l0)]
            out.append(self.process_cpi(seg, n_sym, l0, s, n0=st, t0=t0))
        return out

    def _reference(self, n_id: int, port: int, n_sym: int, l0: int):
        """CRS grid on the processing device. The CRS repeats every radio
        frame, so grids are cached per (symbol-in-frame, length)."""
        key = (n_id, port, l0 % self.num.symbols_per_frame, n_sym)
        if key not in self._ref_cache:
            if len(self._ref_cache) >= 16:
                self._ref_cache.pop(next(iter(self._ref_cache)))
            X, valid = LteCrsReference(self.num, n_id, port).grid(n_sym, l0)
            self._ref_cache[key] = (self.xp.asarray(X), self.xp.asarray(valid))
        return self._ref_cache[key]

    def process_cpi(self, seg, n_sym: int, l0: int, sync: SyncResult,
                    n0: int = 0, t0: float = 0.0) -> CpiResult:
        """One CPI. ``seg``: raw samples from the CP start of frame symbol
        ``l0``; ``n0``: index of seg[0] in the stream whose sample 0 is at
        time ``t0`` (keeps the CFO correction phase-continuous)."""
        num, xp = self.num, self.xp
        seg = xp.asarray(seg)
        xc = seg * phasor(xp, -sync.cfo_hz / num.fs, n0, len(seg))
        Y = demodulate(xc, num, n_sym, l0=l0, start=0)
        times = num.symbol_times(n_sym, l0) + n0 / num.fs + t0
        maps = []
        for port in self.ports:
            X, valid = self._reference(sync.n_id, port, n_sym, l0)
            maps.append(range_doppler(Y, X, valid, times, num, self.cfg))
        rd = combine(maps)
        tc = float(times[0])
        return CpiResult(self.pair_id, tc, rd, detect(rd, self.cfg, self.pair_id, tc),
                         {"n_id": sync.n_id, "cfo_hz": sync.cfo_hz, "pss_snr_db": sync.pss_snr_db,
                          "pci_confidence_db": sync.pci_confidence_db})


def estimate_lag(tx, rx, max_lag: int, n: int = 1 << 16) -> int:
    """Integer lag of the strongest Tx->Rx path (direct path) by cross-correlation."""
    n = min(n, len(tx) - max_lag, len(rx) - max_lag)
    tx, rx = to_numpy(tx[:n]), to_numpy(rx[: n + max_lag])
    c = fftconvolve(rx, np.conj(tx[::-1]), mode="valid")
    return int(np.argmax(np.abs(c)))


class TxTapNode:
    """Network-integrated ISAC (or two-channel passive radar).

    ``tx`` is the transmitted baseband (tapped at the DU / RU / fronthaul or
    a high-SNR reference antenna), ``rx`` the sensing receiver, both on a
    common time base (GNSS/PTP). Every RE is known -> maximum processing gain.
    ``backend``: "numpy", "cupy" or "auto" (see ``isac.backend``).
    """

    n_neg = 4

    def __init__(self, pair_id: str, num: Numerology, cfg: SensingConfig, cpi_s: float = 0.05,
                 max_lag_s: float = 50e-6, use_eca: bool = True, backend: str | None = None):
        self.pair_id, self.num, self.cfg, self.cpi_s = pair_id, num, cfg, cpi_s
        self.max_lag = int(max_lag_s * num.fs)
        self.use_eca = use_eca
        self.xp = get_xp(backend)

    def config_for_lag(self, lag: int):
        """(SensingConfig, ECA taps) for a measured Tx->Rx lag."""
        num, cfg = self.num, self.cfg
        if self.use_eca:
            # ECA removes the direct path, so ranges must be referenced to the
            # Tx/Rx clock; fall back to the measured lag if the baseline is unknown.
            cfg = replace(cfg, cpe_correction=False)
            if cfg.range_reference != "absolute":
                cfg = replace(cfg, range_reference="absolute", baseline_m=lag / num.fs * C)
        n_taps = int(np.ceil(cfg.max_range_m / C * num.fs)) + self.n_neg + 8
        return cfg, n_taps

    def process(self, tx, rx, start: int = 0, l0: int = 0,
                t0: float = 0.0, max_cpis: int | None = None) -> list[CpiResult]:
        num, xp = self.num, self.xp
        lag = estimate_lag(tx[start:], rx[start:], self.max_lag)
        tx, rx = xp.asarray(tx), xp.asarray(rx)
        n_tot = symbols_in_buffer(num, len(rx) - lag - 1, start, l0)
        n_cpi = symbols_per_cpi(num, self.cpi_s)
        starts = num.symbol_starts(max(n_tot, 1), l0)
        out = []
        for c, off in enumerate(range(0, n_tot - n_cpi // 2, n_cpi)):
            if max_cpis is not None and c >= max_cpis:
                break
            n_sym = min(n_cpi, n_tot - off)
            st = start + int(starts[off])
            seg = cpi_samples(num, n_sym, l0 + off)
            out.append(self.process_cpi(tx[st:st + seg], rx[st + lag:st + lag + seg], n_sym,
                                        l0 + off, lag, t_rx=t0 + (st + lag) / num.fs))
        return out

    def process_cpi(self, xs, ys, n_sym: int, l0: int, lag: int, t_rx: float = 0.0) -> CpiResult:
        """One CPI. ``xs``: Tx samples from the CP start of symbol ``l0``;
        ``ys``: Rx samples ``lag`` later; ``t_rx``: time of ys[0]."""
        num, xp = self.num, self.xp
        cfg, n_taps = self.config_for_lag(lag)
        xs, ys = xp.asarray(xs), xp.asarray(ys)
        if self.use_eca:
            ys = eca(xs, ys, n_taps, self.n_neg)
        X = demodulate(xs, num, n_sym, l0=l0, start=0)
        Y = demodulate(ys, num, n_sym, l0=l0, start=0)
        times = num.symbol_times(n_sym, l0) + t_rx
        Xr, valid = KnownGridReference(X).grid(n_sym)
        rd = range_doppler(Y, Xr, valid, times, num, cfg, timing_offset_s=lag / num.fs)
        tc = float(times[0])
        dets = detect(rd, cfg, self.pair_id, tc)
        annotate(rd, dets, cfg)                       # rotor micro-Doppler -> drone evidence
        return CpiResult(self.pair_id, tc, rd, dets, {"lag_samples": lag, "lag_m": lag / num.fs * C})


def process_grids(pair_id: str, Y: np.ndarray, X: np.ndarray, times: np.ndarray,
                  num: Numerology, cfg: SensingConfig) -> CpiResult:
    """Entry point when frequency-domain grids are available directly, e.g. an
    O-RAN 7.2x fronthaul tap (U-plane IQ per PRB) or a gNB/dApp hook."""
    Xr, valid = KnownGridReference(X).grid(X.shape[1])
    rd = range_doppler(Y, Xr, valid, times, num, cfg)
    dets = detect(rd, cfg, pair_id, float(times[0]))
    annotate(rd, dets, cfg)
    return CpiResult(pair_id, float(times[0]), rd, dets, {})


class FusionCenter:
    def __init__(self, pairs: list[Pair], area, origin=None, locator_kw=None, tracker_kw=None):
        self.locator = MultistaticLocator(pairs, area, **(locator_kw or {}))
        self.tracker = Tracker(**(tracker_kw or {}))
        self.origin = origin

    def step(self, detections: list[Detection], t: float):
        fixes = self.locator.locate(detections)
        tracks = self.tracker.update(fixes, t)
        return fixes, tracks


def config_with(cfg: SensingConfig, **kw) -> SensingConfig:
    return replace(cfg, **kw)
