"""Physically-scaled time-domain simulator for bistatic/multistatic ISAC.

Link budget: Friis for the direct path, bistatic radar equation for targets
and static clutter, thermal noise kTB*NF over the full sample rate. Signals
are returned normalised to unit noise power. Each path gets its own
fractional delay (exact, FFT-based), carrier phase and Doppler shift.
Targets can carry micro-motion: ``kind="drone"`` adds spinning rotor blades
(each blade modelled as a line of point scatterers, so the familiar blade
"flashes" and HERM sidebands emerge from the geometry), ``kind="bird"`` adds
wing-beat modulation. Simplifications: no range migration within a CPI,
free-space propagation, isotropic Tx pattern.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import bistatic_rate
from .numerology import C


@dataclass
class Transmitter:
    tx_id: str
    pos: np.ndarray
    eirp_dbm: float = 60.0
    n_id: int = 0

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float)


@dataclass
class Receiver:
    rx_id: str
    pos: np.ndarray
    gain_dbi: float = 10.0
    nf_db: float = 6.0
    dpi_rejection_db: float = 20.0   # surveillance-antenna null toward the Tx
    cfo_hz: float = 0.0

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float)


@dataclass
class Target:
    pos0: np.ndarray
    vel: np.ndarray
    rcs_m2: float = 0.02             # small multirotor at 2-4 GHz: 0.01-0.1 m^2
    name: str = "uav"
    kind: str = "point"              # "point", "drone" (rotor micro-Doppler) or "bird" (wing beat)
    rotors: int = 4
    blades: int = 2
    blade_len_m: float = 0.12        # DJI-class 9-10" props
    arm_m: float = 0.17
    rpm: float = 6000.0              # hover ~5000-7000 rpm -> tip speed ~65-90 m/s
    blade_rcs_db: float = -15.0      # all blades together vs body; S/C-band literature: -15 ... -25 dB
    wingbeat_hz: float = 6.0         # pigeons/crows ~5-8 Hz, small birds up to ~15 Hz
    wing_amp_m: float = 0.12
    wing_rcs_db: float = -3.0
    seed: int = 0

    def __post_init__(self):
        self.pos0 = np.asarray(self.pos0, float)
        self.vel = np.asarray(self.vel, float)

    def pos(self, t: float) -> np.ndarray:
        return self.pos0 + self.vel * t


@dataclass
class Scatterer:
    pos: np.ndarray
    rcs_m2: float = 500.0            # buildings, masts, terrain patches

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float)


@dataclass
class Path:
    delay_s: float
    power_mw: float
    doppler_hz: float
    kind: str
    mod: object = None               # optional callable t -> complex modulation (replaces Doppler)


def paths(tx: Transmitter, rx: Receiver, fc: float, t: float,
          targets=(), scatterers=()) -> list[Path]:
    lam = C / fc
    L = np.linalg.norm(tx.pos - rx.pos)
    eirp = 10 ** (tx.eirp_dbm / 10)
    gr = 10 ** (rx.gain_dbi / 10)
    out = [Path(L / C, eirp * gr * (lam / (4 * np.pi * L)) ** 2 * 10 ** (-rx.dpi_rejection_db / 10),
                0.0, "direct")]
    k = eirp * gr * lam ** 2 / (4 * np.pi) ** 3
    for s in scatterers:
        rt, rr = np.linalg.norm(s.pos - tx.pos), np.linalg.norm(s.pos - rx.pos)
        out.append(Path((rt + rr) / C, k * s.rcs_m2 / (rt * rr) ** 2, 0.0, "clutter"))
    for tg in targets:
        p = tg.pos(t)
        rt, rr = np.linalg.norm(p - tx.pos), np.linalg.norm(p - rx.pos)
        rate = float(bistatic_rate(p, tg.vel, tx.pos, rx.pos))
        fd = -rate / lam
        tau, pw = (rt + rr) / C, k * tg.rcs_m2 / (rt * rr) ** 2
        b = (p - tx.pos) / rt + (p - rx.pos) / rr      # bistatic bisector: dR = b . displacement
        if tg.kind == "drone":
            out.append(Path(tau, pw, fd, tg.name))
            out.append(Path(tau, pw * 10 ** (tg.blade_rcs_db / 10), fd, tg.name + ":blades",
                            _rotor_mod(tg, b, lam, fd)))
        elif tg.kind == "bird":
            body, wings = _bird_mods(tg, b, lam, fd)
            out.append(Path(tau, pw, fd, tg.name, body))
            out.append(Path(tau, pw * 10 ** (tg.wing_rcs_db / 10), fd, tg.name + ":wings", wings))
        else:
            out.append(Path(tau, pw, fd, tg.name))
    return out


_MOD_FS = 50e3   # micro-motion is evaluated at 50 kHz and interpolated (band < ~5 kHz)


def _resample(tn, td, acc):
    return np.interp(tn, td, acc.real) + 1j * np.interp(tn, td, acc.imag)


def _rotor_mod(tg: Target, b, lam: float, fd: float):
    """Blade returns of a multirotor: unit mean power, includes the body Doppler."""
    rng = np.random.default_rng(tg.seed)
    rotors = []
    for k in range(tg.rotors):
        ang = 2 * np.pi * k / tg.rotors + np.pi / 4
        off = tg.arm_m * np.array([np.cos(ang), np.sin(ang), 0.0])
        om = 2 * np.pi * tg.rpm / 60 * (1 + 0.04 * rng.standard_normal()) * (1 if k % 2 == 0 else -1)
        rotors.append((off, om, rng.uniform(0, 2 * np.pi)))
    bh = np.hypot(b[0], b[1])
    n_pts = max(6, int(np.ceil(tg.blade_len_m / (lam / (4 * max(bh, 1e-3))))))
    rr = np.arange(1, n_pts + 1) / n_pts * tg.blade_len_m

    def mod(tn):
        td = np.arange(0, tn[-1] + 2 / _MOD_FS, 1 / _MOD_FS)
        acc = np.zeros(len(td), dtype=np.complex128)
        for off, om, ph0 in rotors:
            c0 = np.exp(-2j * np.pi / lam * (off @ b))
            for kb in range(tg.blades):
                a = om * td + ph0 + 2 * np.pi * kb / tg.blades
                proj = b[0] * np.cos(a) + b[1] * np.sin(a)
                acc += c0 * np.exp(-2j * np.pi / lam * np.outer(rr, proj)).sum(axis=0)
        acc /= np.sqrt(np.mean(np.abs(acc) ** 2))
        return _resample(tn, td, acc * np.exp(2j * np.pi * fd * td))
    return mod


def _bird_mods(tg: Target, b, lam: float, fd: float):
    """Bird body (wing-beat RCS modulation) and flapping wing tips."""
    rng = np.random.default_rng(tg.seed)
    ph = rng.uniform(0, 2 * np.pi)
    w = 2 * np.pi * tg.wingbeat_hz
    head = tg.vel / max(np.linalg.norm(tg.vel), 1e-6)
    side = np.cross(head, [0, 0, 1.0])
    side /= max(np.linalg.norm(side), 1e-6)
    up = np.array([0, 0, 1.0])

    def body(tn):
        return (1 + 0.3 * np.sin(w * tn + ph)) / np.sqrt(1.045) * np.exp(2j * np.pi * fd * tn)

    def wings(tn):
        td = np.arange(0, tn[-1] + 2 / _MOD_FS, 1 / _MOD_FS)
        acc = np.zeros(len(td), dtype=np.complex128)
        for sgn in (-1, 1):
            disp = (np.outer(np.sin(w * td + ph), up) * tg.wing_amp_m
                    + np.outer(np.cos(w * td + ph), head) * 0.4 * tg.wing_amp_m
                    + sgn * 0.25 * side)
            acc += np.exp(-2j * np.pi / lam * (disp @ b))
        acc /= np.sqrt(np.mean(np.abs(acc) ** 2))
        return _resample(tn, td, acc * np.exp(2j * np.pi * fd * td))
    return body, wings


def noise_mw(fs: float, nf_db: float) -> float:
    return 10 ** ((-174 + 10 * np.log10(fs) + nf_db) / 10)


def propagate(x: np.ndarray, fs: float, fc: float, plist: list[Path], noise_power_mw: float,
              cfo_hz: float = 0.0, timing_ref_s: float = 0.0, add_noise: bool = True,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply multipath to unit-power baseband ``x``. Sample n of the output is
    received at absolute time n/fs + timing_ref_s (same clock as the Tx)."""
    rng = rng or np.random.default_rng()
    n = len(x)
    p_x = float(np.mean(np.abs(x) ** 2))
    Xf = np.fft.fft(x / np.sqrt(p_x))
    f = np.fft.fftfreq(n, 1 / fs)
    tn = np.arange(n) / fs
    y = np.zeros(n, dtype=np.complex128)
    for p in plist:
        tau = p.delay_s - timing_ref_s
        d = np.fft.ifft(Xf * np.exp(-2j * np.pi * f * tau))
        amp = np.sqrt(p.power_mw / noise_power_mw)
        ph = np.exp(-2j * np.pi * fc * p.delay_s)
        if p.mod is not None:
            d *= p.mod(tn)
        elif p.doppler_hz:
            d *= np.exp(2j * np.pi * p.doppler_hz * tn)
        y += amp * ph * d
    if cfo_hz:
        y *= np.exp(2j * np.pi * cfo_hz * tn)
    if add_noise:
        y += (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    return y.astype(np.complex64)


@dataclass
class Scenario:
    transmitters: list[Transmitter]
    receivers: list[Receiver]
    targets: list[Target] = field(default_factory=list)
    scatterers: list[Scatterer] = field(default_factory=list)

    def pair_list(self):
        return [(t, r) for t in self.transmitters for r in self.receivers]
