"""Per-CPI latency of a sensing node, CPU (numpy) vs GPU (CuPy).

    python examples/benchmark.py                       # all configs, auto backend
    python examples/benchmark.py --backend numpy --configs lte20,nr100 --cpi 0.1
    python examples/benchmark.py --stream --overlap 0.5 # ring-buffer streaming run
    python examples/benchmark.py --check               # numpy vs CuPy outputs (needs a GPU)

Configs: lte10 / lte20 = passive CRS node (single channel, CFO + CRS
reference), nr20 / nr100 = network-integrated TX-tap node with ECA (n78,
30 kHz SCS, 51 / 273 PRB). Signals are synthetic (direct path, static
clutter, one moving target, CFO, noise) and looped, which is enough for
timing; see isac/demo.py for physically simulated scenes.

"Real-time factor" = time between CPIs / processing time per CPI; it must be
> 1 for a node to keep up (with overlap the time between CPIs is the hop,
not the CPI length). Acquisition (LTE) is a one-off and reported separately.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from isac import backend, ofdm  # noqa: E402
from isac import lte as L  # noqa: E402
from isac import nr as N  # noqa: E402
from isac.cfar import detect  # noqa: E402
from isac.clutter import eca  # noqa: E402
from isac.numerology import C, lte_carrier, nr_carrier  # noqa: E402
from isac.pipeline import (LtePassiveNode, TxTapNode, cpi_samples, estimate_lag,  # noqa: E402
                           symbols_per_cpi)
from isac.processing import SensingConfig, range_doppler  # noqa: E402
from isac.reference import KnownGridReference  # noqa: E402
from isac.stream import LtePassiveStream, TxTapStream  # noqa: E402

CONFIGS = {
    "lte10": ("passive", lambda: lte_carrier(10, 2.655e9)),
    "lte20": ("passive", lambda: lte_carrier(20, 2.655e9)),
    "nr20": ("txtap", lambda: nr_carrier(51, 1, 3.5e9)),
    "nr100": ("txtap", lambda: nr_carrier(273, 1, 3.5e9)),
}
N_ID = 222
LAG = 3          # direct-path lag of the synthetic receiver (samples)


# ------------------------------------------------------------------ signals
def make_signals(num, mode: str, cpi_s: float, rng):
    """Tx baseband of a whole number of 10 ms frames (so it can be looped
    without breaking the OFDM / CRS structure) and a synthetic Rx."""
    n_frames = int(np.ceil(cpi_s / 0.01)) + 1
    n_sym = n_frames * num.symbols_per_frame
    if num.rat == "LTE":
        grid = L.build_frame_grid(num, N_ID, n_sym, rng=rng)
    else:
        grid = N.build_grid(num, n_sym, rng=rng)
    x = ofdm.modulate(grid, num)
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    n = np.arange(len(x))
    y = np.roll(x, LAG).astype(np.complex128)
    for d, a in ((40, 0.05), (130, 0.02j), (300, 0.01)):                  # static clutter
        y += a * np.roll(x, LAG + d)
    d_t = LAG + int(round(700 / C * num.fs))                              # 700 m, 150 Hz
    y += 3e-3 * np.roll(x, d_t) * np.exp(2j * np.pi * 150.0 * n / num.fs)
    if mode == "passive":
        y *= np.exp(2j * np.pi * 400.0 * n / num.fs)                      # receiver CFO
    y += 0.01 * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x.astype(np.complex64), y.astype(np.complex64)


def looped(a, start: int, n: int):
    """a[start:start+n] of the infinitely repeated array a."""
    i = start % len(a)
    if i + n <= len(a):
        return a[i:i + n]
    return np.concatenate([a[i:], np.resize(a, n - (len(a) - i))])


# ------------------------------------------------------------------ timing
def timed(xp, f, repeat: int):
    f()                                     # warm-up: FFT plans, kernel compilation, caches
    backend.synchronize(xp)
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        r = f()
        backend.synchronize(xp)
        ts.append(time.perf_counter() - t)
    return r, float(np.median(ts))


def bench_passive(num, cfg, cpi_s, backend_name, repeat, rng):
    x, y = make_signals(num, "passive", cpi_s, rng)
    node = LtePassiveNode("bench", num, cfg, n_id=N_ID, cpi_s=cpi_s, backend=backend_name)
    xp = node.xp
    yd = xp.asarray(y)
    n_acq = int(0.02 * num.fs)
    s, t_acq = timed(xp, lambda: node.acquire(yd[:n_acq]), max(1, repeat // 2))
    n_sym = symbols_per_cpi(num, cpi_s)
    seg = yd[s.start:s.start + cpi_samples(num, n_sym, s.l0)]
    times = num.symbol_times(n_sym, s.l0)
    st = {}

    def demod():
        xc = seg * backend.phasor(xp, -s.cfo_hz / num.fs, s.start, len(seg))
        return ofdm.demodulate(xc, num, n_sym, l0=s.l0)

    Y, st["cfo+demod"] = timed(xp, demod, repeat)
    X, valid = node._reference(s.n_id, 0, n_sym, s.l0)
    rd, st["rd"] = timed(xp, lambda: range_doppler(Y, X, valid, times, num, cfg), repeat)
    det, st["cfar"] = timed(xp, lambda: detect(rd, cfg), repeat)
    res, total = timed(xp, lambda: node.process_cpi(seg, n_sym, s.l0, s, n0=s.start), repeat)
    return dict(stages=st, total=total, acquire=t_acq, n_sym=n_sym, rd_shape=rd.power.shape,
                detections=len(res.detections), sync=dict(n_id=s.n_id, cfo_hz=round(s.cfo_hz, 1)),
                result=res, signals=(x, y))


def bench_txtap(num, cfg, cpi_s, backend_name, repeat, rng):
    x, y = make_signals(num, "txtap", cpi_s, rng)
    node = TxTapNode("bench", num, cfg, cpi_s=cpi_s, backend=backend_name)
    xp = node.xp
    lag = estimate_lag(x, y, node.max_lag)
    n_sym = symbols_per_cpi(num, cpi_s)
    seg = cpi_samples(num, n_sym, 0)
    xs, ys = xp.asarray(x[:seg]), xp.asarray(y[lag:lag + seg])
    cfg_l, n_taps = node.config_for_lag(lag)
    times = num.symbol_times(n_sym, 0) + lag / num.fs
    st = {}
    yc, st["eca"] = timed(xp, lambda: eca(xs, ys, n_taps, node.n_neg), repeat)
    (X, Y), st["demod x2"] = timed(xp, lambda: (ofdm.demodulate(xs, num, n_sym),
                                                ofdm.demodulate(yc, num, n_sym)), repeat)

    def rd_f():
        Xr, valid = KnownGridReference(X).grid(n_sym)
        return range_doppler(Y, Xr, valid, times, num, cfg_l, timing_offset_s=lag / num.fs)

    rd, st["rd"] = timed(xp, rd_f, repeat)
    det, st["cfar"] = timed(xp, lambda: detect(rd, cfg_l), repeat)
    res, total = timed(xp, lambda: node.process_cpi(xs, ys, n_sym, 0, lag, t_rx=lag / num.fs), repeat)
    return dict(stages=st, total=total, acquire=None, n_sym=n_sym, rd_shape=rd.power.shape,
                detections=len(res.detections), eca_taps=n_taps, lag=lag,
                result=res, signals=(x, y))


# ------------------------------------------------------------------ streaming
def run_stream(num, mode, cfg, cpi_s, backend_name, overlap, n_cpis, block_ms, signals):
    x, y = signals
    if mode == "passive":
        node = LtePassiveNode("stream", num, cfg, n_id=N_ID, cpi_s=cpi_s, backend=backend_name)
        st = LtePassiveStream(node, overlap=overlap)
    else:
        node = TxTapNode("stream", num, cfg, cpi_s=cpi_s, backend=backend_name)
        st = TxTapStream(node, overlap=overlap)
    hop_s = st.hop / symbols_per_cpi(num, cpi_s) * cpi_s
    duration = 0.025 + cpi_s + (n_cpis - 1) * hop_s
    blk = int(round(block_ms * 1e-3 * num.fs))
    n_total = int(duration * num.fs)
    lat, n_res, n_det = [], 0, 0
    t_start = time.perf_counter()
    for i in range(0, n_total, blk):
        t = time.perf_counter()
        if mode == "passive":
            out = st.push(looped(y, i, blk))
        else:
            out = st.push(looped(x, i, blk), looped(y, i, blk))
        if out:                       # time from the block that completed the CPI to results
            lat.append((time.perf_counter() - t) / len(out))
            n_res += len(out)
            n_det += sum(len(r.detections) for r in out)
    wall = time.perf_counter() - t_start
    data_s = n_total / num.fs
    return dict(cpis=n_res, dropped=st.dropped, data_s=data_s, wall_s=wall,
                throughput_rt=data_s / wall, hop_ms=hop_s * 1e3,
                latency_ms_median=1e3 * float(np.median(lat[1:] or lat)) if lat else None,
                latency_ms_first=1e3 * lat[0] if lat else None, detections=n_det)


# ------------------------------------------------------------------ main
def describe(xp) -> str:
    if xp is np:
        return f"numpy (CPU, {os.environ.get('ISAC_FFT_WORKERS') or os.cpu_count()} FFT workers)"
    p = xp.cuda.runtime.getDeviceProperties(0)
    name = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
    return f"cupy {xp.__version__} on {name}"


def rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="auto", choices=["auto", "numpy", "cupy"])
    ap.add_argument("--configs", default="lte10,lte20,nr20,nr100")
    ap.add_argument("--cpi", type=float, default=0.1, help="CPI length (s)")
    ap.add_argument("--max-range", type=float, default=4000.0, help="max bistatic excess range (m)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--stream", action="store_true", help="also run the ring-buffer streaming mode")
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--stream-cpis", type=int, default=6)
    ap.add_argument("--block-ms", type=float, default=1.0, help="SDR block size pushed per call")
    ap.add_argument("--check", action="store_true", help="compare numpy and CuPy outputs (needs GPU)")
    ap.add_argument("--json", help="write results to this file")
    a = ap.parse_args(argv)

    xp = backend.get_xp(a.backend)
    cfg = SensingConfig(max_range_m=a.max_range)
    print(f"backend: {describe(xp)}   CPI {a.cpi * 1e3:.0f} ms   max range {a.max_range:.0f} m")
    if a.backend == "auto" and xp is np and not backend.gpu_available():
        print("         (no usable GPU / CuPy - running on CPU)")
    print()
    hdr = f"{'config':7s} {'fs Msps':>7s} {'n_sc':>5s} {'n_sym':>5s} {'RD map':>9s}  " \
          f"{'stages (ms)':44s} {'total ms':>9s} {'RT x':>6s} {'RT x @ovl':>9s}"
    print(hdr)
    print("-" * len(hdr))
    report = {"backend": describe(xp), "cpi_s": a.cpi, "configs": {}}
    ok = True
    for key in a.configs.split(","):
        mode, mk = CONFIGS[key.strip()]
        num = mk()
        rng = np.random.default_rng(0)
        f = bench_passive if mode == "passive" else bench_txtap
        r = f(num, cfg, a.cpi, a.backend, a.repeat, rng)
        stages = " | ".join(f"{k} {v * 1e3:.1f}" for k, v in r["stages"].items())
        rt = a.cpi / r["total"]
        rt_ovl = rt * (1 - a.overlap)
        print(f"{key:7s} {num.fs / 1e6:7.2f} {num.n_sc:5d} {r['n_sym']:5d} "
              f"{r['rd_shape'][0]:4d}x{r['rd_shape'][1]:<4d}  {stages:44s} "
              f"{r['total'] * 1e3:9.1f} {rt:6.2f} {rt_ovl:9.2f}")
        if r["acquire"] is not None:
            print(f"{'':7s} acquisition (20 ms, one-off): {r['acquire'] * 1e3:.1f} ms  {r['sync']}")
        rec = {k: v for k, v in r.items() if k not in ("result", "signals")}
        rec.update(rt_factor=rt, rt_factor_overlap=rt_ovl, rd_shape=list(r["rd_shape"]))
        if a.stream:
            s = run_stream(num, mode, cfg, a.cpi, a.backend, a.overlap, a.stream_cpis, a.block_ms,
                           r["signals"])
            print(f"{'':7s} stream: {s['cpis']} CPIs every {s['hop_ms']:.0f} ms, {s['dropped']} dropped, "
                  f"{s['data_s']:.2f} s of data in {s['wall_s']:.2f} s "
                  f"(throughput {s['throughput_rt']:.2f}x real time), "
                  f"latency/CPI {s['latency_ms_median']:.1f} ms (first {s['latency_ms_first']:.1f} ms)")
            rec["stream"] = s
        if a.check:
            if not backend.gpu_available():
                print(f"{'':7s} check: skipped (no usable GPU / CuPy)")
            else:
                other = "numpy" if xp is not np else "cupy"
                r2 = f(num, cfg, a.cpi, other, 1, np.random.default_rng(0))
                d = rel(r["result"].rd.power, r2["result"].rd.power)
                good = d < 1e-3
                ok &= good
                print(f"{'':7s} check numpy vs cupy: RD power rel diff {d:.2e} "
                      f"({'OK' if good else 'FAIL'} < 1e-3), detections "
                      f"{len(r['result'].detections)} vs {len(r2['result'].detections)}")
                rec["check_rel_diff"] = d
        report["configs"][key] = rec
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
