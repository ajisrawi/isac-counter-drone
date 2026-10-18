import warnings

import numpy as np
import pytest
from scipy.linalg import solve_toeplitz
from scipy.signal import fftconvolve

from isac import backend, ofdm, sim
from isac import nr as N
from isac.clutter import _solve_toeplitz, eca
from isac.geometry import bistatic_excess
from isac.numerology import C, nr_carrier
from isac.pipeline import LtePassiveNode, TxTapNode
from isac.processing import SensingConfig, range_doppler
from isac.stream import LtePassiveStream, RingBuffer, TxTapStream
from isac.sync import pss_template, xcorr_power

from test_isac import _lte_scene

GPU = backend.gpu_available()


def _nr_txtap_scene(seed=5, n_sym=28 * 22):
    rng = np.random.default_rng(seed)
    num = nr_carrier(51, 1, 3.5e9)
    x = ofdm.modulate(N.build_grid(num, n_sym, rng=rng), num)
    tx = sim.Transmitter("g", [0, 0, 30], 62.0)
    rx = sim.Receiver("r", [1200, 300, 20], dpi_rejection_db=10)
    tg = sim.Target([500, 700, 100], [-9, 5, 0], 0.02)
    pl = sim.paths(tx, rx, num.fc_hz, 0.0, [tg], [sim.Scatterer([900, -400, 30], 3000)])
    y = sim.propagate(x, num.fs, num.fc_hz, pl, sim.noise_mw(num.fs, rx.nf_db), rng=rng)
    base = float(np.linalg.norm(tx.pos - rx.pos))
    cfg = SensingConfig(max_range_m=2000, range_reference="absolute", baseline_m=base)
    return num, x, y, cfg, bistatic_excess(tg.pos0, tx.pos, rx.pos)


# ------------------------------------------------------------------ backend
def test_backend_selection_and_fallback():
    assert backend.get_xp("numpy") is np
    assert backend.array_module(np.zeros(3)) is np
    if not GPU:
        assert backend.get_xp("auto") is np
        with pytest.warns(RuntimeWarning):
            assert backend.get_xp("cupy") is np
    with pytest.raises(ValueError):
        backend.get_xp("tpu")


def test_frames_zero_pads_outside_signal():
    x = np.arange(1, 11).astype(np.complex64)
    f = backend.frames(np, x, -2, 4, 3, 6, 8)
    ref = np.zeros((3, 8), np.complex64)
    for b in range(3):
        for i in range(6):
            k = -2 + 4 * b + i
            ref[b, i] = x[k] if 0 <= k < len(x) else 0
    assert np.array_equal(f, ref)


def test_xcorr_power_matches_fftconvolve():
    rng = np.random.default_rng(0)
    num = nr_carrier(51, 1, 3.5e9)
    x = (rng.standard_normal(50_000) + 1j * rng.standard_normal(50_000)).astype(np.complex64)
    tpl = pss_template(num, 1)
    ref = np.abs(fftconvolve(x, np.conj(tpl[::-1]), mode="valid")) ** 2
    got = xcorr_power(x, [tpl])[0]
    assert got.shape == ref.shape
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-5


def test_dense_toeplitz_branch_matches_levinson():
    """The GPU path solves the ECA normal equations densely; check it on numpy."""
    class NumpyShim:                       # any module that is not numpy takes the dense path
        def __getattr__(self, k):
            return getattr(np, k)
    rng = np.random.default_rng(1)
    col = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    col[0] = 50.0
    b = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    w = _solve_toeplitz(col, b, NumpyShim())
    assert np.allclose(w, solve_toeplitz((col, np.conj(col)), b), rtol=1e-10)


def test_eca_blocks_match_direct_formulas():
    """Block-wise ECA == Toeplitz normal equations built from full-length correlations."""
    rng = np.random.default_rng(2)
    n, K, n_neg = 6000, 24, 4
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    y = (2 * x + 0.3 * np.roll(x, 9) + 0.1 * rng.standard_normal(n)).astype(np.complex64)
    xd, yd = x.astype(np.complex128), y.astype(np.complex128)
    full = np.correlate(xd, xd, "full")          # index n-1+k: sum x[m+k] x*[m]
    r = full[n - 1:n - 1 + K].copy()
    c = np.correlate(yd, xd, "full")[n - 1 - n_neg:n - 1 - n_neg + K]
    r[0] *= 1 + 1e-6
    w = solve_toeplitz((r, np.conj(r)), c)
    ref = yd - np.convolve(xd, w)[n_neg:n_neg + n]
    got = eca(x, y, K, n_neg, block=128)                       # many blocks
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-4


# ------------------------------------------------------------------ streaming
def test_ring_buffer_windows_across_wrap():
    rb = RingBuffer(100)
    data = np.arange(1000).astype(np.complex64)
    for i in range(0, 1000, 37):
        rb.write(data[i:i + 37])
        lo = max(rb.tail, rb.head - 60)
        assert np.array_equal(rb.window(lo, rb.head - lo), data[lo:rb.head])
    with pytest.raises(IndexError):
        rb.window(rb.tail - 1, 10)
    rb.write(data[:250])                    # block larger than the ring
    assert rb.head == 1250 and np.array_equal(rb.window(1150, 100), data[150:250])


def test_txtap_stream_matches_batch():
    num, x, y, cfg, rho = _nr_txtap_scene()
    node = TxTapNode("p", num, cfg, cpi_s=0.005)
    batch = node.process(x, y, max_cpis=3)
    st = TxTapStream(node, overlap=0.0)
    got = []
    for i in range(0, len(x), 30_000):     # ~1 ms blocks
        got += st.push(x[i:i + 30_000], y[i:i + 30_000])
    assert len(got) >= 3 and st.dropped == 0
    for a, b in zip(batch, got):
        assert a.t == pytest.approx(b.t)
        assert np.allclose(a.rd.power, b.rd.power, rtol=1e-4, atol=1e-6 * a.rd.power.max())


def test_txtap_stream_overlap_hop():
    num, x, y, cfg, rho = _nr_txtap_scene()
    st = TxTapStream(TxTapNode("p", num, cfg, cpi_s=0.004), overlap=0.5)
    res = []
    for i in range(0, len(x), 50_000):
        res += st.push(x[i:i + 50_000], y[i:i + 50_000])
    dt = np.diff([r.t for r in res])
    assert len(res) >= 6 and np.allclose(dt, 0.002, atol=2e-5)
    # every other overlapped CPI is exactly a non-overlapped one
    ref = TxTapNode("p", num, cfg, cpi_s=0.004).process(x, y, max_cpis=3)
    for k, r in enumerate(ref):
        assert np.allclose(res[2 * k].rd.power, r.rd.power, rtol=1e-4, atol=1e-6 * r.rd.power.max())


def test_lte_passive_stream_detects_target():
    num, y, tx, rx, tg = _lte_scene()
    node = LtePassiveNode("p", num, SensingConfig(max_range_m=2000), None, cpi_s=0.05)
    st = LtePassiveStream(node, overlap=0.5)
    res = []
    for i in range(0, len(y), 15_360):     # 1 ms blocks
        res += st.push(y[i:i + 15_360])
    assert st.sync.n_id == 222 and len(res) >= 1
    rho = bistatic_excess(tg.pos0, tx.pos, rx.pos)
    assert min(abs(d.excess_range_m - rho) for d in res[0].detections) < 8


# ------------------------------------------------------------------ GPU parity
def _rel(a, b):
    a, b = backend.to_numpy(a), backend.to_numpy(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


@pytest.mark.skipif(not GPU, reason="CuPy / CUDA GPU not available")
def test_gpu_matches_numpy():
    cp = backend.get_xp("cupy")
    num, x, y, cfg, rho = _nr_txtap_scene()
    n_sym = 112
    seg = int(num.symbol_starts(n_sym)[-1]) + 2 * num.nfft
    assert _rel(ofdm.demodulate(y, num, n_sym), ofdm.demodulate(cp.asarray(y), num, n_sym)) < 1e-3
    assert _rel(eca(x[:seg], y[:seg], 80), eca(cp.asarray(x[:seg]), cp.asarray(y[:seg]), 80)) < 1e-3
    tpl = [pss_template(num, k) for k in range(3)]
    assert _rel(xcorr_power(y[:200_000], tpl), xcorr_power(cp.asarray(y[:200_000]), tpl)) < 1e-3
    X = ofdm.demodulate(x, num, n_sym)
    Y = ofdm.demodulate(y, num, n_sym)
    t = num.symbol_times(n_sym)
    a = range_doppler(Y, X, np.abs(X) > 0, t, num, cfg)
    b = range_doppler(cp.asarray(Y), X, np.abs(X) > 0, t, num, cfg)
    assert isinstance(b.power, np.ndarray) and _rel(a.power, b.power) < 1e-3
    assert abs(a.tau_direct_s - b.tau_direct_s) < 1e-3 / (num.fs)
    for mk, args in ((lambda be: TxTapNode("p", num, cfg, cpi_s=0.005, backend=be), (x, y)),
                     (lambda be: LtePassiveNode("p", _lte_scene()[0], SensingConfig(max_range_m=2000),
                                                None, cpi_s=0.05, backend=be), (_lte_scene()[1],))):
        ra = mk("numpy").process(*args, max_cpis=1)[0]
        rb = mk("cupy").process(*args, max_cpis=1)[0]
        assert _rel(ra.rd.power, rb.rd.power) < 1e-3
        assert [round(d.excess_range_m) for d in ra.detections[:3]] == \
               [round(d.excess_range_m) for d in rb.detections[:3]]
