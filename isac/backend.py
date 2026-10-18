"""Array backend: numpy (CPU) or CuPy (GPU).

The signal-processing functions (``ofdm.demodulate``, ``processing.range_doppler``,
``clutter.eca``, ``sync.find_pss``) follow the array they are given: pass a CuPy
array and they run on the GPU, pass a numpy array and they run on the CPU.
Results that feed the host-side CFAR / tracker (``RDMap``) always come back as
numpy.

    from isac import backend
    xp = backend.get_xp("auto")      # cupy if usable, else numpy
    x_dev = xp.asarray(x)            # move once, keep it there

``"auto"`` and ``"cupy"`` fall back to numpy when CuPy is not installed or no
working GPU is present (``"cupy"`` also warns). ``ISAC_BACKEND`` sets the
default. On the CPU, FFTs go through ``scipy.fft`` with all cores
(``ISAC_FFT_WORKERS`` overrides the count).
"""
from __future__ import annotations

import os
import warnings
from types import SimpleNamespace

import numpy as np

_cupy = None
_cupy_checked = False


def _load_cupy():
    global _cupy, _cupy_checked
    if not _cupy_checked:
        _cupy_checked = True
        try:
            import cupy

            if cupy.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("no CUDA device")
            float(cupy.abs(cupy.fft.fft(cupy.ones(8, cupy.complex64)))[0])  # device really works
            _cupy = cupy
        except Exception as e:  # ImportError, CUDARuntimeError, driver errors ...
            _cupy = None
            _load_cupy.error = f"{type(e).__name__}: {e}"
    return _cupy


_load_cupy.error = ""


def gpu_available() -> bool:
    return _load_cupy() is not None


def get_xp(name: str | None = None):
    """Array module for ``name`` in {"numpy", "cupy", "auto"} (default: $ISAC_BACKEND or numpy)."""
    name = (name or os.environ.get("ISAC_BACKEND", "numpy")).lower()
    if name in ("numpy", "np", "cpu"):
        return np
    if name not in ("cupy", "cp", "gpu", "auto"):
        raise ValueError(f"unknown backend {name!r}")
    cp = _load_cupy()
    if cp is None:
        if name != "auto":
            warnings.warn(f"CuPy backend unavailable ({_load_cupy.error}); using numpy", RuntimeWarning)
        return np
    return cp


def array_module(*arrays):
    """cupy if any argument is a CuPy array, else numpy (never imports CuPy)."""
    for a in arrays:
        if type(a).__module__.startswith("cupy"):
            return _load_cupy() or np
    return np


def is_gpu(xp) -> bool:
    return xp is not np


def to_numpy(a):
    if type(a).__module__.startswith("cupy"):
        return a.get()
    return np.asarray(a)


def synchronize(xp) -> None:
    """Block until queued GPU work is finished (for timing)."""
    if xp is not np:
        xp.cuda.Device().synchronize()


def _cpu_fft():
    import scipy.fft as sf

    workers = int(os.environ.get("ISAC_FFT_WORKERS", "0")) or os.cpu_count() or 1

    def wrap(f):
        return lambda a, n=None, axis=-1: f(a, n=n, axis=axis, workers=workers)

    return SimpleNamespace(fft=wrap(sf.fft), ifft=wrap(sf.ifft))


_CPU_FFT = None


def fft_module(xp):
    """``fft`` / ``ifft`` with numpy.fft signatures: cupy.fft on the GPU,
    multithreaded scipy.fft on the CPU. Both keep complex64 as complex64."""
    global _CPU_FFT
    if xp is not np:
        return xp.fft
    if _CPU_FFT is None:
        _CPU_FFT = _cpu_fft()
    return _CPU_FFT


def phasor(xp, cycles_per_sample: float, n0: int, n: int, block: int = 1024):
    """complex64 exp(2j*pi*f*(n0 + k)), k = 0..n-1. The phase is exact (float64)
    at every block start and float32 only inside blocks: ~20x cheaper than a
    complex128 exp, error ~1e-7, and stays exact for huge stream indices n0."""
    w = 2 * np.pi * cycles_per_sample
    nb = -(-n // block)
    base = xp.exp(1j * (w * (block * xp.arange(nb, dtype=xp.float64) + n0))).astype(xp.complex64)
    inner = xp.exp(1j * w * xp.arange(block, dtype=xp.float64)).astype(xp.complex64)
    return (base[:, None] * inner[None, :]).reshape(-1)[:n]


def next_pow2(n: int) -> int:
    return 1 << max(int(np.ceil(np.log2(max(n, 1)))), 0)


def frames(xp, x, first: int, hop: int, n_frames: int, length: int, nfft: int):
    """(n_frames, nfft) matrix whose row b is x[first + b*hop : first + b*hop + length],
    zero outside x and zero-padded to nfft. Building block for the batched
    overlap-save correlations / convolutions."""
    last = first + hop * (n_frames - 1) + length          # one past the last sample needed
    lo, hi = max(first, 0), min(last, len(x))
    seg = x[lo:hi]
    if first < 0 or last > len(x):
        seg = xp.concatenate([xp.zeros(lo - first, x.dtype), seg,
                              xp.zeros(last - max(hi, lo), x.dtype)])
    seg = xp.ascontiguousarray(seg)
    st = seg.strides[0]
    view = xp.lib.stride_tricks.as_strided(seg, shape=(n_frames, length), strides=(hop * st, st))
    out = xp.zeros((n_frames, nfft), dtype=x.dtype)
    out[:, :length] = view
    return out
