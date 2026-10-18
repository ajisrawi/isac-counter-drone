"""Real-time streaming: overlapping CPIs from a sample ring buffer.

SDR / RU blocks of any size are pushed in as they arrive; every time a full
CPI is available the node processes it and the result is returned. CPIs
start every ``hop`` OFDM symbols, so ``overlap=0.5`` gives a new
range-Doppler map every half CPI.

    node = TxTapNode("p", num, cfg, cpi_s=0.1, backend="auto")
    st = TxTapStream(node, overlap=0.5)
    while True:
        tx, rx = radio.read()              # e.g. 1 ms blocks
        for res in st.push(tx, rx):
            send(res.detections)

The ring lives on the processing device (host or GPU) so each sample crosses
PCIe once. If processing falls behind, the oldest CPIs are skipped (counted
in ``dropped``) rather than letting the latency grow without bound.
"""
from __future__ import annotations

import numpy as np

from .numerology import Numerology
from .pipeline import (CpiResult, LtePassiveNode, TxTapNode, cpi_samples, estimate_lag,
                       symbols_per_cpi)


class RingBuffer:
    """Fixed-capacity ring of samples addressed by absolute sample index.

    Every sample is stored twice (slots i and i + capacity), so any window of
    up to ``capacity`` samples is a contiguous view: no copy, no wrap-around
    for the consumer. A view is valid until another ``capacity - len(view)``
    samples have been written.
    """

    def __init__(self, capacity: int, xp=np, dtype=np.complex64):
        self.cap = int(capacity)
        self.xp = xp
        self.buf = xp.zeros(2 * self.cap, dtype=dtype)
        self.head = 0                      # absolute index of the next sample

    @property
    def tail(self) -> int:
        """Oldest absolute index still held."""
        return max(0, self.head - self.cap)

    def write(self, block) -> None:
        block = self.xp.asarray(block, dtype=self.buf.dtype)
        n = len(block)
        if n > self.cap:
            self.head += n - self.cap
            block, n = block[-self.cap:], self.cap
        pos = self.head % self.cap
        first = min(n, self.cap - pos)
        for off in (0, self.cap):
            self.buf[off + pos:off + pos + first] = block[:first]
            self.buf[off:off + n - first] = block[first:]
        self.head += n

    def window(self, start: int, n: int):
        if n > self.cap or start < self.tail or start + n > self.head:
            raise IndexError(f"samples [{start}, {start + n}) not in ring [{self.tail}, {self.head})")
        pos = start % self.cap
        return self.buf[pos:pos + n]


def symbol_offset(num: Numerology, l0: int, s: int) -> int:
    """Samples from the CP start of symbol l0 to the CP start of symbol l0 + s."""
    P = num.symbols_per_half_subframe
    half = int(num.symbol_starts(P + 1, 0)[-1])          # samples per 0.5 ms
    full, r = divmod(int(s), P)
    return full * half + int(num.symbol_starts(r + 1, l0)[r])


class _Stream:
    def __init__(self, num: Numerology, cpi_s: float, overlap: float):
        if not 0 <= overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        self.num = num
        self.n_cpi = symbols_per_cpi(num, cpi_s)
        self.hop = max(1, int(round(self.n_cpi * (1 - overlap))))
        self.k = 0                         # index of the next CPI
        self.dropped = 0


class TxTapStream(_Stream):
    """Streaming front end for ``TxTapNode`` (Tx tap + sensing receiver on a
    common clock). ``lag``: Tx->Rx lag in samples, estimated from the first
    samples if None. ``l0``: symbol index of the CP start at stream sample 0."""

    def __init__(self, node: TxTapNode, overlap: float = 0.5, l0: int = 0,
                 lag: int | None = None, t0: float = 0.0, capacity: int | None = None):
        super().__init__(node.num, node.cpi_s, overlap)
        self.node, self.l0, self.lag, self.t0 = node, l0, lag, t0
        span = cpi_samples(node.num, self.n_cpi, l0) + 64
        self._lag_need = (1 << 16) + node.max_lag
        cap = capacity or max(2 * span + node.max_lag, self._lag_need)
        self.tx = RingBuffer(cap, node.xp)
        self.rx = RingBuffer(cap, node.xp)

    def push(self, tx_block, rx_block) -> list[CpiResult]:
        self.tx.write(tx_block)
        self.rx.write(rx_block)
        num, out = self.num, []
        if self.lag is None:
            if self.rx.head < self._lag_need or self.tx.head < self._lag_need:
                return out
            self.lag = estimate_lag(self.tx.window(0, self._lag_need),
                                    self.rx.window(0, self._lag_need), self.node.max_lag)
        while True:
            s = self.k * self.hop
            l = self.l0 + s
            st = symbol_offset(num, self.l0, s)
            seg = cpi_samples(num, self.n_cpi, l)
            if st + self.lag + seg > self.rx.head or st + seg > self.tx.head:
                return out
            self.k += 1
            if st < self.tx.tail or st + self.lag < self.rx.tail:
                self.dropped += 1
                continue
            out.append(self.node.process_cpi(
                self.tx.window(st, seg), self.rx.window(st + self.lag, seg), self.n_cpi, l,
                self.lag, t_rx=self.t0 + (st + self.lag) / num.fs))


class LtePassiveStream(_Stream):
    """Streaming front end for ``LtePassiveNode``: acquires PSS / CFO / PCI on
    the first ``acq_s`` seconds, then processes CPIs aligned to that timing."""

    def __init__(self, node: LtePassiveNode, overlap: float = 0.5, acq_s: float = 0.02,
                 t0: float = 0.0, capacity: int | None = None):
        super().__init__(node.num, node.cpi_s, overlap)
        self.node, self.t0 = node, t0
        self.n_acq = int(acq_s * node.num.fs)
        span = cpi_samples(node.num, self.n_cpi, 0) + 64
        self.ring = RingBuffer(capacity or max(2 * span, self.n_acq + node.num.samples_per_frame),
                               node.xp)
        self.sync = None

    def push(self, block) -> list[CpiResult]:
        self.ring.write(block)
        num, out = self.num, []
        if self.sync is None:
            if self.ring.head < self.n_acq:
                return out
            self.sync = self.node.acquire(self.ring.window(0, self.n_acq))
        s0 = self.sync
        while True:
            s = self.k * self.hop
            l = s0.l0 + s
            st = s0.start + symbol_offset(num, s0.l0, s)
            seg = cpi_samples(num, self.n_cpi, l)
            if st + seg > self.ring.head:
                return out
            self.k += 1
            if st < self.ring.tail:
                self.dropped += 1
                continue
            out.append(self.node.process_cpi(self.ring.window(st, seg), self.n_cpi, l, s0,
                                             n0=st, t0=self.t0))


__all__ = ["RingBuffer", "TxTapStream", "LtePassiveStream", "symbol_offset"]
