"""Regenerate the explanatory figures used in the README (docs/images/)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from isac.demo import default_scenario  # noqa: E402
from isac.geometry import bistatic_excess  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "images")
COLORS = ["#2563eb", "#16a34a", "#d97706", "#9333ea"]


def ellipses_figure(tracks_jsonl: str | None = None):
    scn = default_scenario()
    tx = scn.transmitters[0]
    tg = scn.targets[0]
    p = tg.pos(0.0)
    xs = np.linspace(-1900, 1900, 600)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X, Y, np.full_like(X, p[2])], axis=-1)

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for i, r in enumerate(scn.receivers):
        rho = float(bistatic_excess(p, tx.pos, r.pos))
        Z = bistatic_excess(P, tx.pos, r.pos)
        ax.contour(X, Y, Z, levels=[rho], colors=[COLORS[i]], linewidths=2)
        ax.plot(*r.pos[:2], "s", color=COLORS[i], ms=11, mec="k")
        ax.annotate(f"sensing Rx {i + 1}", r.pos[:2], xytext=(8, 8), textcoords="offset points",
                    fontsize=9, color=COLORS[i], weight="bold")
    ax.plot(*tx.pos[:2], "^", color="#dc2626", ms=15, mec="k")
    ax.annotate("cell site (Tx)", tx.pos[:2], xytext=(10, -16), textcoords="offset points",
                fontsize=10, color="#dc2626", weight="bold")
    for s in scn.scatterers:
        ax.plot(*s.pos[:2], "o", color="#9ca3af", ms=7)
    ax.plot([], [], "o", color="#9ca3af", label="static clutter (removed)")
    for g in scn.targets:
        ax.plot(*g.pos(0)[:2], "*", color="k", ms=16)
    ax.plot([], [], "*", color="k", ms=12, label="drones (truth)")
    if tracks_jsonl and os.path.exists(tracks_jsonl):
        last = [json.loads(line) for line in open(tracks_jsonl)][-1]
        for t in last["tracks"]:
            ax.plot(*t["pos_enu"][:2], "o", mfc="none", mec="#dc2626", ms=20, mew=2)
        ax.plot([], [], "o", mfc="none", mec="#dc2626", ms=12, mew=2, label="ISAC tracks")
    ax.set_title("Each Tx→Rx pair puts the drone on an ellipse;\nthe ellipses intersect at the drone",
                 fontsize=11)
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "multistatic_geometry.png"), dpi=130)
    plt.close(fig)


def micro_doppler_figure(seed: int = 3):
    """Close-range 5G NR example: rotor blade flashes vs bird wing beat."""
    from isac import nr as N
    from isac import ofdm, sim
    from isac.microdoppler import _remove_body, _spectra, spectrogram
    from isac.numerology import nr_carrier
    from isac.pipeline import TxTapNode
    from isac.processing import SensingConfig

    rng = np.random.default_rng(seed)
    num = nr_carrier(106, 1, 3.5e9)
    x = ofdm.modulate(N.build_grid(num, 28 * 42, rng=rng), num)
    tx = sim.Transmitter("gNB", [0, 0, 30], 62.0)
    rx = sim.Receiver("rx", [700, 100, 20], dpi_rejection_db=15)
    drone = sim.Target([380, 260, 60], [5, -3, 0], 0.05, "drone", kind="drone", seed=1)
    bird = sim.Target([250, -300, 50], [-7, 3, 0], 0.05, "bird", kind="bird", seed=2)
    y = sim.propagate(x, num.fs, num.fc_hz, sim.paths(tx, rx, num.fc_hz, 0, [drone, bird], []),
                      sim.noise_mw(num.fs, rx.nf_db), rng=rng)
    cfg = SensingConfig(max_range_m=1500, range_reference="absolute",
                        baseline_m=float(np.linalg.norm(tx.pos - rx.pos)))
    res = TxTapNode("p", num, cfg, cpi_s=0.04).process(x, y, max_cpis=1)[0]
    rd = res.rd
    by_name = {}
    for tg in (drone, bird):
        rho = float(bistatic_excess(tg.pos0, tx.pos, rx.pos))
        by_name[tg.name] = min(res.detections, key=lambda d: abs(d.excess_range_m - rho))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, name, title in ((axes[0], "drone", "Quadcopter: rotor blade flashes"),
                            (axes[1], "bird", "Bird: wing beat only near the body line")):
        d = by_name[name]
        tc, f, S = spectrogram(rd, d.excess_range_m, win=96, hop=8, f_max=3000,
                               remove_body_hz=d.doppler_hz)
        img = 10 * np.log10(S / np.median(S))
        ax.imshow(img, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=30,
                  extent=[tc[0] * 1e3, tc[-1] * 1e3, f[0], f[-1]])
        ax.set_title(f"{title} (body line removed)\nmicro-Doppler verdict: {d.md['label']}", fontsize=10)
        ax.set_xlabel("time in CPI (ms)")
        ax.set_ylabel("Doppler (Hz)")
    ax = axes[2]
    t = rd.t_slow
    T = t[-1]
    fgrid = np.arange(-3200, 3200, 0.5 / T)
    i_ref = int(np.argmin(np.abs(rd.excess_range_m - 1200)))
    for name, col in (("drone", COLORS[0]), ("bird", COLORS[1])):
        d = by_name[name]
        i = int(np.argmin(np.abs(rd.excess_range_m - d.excess_range_m)))
        xr, _ = _remove_body(rd.slow[i].astype(np.complex128), t, d.doppler_hz, T)
        S = _spectra(xr[None, :], t, d.doppler_hz + fgrid)[0]
        k = np.ones(15) / 15
        ax.plot(fgrid, 10 * np.log10(np.convolve(S, k, "same")), color=col, lw=1.6,
                label=f"{name} (body line removed)")
    Sn = _spectra(rd.slow[i_ref:i_ref + 1], t, fgrid)[0]
    ax.plot(fgrid, 10 * np.log10(np.convolve(Sn, np.ones(15) / 15, "same")), color="#9ca3af", lw=1.2,
            label="noise (empty range bin)")
    for s in (-1, 1):
        ax.axvspan(s * 150, s * 3000, color=COLORS[2], alpha=0.08)
    for xt in (0.2, 0.8):
        ax.text(xt, 0.96, "rotor band", transform=ax.transAxes, ha="center", va="top", fontsize=9,
                color=COLORS[2])
    ax.set_xlabel("Doppler offset from body line (Hz)")
    ax.set_ylabel("power (dB)")
    ax.set_title("What the classifier measures:\nextra energy in the rotor band", fontsize=10)
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(alpha=0.25)
    fig.suptitle("5G NR (n78, 40 MHz) integrated ISAC: drone vs bird by rotor micro-Doppler "
                 "(simulation, close range)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "micro_doppler.png"), dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ellipses_figure(sys.argv[1] if len(sys.argv) > 1 else None)
    micro_doppler_figure()
    print("written to", os.path.abspath(OUT))
