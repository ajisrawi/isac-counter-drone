import numpy as np

from isac import nr as N
from isac import ofdm, sim
from isac.geometry import bistatic_excess
from isac.localize import Fix
from isac.numerology import nr_carrier
from isac.pipeline import LtePassiveNode, TxTapNode
from isac.processing import SensingConfig
from isac.tracker import Tracker


def _nr_scene(seed):
    rng = np.random.default_rng(seed)
    num = nr_carrier(106, 1, 3.5e9)
    x = ofdm.modulate(N.build_grid(num, 28 * 42, rng=rng), num)
    tx = sim.Transmitter("g", [0, 0, 30], 62.0)
    rx = sim.Receiver("r", [700, 100, 20], dpi_rejection_db=15)
    targets = [sim.Target([380, 260, 60], [5, -3, 0], 0.05, "drone", kind="drone", seed=seed),
               sim.Target([250, -300, 50], [-7, 3, 0], 0.05, "bird", kind="bird", seed=seed),
               sim.Target([-200, 350, 80], [4, 6, 0], 0.05, "point", kind="point")]
    y = sim.propagate(x, num.fs, num.fc_hz, sim.paths(tx, rx, num.fc_hz, 0, targets,
                                                      [sim.Scatterer([300, -150, 20], 2000)]),
                      sim.noise_mw(num.fs, rx.nf_db), rng=rng)
    cfg = SensingConfig(max_range_m=1500, range_reference="absolute",
                        baseline_m=float(np.linalg.norm(tx.pos - rx.pos)))
    res = TxTapNode("p", num, cfg, cpi_s=0.04).process(x, y, max_cpis=1)[0]
    out = {}
    for tg in targets:
        rho = float(bistatic_excess(tg.pos0, tx.pos, rx.pos))
        hits = [d for d in res.detections if abs(d.excess_range_m - rho) < 12]
        out[tg.name] = hits[0] if hits else None
    return out


def test_rotor_micro_doppler_separates_drone_and_bird():
    for seed in (1, 2):
        d = _nr_scene(seed)
        assert d["drone"] is not None and d["drone"].md is not None
        assert d["drone"].md["label"] == "drone" and d["drone"].llr_drone >= 2
        assert d["drone"].md["spread_hz"] > 300                     # wide rotor sidebands
        assert d["bird"].md["label"] in ("bird", "unknown") and d["bird"].llr_drone < 2
        assert d["point"].llr_drone < 2                            # no rotors -> never a drone


def test_tracker_accumulates_class_evidence():
    tr = Tracker()

    class D:
        def __init__(self, llr):
            self.llr_drone = llr
    for k in range(4):
        t = 0.1 * k
        drone = Fix(np.array([100 + t, 0, 100.0]), np.zeros(3), np.diag([25, 25, 400, 1, 1, 1.0]), 1, 3, t,
                    [D(1.2), D(0.4), D(0.0)])
        bird = Fix(np.array([-400 - t, 300, 60.0]), np.zeros(3), np.diag([25, 25, 400, 1, 1, 1.0]), 1, 3, t,
                   [D(-1.5), D(-0.5), D(0.0)])
        tracks = tr.update([drone, bird], t)
    cls = sorted((t_.x[0] > 0, t_.category) for t_ in tracks)
    assert cls == [(False, "bird"), (True, "drone")]


def test_lte_passive_node_is_detection_only():
    from isac.numerology import lte_carrier
    node = LtePassiveNode("p", lte_carrier(10, 2.6e9), SensingConfig())
    assert node.cfg.micro_doppler is False
