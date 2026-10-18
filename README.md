<div align="center">

# 📡 ISAC Counter-Drone

### Turn 5G (and 4G) cell towers into a silent drone-detection network

**Integrated Sensing and Communication (ISAC)**: detect, locate, track **and classify** small drones
using the signals mobile networks already transmit. No new radars, no new spectrum, no new emissions.

[![Tests](https://github.com/ajisrawi/isac-counter-drone/actions/workflows/tests.yml/badge.svg)](https://github.com/ajisrawi/isac-counter-drone/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![5G NR](https://img.shields.io/badge/5G-NR%20(38.211)-7B2FBE)
![4G LTE](https://img.shields.io/badge/4G-LTE%20(36.211)-0A66C2)
![Micro-Doppler](https://img.shields.io/badge/drone%20vs%20bird-micro--Doppler-E11D48)
![Status](https://img.shields.io/badge/status-simulation%20validated-F59E0B)

[Why 5G](#-why-5g-first) •
[How it works](#-how-it-works) •
[Drone or bird?](#-drone-or-bird-5g-micro-doppler) •
[Quick start](#-quick-start) •
[Results](#-results) •
[Deployment](#%EF%B8%8F-deployment-modes) •
[Network rollout](docs/NETWORK_IMPLEMENTATION.md)

</div>

---

## ✨ Why ISAC for counter-drone

| | |
|---|---|
| 🌍 **Wide-area by design** | Coverage follows the mobile network: cities, borders, airports, energy sites, stadiums. No new towers. |
| 🤫 **Silent** | Emits nothing. It cannot be located or jammed like a conventional radar. |
| 🛰️ **Sees "dark" drones** | Works on the drone's *echo*, so it also detects autonomous and fibre-optic drones that send no radio signal. |
| 🚁 **Tells drones from birds** | In 5G, spinning rotor blades leave a micro-Doppler signature that a bird's wing beat does not. |
| 💰 **Software-defined** | Runs inside the operator's RAN and edge cloud, or on SDRs. Mostly software on infrastructure that already exists. |

---

## 📶 Why 5G first

5G is the primary mode of this project. Network-integrated 5G sensing is better on every axis that
matters for counter-drone:

| | 🟣 **5G NR, network-integrated** | 🔵 4G LTE, passive (CRS) |
|---|---|---|
| Known signal | every transmitted resource element | ~5 % (CRS pilots only) |
| Processing gain (100 ms) | **~59 dB** at 20 MHz, more with wider carriers | ~46 dB at 10 MHz |
| Range resolution | **3 m** at 100 MHz (n78) · 7.5 m at 40 MHz | 17 m at 20 MHz |
| Slow-time sampling | **~28 000 symbols/s** (30 kHz SCS) | ~4 000 samples/s |
| Rotor micro-Doppler (drone vs bird) | ✅ | ❌ (aliases) |
| Far-clutter cancellation (ECA) | ✅ | ❌ |
| Needs the operator | yes (Tx-grid tap at DU / fronthaul) | no |

> [!NOTE]
> **Coverage reality.** 5G is mostly urban today. In Jordan, Zain, Orange and Umniah launched n78 in
> 2023 and coverage is still growing. That matches the counter-drone need, which is concentrated around
> cities, airports and critical sites. Where there is no 5G, the passive LTE mode gives detection
> and tracking without classification.

---

## 🧭 How it works

A drone near a cell site reflects a tiny part of that site's downlink signal.
Every **Tx → Rx pair** measures, per drone:

- 📏 **bistatic excess range** `ρ = R_tx + R_rx − baseline`, which puts the drone on an **ellipse** around the two sites
- 🏃 **bistatic range rate** `ρ̇` from the Doppler shift, which gives its **speed**
- 🚁 **micro-Doppler**: rotor blade sidebands around the body Doppler line (5G full grid)

Three or more pairs make the ellipses intersect **at the drone**. A Kalman tracker turns those fixes into
live tracks and accumulates the micro-Doppler evidence into a **drone / bird** verdict.

<div align="center">
<img src="docs/images/multistatic_geometry.png" width="560" alt="Bistatic ellipses from four sensing receivers intersecting at the drone">
</div>

### Signal chain

```mermaid
flowchart TB
    subgraph S1["① Receive: per sensing node"]
        direction LR
        A["📶 IQ samples<br/>RAN tap or SDR"] --> B["⏱️ Align<br/>lag · CFO · PCI"] --> C["〰️ OFDM demod<br/>grid Y"] --> D["🔑 Reference X<br/>full 5G grid · CRS"]
    end
    subgraph S2["② Detect and classify: per sensing node"]
        direction LR
        E["🧹 ECA + static<br/>clutter removal"] --> F["🗺️ Range–Doppler<br/>map"] --> G["🎯 2-D CFAR<br/>detections"] --> H["🚁 Micro-Doppler<br/>rotor evidence"]
    end
    subgraph S3["③ Fuse: edge / MEC"]
        direction LR
        I["📐 Multistatic<br/>localisation"] --> J["🛤️ Kalman tracking<br/>+ drone/bird class"] --> K["🖥️ C2 / map<br/>JSON · UDP"]
    end
    S1 --> S2 --> S3
```

---

## 🚁 Drone or bird? 5G micro-Doppler

Both drones and birds are small, slow, low-flying echoes, so range and Doppler alone cannot tell them
apart. Rotor blades can. Each blade **flashes** when it is broadside to the radio path, adding weak
sidebands that spread **hundreds of Hz to ~2 kHz** around the body line at 3.5 GHz. A bird's wing beat
only modulates within about ±100 Hz.

<img src="docs/images/micro_doppler.png" alt="Rotor blade flashes of a quadcopter vs the narrow line of a bird in 5G NR micro-Doppler">

How [`isac/microdoppler.py`](isac/microdoppler.py) decides, for every 5G detection:

1. 🔇 **Remove the body line**, and the body lines of neighbouring targets, from the detection's slow-time signal.
2. 📊 **Measure extra energy in the rotor band** (150–3000 Hz from the body line) against empty range bins of the same CPI → significance `z`.
3. ⚖️ **Likelihood ratio**: a drone with blades at least −20 dB below the body *would* reach a known `z` at this SNR. Seeing it is drone evidence; not seeing it when it should be visible is bird evidence.
4. 🛤️ **The tracker sums the evidence** over receivers and CPIs. One 40 ms CPI is rarely conclusive at long range, but a few are.

| Simulation (n78, 40 MHz, 40 ms CPI) | Result |
|---|---|
| Single CPI, close range: drone / bird / point target, 8 random seeds | drone **8/8**, bird **7/8** (1 unknown, never drone), point **8/8 unknown** |
| Multistatic demo: 2 drones + 1 bird | all three classified correctly after 2–3 CPIs |

> [!IMPORTANT]
> Blade returns are weak (about −15 to −25 dB below the body at S/C-band), so micro-Doppler needs high SNR.
> It works best within a few hundred metres to ~1 km of the sensing receivers. Beyond that, tracks stay
> **unknown** rather than being guessed. Wider 5G carriers (100 MHz) and longer CPIs extend the range.

---

## 🚀 Quick start

```bash
git clone https://github.com/ajisrawi/isac-counter-drone.git
cd isac-counter-drone
pip install -e ".[dev]"

python -m pytest                                      # ✅ 24 tests (GPU parity test skips without CUDA)
python -m isac demo --plot nr.png --md-plot md.png    # 🟣 5G integrated: 1 gNB, 3 receivers, 2 drones + 1 bird
python -m isac demo lte --plot lte.png                # 🔵 4G passive: 1 eNB + 4 SDR sites
python examples/benchmark.py --stream                 # per-CPI latency, CPU or GPU (pip install -e ".[gpu]")
```

<details>
<summary>📋 Example output (5G NR n78, 40 MHz, two 0.03 m² quadcopters and one bird)</summary>

```text
[rx1] direct-path lag 1405 m, 3 detections
     uav1: truth   283.1 m  -7.98 m/s | det   283.1 m  -7.98 m/s SNR 32.1 dB  micro-Doppler: drone (z +4.6)
     uav2: truth  1093.2 m  +6.27 m/s | det  1093.2 m  +6.24 m/s SNR 28.6 dB  micro-Doppler: unknown (z +1.6)
     bird1: truth   454.1 m  -6.85 m/s | det   453.9 m  -6.77 m/s SNR 34.9 dB  micro-Doppler: bird (z +0.3)
...
t= 0.200s  fixes=3  confirmed tracks=3
   track 1: pos [ 248. -496.   91.]  vel [-6.1  7.  -0.1]  -> bird1 horiz. error   2.4 m   class bird    p(drone) 0.00
   track 2: pos [-500.  297.   93.]  vel [ -7.  -11.    0.4]  -> uav2 horiz. error   1.2 m   class drone   p(drone) 1.00
   track 3: pos [603. 500. 111.]  vel [12.  -6.  -0.1]  -> uav1 horiz. error   1.2 m   class drone   p(drone) 1.00
```

</details>

---

## 📊 Results

Range–Doppler maps from the end-to-end simulator, with realistic link budgets, thermal noise, static
clutter and unknown receiver timing and frequency offsets. 🔴 circles mark CFAR detections.

**🟣 5G NR, network-integrated mode** (every transmitted resource element known):

<img src="docs/images/rd_maps_nr_integrated.png" alt="5G NR integrated range-Doppler maps">

**🔵 4G LTE, passive mode** (only the always-on CRS pilots regenerated, no operator cooperation):

<img src="docs/images/rd_maps_lte_passive.png" alt="4G LTE passive range-Doppler maps">

| Scenario | Per-pair accuracy | Track accuracy | Drone vs bird |
|---|---|---|---|
| 🟣 5G NR integrated · 40 MHz · 40 ms CPI · 3 Rx | ≈ 0.1–1 m range · ≈ 0.05 m/s rate | ≈ **1–2 m** horizontal | ✅ micro-Doppler |
| 🔵 4G LTE passive · 10 MHz · 100 ms CPI · 4 Rx | ≈ 1–5 m range · ≈ 0.1–0.3 m/s rate | ≈ **2 m** horizontal | ❌ |

> [!NOTE]
> These are **simulation** results: free space, ideal GNSS clocks, modelled rotors and wings.
> Expect several times worse in the field. Measuring that is the purpose of the field pilot in the
> [rollout guide](docs/NETWORK_IMPLEMENTATION.md).

---

## 🏗️ Deployment modes

```mermaid
flowchart TB
    subgraph B["🟣 Recommended · Network-integrated 5G / 4G"]
        B1["gNB DU / O-RAN fronthaul<br/>Tx grid tap"] --> B3["Edge sensing node<br/>detection + micro-Doppler"]
        B2["Sensing receivers<br/>GNSS / PTP time"] --> B3
    end
    subgraph A["🔵 Fallback · Passive LTE (no operator needed)"]
        A1["eNB<br/>always-on CRS"] -. reflection .-> A2["SDR + GPSDO<br/>at each site"]
    end
    subgraph C["🟢 Extension · Uplink 5G sensing"]
        C1["UE SRS<br/>known to gNB"] -. reflection .-> C2["gNB receiver"]
    end
```

| | 🟣 **Integrated 5G / 4G** | 🔵 **Passive LTE** | 🟢 **Uplink 5G** |
|---|---|---|---|
| Operator cooperation | Tx IQ / grid tap | none (reception only) | SRS configuration |
| Known signal | every transmitted RE | CRS, regenerated from cell ID | UE SRS |
| Processing gain (10 MHz, 100 ms) | ~59 dB | ~46 dB | config-dependent |
| Far-clutter cancellation (ECA) | ✅ | ❌ | ✅ |
| Drone vs bird (micro-Doppler) | ✅ | ❌ | ⚠️ needs dense SRS |
| Entry point | `TxTapNode`, `process_grids` | `LtePassiveNode` | `process_grids` |
| Best for | production coverage | fast pilots, covert sites, no 5G | dense urban geometry |

> [!TIP]
> Passive 5G (SSB only) is too sparse in time (one burst per 20 ms) for Doppler, let alone micro-Doppler.
> **For 5G, plan on the integrated mode with the operator.**

➡️ The **step-by-step network rollout** covers approvals, site planning, lab work, field pilot,
O-RAN fronthaul integration, RIC xApp configuration, KPIs and scale-out:
**[docs/NETWORK_IMPLEMENTATION.md](docs/NETWORK_IMPLEMENTATION.md)**

---

## 🛰️ Field use

```bash
# 🟣 5G integrated: gNB Tx tap + sensing receivers on GNSS/PTP time
python -m isac run examples/config_nr_integrated.yaml -v

# 🔵 4G passive: record at each site (GPSDO-locked SDR, native LTE rate), then fuse
python -m isac record --args "driver=uhd" --freq 2655e6 --rate 15.36e6 --seconds 30 --out rx1.cf32
python -m isac run examples/config_lte_passive.yaml -v
```

Every track in the JSON / UDP output carries `"class": "drone" | "bird" | "unknown"` and `"p_drone"`.

<details>
<summary>🐍 Library use (5G integrated)</summary>

```python
from isac import nr_carrier, SensingConfig, TxTapNode

num = nr_carrier(106, 1, 3.5e9)                 # n78, 40 MHz, 30 kHz SCS
node = TxTapNode("gnb-rx1", num, SensingConfig(max_range_m=3000), cpi_s=0.04)

for cpi in node.process(tx_iq, rx_iq):          # complex64 @ 61.44 Msps, common time base
    for d in cpi.detections:
        verdict = d.md["label"] if d.md else "n/a"
        print(f"{d.excess_range_m:7.1f} m  {d.range_rate_mps:+6.2f} m/s  {d.snr_db:4.1f} dB  {verdict}")
```

</details>

---

## 🧩 Software architecture

```mermaid
flowchart LR
    subgraph SN["Sensing node (per Tx/Rx pair)"]
        direction TB
        n1["numerology · ofdm<br/>lte · nr · sequences"] --> n2["sync<br/>reference"]
        n2 --> n3["clutter · processing<br/>cfar · microdoppler"]
    end
    subgraph FC["Fusion centre (edge / MEC)"]
        direction TB
        f1["localize"] --> f2["tracker<br/>+ class"]
    end
    SN -- detections + rotor evidence --> FC
    FC -- classified tracks --> C2["🖥️ C2"]
```

| 📁 Module | Role |
|---|---|
| `numerology.py` `ofdm.py` | NR / LTE frame structure, CP-OFDM |
| `nr.py` `lte.py` `sequences.py` | SS/PBCH block, CRS, PSS, Gold sequences (3GPP 38.211 / 36.211) |
| `sync.py` | Passive LTE acquisition: PSS timing, CFO, half-frame, PCI search |
| `reference.py` | Which resource elements are known: full grid / CRS / SSB |
| `clutter.py` | ECA time-domain cancellation of direct path and static clutter |
| `processing.py` `cfar.py` | Range–Doppler map, 2-D CA-CFAR, detections |
| `microdoppler.py` | Rotor micro-Doppler features, drone/bird likelihood, spectrograms |
| `localize.py` `tracker.py` | Multistatic localisation with ghost rejection, Kalman tracking, class evidence |
| `pipeline.py` | Sensing nodes and fusion centre |
| `backend.py` `stream.py` | numpy / CuPy (GPU) switch; ring-buffer streaming of overlapping CPIs |
| `sim.py` `demo.py` | Physics-based simulator (rotor blades, bird wings) and end-to-end demos |
| `sources.py` `cli.py` | SDR recording (SoapySDR), file replay, JSON / UDP output |

---

## ⚠️ Status and limitations

- ✅ Full chain verified **in simulation**. 24 automated tests run on every push.
- 🔬 The NR and LTE signal generators follow the 3GPP formulas but have **not yet been validated
  against over-the-air captures**. That is the first lab task.
- 🚁 **Micro-Doppler** is modelled, not measured. Real blade returns, TDD uplink gaps in the 5G slow-time
  sampling, and urban moving clutter (traffic, trees) must be checked in the field pilot.
- ⏱️ Real time: on 8 CPU cores (numpy) a 100 ms CPI of LTE 10 MHz takes 56 ms, so passive LTE
  keeps up; NR with ECA (0.7 s at 20 MHz, 2.8 s at 100 MHz) needs the optional **CuPy GPU backend**
  (`backend="auto"`). GPU timings: `python examples/benchmark.py --check`.
- 📐 Known physical limits: **hovering drones** (zero Doppler) are suppressed together with clutter,
  although their rotor sidebands are not; **altitude** accuracy is poor with masts at similar heights.

See section 5 of the [rollout guide](docs/NETWORK_IMPLEMENTATION.md#5-known-limitations-and-mitigations)
for each limitation and its mitigation.

---

<div align="center">

📡 Built for counter-drone protection over 5G / 4G networks in Jordan and the MENA region.

© 2026 · All rights reserved. No license is granted for reuse.

</div>
