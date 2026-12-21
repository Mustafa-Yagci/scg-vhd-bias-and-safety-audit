# Which Heart Diseases Can a Chest Accelerometer & Gyroscope Detect Without ECG? (4 Cohorts, 225 Unique Subjects)

> **Plain-language summary (EN):** Once a chest motion sensor (SCG + GCG) can read heartbeats without ECG (see Paper 1), which **real heart diseases** can it reliably detect, and where does it hit a physical ceiling? We audited **4 independent open-access cohorts (225 unique subjects, 307 recordings)** — `CEBSDB`, `VHD-100`, `SCG-RHC` (invasive heart-failure catheterization), and `SensSmartTech` (142.2 bpm post-exercise sinus tachycardia) — eliminating beat-level leakage and hospital/hardware confounding. Our results show that **beat-to-beat HRV timing** and **active irregular Arrhythmia / AFib-like rhythm screening** work reliably today across hospitals (`CP-only = 0.961`, zero-shot external `VHD → SCG-RHC = 0.770`, **`0.0%` false alarms during 142 bpm exercise tachycardia**), while structural valve lesions and cross-patient catheter pressures require ECG+echo-anchored calibration and within-subject baseline (`Δ`) tracking.
>
> **Sade Özet (TR):** Göğse takılan bir ivmeölçer ve jiroskop (SCG + GCG), ECG olmadan hangi **gerçek kalp hastalıklarını** güvenle tespit edebilir, hangilerinde fiziksel sınırına çarpar? **4 bağımsız açık erişimli veri setinde (225 benzersiz denek, 307 kayıt)** — `CEBSDB`, `VHD-100`, `SCG-RHC` (invaziv kalp yetmezliği kateterizasyonu) ve `SensSmartTech` (142.2 bpm egzersiz sonrası sinüs taşikardisi) — veri sızıntısı ve hastane/donanım karıştırıcılarını temizleyerek test ettik. **Atım-atım HRV zamanlaması** ve **aktif düzensiz Aritmi / AFib-benzeri ritim taraması** farklı hastanelerde ve 142 bpm egzersiz taşikardisinde (`%0.0` yanlış alarm) güvenle çalışırken, yapısal kapak hastalıkları ve tek-anlık kateter basınçları için eğitimde eş zamanlı ECG+Eko kalibrasyonu ve kişi içi bazal (`Δ`) takip gerekmektedir.

![ECG-Free Diagnostic Boundary Map](results/figures/fig9_diagnostic_boundary_EN.png)

---

## Papers & Overleaf Packages (Cleaned Final Release)
- **Final English IEEE PDF (8 pp., `IEEEtran` Overleaf Compile):** [`paper/SCG_Paper2_VHD_EN.pdf`](paper/SCG_Paper2_VHD_EN.pdf)
- **Final Turkish IEEE PDF (10 pp., Direct Clean Render):** [`paper/SCG_Paper2_VHD_TR.pdf`](paper/SCG_Paper2_VHD_TR.pdf)
- **Final Overleaf Sources (`IEEEtran`, EN & TR):** [`paper/overleaf_en/`](paper/overleaf_en/) · [`paper/overleaf_tr/`](paper/overleaf_tr/)
- **Ready-to-Upload Overleaf ZIPs (Final EN & TR):** [`paper/overleaf_makale2_final_EN.zip`](paper/overleaf_makale2_final_EN.zip) · [`paper/overleaf_makale2_final_TR.zip`](paper/overleaf_makale2_final_TR.zip)
- **Companion Signal-Processing Paper (Paper 1):** [`Mustafa-Yagci/scg-ecg-free-rr-sqi`](https://github.com/Mustafa-Yagci/scg-ecg-free-rr-sqi)

---

## Key Verified Results Across 4 Independent Cohorts (225 Subjects, 307 Recordings)

### 1. Universal ECG-Free Beat Validation (Stage-4 Parabolic + Viterbi DP)
| Cohort | Recordings (`n`) | `f_s` (Hz) | Med. `F1_150` | Med. RR MAE | Med. *r* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CEBSDB** (Healthy Rest/Music) | 60 | 5000 | **100.0%** | 2.27 ms | 0.998 |
| **SensSmartTech** (Rest) | 32 | 1000 | **100.0%** | 2.08 ms | 0.993 |
| **SensSmartTech** (Post-Exercise Tachycardia, 142 bpm) | 32 | 1000 | **99.3%** | 7.12 ms | 0.684 |
| **VHD-100** (Clinical Valve Patients) | 100 | 256 / 512 | **96.5%** | 10.74 ms | 0.941 |
| **SCG-RHC** (HF Catheterization, Upper Chest) | 83 | 500 | **80.0%** | 29.06 ms | 0.722 |

### 2. Three Critical VHD-100 Audit Fixes & Four-Regime Leakage Staircase
Inspecting raw MATLAB files uncovered three major data bugs fixed in v3/v4: (1) negated `ax, ay, gx, gy` axes on `CP-01..38`, (2) true sampling rate (`UP-01..21` are `256 Hz`; only `UP-22..30` are `512 Hz` with a **2.1× RMS jump**), and (3) exact `[Start, Start+Duration]` window slicing + `ECG_LLLA` fallback on `UP-28`.

![Leakage Staircase](results/figures/fig2_three_tier_leakage_staircase.png)

### 3. Definitive ECG-Free Diagnostic Boundary (16 Clinical Targets)
| Performance Tier | Clinical Targets | Honest Score (Single-Center / External) |
| :--- | :--- | :--- |
| **Validated Detection (`≥ 0.85`)** | Beat/RR & HRV Timing; **Active Arrhythmia / AFib-like Rhythm** | `0.965` F1 (`VHD-100`), `0.961` (`CP-only`), `0.984` (Deconfounded), **`0.770`** Zero-Shot `VHD → SCG-RHC`, **`0.0%` FPR** at 142 bpm tachycardia, **`0.8%` FPR** at 0 dB walking |
| **Preliminary Signal (`0.64–0.84`)** | LV Wall Thickening (`≥ 12 mm`), RV Dysfunction (`TAPSE < 17 mm`), Reduced EF (`< 55%`), Severe Hemodynamic AS | `0.732`, `0.710` (6-axis KCG), `0.708`, `0.650` (`CP-only`) — real mechanical signal within one device, but requires calibration before clinical use |
| **Single-Snapshot Insufficient (`< 0.64`)** | `TR` (`0.639`), Invasive `PAM ≥ 25` (`0.628`), `LAD ≥ 45` (`0.623`), Invasive `PCWP ≥ 18` (`0.620`), `LVIDd ≥ 55` (`0.547`), `AR` (`0.526`), `MS` (`0.499`), `ASE LVH` (`0.468`), `MR` (`0.448`), Moderate+ `AS` (`0.348`), `CAD` | Uncalibrated single-snapshot screening across different patients hits a physical ceiling due to anatomy, BMI, placement, and sensor gain shifts |

### 4. Engineering Roadmap to Improve Remaining Targets
1. **Simultaneous ECG + Echocardiography / Catheterization During Training & Initial Calibration** *(daily wearable inference stays 100% ECG-free, while training & personal calibration use ECG PEP + gold-standard echo/RHC labels)*.
2. **Within-Subject Baseline (`Δ`) Tracking** *(track `ΔPCWP`, `ΔLVET`, `ΔS2/S1` relative to each patient's own baseline template)*.
3. **Multi-Center, Age- and Device-Matched Balanced Cohorts** (`n = 300–500+`).
4. **Hardware Fusion** *(6-axis SCG+GCG + 50–500 Hz acoustic PCG microphone + 2–3 standardized chest sites)*.

---

## Repository Structure
```text
scg-vhd-100-center-audit-sqi/
├── paper/
│   ├── SCG_Paper2_VHD_EN.pdf        # Final compiled English IEEE PDF (8 pp.)
│   ├── SCG_Paper2_VHD_TR.pdf        # Final cleaned Turkish IEEE PDF (10 pp.)
│   ├── overleaf_en/                 # Final cleaned English IEEEtran source
│   ├── overleaf_tr/                 # Final cleaned Turkish IEEEtran source
│   ├── overleaf_makale2_final_EN.zip
│   └── overleaf_makale2_final_TR.zip
├── scripts/
│   ├── paper2_audited_v3.py         # VHD-100 axis-flip, true fs, Youden-J & Arrhythmia
│   ├── fetch_and_cache_external_cohorts.py  # PhysioNet SCG-RHC + SensSmartTech fetcher
│   ├── paper2_v4_definitive_boundary.py     # 4-cohort / 225-subject definitive boundary
│   ├── build_final_all.py           # Clean IEEE PDF + Overleaf EN/TR builder
│   └── (legacy v1/v2 scripts)
├── results/
│   ├── *.csv                        # All v2, v3, and v4 4-cohort audit CSVs
│   └── figures/                     # All 9 clean final figures (EN & TR Fig 9)
├── requirements.txt
└── LICENSE
```

## Quick Start
```bash
pip install -r requirements.txt
python scripts/paper2_audited_v3.py
python scripts/fetch_and_cache_external_cohorts.py
python scripts/paper2_v4_definitive_boundary.py
python scripts/build_final_all.py
```
