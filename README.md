# ECG-Free Clinical Heart Disease Detection From SCG: Center-Confounding Audit & SQI-Gated Walking Safety (VHD-100)

> **Plain-language summary (EN):** Once a chest accelerometer can read heartbeats without ECG (see Paper 1), can it also detect **actual heart diseases**? We test a strictly 100% ECG-free pipeline on **100 clinical patients with Valvular Heart Disease (VHD-100)** using zero-leakage **Nested 5-Fold Cross-Validation**, and uncover two critical real-world realities: **(1) hospital/hardware confounding** makes pooled Aortic Stenosis (`0.862`) collapse inside a single hospital (`0.350–0.443`), while **Reduced EF (`<55%`)** and **Tricuspid Regurgitation (TR)** genuinely survive both same-hospital and cross-hospital transfer; **(2) walking motion** triggers up to `91–100%` false alarms unless gated by Paper 1's 4-check SQI bouncer.
>
> **Sade Özet (TR):** Göğüs ivmeölçeriyle ECG'siz nabız yakalayabildiğimize göre, **gerçek kalp hastalıklarını** da tespit edebilir miyiz? **100 klinik kapak hastası (VHD-100)** üzerinde sıfır sızıntılı **Nested 5-Fold CV** ile denedik ve iki kritik gerçeği ortaya koyduk: **(1) hastane/donanım karışması** yüzünden birleşik Aort Darlığı (`0.862`) tek hastane içinde `0.350–0.443`'e çökerken, **Düşük EF (`<55%`)** ve **Triküspit Yetmezliği (TR)** hem tek hastane hem hastaneler arası ayakta kalıyor; **(2) yürüyüş** SQI kapısı olmadan `%91–%100` yanlış alarm üretiyor.

![Center Confounding Audit](results/figures/fig_center_confounding_audit.png)

---

## Papers (Compiled PDFs Included)
- **English IEEE PDF:** [`paper/SCG_Paper2_VHD_EN.pdf`](paper/SCG_Paper2_VHD_EN.pdf) *(7 pp., verified clean layout)*
- **Turkish IEEE PDF:** [`paper/SCG_Paper2_VHD_TR.pdf`](paper/SCG_Paper2_VHD_TR.pdf) *(6 pp.; note: exported prior to `\FloatBarrier` fix — `paper/overleaf_tr/main.tex` already includes the fix for clean recompilation in Overleaf)*
- **LaTeX / Overleaf Sources:** [`paper/overleaf_en/`](paper/overleaf_en/) and [`paper/overleaf_tr/`](paper/overleaf_tr/)
- **Companion Signal-Processing Paper (Paper 1):** [`Mustafa-Yagci/scg-ecg-free-rr-sqi`](https://github.com/Mustafa-Yagci/scg-ecg-free-rr-sqi)

---

## Key Verified Findings (Zero Data Leakage, 100% ECG-Free)

### 1. The Center-Confounding Audit (China `CP-01..70` @ 256 Hz vs. US `UP-01..30` @ 512 Hz)
Pooled 100-patient Nested CV jumped to **`AS = 0.862`** (`[0.77, 0.94]`), **`CAD = 0.773`**, and **`AR = 0.743`** once we added a `45–115 Hz` murmur band, `600 ms` S1–S2 timing (`LVET`, `LVET/RR`, `S2/S1`), and beat-level Morlet CWT+MLP. **However, checking hospital separability exposed a crucial trap:**

| Target | China `CP` Pos | US `UP` Pos | Pooled 100 (`+S1/S2`) | Same-Hospital `CP`-Only (`+S1/S2`) | Cross-Hospital `CP → UP` (Dimensionless) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hospital (`UP` vs `CP`)** | `0/70` | `30/30` | **`0.984`** *(Hardware/Site Leak!)* | — | — |
| Aortic Stenosis (AS)† | `9/70` | `30/30` | `0.845` *(Nested: 0.862)* | **`0.350`** *(Collapses)* | N/A (`30/30` in UP) |
| Coronary History (CAD)† | `4/70` | `23/30` | `0.811` *(Nested: 0.773)* | **`0.383`** *(Collapses)* | `0.441` *(Fails)* |
| **Reduced EF (`<55%`)** | `25/70` | `7/30` | `0.686` *(Nested: **0.770**)* | **`0.645`** *(+HF: **0.675**)* | **`0.689`** *(Raw: 0.708)* |
| **Tricuspid Regurg. (TR)** | `31/70` | `9/30` | `0.685` *(v1: **0.755**)* | **`0.649`** *(v1: **0.719**)* | **`0.714`** *(Raw: 0.725)* |

**Takeaway:** On VHD-100, **Reduced EF** and **TR** are the clinical targets that genuinely survive *both* same-hospital and cross-hospital ECG-free evaluation.

### 2. Dual-Cue SQI Gate Under Real Human Walking (`0 dB` SNR, 20 Healthy Subjects)
Placing Paper 1's 4-check SQI gate (`n_beats ≥ 5`, `NCC_med ≥ 0.82`, `R_LF ≤ 2.0`, `≥ 70%` smooth RR) in front of the disease models abstains on **`84.2%`** of ruined `0 dB` walking windows:
- **Reduced EF:** Ungated FPR `90.8%` → **System Effective FPR `14.2%`** *(residual FPR on accepted 15.8% windows: `89.5%` due to cross-sensor noise-floor shift)*.
- **TR:** Ungated FPR `41.7%` → **System Effective FPR `2.5%`** *(residual FPR on accepted windows: `15.8%`)*.
- **Healthy vs. VHD pre-screen (unseen 10 subjects):** Rest **`1.7%`**, Walk `+5 dB` / `0 dB` **`0.0%`**.
- **Clinical resting acceptance:** On the 100 VHD patients themselves, the strict gate accepts **`46.5%` (`279/600`)** of 10 s windows.

![SQI Walking FPR Reduction](results/figures/fig_sqi_fpr_reduction.png)

---

## Quick Glossary (Kısaltmalar Sözlüğü)
| Term | Plain Meaning | Türkçe Karşılığı |
| :--- | :--- | :--- |
| **VHD** | Valvular Heart Disease (stiff/leaky valves) | Kalp kapak hastalıkları |
| **AS / AR / MS / MR / TR** | Aortic / Mitral / Tricuspid valve lesions | Aort / Mitral / Triküspit kapak lezyonları |
| **EF (`<55%`)** | Ejection Fraction (pumping strength) | Kalbin pompa gücü |
| **LVET** | Left Ventricular Ejection Time (`S2 − S1`) | Kan pompalama süresi |
| **HF (45–115 Hz)** | High-frequency murmur/turbulence band | Kapak üfürümü / türbülans bandı |
| **FPR** | False positive rate on healthy users | Sağlıklıya yanlış hastalık deme %'si |

---

## Repository Structure
```text
scg-vhd-100-center-audit-sqi/
├── paper/
│   ├── SCG_Paper2_VHD_EN.pdf    # Compiled English IEEE paper (7 pp.)
│   ├── SCG_Paper2_VHD_TR.pdf    # Compiled Turkish IEEE paper (6 pp.)
│   ├── overleaf_en/             # English LaTeX source (main.tex, references.bib)
│   └── overleaf_tr/             # Turkish LaTeX source (main.tex, references.bib, w/ \FloatBarrier)
├── scripts/
│   ├── vhd_100_patients_scg_disease_analysis.py
│   ├── vhd_generalization_and_false_positive_audit.py
│   ├── vhd_comprehensive_real_audit.py
│   └── paper2_vhd_sota_upgrade.py
├── results/
│   ├── *.csv                    # Nested CV, HF ablation, Center audit & SQI tables
│   └── figures/                 # All 5 publication figures
├── requirements.txt
└── LICENSE
```

## Quick Start
```bash
pip install -r requirements.txt
# Download VHD-100 dataset (Zenodo DOI: 10.5281/zenodo.5279448) into vhd_dataset/Public_version_1_0/
python scripts/paper2_vhd_sota_upgrade.py
```
