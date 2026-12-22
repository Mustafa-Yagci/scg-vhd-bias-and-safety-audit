# Which Heart Diseases Can a Chest Accelerometer & Gyroscope Detect Without ECG?

**A 4-Cohort (225-Subject, 307-Recording) Audit, Definitive Diagnostic Boundary, and Engineering Roadmap**

- **Full Paper (IEEE 8-Page PDF):** [`paper/ECG_Free_SCG_GCG_Diagnostic_Boundary_IEEE.pdf`](paper/ECG_Free_SCG_GCG_Diagnostic_Boundary_IEEE.pdf)
- **Author:** Mustafa Yağcı — Department of Engineering, Università degli Studi di Palermo (UNIPA)

---

## What Is This Project About? (Plain-Language Overview)

Every heartbeat has two sides: first, an electrical spark tells the heart muscle to contract (**ECG** measures this); about a tenth of a second later, a tiny mechanical vibration travels through the chest wall (**SCG** measures this linear vibration with an accelerometer, and **GCG** measures the subtle rotational twist with a gyroscope).

Over the past few years, several machine-learning papers have reported **95%–99% accuracy** for detecting aortic stenosis and heart valve diseases using a chest motion sensor alone. We wanted to ask an honest, practical question: **Do those headline numbers actually come from cardiac mechanics, or are they inflated by hidden shortcuts—like splitting the same patient's heartbeats across train and test sets (data leakage) or mixing two hospitals with different sensors and age groups?**

To find the real boundary without fooling ourselves, we audited **4 independent open-access cohorts totaling 225 unique subjects (307 recordings)** with **zero data leakage** and **100% ECG-free inference**:
1. **CEBSDB** — 20 healthy volunteers (60 resting/music recordings + 20 real walking stress tests)
2. **VHD-100** — 100 clinical valvular heart disease patients from two hospitals (axis-corrected 6-axis SCG+GCG)
3. **SCG-RHC** — 73 heart failure patients undergoing invasive right-heart catheterization (83 recordings with direct pressure measurements)
4. **SensSmartTech** — 32 healthy volunteers recorded at rest and during **142.2 bpm** post-exercise sinus tachycardia

**The Bottom Line:**
- **Works reliably today (≥ 0.85):** Beat-to-beat heart rate / HRV timing (**96.5%–100.0% F1**) and **active irregular Arrhythmia / AFib-like rhythm screening** (single-hospital AUC **0.961**, zero-shot external hospital transfer **0.770**, **0.0% false alarms** during 142 bpm exercise tachycardia, and **0.8% false alarms** during 0 dB walking).
- **Real signal, but not ready for standalone diagnosis (0.64–0.84):** Left-ventricular wall thickening (**0.732**), right-ventricular dysfunction `TAPSE < 17 mm` (**0.710**), reduced ejection fraction `EF < 55%` (**0.708**), and severe hemodynamic aortic stenosis (**0.650**).
- **Not reliably separable from a single uncalibrated snapshot (< 0.64):** Moderate valvular regurgitations/stenoses (`MR` 0.448, `MS` 0.499, `AR` 0.526, center-confounded `AS` 0.348) and cross-patient invasive catheter pressures (`PCWP` 0.620, `PAM` 0.628).

---

## Visual Walkthrough of Every Result

### 1. What a Heartbeat Looks Like Mechanically (S1 and S2 Bursts)
![S1+S2 Ensemble Templates](results/figures/fig_s1_s2_template_as_vs_nonas.png)

> **What is happening here?**  
> This is the average 600 ms chest vibration of a single heartbeat across 100 valve-disease patients, extracted without ECG. The blue window marks **S1** (when the heart contracts and opens its outlet valve) and the yellow window marks **S2** (when pumping finishes and the valve closes). Notice how the average red and blue curves separate slightly, yet their shaded error bands overlap heavily—visually explaining why waveform shape alone struggles to separate every individual patient cleanly.

---

### 2. Catching Heartbeats Without ECG Across All 4 Cohorts
![Four-Cohort Beat Validation](results/figures/fig1_four_cohort_step4_validation.png)

> **What is happening here?**  
> The left bars show what percentage of true ECG heartbeats our chest-motion algorithm caught, and the right bars show how many milliseconds off the beat-to-beat timing was. Resting healthy subjects (CEBSDB and SensSmartTech) are virtually perfect (**~100% F1**, **~2 ms** error). Even when heart rate jumps to **142 bpm** after exercise (orange bar), **99.3%** of beats are still captured. The purple bar (`SCG-RHC`) transparently shows how upper-chest placement and catheter-lab noise push timing error to 29 ms.

---

### 3. The Hidden Hardware & Hospital Trap in VHD-100
![Hardware and Center Confounding Audit](results/figures/fig_hardware_and_center_audit_v3.png)

> **What is happening here?**  
> Reading the raw VHD-100 MATLAB files line by line revealed a huge trap: the tall red bar on the left shows that the 9 US patients sampled at 512 Hz have **2.1× stronger vibration amplitude** than everyone else, and all 30 US patients are elderly Aortic Stenosis cases (~83 years old). When you pool both hospitals together, a model does not learn the valve disease—it simply learns which hospital and age group the recording came from (hospital discrimination AUC = **0.992**). Moving inside a single hospital (`CP-only`, right panel) tells the truth: **Arrhythmia** (green) stays rock-solid, while Aortic Stenosis (red) drops to chance level.

---

### 4. The "Leakage Staircase" Explaining Published >95% Aortic Stenosis Claims
![Four-Regime Leakage Staircase](results/figures/fig2_three_tier_leakage_staircase.png)

> **What is happening here?**  
> Each condition has four bars side by side. Every **red bar** sits at **0.97–0.99** because splitting heartbeats from the same person across train and test sets lets the model memorize that person's chest like a fingerprint. Look at **AS (Aortic Stenosis)**: it drops down a staircase from **0.97** (red, beat leak) → **0.85** (orange, two hospitals mixed) → **0.35** (green, single hospital). Now look at **Arrhythmia** on the far left: all four bars stay at **0.96–0.99**, proving its signal is genuinely physiological.

---

### 5. Adding the Gyroscope: Full 6-Axis Kinocardiography
![6-Axis Kinocardiography Comparison](results/figures/fig3_kinocardiography_gcg_lvh_and_vhd.png)

> **What is happening here?**  
> We added rotational gyroscope and angular-acceleration features to linear SCG and evaluated all 13 primary VHD-100 targets with 95% confidence intervals. The dashed red line at **0.50** is a coin flip. Whenever a green bar crosses that line (`MultiValve`, `MS`, `MR`), the result is indistinguishable from chance. The gyroscope's cleanest real gains appear in right-ventricular dysfunction (`TAPSE`) and reduced `EF`.

---

### 6. Fixing Class-Imbalance Threshold Blindness with In-Fold Youden-J
![In-Fold Youden-J Calibration](results/figures/fig_youden_and_new_targets_v3.png)

> **What is happening here?**  
> When positive cases are a minority (for example, only 32/100 patients have Reduced EF), a default 0.50 probability cutoff misses most patients (only **28.1%** sensitivity). Tuning the decision threshold strictly inside each training fold with **Youden-J** doubles Reduced EF sensitivity to **56.2%** and lifts AS sensitivity from **51.3%** to **74.4%** without leaking test data.

---

### 7. Zero-Shot External Hospital Test on Heart Failure Patients (SCG-RHC)
![External SCG-RHC Validation](results/figures/fig4_scg_rhc_external_hf_hemodynamics.png)

> **What is happening here?**  
> We took the Arrhythmia model trained solely on VHD-100 and ran it with **zero retraining** on 73 heart failure patients wearing a completely different upper-chest sensor in another hospital. On the left, the blue ROC curve shows it still works (**AUC = 0.770**; within-cohort **0.798**). On the right, the red bars highlight a clear physical limit: a single uncalibrated chest snapshot cannot reliably read absolute invasive catheter pressures (`PAM`, `PCWP`, `CI`) or past chart AF history (`0.520`)—SCG sees the *active rhythm right now*, not medical history.

---

### 8. Real-World Stress Test: 142 bpm Exercise Tachycardia & Walking
![Exercise Tachycardia and Walking Specificity](results/figures/fig5_tachycardia_and_walking_specificity.png)

> **What is happening here?**  
> Shorter bars mean a safer detector (fewer false alarms). The **green bars (Arrhythmia / AFib)** are practically flat at zero: even when a healthy person exercises up to **142 bpm** (**0.0% FPR**) or walks under 0 dB motion noise (**0.8% FPR**), our 5-check `SQI v3` quality gate prevents false alarms. In contrast, the tall orange (`Reduced EF`) and red (`AS`) bars reaching **54%–69% FPR** even at rest prove that waveform-morphology models break down across different sensors without calibration.

---

### 9. The Big Picture: Definitive ECG-Free Diagnostic Boundary Map
![Definitive Diagnostic Boundary Map](results/figures/fig9_diagnostic_boundary_EN.png)

> **What is happening here?**  
> The entire paper in one chart:
> - **Green (≥ 0.85 — Validated Today):** Beat/HRV timing and active Arrhythmia/AFib screening. Why? Because beat-to-beat timing lives in *milliseconds*—changing sensor brand, body weight, or chest thickness does not alter the time between two heartbeats.
> - **Amber (0.64–0.84 — Preliminary Signal):** Wall thickening, TAPSE, Reduced EF, and severe AS carry genuine mechanical signatures, but need simultaneous ECG+echo calibration during training/setup and within-subject baseline (`Δ`) tracking before clinical use.
> - **Red (< 0.64 — Single-Snapshot Insufficient):** Isolated moderate valve lesions and uncalibrated cross-patient catheter pressures are overwhelmed by chest anatomy, BMI, and sensor placement differences.

---

## Repository Structure

```text
scg-vhd-bias-and-safety-audit/
├── paper/
│   └── ECG_Free_SCG_GCG_Diagnostic_Boundary_IEEE.pdf   # Final 8-page IEEE PDF
├── scripts/
│   ├── 01_audit_vhd100_and_sqi.py                      # VHD-100 loader fixes, Youden-J & SQI v3
│   ├── 02_fetch_external_cohorts.py                    # PhysioNet SCG-RHC & SensSmartTech fetcher
│   └── 03_four_cohort_diagnostic_boundary.py           # 4-cohort / 225-subject boundary pipeline
├── results/
│   ├── *.csv, v4_summary_extras.json                   # Verified audit tables across all 4 cohorts
│   └── figures/                                        # All 9 figures used in the final PDF
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt
python scripts/01_audit_vhd100_and_sqi.py
python scripts/02_fetch_external_cohorts.py
python scripts/03_four_cohort_diagnostic_boundary.py
```

## Related Technical Articles

- [Which Heart Diseases Can a Chest Accelerometer Really Detect Without ECG?](https://medium.com/@mrmustafayagci/which-heart-diseases-can-a-chest-accelerometer-really-detect-without-ecg-f3c9ed752a32) (Medium) | [Open Web Mirror](https://mustafa-yagci.github.io/articles/which-heart-diseases-can-a-chest-accelerometer-really-detect-without-ecg/)
- [Why 99% Heart-Disease ML Scores Collapse Under Zero-Leakage Auditing](https://medium.com/@mrmustafayagci/why-99-heart-disease-ml-scores-collapse-under-zero-leakage-auditing-066b740d434d) (Medium) | [Open Web Mirror](https://mustafa-yagci.github.io/articles/why-99-heart-disease-ml-scores-collapse-under-zero-leakage-auditing/)
