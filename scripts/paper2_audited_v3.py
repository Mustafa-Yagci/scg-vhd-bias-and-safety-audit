"""Paper 2 Audited v3 Pipeline (Strictly inside denetleme ve düzeltme/).

Fixes & Upgrades over v2:
  1. Corrected VHD-100 Loader:
     - Flips ax, ay, gx, gy for CP-01..CP-38 per Chenxi Yang's Mat_Convert_CP.m.
     - Reads TRUE sampling rate (CP-01..70 = 256 Hz, UP-01..21 = 256 Hz, UP-22..30 = 512 Hz).
     - Slices annotated [Start, Start + Duration] window BEFORE taking up to 120 s middle segment.
     - Loads ECG_LARA with ECG_LLLA fallback (UP-28) strictly for ground-truth validation / arrhythmia labeling.
  2. Module 1 — 100-Patient Clinical Beat-to-Beat & HRV Validation of Paper 1's Step 4:
     - Validates Step 3 (greedy) vs Step 4 (Viterbi DP) against raw ECG R-peaks & readable expert RR_int
       across all 100 diseased VHD patients.
  3. Module 2 — 9-Target Strict Nested 5-Fold CV with In-Fold SelectKBest + Youden-J Calibration:
     - Adds Target 8: ECG-Confirmed Arrhythmia / AFib-like Rhythm (RMSSD/MeanRR >= 0.10 & pNN50 >= 0.25)
     - Adds Target 9: Echo LV Dilatation (LVIDd >= 55 mm)
     - Tunes SelectKBest(f_classif, k in {12, 25, 45, all}) strictly inside inner 3-fold CV.
     - Calibrates Youden-J threshold strictly from inner OOF inside each outer training fold.
  4. Module 3 — Single-Hospital CP Audit (+ LAD >= 45 mm, TAPSE < 17 mm),
     Hardware Subgroup Breakdown (CP_256 / UP_256 / UP_512), & Dimensionless CP -> UP.
  5. Module 4 — Band-Matched 5-45 Hz Cross-Sensor (Shimmer -> CEBSDB) + SQI v2 vs v3 Walking FPR Audit.
"""
from __future__ import annotations

from pathlib import Path
import csv
import datetime
import json
import os
import sys
import time
import warnings
import numpy as np
import openpyxl
import pywt
import scipy.io
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, correlate, find_peaks, hilbert, resample, sosfiltfilt, welch
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
VHD_DIR = ROOT / "vhd_dataset" / "Public_version_1_0"
MAT_DIR = VHD_DIR / "MAT_Files"
OUT = HERE / "results"
FIG = OUT / "figures"
CACHE_P1 = ROOT / "paper1_sota_results" / "cache"
for d in (OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "makale_1_scg_rr"))
sys.path.insert(0, r"E:\AI_RESEARCH_LAB\08_CODE")
import analyze_cebsdb as cebs_base
import paper1_audited_v3 as p1v3
import paper2_vhd_sota_upgrade as p2v2
import real_walking_and_external_test as rwalk
import stepwise_scg_improvement as st
import vhd_100_patients_scg_disease_analysis as vhd_v1

COMMON_FS = 256.0
RNG_SEED = 42


def parse_start_seconds(val) -> float:
    if val is None:
        return 0.0
    if isinstance(val, datetime.time):
        return float(val.hour * 3600 + val.minute * 60 + val.second + val.microsecond / 1e6)
    if isinstance(val, datetime.timedelta):
        return float(val.total_seconds())
    try:
        return float(val)
    except Exception:
        return 0.0


def parse_duration_seconds(val, fallback: float) -> float:
    if val is None:
        return fallback
    if isinstance(val, datetime.timedelta):
        return float(val.total_seconds())
    if isinstance(val, datetime.time):
        return float(val.hour * 3600 + val.minute * 60 + val.second)
    try:
        v = float(val)
        return v if v > 0 else fallback
    except Exception:
        return fallback


def load_patient_signals_corrected(pid: str):
    """Load 6-axis IMU + ECG with CP-01..38 axis-inversion fix and ECG_LLLA fallback."""
    fpath = MAT_DIR / f"{pid}-Vectors.mat"
    m = scipy.io.loadmat(str(fpath))
    keys = [k for k in m.keys() if not k.startswith("__")]

    def find_key(substr: str):
        for k in keys:
            if substr in k:
                return np.asarray(m[k]).ravel().astype(float)
        return None

    ax = find_key("Accel_LN_X")
    ay = find_key("Accel_LN_Y")
    az = find_key("Accel_LN_Z")
    gx = find_key("Gyro_X")
    gy = find_key("Gyro_Y")
    gz = find_key("Gyro_Z")
    ecg = find_key("ECG_LARA")
    ecg_lead = "ECG_LARA"
    if ecg is None or np.all(~np.isfinite(ecg)) or np.nanstd(ecg) < 1e-12:
        ecg_alt = find_key("ECG_LLLA")
        if ecg_alt is not None and np.nanstd(ecg_alt) > 1e-12:
            ecg = ecg_alt
            ecg_lead = "ECG_LLLA"

    # CRITICAL FIX per Chenxi Yang's Mat_Convert_CP.m:
    # CP-01..CP-38 (CP_Number < 39) have inverted X and Y axes for both accel & gyro.
    if pid.startswith("CP-"):
        cp_num = int(pid.split("-")[1])
        if cp_num < 39:
            ax = -ax
            ay = -ay
            gx = -gx
            gy = -gy

    # Sanitize NaNs if any
    def clean(arr):
        if arr is None:
            return None
        if not np.all(np.isfinite(arr)):
            med = float(np.nanmedian(arr))
            arr = np.where(np.isfinite(arr), arr, med)
        return arr

    return clean(ax), clean(ay), clean(az), clean(gx), clean(gy), clean(gz), clean(ecg), ecg_lead


def load_expert_rr_int(pid: str, kind: str = "ECG", ch: int = 0) -> np.ndarray:
    """Read numeric expert RR_int array (in seconds or ms; normalized to ms) from *-ECG.mat / *-SCG.mat."""
    fpath = MAT_DIR / f"{pid}-{kind}.mat"
    if not fpath.exists():
        return np.array([], dtype=float)
    try:
        m = scipy.io.loadmat(str(fpath))
        cell = m["data"][0, 0]["RR_int"]
        arr = np.asarray(cell[0, ch]).ravel().astype(float)
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if len(arr) and np.median(arr) < 10.0:
            arr = arr * 1000.0
        arr = arr[(arr >= 300.0) & (arr <= 1800.0)]
        return arr
    except Exception:
        return np.array([], dtype=float)


def compute_ecg_arrhythmia_metrics(ecg_256: np.ndarray, exp_rr_ms: np.ndarray):
    """Compute ECG rhythm irregularity metrics (preferring expert RR_int when >= 15 beats)."""
    if len(exp_rr_ms) >= 15:
        rr = exp_rr_ms
        src = "expert_RR_int"
    else:
        r_pk = st.detect_true_ecg_r(ecg_256, int(COMMON_FS))
        rr = np.diff(r_pk) * 1000.0
        rr = rr[(rr >= 300.0) & (rr <= 1800.0)]
        src = "ECG_LARA_R"
    if len(rr) < 10:
        return np.nan, np.nan, np.nan, 0, src
    mean_rr = float(np.mean(rr))
    drr = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(drr ** 2)))
    rmssd_ratio = rmssd / (mean_rr + 1e-9)
    pnn50 = float(np.mean(np.abs(drr) > 50.0))
    label = int((rmssd_ratio >= 0.10) and (pnn50 >= 0.25))
    return rmssd_ratio, pnn50, float(np.std(rr, ddof=1)), label, src


def extract_band_matched_5_45_z(raw_z: np.ndarray, fs_orig: float):
    """Band-matched 5-45 Hz preprocessing BEFORE z-score normalization (eliminates 45-115 Hz ADC noise-floor shift)."""
    sig_256 = p2v2.resample_to_256(raw_z, fs_orig)
    sig_lf = p2v2.bandpass(sig_256, COMMON_FS, 0.5, 4.5)
    sig_bp = p2v2.bandpass(sig_256, COMMON_FS, 5.0, 45.0)
    lf_ratio = float(np.sqrt(np.mean(sig_lf ** 2)) / (np.sqrt(np.mean(sig_bp ** 2)) + 1e-12))

    # Band-pass FIRST, THEN z-score normalize!
    sig_z = (sig_bp - np.mean(sig_bp)) / (np.std(sig_bp) + 1e-12)
    beats, ncc_vals = p1v3.step4_viterbi_parabolic_ncc(sig_z, int(COMMON_FS))

    acc_v2 = p1v3.sqi_v2_accept(beats, ncc_vals, lf_ratio)
    acc_v3 = p1v3.sqi_v3_accept(beats, ncc_vals, lf_ratio)

    # Purely dimensionless 5-45 Hz features: RR ratios + waveform shape + Welch ratios + S1/S2 ratios
    f_rr = vhd_v1.extract_rr_features(beats)
    rr_dl = np.array([
        f_rr[4],  # pNN50
        f_rr[6],  # CV_RR
        f_rr[7],  # skew RR
        f_rr[8],  # kurt RR
        (f_rr[3] / (f_rr[0] + 1e-9)) if f_rr[0] > 0 else 0.0,  # RMSSD / MeanRR
    ], dtype=float)

    env_s = uniform_filter1d(np.abs(hilbert(sig_z)), size=max(3, int(round(0.12 * COMMON_FS))), mode="nearest")
    ptp = float(np.percentile(sig_z, 99) - np.percentile(sig_z, 1))
    sk = float(skew(sig_z))
    ku = float(kurtosis(sig_z))
    env_cv = float(np.std(env_s) / (np.mean(env_s) + 1e-12))
    nper = min(len(sig_z), int(4 * COMMON_FS))
    f, psd = welch(sig_z, fs=COMMON_FS, nperseg=nper)
    tot = float(np.sum(psd)) + 1e-12
    p_low = float(np.sum(psd[(f >= 5) & (f < 15)])) / tot
    p_mid = float(np.sum(psd[(f >= 15) & (f < 30)])) / tot
    p_hi = float(np.sum(psd[(f >= 30) & (f <= 45)])) / tot
    centroid = float(np.sum(f * psd) / tot)
    p_norm = psd / tot
    spec_ent = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))
    ncc_med = float(np.median(ncc_vals)) if len(ncc_vals) else 0.0
    ncc_std = float(np.std(ncc_vals)) if len(ncc_vals) else 0.0

    # 1-axis S1/S2 timing/amplitude ratio
    f_s1s2_1ax, _, _, _ = p2v2.extract_s1_s2_and_beats(sig_z, sig_z, sig_z, beats)
    s1s2_dl = f_s1s2_1ax[[2, 3, 4, 5, 6, 9]]

    feat = np.nan_to_num(np.concatenate([
        rr_dl,
        [ptp, sk, ku, env_cv, p_low, p_mid, p_hi, centroid, spec_ent, ncc_med, ncc_std],
        s1s2_dl,
    ]))
    return acc_v2, acc_v3, lf_ratio, ncc_med, feat


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 800, seed: int = RNG_SEED):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def best_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y_true, probs)
    j = tpr - fpr
    idx = int(np.argmax(j))
    t = float(thr[idx])
    return float(np.clip(t, 0.15, 0.85))


def summarize_with_thresholds(y: np.ndarray, probs: np.ndarray, per_sample_tau: np.ndarray | None = None):
    auc = float(roc_auc_score(y, probs))
    ci_lo, ci_hi = bootstrap_auc_ci(y, probs)
    pr_auc = float(average_precision_score(y, probs))

    preds_50 = (probs >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds_50, labels=[0, 1]).ravel()
    out = {
        "roc_auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi, "pr_auc": pr_auc,
        "bal_acc_50": 100.0 * float(balanced_accuracy_score(y, preds_50)),
        "sens_50": 100.0 * tp / max(1, tp + fn),
        "spec_50": 100.0 * tn / max(1, tn + fp),
        "f1_50": float(f1_score(y, preds_50, zero_division=0)),
    }
    if per_sample_tau is not None:
        preds_yj = (probs >= per_sample_tau).astype(int)
        tn2, fp2, fn2, tp2 = confusion_matrix(y, preds_yj, labels=[0, 1]).ravel()
        out.update({
            "mean_tau_yj": float(np.mean(per_sample_tau)),
            "bal_acc_yj": 100.0 * float(balanced_accuracy_score(y, preds_yj)),
            "sens_yj": 100.0 * tp2 / max(1, tp2 + fn2),
            "spec_yj": 100.0 * tn2 / max(1, tn2 + fp2),
            "f1_yj": float(f1_score(y, preds_yj, zero_division=0)),
        })
    return out


def make_candidate_specs(n_features: int, use_kbest: bool = True):
    k_opts = [12, 25, 45, "all"] if (use_kbest and n_features > 25) else ["all"]
    specs = []
    for k in k_opts:
        k_tag = f"k{k}" if k != "all" else "kall"
        specs.append((f"LR0.2_{k_tag}", k, "LR0.2"))
        specs.append((f"RF4_{k_tag}", k, "RF4"))
        specs.append((f"ET6_{k_tag}", k, "ET6"))
    return specs


def build_estimator(k, kind: str, n_features: int):
    if kind == "LR0.2":
        base = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000)
    elif kind == "RF4":
        base = RandomForestClassifier(n_estimators=160, max_depth=4, class_weight="balanced", random_state=RNG_SEED)
    else:
        base = ExtraTreesClassifier(n_estimators=160, max_depth=6, class_weight="balanced", random_state=RNG_SEED)

    steps = [("sc", StandardScaler())]
    if k != "all" and isinstance(k, int) and k < n_features:
        steps.append(("sel", SelectKBest(score_func=f_classif, k=k)))
    steps.append(("clf", base))
    return Pipeline(steps)


def nested_cv_v3(X: np.ndarray, y: np.ndarray, use_kbest: bool = True, n_outer: int = 5, n_inner: int = 3):
    """Strict Nested Stratified 5-Fold CV with in-fold SelectKBest & in-fold Youden-J threshold."""
    outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=RNG_SEED)
    oof_probs = np.zeros(len(y), dtype=float)
    oof_taus = np.full(len(y), 0.50, dtype=float)
    chosen = []
    n_feat = X.shape[1]
    specs = make_candidate_specs(n_feat, use_kbest=use_kbest)

    for fi, (tr, te) in enumerate(outer.split(X, y)):
        X_tr, y_tr = X[tr], y[tr]
        X_te = X[te]
        inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=RNG_SEED + fi)

        best_auc = -1.0
        best_spec = specs[0]
        best_in_probs = None
        for sname, k, kind in specs:
            in_probs = np.zeros(len(y_tr), dtype=float)
            for itr, iva in inner.split(X_tr, y_tr):
                est = build_estimator(k, kind, n_feat)
                est.fit(X_tr[itr], y_tr[itr])
                in_probs[iva] = est.predict_proba(X_tr[iva])[:, 1]
            sc = roc_auc_score(y_tr, in_probs)
            if sc > best_auc:
                best_auc = sc
                best_spec = (sname, k, kind)
                best_in_probs = in_probs

        chosen.append(best_spec[0])
        tau_fold = best_youden_threshold(y_tr, best_in_probs)
        est_f = build_estimator(best_spec[1], best_spec[2], n_feat)
        est_f.fit(X_tr, y_tr)
        oof_probs[te] = est_f.predict_proba(X_te)[:, 1]
        oof_taus[te] = tau_fold

    return oof_probs, oof_taus, summarize_with_thresholds(y, oof_probs, oof_taus), chosen


def main():
    t0 = time.time()
    wb = openpyxl.load_workbook(str(VHD_DIR / "Summary_Pub_Deidentified.xlsx"), data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    col = {h: i for i, h in enumerate(rows[0])}

    X_v1_scg, X_v1_imu6, X_hf_3ax, X_s1s2, X_dimless = [], [], [], [], []
    X_bm_train = []  # band-matched 5-45 Hz z-axis features for Module 4
    beat_vecs_list = []
    meta, pids, centers, fs_groups = [], [], [], []
    hw_rows = []
    beat_val_rows = []
    arr_labels, arr_ratios, arr_pnn50s, arr_srcs = [], [], [], []

    print("=== LOADING 100 VHD PATIENTS (CORRECTED LOADER + MODULE 1 BEAT VALIDATION) ===", flush=True)
    for r in rows[1:]:
        pid = r[0]
        if not pid or not (str(pid).startswith("CP-") or str(pid).startswith("UP-")):
            continue
        pid = str(pid)
        center = "CP" if pid.startswith("CP-") else "UP"
        fs_orig = float(r[col["Sampling rate(Hz)"]])
        age = float(r[col["Age"]]) if r[col["Age"]] is not None else np.nan
        start_s = parse_start_seconds(r[col["Start"]])
        ax_o, ay_o, az_o, gx_o, gy_o, gz_o, ecg_o, ecg_lead = load_patient_signals_corrected(pid)

        total_dur_s = len(az_o) / fs_orig
        dur_s = parse_duration_seconds(r[col["Duration"]], total_dur_s - start_s)
        a_idx = max(0, min(len(az_o) - 1, int(round(start_s * fs_orig))))
        b_idx = max(a_idx + 1, min(len(az_o), int(round((start_s + dur_s) * fs_orig))))

        # Slice annotated [Start, Start + Duration] first, then middle up to 120 s
        ax_w, ay_w, az_w = ax_o[a_idx:b_idx], ay_o[a_idx:b_idx], az_o[a_idx:b_idx]
        gx_w, gy_w, gz_w = gx_o[a_idx:b_idx], gy_o[a_idx:b_idx], gz_o[a_idx:b_idx]
        ecg_w = ecg_o[a_idx:b_idx] if ecg_o is not None else None

        max_n = int(120 * fs_orig)
        if len(az_w) > max_n:
            s0 = (len(az_w) - max_n) // 2
            e0 = s0 + max_n
        else:
            s0, e0 = 0, len(az_w)
        ax_w, ay_w, az_w = ax_w[s0:e0], ay_w[s0:e0], az_w[s0:e0]
        gx_w, gy_w, gz_w = gx_w[s0:e0], gy_w[s0:e0], gz_w[s0:e0]
        ecg_w = ecg_w[s0:e0] if ecg_w is not None else None

        # Resample to common 256 Hz
        ax = p2v2.resample_to_256(ax_w, fs_orig)
        ay = p2v2.resample_to_256(ay_w, fs_orig)
        az = p2v2.resample_to_256(az_w, fs_orig)
        gx = p2v2.resample_to_256(gx_w, fs_orig)
        gy = p2v2.resample_to_256(gy_w, fs_orig)
        gz = p2v2.resample_to_256(gz_w, fs_orig)
        ecg = p2v2.resample_to_256(ecg_w, fs_orig) if ecg_w is not None else np.zeros_like(az)

        # Hardware subgroup RMS stats (5-45 Hz & 45-115 Hz)
        az_card = p2v2.bandpass(az, COMMON_FS, 5.0, 45.0)
        az_hf = p2v2.bandpass(az, COMMON_FS, 45.0, 115.0)
        rms_card = float(np.sqrt(np.mean(az_card ** 2)))
        rms_hf = float(np.sqrt(np.mean(az_hf ** 2)))
        fs_grp = f"{center}_{int(fs_orig)}"
        hw_rows.append({"pid": pid, "center": center, "fs_orig": int(fs_orig), "subgroup": fs_grp, "age": age, "rms_5_45": rms_card, "hf_over_card": rms_hf / (rms_card + 1e-12)})

        # MODULE 1: Validate Paper 1's Step 3 & Step 4 against raw ECG R-peaks & readable expert RR_int
        refs_ecg = st.detect_true_ecg_r(ecg, int(COMMON_FS))
        refs_ecg = refs_ecg[refs_ecg >= 2.0]
        exp_ecg_rr = load_expert_rr_int(pid, "ECG", ch=0)
        exp_scg_rr = load_expert_rr_int(pid, "SCG", ch=2)

        b_s3, _, _, _, tmpl_info = p2v2.ncc_beats_256(az)
        b_s4, _ = p1v3.step4_viterbi_parabolic_ncc(az, int(COMMON_FS))
        m_s3, _, _ = p1v3.score_beats_v3(refs_ecg, b_s3, warmup=2.0)
        m_s4, _, _ = p1v3.score_beats_v3(refs_ecg, b_s4, warmup=2.0)

        exp_ecg_med_rr = float(np.median(exp_ecg_rr)) if len(exp_ecg_rr) else np.nan
        exp_scg_med_rr = float(np.median(exp_scg_rr)) if len(exp_scg_rr) else np.nan
        beat_val_rows.append({
            "pid": pid, "center": center, "fs_orig": int(fs_orig), "ecg_lead": ecg_lead,
            "s3_f1_150": m_s3["f1_150_pct"], "s3_mae_ms": m_s3["mae_ms"], "s3_r": m_s3["pearson_r"], "s3_cov": m_s3["rr_coverage_pct"],
            "s4_f1_150": m_s4["f1_150_pct"], "s4_se_150": m_s4["se_150_pct"], "s4_ppv_150": m_s4["ppv_150_pct"],
            "s4_mae_ms": m_s4["mae_ms"], "s4_rmse_ms": m_s4["rmse_ms"], "s4_r": m_s4["pearson_r"], "s4_cov": m_s4["rr_coverage_pct"],
            "s4_ecg_sdnn": m_s4["ecg_sdnn"], "s4_scg_sdnn": m_s4["scg_sdnn"], "s4_sdnn_rel_err": m_s4["sdnn_rel_err_pct"],
            "s4_ecg_rmssd": m_s4["ecg_rmssd"], "s4_scg_rmssd": m_s4["scg_rmssd"], "s4_rmssd_rel_err": m_s4["rmssd_rel_err_pct"],
            "exp_ecg_rr_n": len(exp_ecg_rr), "exp_scg_rr_n": len(exp_scg_rr),
            "exp_ecg_med_rr": exp_ecg_med_rr, "exp_scg_med_rr": exp_scg_med_rr,
        })

        # Target 8 label (strictly from ECG, NEVER fed as feature)
        ar_ratio, ar_pnn50, _ar_sdnn, ar_lbl, ar_src = compute_ecg_arrhythmia_metrics(ecg, exp_ecg_rr)
        arr_labels.append(ar_lbl); arr_ratios.append(ar_ratio); arr_pnn50s.append(ar_pnn50); arr_srcs.append(ar_src)

        # Feature extraction (100% ECG-free, using Step 4 beats!)
        f_rr = vhd_v1.extract_rr_features(b_s4)
        t_med = tmpl_info[1] if tmpl_info else 0.0
        t_std = tmpl_info[2] if tmpl_info else 0.0

        f_ax = vhd_v1.extract_axis_morph_features(ax, COMMON_FS)
        f_ay = vhd_v1.extract_axis_morph_features(ay, COMMON_FS)
        f_az = vhd_v1.extract_axis_morph_features(az, COMMON_FS)
        e_tot = f_ax[0] ** 2 + f_ay[0] ** 2 + f_az[0] ** 2 + 1e-12
        ratios_scg = np.array([f_ax[0] ** 2 / e_tot, f_ay[0] ** 2 / e_tot, f_az[0] ** 2 / e_tot, t_med, t_std])
        f_v1_scg = np.concatenate([f_rr, f_ax, f_ay, f_az, ratios_scg])

        f_gx = vhd_v1.extract_axis_morph_features(gx, COMMON_FS)
        f_gy = vhd_v1.extract_axis_morph_features(gy, COMMON_FS)
        f_gz = vhd_v1.extract_axis_morph_features(gz, COMMON_FS)
        f_v1_imu6 = np.concatenate([f_v1_scg, f_gx, f_gy, f_gz])

        mag_raw = np.sqrt((ax - np.mean(ax)) ** 2 + (ay - np.mean(ay)) ** 2 + (az - np.mean(az)) ** 2)
        f_hf = np.concatenate([
            p2v2.extract_hf_features_1axis(ax),
            p2v2.extract_hf_features_1axis(ay),
            p2v2.extract_hf_features_1axis(az),
            p2v2.extract_hf_features_1axis(mag_raw),
        ])

        f_s1s2, _, beat_tensors, _ = p2v2.extract_s1_s2_and_beats(ax, ay, az, b_s4)
        bvecs = np.asarray([p2v2.beat_to_cwt_vector(bt) for bt in beat_tensors], dtype=float) if len(beat_tensors) else np.zeros((0, 130))

        # Dimensionless vector for cross-center CP -> UP
        rr_dl = f_rr[[4, 6, 7, 8]]
        f_dl = np.concatenate([rr_dl, f_ax[1:], f_ay[1:], f_az[1:], ratios_scg, f_hf, f_s1s2[[2, 3, 4, 5, 6, 9, 10, 11]]])

        # Band-matched 5-45 Hz z-axis feature (60 s middle) for Module 4
        mid_z = az[: min(len(az), int(60 * COMMON_FS))]
        _, _, _, _, f_bm = extract_band_matched_5_45_z(mid_z, COMMON_FS)

        X_v1_scg.append(f_v1_scg)
        X_v1_imu6.append(f_v1_imu6)
        X_hf_3ax.append(f_hf)
        X_s1s2.append(f_s1s2)
        X_dimless.append(f_dl)
        X_bm_train.append(f_bm)
        beat_vecs_list.append(bvecs)
        meta.append(r); pids.append(pid); centers.append(center); fs_groups.append(fs_grp)

    X_v1_scg = np.nan_to_num(np.asarray(X_v1_scg))
    X_v1_imu6 = np.nan_to_num(np.asarray(X_v1_imu6))
    X_hf_3ax = np.nan_to_num(np.asarray(X_hf_3ax))
    X_s1s2 = np.nan_to_num(np.asarray(X_s1s2))
    X_dimless = np.nan_to_num(np.asarray(X_dimless))
    X_bm_train = np.nan_to_num(np.asarray(X_bm_train))
    centers = np.asarray(centers)
    arr_labels = np.asarray(arr_labels, dtype=int)

    X_plus_hf = np.hstack([X_v1_scg, X_hf_3ax])
    X_plus_hf_s1s2 = np.hstack([X_v1_scg, X_hf_3ax, X_s1s2])
    X_full_6ax = np.hstack([X_v1_imu6, X_hf_3ax, X_s1s2])

    with (OUT / "vhd_100_clinical_beat_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(beat_val_rows[0].keys()))
        w.writeheader(); w.writerows(beat_val_rows)

    def smed(vals):
        a = [float(v) for v in vals if v is not None and np.isfinite(v)]
        return float(np.median(a)) if a else float("nan")

    print(f"Loaded {len(pids)} VHD patients in {time.time()-t0:.1f}s.", flush=True)
    print(f"[Module 1 — 100 Diseased VHD Clinical Beat Validation]:", flush=True)
    print(f"  Step 3 (Greedy)   : Med F1_150={smed([x['s3_f1_150'] for x in beat_val_rows]):5.1f}% | Med RR MAE={smed([x['s3_mae_ms'] for x in beat_val_rows]):5.2f} ms | Med r={smed([x['s3_r'] for x in beat_val_rows]):.3f}", flush=True)
    print(f"  Step 4 (ViterbiDP): Med F1_150={smed([x['s4_f1_150'] for x in beat_val_rows]):5.1f}% | Med RR MAE={smed([x['s4_mae_ms'] for x in beat_val_rows]):5.2f} ms | Med r={smed([x['s4_r'] for x in beat_val_rows]):.3f} | SDNN rel err={smed([x['s4_sdnn_rel_err'] for x in beat_val_rows]):5.1f}%", flush=True)
    print(f"  Expert RR_int readable: ECG={sum(1 for x in beat_val_rows if x['exp_ecg_rr_n']>0)}/100 | SCG={sum(1 for x in beat_val_rows if x['exp_scg_rr_n']>0)}/100", flush=True)
    cp_arr = int(arr_labels[centers == "CP"].sum())
    up_arr = int(arr_labels[centers == "UP"].sum())
    print(f"  Target 8 (Arrhythmia/AFib-like): {int(arr_labels.sum())}/100 (CP={cp_arr}/70, UP={up_arr}/30)", flush=True)

    # Hardware subgroup summary
    hw_summary = []
    for sg in ("CP_256", "UP_256", "UP_512"):
        sub = [h for h in hw_rows if h["subgroup"] == sg]
        ages = [h["age"] for h in sub if np.isfinite(h["age"])]
        hw_summary.append({
            "subgroup": sg, "n": len(sub),
            "age_mean": round(float(np.mean(ages)), 1), "age_sd": round(float(np.std(ages, ddof=1)), 1),
            "rms_5_45_median": round(smed([h["rms_5_45"] for h in sub]), 5),
            "hf_over_card_median": round(smed([h["hf_over_card"] for h in sub]), 4),
        })
    with (OUT / "hardware_subgroup_breakdown_v3.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(hw_summary[0].keys()))
        w.writeheader(); w.writerows(hw_summary)
    print("[Module 3 — Hardware Subgroup Breakdown]:", hw_summary, flush=True)

    # Targets (9 total)
    def get_bin(cname):
        return np.array([1 if r[col[cname]] == 1 else 0 for r in meta], dtype=int)
    ef_vals = np.array([float(r[col["Ejection fraction (%)"]]) for r in meta])
    lvidd_vals = np.array([float(r[col["Left ventricular end diastolic dimension (mm)"]]) if r[col["Left ventricular end diastolic dimension (mm)"]] is not None else np.nan for r in meta])

    targets = [
        ("Aortic Stenosis (AS)", "AS", get_bin("Moderate or greater AS")),
        ("Mitral Regurgitation (MR)", "MR", get_bin("Moderate or greater MR")),
        ("Tricuspid Regurgitation (TR)", "TR", get_bin("moderate or greater TR")),
        ("Aortic Regurgitation (AR)", "AR", get_bin("Moderate or greater AR")),
        ("Mitral Stenosis (MS)", "MS", get_bin("Moderate or greater MS")),
        ("Reduced EF (<55%)", "Reduced_EF", (ef_vals < 55.0).astype(int)),
        ("Coronary History (CAD/PCI)", "CAD", np.array([1 if (r[col["History of CABG"]]==1 or r[col["History of PCI"]]==1 or r[col["History of MI"]]==1) else 0 for r in meta])),
        ("Arrhythmia / AFib-like (ECG)", "Arrhythmia", arr_labels),
        ("LV Dilatation (LVIDd>=55mm)", "LVIDd>=55", (lvidd_vals >= 55.0).astype(int)),
    ]

    # -----------------------------------------------------------------------
    # MODULE 2: 9-TARGET NESTED 5-FOLD CV (SELECTKBEST + YOUDEN-J)
    # -----------------------------------------------------------------------
    print("\n=== MODULE 2: 9-TARGET STRICT NESTED 5-FOLD CV (SelectKBest + Youden-J) ===", flush=True)
    nested_rows = []
    fs_ablation_rows = []
    roc_store = {}

    for tname, tshort, y in targets:
        p_v1, _, m_v1, _ = nested_cv_v3(X_v1_scg, y, use_kbest=False)
        p_6ax_nok, _, m_6ax_nok, _ = nested_cv_v3(X_full_6ax, y, use_kbest=False)
        p_6ax_k, t_6ax_k, m_6ax_k, ch_k = nested_cv_v3(X_full_6ax, y, use_kbest=True)
        p_mlp, m_mlp = p2v2.beat_level_mlp_cv_oof(beat_vecs_list, y)

        # Ensemble: 0.65 * Tabular(6-Ax + SelectKBest) + 0.35 * CWT-MLP
        p_ens = 0.65 * p_6ax_k + 0.35 * p_mlp
        # Compute outer-fold Youden threshold for ensemble using only training-fold tau from tabular (leak-free)
        m_ens = summarize_with_thresholds(y, p_ens, t_6ax_k)

        fs_ablation_rows.append({
            "disease": tname, "short": tshort, "positives": int(y.sum()),
            "v1_scg_auc": round(m_v1["roc_auc"], 4),
            "full_6ax_no_kbest_auc": round(m_6ax_nok["roc_auc"], 4),
            "full_6ax_kbest_auc": round(m_6ax_k["roc_auc"], 4),
            "delta_kbest": round(m_6ax_k["roc_auc"] - m_6ax_nok["roc_auc"], 4),
            "cwt_mlp_auc": round(m_mlp["roc_auc"], 4),
            "ensemble_v3_auc": round(m_ens["roc_auc"], 4),
            "chosen_folds": ",".join(ch_k),
        })

        nested_rows.append({
            "disease": tname, "short": tshort, "positives": int(y.sum()),
            "auc_6ax_kbest": round(m_6ax_k["roc_auc"], 4),
            "auc_ens_v3": round(m_ens["roc_auc"], 4),
            "ci_lo": round(m_ens["ci_lo"], 4), "ci_hi": round(m_ens["ci_hi"], 4),
            "pr_auc": round(m_ens["pr_auc"], 4),
            "bal_acc_50": round(m_ens["bal_acc_50"], 1),
            "sens_50": round(m_ens["sens_50"], 1), "spec_50": round(m_ens["spec_50"], 1),
            "f1_50": round(m_ens["f1_50"], 3),
            "mean_tau_yj": round(m_ens["mean_tau_yj"], 3),
            "bal_acc_yj": round(m_ens["bal_acc_yj"], 1),
            "sens_yj": round(m_ens["sens_yj"], 1), "spec_yj": round(m_ens["spec_yj"], 1),
            "f1_yj": round(m_ens["f1_yj"], 3),
        })
        roc_store[tshort] = (y, p_ens, m_ens)

        print(
            f"  {tshort:11s} (n={int(y.sum()):2d}) | v1={m_v1['roc_auc']:.3f} | 6Ax={m_6ax_nok['roc_auc']:.3f}->KBest={m_6ax_k['roc_auc']:.3f} "
            f"| Ens={m_ens['roc_auc']:.3f} [{m_ens['ci_lo']:.2f}-{m_ens['ci_hi']:.2f}] | "
            f"Sens 0.50:{m_ens['sens_50']:4.1f}% -> YJ:{m_ens['sens_yj']:4.1f}% (BalAcc {m_ens['bal_acc_50']:4.1f}%->{m_ens['bal_acc_yj']:4.1f}%)",
            flush=True,
        )

    with (OUT / "nested_cv_v3_all9_targets.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(nested_rows[0].keys()))
        w.writeheader(); w.writerows(nested_rows)
    with (OUT / "feature_selection_ablation_v3.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(fs_ablation_rows[0].keys()))
        w.writeheader(); w.writerows(fs_ablation_rows)

    # -----------------------------------------------------------------------
    # MODULE 3: CP-ONLY SINGLE-HOSPITAL AUDIT + DIMENSIONLESS CP -> UP
    # -----------------------------------------------------------------------
    print("\n=== MODULE 3: CP-ONLY SINGLE-HOSPITAL AUDIT & CP -> UP ===", flush=True)
    cp_mask = centers == "CP"
    up_mask = centers == "UP"

    # Hospital UP vs CP baseline
    _, _, m_hosp, _ = nested_cv_v3(X_full_6ax, up_mask.astype(int), use_kbest=False)
    print(f"  [Confounding Baseline] Hospital UP vs CP AUC = {m_hosp['roc_auc']:.3f}", flush=True)

    cp_rows = []
    # Add LAD >= 45 mm and TAPSE < 17 mm strictly inside CP
    cp_extra = []
    lad_vals = np.array([float(r[col["LAD (mm)"]]) if r[col["LAD (mm)"]] is not None else np.nan for r in meta])
    tapse_vals = np.array([float(r[col["TAPSE"]]) if r[col["TAPSE"]] is not None else np.nan for r in meta])
    for tname, tshort, y in targets:
        y_cp = y[cp_mask]
        if len(np.unique(y_cp)) < 2 or int(y_cp.sum()) < 5 or int((1 - y_cp).sum()) < 5:
            cp_rows.append({"target": tname, "cp_n": int(cp_mask.sum()), "cp_pos": int(y_cp.sum()), "cp_auc_kbest": np.nan})
            continue
        _, _, m_cp, _ = nested_cv_v3(X_full_6ax[cp_mask], y_cp, use_kbest=True)
        cp_rows.append({"target": tname, "cp_n": int(cp_mask.sum()), "cp_pos": int(y_cp.sum()), "cp_auc_kbest": round(m_cp["roc_auc"], 4)})
        print(f"  CP-only {tshort:11s} (pos={int(y_cp.sum()):2d}/70) | AUC={m_cp['roc_auc']:.3f}", flush=True)

    for ename, vals, cond_fn in [
        ("LAD >= 45 mm (CP only)", lad_vals, lambda v: v >= 45.0),
        ("TAPSE < 17 mm (CP only)", tapse_vals, lambda v: v < 17.0),
    ]:
        ok = cp_mask & np.isfinite(vals)
        ye = cond_fn(vals[ok]).astype(int)
        if len(np.unique(ye)) == 2 and min(ye.sum(), len(ye) - ye.sum()) >= 5:
            _, _, me, _ = nested_cv_v3(X_full_6ax[ok], ye, use_kbest=True)
            cp_rows.append({"target": ename, "cp_n": int(ok.sum()), "cp_pos": int(ye.sum()), "cp_auc_kbest": round(me["roc_auc"], 4)})
            print(f"  CP-only {ename:24s} (pos={int(ye.sum()):2d}/{int(ok.sum())}) | AUC={me['roc_auc']:.3f}", flush=True)

    with (OUT / "cp_only_single_hospital_audit_v3.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cp_rows[0].keys()))
        w.writeheader(); w.writerows(cp_rows)

    cc_rows = []
    for tname, tshort, y in targets:
        up_pos = int(y[up_mask].sum())
        if len(np.unique(y[up_mask])) < 2 or len(np.unique(y[cp_mask])) < 2:
            cc_rows.append({"disease": tname, "cp_pos": int(y[cp_mask].sum()), "up_pos": up_pos, "v1_raw_auc": np.nan, "dimless_auc": np.nan})
            continue
        def fit_pred(X_in):
            m1 = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000))])
            m2 = RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=RNG_SEED)
            m1.fit(X_in[cp_mask], y[cp_mask]); m2.fit(X_in[cp_mask], y[cp_mask])
            return 0.5 * m1.predict_proba(X_in[up_mask])[:, 1] + 0.5 * m2.predict_proba(X_in[up_mask])[:, 1]
        a_raw = float(roc_auc_score(y[up_mask], fit_pred(X_v1_scg)))
        a_dl = float(roc_auc_score(y[up_mask], fit_pred(X_dimless)))
        cc_rows.append({"disease": tname, "cp_pos": int(y[cp_mask].sum()), "up_pos": up_pos, "v1_raw_auc": round(a_raw, 4), "dimless_auc": round(a_dl, 4)})
        print(f"  CP->UP {tshort:11s} (UP={up_pos:2d}/30) | Raw={a_raw:.3f} -> Dimless={a_dl:.3f}", flush=True)

    with (OUT / "cross_center_dimensionless_v3.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cc_rows[0].keys()))
        w.writeheader(); w.writerows(cc_rows)

    # -----------------------------------------------------------------------
    # MODULE 4: BAND-MATCHED 5-45 Hz CROSS-SENSOR + SQI v2 vs v3 WALKING FPR
    # -----------------------------------------------------------------------
    print("\n=== MODULE 4: BAND-MATCHED 5-45 Hz CROSS-SENSOR + SQI v2 vs v3 FPR ===", flush=True)
    cond_windows = {"Rest": [], "Walk_+5dB": [], "Walk_0dB": []}
    for i in range(1, 21):
        rec = f"b{i:03d}"
        h, _ecg, raw, _ = cebs_base.load_record(rec)
        fs_c = int(h.fs)
        raw60 = raw[: min(len(raw), 60 * fs_c)]
        d_w = np.load(CACHE_P1 / f"walk_{i}.npz")
        walk_az, fs_w = d_w["az"].astype(float), int(d_w["fs"])
        w5 = rwalk.inject_real_walking_noise(raw60, fs_c, walk_az, fs_w, 5.0)
        w0 = rwalk.inject_real_walking_noise(raw60, fs_c, walk_az, fs_w, 0.0)
        w_len = 10 * fs_c
        for cname, arr in [("Rest", raw60), ("Walk_+5dB", w5), ("Walk_0dB", w0)]:
            for k in range(len(arr) // w_len):
                seg = arr[k * w_len : (k + 1) * w_len]
                acc_v2, acc_v3, _lf, _ncc, feat = extract_band_matched_5_45_z(seg, fs_c)
                cond_windows[cname].append((acc_v2, acc_v3, feat))

    X_rest_all = np.asarray([fw for _, _, fw in cond_windows["Rest"]])
    fpr_rows = []
    wp4_targets = [
        ("Reduced EF (<55%)", targets[5][2]),
        ("Aortic Stenosis (AS)", targets[0][2]),
        ("Tricuspid Regurg. (TR)", targets[2][2]),
        ("Arrhythmia / AFib-like", targets[7][2]),
    ]
    for mlabel, y_m in wp4_targets:
        clf = Pipeline([("sc", StandardScaler()), ("rf", RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=RNG_SEED))])
        clf.fit(X_bm_train, y_m)
        for cname in ("Rest", "Walk_+5dB", "Walk_0dB"):
            f_v2 = np.array([a2 for a2, _, _ in cond_windows[cname]], dtype=bool)
            f_v3 = np.array([a3 for _, a3, _ in cond_windows[cname]], dtype=bool)
            Xw = np.asarray([fw for _, _, fw in cond_windows[cname]])
            preds = clf.predict(Xw)
            fpr_rows.append({
                "model": mlabel, "condition": cname, "n_windows": len(preds),
                "ungated_fpr_pct": round(100.0 * float(np.mean(preds == 1)), 1),
                "v2_eff_fpr_pct": round(100.0 * float(np.sum((preds == 1) & f_v2) / len(preds)), 1),
                "v2_abstain_pct": round(100.0 * float(np.mean(~f_v2)), 1),
                "v3_eff_fpr_pct": round(100.0 * float(np.sum((preds == 1) & f_v3) / len(preds)), 1),
                "v3_abstain_pct": round(100.0 * float(np.mean(~f_v3)), 1),
            })

    # Healthy vs VHD (10 healthy train / 10 healthy unseen test)
    X_hv_tr = np.vstack([X_bm_train, X_rest_all[:60]])
    y_hv_tr = np.concatenate([np.ones(len(X_bm_train), dtype=int), np.zeros(60, dtype=int)])
    clf_hv = Pipeline([("sc", StandardScaler()), ("rf", RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=RNG_SEED))])
    clf_hv.fit(X_hv_tr, y_hv_tr)
    for cname in ("Rest", "Walk_+5dB", "Walk_0dB"):
        sub = cond_windows[cname][60:]
        f_v2 = np.array([a2 for a2, _, _ in sub], dtype=bool)
        f_v3 = np.array([a3 for _, a3, _ in sub], dtype=bool)
        Xw = np.asarray([fw for _, _, fw in sub])
        preds = clf_hv.predict(Xw)
        fpr_rows.append({
            "model": "Healthy vs. VHD", "condition": cname, "n_windows": len(preds),
            "ungated_fpr_pct": round(100.0 * float(np.mean(preds == 1)), 1),
            "v2_eff_fpr_pct": round(100.0 * float(np.sum((preds == 1) & f_v2) / len(preds)), 1),
            "v2_abstain_pct": round(100.0 * float(np.mean(~f_v2)), 1),
            "v3_eff_fpr_pct": round(100.0 * float(np.sum((preds == 1) & f_v3) / len(preds)), 1),
            "v3_abstain_pct": round(100.0 * float(np.mean(~f_v3)), 1),
        })

    for fr in fpr_rows:
        print(
            f"  {fr['model']:22s} | {fr['condition']:9s} | Ung={fr['ungated_fpr_pct']:4.1f}% | "
            f"v2Eff={fr['v2_eff_fpr_pct']:4.1f}% (Abst {fr['v2_abstain_pct']:4.1f}%) | "
            f"v3Eff={fr['v3_eff_fpr_pct']:4.1f}% (Abst {fr['v3_abstain_pct']:4.1f}%)",
            flush=True,
        )

    with (OUT / "sqi_v2_vs_v3_fpr_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(fpr_rows[0].keys()))
        w.writeheader(); w.writerows(fpr_rows)

    # -----------------------------------------------------------------------
    # 5 CLEAN HIGH-DPI FIGURES
    # -----------------------------------------------------------------------
    # Fig 1: 100-Patient Clinical Beat Validation (Step 3 vs Step 4)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    s3_f1 = [r["s3_f1_150"] for r in beat_val_rows if np.isfinite(r["s3_f1_150"])]
    s4_f1 = [r["s4_f1_150"] for r in beat_val_rows if np.isfinite(r["s4_f1_150"])]
    s3_m = [r["s3_mae_ms"] for r in beat_val_rows if np.isfinite(r["s3_mae_ms"])]
    s4_m = [r["s4_mae_ms"] for r in beat_val_rows if np.isfinite(r["s4_mae_ms"])]
    s3_r = [r["s3_r"] for r in beat_val_rows if np.isfinite(r["s3_r"])]
    s4_r = [r["s4_r"] for r in beat_val_rows if np.isfinite(r["s4_r"])]

    for ax, d3, d4, title, yl in [
        (axes[0], s3_f1, s4_f1, "Beat F1 (±150 ms) [%]", "F1 [%]"),
        (axes[1], s3_m, s4_m, "RR Interval MAE [ms]", "MAE [ms]"),
        (axes[2], s3_r, s4_r, "RR Pearson Correlation r", "Pearson r"),
    ]:
        bp = ax.boxplot([d3, d4], tick_labels=["Step 3\n(Greedy NCC)", "Step 4\n(Viterbi DP)"], patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor("#f59e0b"); bp["boxes"][0].set_alpha(0.65)
        bp["boxes"][1].set_facecolor("#16a34a"); bp["boxes"][1].set_alpha(0.65)
        ax.set_title(f"{title}\nMed: {np.median(d3):.2f} → {np.median(d4):.2f}", fontsize=10.5, fontweight="bold")
        ax.set_ylabel(yl)
        ax.grid(axis="y", alpha=0.25)
    axes[1].set_ylim(0, min(200, np.percentile(s3_m + s4_m, 95) * 1.25))
    fig.suptitle("Paper 1 → Paper 2 Clinical Validation: Step 3 vs. Step 4 on 100 Diseased VHD Patients (ECG Reference)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig_vhd100_clinical_beat_validation.png", dpi=180)
    plt.close(fig)

    # Fig 2: Nested CV ROC Curves (All 9 Targets)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    cmap = {
        "Arrhythmia": "#dc2626", "AS": "#2563eb", "LVIDd>=55": "#7c3aed",
        "Reduced_EF": "#16a34a", "TR": "#d97706", "CAD": "#0891b2",
        "MR": "#ec4899", "MS": "#64748b", "AR": "#94a3b8",
    }
    for tshort in ["Arrhythmia", "AS", "LVIDd>=55", "Reduced_EF", "TR", "CAD", "MR", "MS", "AR"]:
        yt, pt, mt = roc_store[tshort]
        fpr_c, tpr_c, _ = roc_curve(yt, pt)
        ax.plot(fpr_c, tpr_c, lw=1.9, color=cmap[tshort], label=f"{tshort}: AUC={mt['roc_auc']:.3f} [{mt['ci_lo']:.2f}-{mt['ci_hi']:.2f}]")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.55)
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Nested 5-Fold CV ROC Curves — All 9 Targets (v3: Corrected Loader + SelectKBest)", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_nested_roc_9targets_v3.png", dpi=180)
    plt.close(fig)

    # Fig 3: Youden-J Calibration Impact (Sens @0.50 vs Sens @Youden-J) & New Targets
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    order = ["Arrhythmia", "AS", "LVIDd>=55", "Reduced_EF", "TR", "CAD", "MR", "MS", "AR"]
    xo = np.arange(len(order))
    s50 = [next(r["sens_50"] for r in nested_rows if r["short"] == s) for s in order]
    syj = [next(r["sens_yj"] for r in nested_rows if r["short"] == s) for s in order]
    b50 = [next(r["bal_acc_50"] for r in nested_rows if r["short"] == s) for s in order]
    byj = [next(r["bal_acc_yj"] for r in nested_rows if r["short"] == s) for s in order]
    bw = 0.36
    axes[0].bar(xo - bw / 2, s50, bw, color="#94a3b8", label="Fixed thr = 0.50")
    axes[0].bar(xo + bw / 2, syj, bw, color="#2563eb", label="In-Fold Youden-J")
    axes[0].set_title("Sensitivity: Fixed 0.50 vs. In-Fold Youden-J", fontsize=10.8, fontweight="bold")
    axes[0].set_ylabel("Sensitivity [%]")
    axes[0].set_ylim(0, 108)
    axes[0].set_xticks(xo); axes[0].set_xticklabels(order, rotation=28, ha="right", fontsize=8.2)
    axes[0].legend(fontsize=8.3); axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(xo - bw / 2, b50, bw, color="#94a3b8", label="Fixed thr = 0.50")
    axes[1].bar(xo + bw / 2, byj, bw, color="#16a34a", label="In-Fold Youden-J")
    axes[1].set_title("Balanced Accuracy: Fixed 0.50 vs. In-Fold Youden-J", fontsize=10.8, fontweight="bold")
    axes[1].set_ylabel("Balanced Accuracy [%]")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(xo); axes[1].set_xticklabels(order, rotation=28, ha="right", fontsize=8.2)
    axes[1].legend(fontsize=8.3); axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("In-Fold Youden-J Threshold Calibration Across All 9 Clinical Targets (Strictly Out-of-Fold)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_youden_and_new_targets_v3.png", dpi=180)
    plt.close(fig)

    # Fig 4: Hardware Subgroup Breakdown (CP_256 vs UP_256 vs UP_512) & CP-only Audit
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    sgs = [h["subgroup"] + f"\n(n={h['n']})" for h in hw_summary]
    rms_v = [h["rms_5_45_median"] for h in hw_summary]
    hf_v = [h["hf_over_card_median"] for h in hw_summary]
    xh = np.arange(len(sgs))
    b1 = axes[0].bar(xh, rms_v, color=["#2563eb", "#0ea5e9", "#dc2626"], width=0.52)
    for b, v in zip(b1, rms_v):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.0018, f"{v:.4f}", ha="center", fontsize=8.8, fontweight="bold")
    axes[0].set_xticks(xh); axes[0].set_xticklabels(sgs, fontsize=9.2)
    axes[0].set_ylabel("Median 5–45 Hz RMS")
    axes[0].set_ylim(0, max(rms_v) * 1.25)
    axes[0].set_title("Hardware RMS Shift (True Sampling Rates)\nOnly UP-22..30 Are 512 Hz!", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    cp_valid = [r for r in cp_rows if np.isfinite(r["cp_auc_kbest"])]
    cp_labels = [r["target"].replace(" (CP only)", "").replace(" (ECG)", "") for r in cp_valid]
    cp_aucs = [r["cp_auc_kbest"] for r in cp_valid]
    yc = np.arange(len(cp_labels))
    bar_cols = ["#16a34a" if a >= 0.70 else ("#f59e0b" if a >= 0.55 else "#dc2626") for a in cp_aucs]
    axes[1].barh(yc, cp_aucs, color=bar_cols, height=0.62)
    axes[1].axvline(0.50, color="k", ls="--", lw=1.0, alpha=0.6)
    axes[1].set_yticks(yc); axes[1].set_yticklabels(cp_labels, fontsize=8.0)
    axes[1].set_xlim(0.25, 1.05)
    axes[1].set_xlabel("Single-Hospital CP-Only Nested CV ROC-AUC")
    axes[1].set_title("CP-Only Audit (Zero Center Confounding, n=70)", fontsize=10.5, fontweight="bold")
    for i, a in enumerate(cp_aucs):
        axes[1].text(a + 0.015, i, f"{a:.2f}", va="center", fontsize=8.0, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle("Center & Hardware Confounding Audit (Corrected Loader: CP-01..38 Flipped + True UP fs)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_hardware_and_center_audit_v3.png", dpi=180)
    plt.close(fig)

    # Fig 5: Band-Matched SQI v2 vs v3 Walking FPR Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    m_list = ["Reduced EF (<55%)", "Aortic Stenosis (AS)", "Tricuspid Regurg. (TR)", "Arrhythmia / AFib-like", "Healthy vs. VHD"]
    short_m = ["Reduced EF", "AS", "TR", "Arrhythmia", "Healthy\nvs VHD"]
    xm = np.arange(len(m_list))
    w3 = 0.25
    for ax, cond, ctitle in zip(axes, ["Walk_+5dB", "Walk_0dB"], ["Moderate Walking (+5 dB SNR)", "Strong Walking (0 dB SNR)"]):
        ung = [next(r["ungated_fpr_pct"] for r in fpr_rows if r["model"] == m and r["condition"] == cond) for m in m_list]
        v2e = [next(r["v2_eff_fpr_pct"] for r in fpr_rows if r["model"] == m and r["condition"] == cond) for m in m_list]
        v3e = [next(r["v3_eff_fpr_pct"] for r in fpr_rows if r["model"] == m and r["condition"] == cond) for m in m_list]
        abst3 = next(r["v3_abstain_pct"] for r in fpr_rows if r["model"] == m_list[0] and r["condition"] == cond)
        ax.bar(xm - w3, ung, w3, color="#dc2626", label="Ungated")
        ax.bar(xm, v2e, w3, color="#f59e0b", label="SQI v2 Effective FPR")
        ax.bar(xm + w3, v3e, w3, color="#16a34a", label="SQI v3 Effective FPR")
        ax.set_title(f"{ctitle}\n(SQI v3 Abstention: {abst3:.1f}%)", fontsize=10.5, fontweight="bold")
        ax.set_xticks(xm); ax.set_xticklabels(short_m, fontsize=8.5)
        ax.set_ylim(0, 110); ax.set_ylabel("False Diagnosis Rate [%]")
        ax.legend(fontsize=8.0, loc="upper right"); ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Band-Matched (5–45 Hz) Cross-Sensor Audit: SQI v2 vs. SQI v3 Walking FPR Reduction", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_sqi_v3_fpr_comparison.png", dpi=180)
    plt.close(fig)

    print(f"\nALL PAPER 2 AUDITED V3 OUTPUTS COMPLETE in {time.time()-t0:.1f}s! Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
