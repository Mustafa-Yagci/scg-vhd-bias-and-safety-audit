"""Paper 2 (VHD-100) SOTA Upgrade Pipeline — All 5 Work Packages.

Strict Hard Rules enforced:
  1. 100% ECG-free inference (no ECG or .mat fiducial labels ever enter any classifier).
  2. Zero data leakage (every CV split, beat-level CWT-MLP split, and Nested CV is strictly patient-ID grouped).
  3. Reproducible (fixed seeds) and honest reporting (every gain and failure reported verbatim).

Work Packages:
  WP1: 45-115 Hz High-Frequency (HF) Valvular Murmur / Turbulence Band ablation
  WP2: 600 ms [-100, +500 ms] S1+S2 Window -> ECG-Free LVET, LVET/RR, S2/S1, S1/S2 FWHM + AO sanity check
  WP3: Beat-Level Time-Frequency (Morlet CWT) + 600 ms Waveform MLP (patient-grouped) + Ensemble
  WP4: Dual-Cue ECG-Free SQI Gate (from Paper 1) for Walking FPR Reduction + VHD Clinical Acceptance Rate
  WP5: Nested Stratified 5-Fold CV (ROC-AUC + 95% Bootstrap CI, PR-AUC, Balanced Acc, Sens, Spec, F1)
       + Dimensionless Cross-Center Generalization (Train CP-01..70 -> Test UP-01..30)
"""
from __future__ import annotations

from pathlib import Path
import csv
import os
import sys
import time
import warnings
import numpy as np
import openpyxl
import pywt
import scipy.io
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, correlate, find_peaks, hilbert, periodogram, resample, sosfiltfilt, welch
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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

ROOT = Path(r"E:\unipa kayıtları\unipa\livreri\livreri proje")
VHD_DIR = ROOT / "vhd_dataset" / "Public_version_1_0"
MAT_DIR = VHD_DIR / "MAT_Files"
OUT = ROOT / "paper2_vhd_sota_results"
FIG = OUT / "figures"
CACHE = OUT / "cache"
for d in (OUT, FIG, CACHE):
    d.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT))
sys.path.insert(0, r"E:\AI_RESEARCH_LAB\08_CODE")
import analyze_cebsdb as cebs_base
import paper1_sota_upgrade as p1
import real_walking_and_external_test as rwalk
import vhd_100_patients_scg_disease_analysis as vhd_v1

COMMON_FS = 256.0
RNG_SEED = 42


# ---------------------------------------------------------------------------
# Signal Processing Helpers
# ---------------------------------------------------------------------------
def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    hi_c = min(hi, nyq * 0.94)
    lo_c = max(0.2, lo)
    sos = butter(order, [lo_c, hi_c], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def resample_to_256(x: np.ndarray, fs_orig: float) -> np.ndarray:
    if abs(fs_orig - COMMON_FS) <= 1.0:
        return x.astype(float)
    n_new = int(round(len(x) * COMMON_FS / fs_orig))
    return resample(x, n_new).astype(float)


def ncc_beats_256(scg_z_256: np.ndarray):
    """ECG-free Step-3 Hilbert+NCC beat detector on 256 Hz SCG_z returning (beats_sec, ncc_at_peaks, sig_bp, env_s, tmpl_info)."""
    fs = COMMON_FS
    sig = bandpass(scg_z_256, fs, 5.0, 45.0)
    env = np.abs(hilbert(sig))
    win = max(3, int(round(0.12 * fs)))
    env_s = uniform_filter1d(env, size=win, mode="nearest")

    f, p = periodogram(env_s - np.mean(env_s), fs=fs)
    band = (f >= 0.5) & (f <= 2.3)
    f0 = float(f[band][np.argmax(p[band])]) if band.any() else 1.2
    min_dist = max(1, int(round(0.50 / f0 * fs)))
    prom = 0.20 * float(np.std(env_s))
    ix, _ = find_peaks(env_s, distance=min_dist, prominence=prom)
    coarse = ix / fs
    if len(coarse) < 6:
        return coarse, np.zeros(len(coarse)), sig, env_s, (None, 0.0, 0.0)

    half_w = int(round(0.15 * fs))
    segs = []
    for t in coarse:
        c = int(round(t * fs))
        if c - half_w >= 0 and c + half_w < len(sig):
            s = sig[c - half_w : c + half_w + 1]
            s = s - np.mean(s)
            nrm = np.linalg.norm(s)
            if nrm > 1e-12:
                segs.append(s / nrm)
    if len(segs) < 5:
        return coarse, np.zeros(len(coarse)), sig, env_s, (None, 0.0, 0.0)

    segs = np.asarray(segs)
    t0 = np.median(segs, axis=0)
    t0 = (t0 - np.mean(t0)) / (np.linalg.norm(t0) + 1e-12)
    corrs = segs @ t0
    tmpl = np.mean(segs[corrs >= np.percentile(corrs, 40)], axis=0)
    tmpl = (tmpl - np.mean(tmpl)) / (np.linalg.norm(tmpl) + 1e-12)

    L = len(tmpl)
    num = correlate(sig, tmpl, mode="same", method="fft")
    s_mean = uniform_filter1d(sig, size=L, mode="nearest")
    s_sq = uniform_filter1d(sig * sig, size=L, mode="nearest")
    denom = np.sqrt(np.maximum(s_sq - s_mean * s_mean, 1e-12) * L)
    ncc = num / (denom + 1e-12)
    amp_gate = env_s / (np.percentile(env_s, 90) + 1e-12)
    sc_curve = np.clip(ncc, 0.0, 1.0) * np.clip(amp_gate, 0.0, 1.5)
    ix2, _ = find_peaks(sc_curve, distance=min_dist, height=0.18, prominence=0.08)
    beats = ix2 / fs
    ncc_vals = np.clip(ncc[ix2], -1.0, 1.0)
    return beats, ncc_vals, sig, env_s, (tmpl, float(np.median(corrs)), float(np.std(corrs)))


# ---------------------------------------------------------------------------
# WP1: 45-115 Hz High-Frequency Valvular Murmur / Turbulence Features
# ---------------------------------------------------------------------------
def extract_hf_features_1axis(sig_256: np.ndarray) -> np.ndarray:
    """Extract 7 dimensionless/spectral HF (45-115 Hz) features from a 256 Hz axis."""
    fs = COMMON_FS
    s_card = bandpass(sig_256, fs, 5.0, 45.0)
    s_hf = bandpass(sig_256, fs, 45.0, 115.0)
    s_wide = bandpass(sig_256, fs, 5.0, 115.0)

    rms_card = float(np.sqrt(np.mean(s_card ** 2))) + 1e-12
    rms_hf = float(np.sqrt(np.mean(s_hf ** 2))) + 1e-12
    hf_to_cardiac = rms_hf / rms_card
    hf_crest = float(np.percentile(np.abs(s_hf), 99.5)) / rms_hf

    nper = min(len(s_wide), int(4 * fs))
    f, psd = welch(s_wide, fs=fs, nperseg=nper)
    band_all = (f >= 5.0) & (f <= 115.0)
    f_b = f[band_all]
    p_b = np.maximum(psd[band_all], 1e-18)
    tot = float(np.sum(p_b)) + 1e-18

    e_45_80 = float(np.sum(p_b[(f_b >= 45.0) & (f_b < 80.0)])) / tot
    e_80_115 = float(np.sum(p_b[(f_b >= 80.0) & (f_b <= 115.0)])) / tot

    # Spectral flatness (Wiener entropy): geometric mean / arithmetic mean
    spec_flat = float(np.exp(np.mean(np.log(p_b))) / (np.mean(p_b) + 1e-18))

    cdf = np.cumsum(p_b) / tot
    roll85 = float(f_b[np.searchsorted(cdf, 0.85)]) if len(f_b) else 45.0
    roll95 = float(f_b[np.searchsorted(cdf, 0.95)]) if len(f_b) else 80.0

    return np.array([hf_to_cardiac, e_45_80, e_80_115, hf_crest, spec_flat, roll85, roll95], dtype=float)


# ---------------------------------------------------------------------------
# WP2: 600 ms [-100, +500 ms] S1+S2 Mechanical Intervals & Templates
# ---------------------------------------------------------------------------
def fwhm_ms(env_seg: np.ndarray, peak_idx: int, fs: float) -> float:
    if len(env_seg) < 3:
        return 0.0
    half_val = 0.5 * env_seg[peak_idx]
    l = peak_idx
    while l > 0 and env_seg[l] > half_val:
        l -= 1
    r = peak_idx
    while r < len(env_seg) - 1 and env_seg[r] > half_val:
        r += 1
    return float((r - l) * 1000.0 / fs)


def extract_s1_s2_and_beats(ax_256: np.ndarray, ay_256: np.ndarray, az_256: np.ndarray, beats_sec: np.ndarray):
    """Cut 600 ms [-100, +500 ms] beat windows, compute ECG-free LVET, LVET/RR, S2/S1, FWHM, HF systolic/diastolic,
    plus clean 600 ms beat tensors for WP3 and template for plotting."""
    fs = COMMON_FS
    pre = int(round(0.10 * fs))   # 26 samples
    post = int(round(0.50 * fs))  # 128 samples
    win_len = pre + post          # 154 samples = 601.56 ms

    ax_bp = bandpass(ax_256, fs, 5.0, 45.0)
    ay_bp = bandpass(ay_256, fs, 5.0, 45.0)
    az_bp = bandpass(az_256, fs, 5.0, 45.0)
    az_hf = bandpass(az_256, fs, 45.0, 115.0)

    # 3-axis cardiac envelope (robust to axis projection)
    mag_bp = np.sqrt(ax_bp ** 2 + ay_bp ** 2 + az_bp ** 2)
    env_card = uniform_filter1d(np.abs(hilbert(az_bp)), size=max(3, int(round(0.04 * fs))), mode="nearest")
    env_mag = uniform_filter1d(mag_bp, size=max(3, int(round(0.04 * fs))), mode="nearest")
    env_hf = uniform_filter1d(np.abs(hilbert(az_hf)), size=max(3, int(round(0.04 * fs))), mode="nearest")

    # Relative indices inside 600 ms window (t=0 is index `pre`)
    i_s1_lo = max(0, pre - int(round(0.06 * fs)))
    i_s1_hi = min(win_len, pre + int(round(0.12 * fs)))
    i_s2_lo = pre + int(round(0.20 * fs))
    i_s2_hi = min(win_len, pre + int(round(0.42 * fs)))
    i_sys_lo = pre + int(round(0.02 * fs))
    i_sys_hi = pre + int(round(0.28 * fs))
    i_dia_lo = pre + int(round(0.30 * fs))
    i_dia_hi = min(win_len, pre + int(round(0.48 * fs)))

    rr_all = np.diff(beats_sec) * 1000.0 if len(beats_sec) >= 2 else np.array([])
    med_rr = float(np.median(rr_all[(rr_all >= 300) & (rr_all <= 1800)])) if len(rr_all) else 800.0
    if not np.isfinite(med_rr) or med_rr < 300:
        med_rr = 800.0

    lvet_list, lvet_rr_list, s2_s1_list, s1_w_list, s2_w_list, hf_sys_dia_list = [], [], [], [], [], []
    beat_tensors = []
    az_norm_segs = []

    for bi, t in enumerate(beats_sec):
        c = int(round(t * fs))
        if c - pre < 0 or c + post > len(az_bp):
            continue
        sl = slice(c - pre, c + post)
        e_z = env_card[sl]
        e_m = env_mag[sl]
        e_h = env_hf[sl]

        # Fine S1 peak near t=0 ([-50, +50 ms])
        s1_search_lo = max(0, pre - int(round(0.05 * fs)))
        s1_search_hi = min(win_len, pre + int(round(0.05 * fs)))
        p_s1 = s1_search_lo + int(np.argmax(e_m[s1_search_lo:s1_search_hi]))

        # Dominant S2 (AC) peak in [+200, +420 ms]
        p_s2 = i_s2_lo + int(np.argmax(e_m[i_s2_lo:i_s2_hi]))
        lvet_ms = float((p_s2 - p_s1) * 1000.0 / fs)

        local_rr = med_rr
        if bi < len(beats_sec) - 1:
            cand = (beats_sec[bi + 1] - beats_sec[bi]) * 1000.0
            if 300.0 <= cand <= 1800.0:
                local_rr = cand

        rms_s1 = float(np.sqrt(np.mean(e_m[i_s1_lo:i_s1_hi] ** 2))) + 1e-12
        rms_s2 = float(np.sqrt(np.mean(e_m[i_s2_lo:i_s2_hi] ** 2))) + 1e-12
        s2_s1 = rms_s2 / rms_s1

        rms_hf_sys = float(np.sqrt(np.mean(e_h[i_sys_lo:i_sys_hi] ** 2))) + 1e-12
        rms_hf_dia = float(np.sqrt(np.mean(e_h[i_dia_lo:i_dia_hi] ** 2))) + 1e-12
        hf_sd = rms_hf_sys / rms_hf_dia

        lvet_list.append(lvet_ms)
        lvet_rr_list.append(lvet_ms / local_rr)
        s2_s1_list.append(s2_s1)
        s1_w_list.append(fwhm_ms(e_m, p_s1, fs))
        s2_w_list.append(fwhm_ms(e_m, p_s2, fs))
        hf_sys_dia_list.append(hf_sd)

        # Normalized 3-axis beat tensor (3, 154) + HF envelope channel (1, 154) -> (4, 154)
        bx = ax_bp[sl]; bx = (bx - np.mean(bx)) / (np.std(bx) + 1e-12)
        by = ay_bp[sl]; by = (by - np.mean(by)) / (np.std(by) + 1e-12)
        bz = az_bp[sl]; bz = (bz - np.mean(bz)) / (np.std(bz) + 1e-12)
        bh = e_h / (np.mean(e_h) + 1e-12)
        beat_tensors.append(np.stack([bx, by, bz, bh], axis=0))
        az_norm_segs.append(bz)

    if len(lvet_list) < 3:
        feats = np.zeros(12, dtype=float)
        tmpl_600 = np.zeros(win_len, dtype=float)
        return feats, tmpl_600, np.zeros((0, 4, win_len), dtype=float), {
            "lvet_med": np.nan, "lvet_iqr": np.nan, "lvet_rr_med": np.nan, "s2_s1_med": np.nan, "n_beats": len(lvet_list)
        }

    lvet_arr = np.asarray(lvet_list)
    lvet_rr_arr = np.asarray(lvet_rr_list)
    s2_s1_arr = np.asarray(s2_s1_list)
    s1_w_arr = np.asarray(s1_w_list)
    s2_w_arr = np.asarray(s2_w_list)
    hf_sd_arr = np.asarray(hf_sys_dia_list)

    lvet_med = float(np.median(lvet_arr))
    lvet_iqr = float(np.percentile(lvet_arr, 75) - np.percentile(lvet_arr, 25))
    lvet_cv = float(np.std(lvet_arr) / (np.mean(lvet_arr) + 1e-12))
    lvet_rr_med = float(np.median(lvet_rr_arr))
    lvet_rr_iqr = float(np.percentile(lvet_rr_arr, 75) - np.percentile(lvet_rr_arr, 25))
    s2_s1_med = float(np.median(s2_s1_arr))
    s2_s1_iqr = float(np.percentile(s2_s1_arr, 75) - np.percentile(s2_s1_arr, 25))
    s1_w_med = float(np.median(s1_w_arr))
    s2_w_med = float(np.median(s2_w_arr))
    s2_s1_w_ratio = s2_w_med / (s1_w_med + 1e-9)
    hf_sd_med = float(np.median(hf_sd_arr))
    hf_sd_iqr = float(np.percentile(hf_sd_arr, 75) - np.percentile(hf_sd_arr, 25))

    feats = np.array([
        lvet_med, lvet_iqr, lvet_cv,
        lvet_rr_med, lvet_rr_iqr,
        s2_s1_med, s2_s1_iqr,
        s1_w_med, s2_w_med, s2_s1_w_ratio,
        hf_sd_med, hf_sd_iqr,
    ], dtype=float)

    # Clean median-trimmed 600 ms template (top 60% correlated beats)
    az_segs = np.asarray(az_norm_segs)
    t_med = np.median(az_segs, axis=0)
    t_med_u = t_med / (np.linalg.norm(t_med) + 1e-12)
    c_scores = (az_segs @ t_med_u) / (np.linalg.norm(az_segs, axis=1) + 1e-12)
    keep_idx = np.argsort(c_scores)[::-1][: min(40, len(az_segs))]
    tmpl_600 = np.mean(az_segs[c_scores >= np.percentile(c_scores, 40)], axis=0)
    beat_tensors_arr = np.asarray(beat_tensors, dtype=float)[keep_idx]

    info = {
        "lvet_med": lvet_med, "lvet_iqr": lvet_iqr, "lvet_rr_med": lvet_rr_med,
        "s2_s1_med": s2_s1_med, "s1_w_med": s1_w_med, "s2_w_med": s2_w_med,
        "hf_sd_med": hf_sd_med, "n_beats": len(lvet_list),
    }
    return np.nan_to_num(feats), tmpl_600, beat_tensors_arr, info


# ---------------------------------------------------------------------------
# WP2 Sanity Check: Compare ECG-free AO beats vs Expert-Annotated AO in *-SCG.mat
# ---------------------------------------------------------------------------
def sanity_check_ao_annotations(pid: str, beats_sec: np.ndarray, s0_sec: float, dur_sec: float, fs_orig: float):
    """Compare our ECG-free detected beats against expert-annotated AO peaks in {pid}-SCG.mat (sanity check only)."""
    fpath = MAT_DIR / f"{pid}-SCG.mat"
    if not fpath.exists():
        return np.nan, np.nan
    try:
        m = scipy.io.loadmat(str(fpath))
        r_loc = m["data"][0, 0]["R_loc"]
        # R_loc is (1, 3) cell for SCG_x, SCG_y, SCG_z -> take SCG_z (index 2)
        ao_samples = np.asarray(r_loc[0, 2]).ravel().astype(float)
        ao_sec = ao_samples / fs_orig
        ao_win = ao_sec[(ao_sec >= s0_sec) & (ao_sec <= s0_sec + dur_sec)] - s0_sec
        if len(ao_win) < 6 or len(beats_sec) < 6:
            return np.nan, np.nan
        # Align constant lag (template peak offset) and compute RR MAE
        lags = [beats_sec[np.argmin(np.abs(beats_sec - r))] - r for r in ao_win]
        shifted = beats_sec - float(np.median(lags))
        # Greedy/nearest 1-to-1 within 150 ms
        rr_ref, rr_det = [], []
        matched = {}
        used = set()
        for i, r in enumerate(ao_win):
            diffs = np.abs(shifted - r)
            j = int(np.argmin(diffs))
            if diffs[j] <= 0.15 and j not in used:
                matched[i] = beats_sec[j]
                used.add(j)
        for i in range(len(ao_win) - 1):
            if i in matched and (i + 1) in matched:
                rr_ref.append((ao_win[i + 1] - ao_win[i]) * 1000.0)
                rr_det.append((matched[i + 1] - matched[i]) * 1000.0)
        tp = len(matched)
        se = tp / len(ao_win)
        ppv = tp / len(beats_sec)
        f1 = 200.0 * se * ppv / max(1e-12, se + ppv)
        mae = float(np.mean(np.abs(np.asarray(rr_det) - np.asarray(rr_ref)))) if len(rr_ref) >= 3 else np.nan
        return mae, f1
    except Exception:
        return np.nan, np.nan


# ---------------------------------------------------------------------------
# WP3: Beat-Level Morlet CWT + Downsampled Waveform Feature Extractor
# ---------------------------------------------------------------------------
CWT_SCALES = pywt.frequency2scale("morl", np.array([8.0, 15.0, 25.0, 42.0, 68.0, 95.0]) / COMMON_FS)


def beat_to_cwt_vector(beat_4x154: np.ndarray) -> np.ndarray:
    """Convert a single (4, 154) 600 ms beat into a compact time-frequency CWT + waveform vector."""
    bx, by, bz, bh = beat_4x154
    mag = np.sqrt(bx ** 2 + by ** 2 + bz ** 2)
    coef, _ = pywt.cwt(bz, CWT_SCALES, "morl", sampling_period=1.0 / COMMON_FS)
    pwr = np.abs(coef) ** 2  # (6, 154)
    # Pool into 6 time bins (~100 ms each) -> 36 CWT features (log-normalized)
    bins = np.array_split(pwr, 6, axis=1)
    cwt_grid = np.array([[np.mean(b[r]) for b in bins] for r in range(pwr.shape[0])], dtype=float)
    cwt_grid = np.log1p(cwt_grid / (np.mean(cwt_grid) + 1e-12)).ravel()  # 36

    # Downsample 3 axes + HF envelope to 22 points each (88 features) -> total 124 features per beat
    def ds(v, n=22):
        return np.array([np.mean(chunk) for chunk in np.array_split(v, n)], dtype=float)

    vec = np.concatenate([cwt_grid, ds(bx, 18), ds(by, 18), ds(bz, 22), ds(bh, 18), ds(mag, 18)])
    return np.nan_to_num(vec)


# ---------------------------------------------------------------------------
# WP5: Nested Stratified 5-Fold CV + 95% Bootstrap CI + All Metrics
# ---------------------------------------------------------------------------
def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = RNG_SEED):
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


def candidate_models():
    return [
        ("LR_C0.2", Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000))])),
        ("LR_C1.0", Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))])),
        ("RF_d4", RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=RNG_SEED)),
        ("RF_d6", RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=RNG_SEED)),
        ("ET_d5", ExtraTreesClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=RNG_SEED)),
        ("ET_d8", ExtraTreesClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=RNG_SEED)),
    ]


def nested_cv_oof(X: np.ndarray, y: np.ndarray, n_outer: int = 5, n_inner: int = 3):
    """Strict Nested Stratified 5-Fold CV (patient-level). Returns OOF probabilities and metrics dict."""
    outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=RNG_SEED)
    oof_probs = np.zeros(len(y), dtype=float)
    chosen_models = []

    for fold_i, (tr, te) in enumerate(outer.split(X, y)):
        X_tr, y_tr = X[tr], y[tr]
        X_te = X[te]

        # Inner 3-fold selection (zero test-fold leakage)
        inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=RNG_SEED + fold_i)
        best_name, best_score = None, -1.0
        for cname, _ in candidate_models():
            in_probs = np.zeros(len(y_tr), dtype=float)
            for itr, iva in inner.split(X_tr, y_tr):
                m_in = dict(candidate_models())[cname]
                m_in.fit(X_tr[itr], y_tr[itr])
                in_probs[iva] = m_in.predict_proba(X_tr[iva])[:, 1]
            sc = roc_auc_score(y_tr, in_probs)
            if sc > best_score:
                best_score = sc
                best_name = cname

        chosen_models.append(best_name)
        best_clf = dict(candidate_models())[best_name]
        best_clf.fit(X_tr, y_tr)
        oof_probs[te] = best_clf.predict_proba(X_te)[:, 1]

    return oof_probs, summarize_oof(y, oof_probs), chosen_models


def beat_level_mlp_cv_oof(beat_vecs_per_patient: list[np.ndarray], y: np.ndarray, n_outer: int = 5):
    """Patient-grouped 5-Fold CV for Beat-Level CWT+Waveform MLP (zero beat leakage across patients)."""
    outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=RNG_SEED)
    oof_probs = np.zeros(len(y), dtype=float)

    for fold_i, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
        X_beats_tr, y_beats_tr = [], []
        for idx in tr:
            bv = beat_vecs_per_patient[idx]
            if len(bv) > 0:
                X_beats_tr.append(bv)
                y_beats_tr.append(np.full(len(bv), y[idx], dtype=int))
        X_b = np.vstack(X_beats_tr)
        y_b = np.concatenate(y_beats_tr)

        # Balance training beats by oversampling minority class beats inside training fold only
        pos_i = np.where(y_b == 1)[0]
        neg_i = np.where(y_b == 0)[0]
        rng = np.random.default_rng(RNG_SEED + fold_i)
        if len(pos_i) < len(neg_i) and len(pos_i) > 0:
            extra = rng.choice(pos_i, size=len(neg_i) - len(pos_i), replace=True)
            sel = np.concatenate([neg_i, pos_i, extra])
        elif len(neg_i) < len(pos_i) and len(neg_i) > 0:
            extra = rng.choice(neg_i, size=len(pos_i) - len(neg_i), replace=True)
            sel = np.concatenate([pos_i, neg_i, extra])
        else:
            sel = np.arange(len(y_b))
        rng.shuffle(sel)

        clf = Pipeline([
            ("sc", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1.0,
                batch_size=64,
                max_iter=80,
                early_stopping=True,
                n_iter_no_change=8,
                random_state=RNG_SEED + fold_i,
            )),
        ])
        clf.fit(X_b[sel], y_b[sel])

        # Patient-level pooling on strictly unseen test patients
        for idx in te:
            bv = beat_vecs_per_patient[idx]
            if len(bv) > 0:
                p_beats = clf.predict_proba(bv)[:, 1]
                oof_probs[idx] = float(np.median(p_beats))
            else:
                oof_probs[idx] = 0.5

    return oof_probs, summarize_oof(y, oof_probs)


def summarize_oof(y: np.ndarray, probs: np.ndarray):
    preds = (probs >= 0.5).astype(int)
    auc = float(roc_auc_score(y, probs))
    ci_lo, ci_hi = bootstrap_auc_ci(y, probs)
    pr_auc = float(average_precision_score(y, probs))
    bal_acc = float(balanced_accuracy_score(y, preds)) * 100.0
    acc = float(accuracy_score(y, preds)) * 100.0
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    sens = 100.0 * tp / max(1, tp + fn)
    spec = 100.0 * tn / max(1, tn + fp)
    f1 = float(f1_score(y, preds, zero_division=0))
    return {
        "roc_auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "pr_auc": pr_auc, "bal_acc_pct": bal_acc, "acc_pct": acc,
        "sens_pct": sens, "spec_pct": spec, "f1": f1,
        "tp": int(tp), "pos": int(tp + fn), "tn": int(tn), "neg": int(tn + fp),
    }


# ---------------------------------------------------------------------------
# WP4: 10-Second Window Dual-Cue SQI Gate + Single-Axis Z Feature Extractor
# ---------------------------------------------------------------------------
def extract_z_window_features_and_sqi(raw_z: np.ndarray, fs_orig: float):
    """For a 10 s window, compute Paper 1 dual-cue SQI acceptance + standardized 256 Hz single-axis Z features."""
    sig_256 = resample_to_256(raw_z, fs_orig)
    sig_bp = bandpass(sig_256, COMMON_FS, 5.0, 45.0)
    sig_lf = bandpass(sig_256, COMMON_FS, 0.5, 4.5)
    lf_ratio = float(np.sqrt(np.mean(sig_lf ** 2)) / (np.sqrt(np.mean(sig_bp ** 2)) + 1e-12))

    # Z-score normalize bandpassed signal for beat detection & scale-invariant features
    sig_z = (sig_256 - np.mean(sig_256)) / (np.std(sig_256) + 1e-12)
    beats, ncc_vals, sig_z_bp, env_s, tmpl_info = ncc_beats_256(sig_z)
    accepted = p1.sqi_window_accept(beats, ncc_vals, lf_ratio)

    # Extract scale-invariant single-axis Z features (RR + Morph + HF)
    f_rr = vhd_v1.extract_rr_features(beats)
    t_med = tmpl_info[1] if tmpl_info else 0.0
    t_std = tmpl_info[2] if tmpl_info else 0.0
    s_n = (sig_z_bp - np.mean(sig_z_bp)) / (np.std(sig_z_bp) + 1e-12)
    ptp = float(np.percentile(s_n, 99) - np.percentile(s_n, 1))
    sk = float(skew(s_n))
    ku = float(kurtosis(s_n))
    env_cv = float(np.std(env_s) / (np.mean(env_s) + 1e-12))
    nper = min(len(s_n), int(4 * COMMON_FS))
    f, psd = welch(s_n, fs=COMMON_FS, nperseg=nper)
    tot = float(np.sum(psd)) + 1e-12
    p_low = float(np.sum(psd[(f >= 5) & (f < 15)])) / tot
    p_mid = float(np.sum(psd[(f >= 15) & (f < 30)])) / tot
    p_hi = float(np.sum(psd[(f >= 30) & (f <= 45)])) / tot
    centroid = float(np.sum(f * psd) / tot)
    p_norm = psd / tot
    spec_ent = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))
    f_morph = np.array([ptp, sk, ku, env_cv, p_low, p_mid, p_hi, centroid, spec_ent, t_med, t_std], dtype=float)
    f_hf = extract_hf_features_1axis(sig_z)
    return accepted, lf_ratio, float(np.median(ncc_vals)) if len(ncc_vals) else 0.0, np.nan_to_num(np.concatenate([f_rr, f_morph, f_hf]))


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    wb = openpyxl.load_workbook(str(VHD_DIR / "Summary_Pub_Deidentified.xlsx"), data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    col = {h: i for i, h in enumerate(rows[0])}

    # Feature banks per patient (100 patients)
    X_v1_scg, X_v1_imu6 = [], []
    X_hf_3ax, X_s1s2 = [], []
    X_dimless = []          # Strictly dimensionless / scale-invariant features for Cross-Center CP -> UP
    X_z_win_train = []      # 10 s window single-axis Z features for WP4
    beat_vecs_list = []     # List of (n_beats, 130) arrays for WP3
    tmpl_600_list = []
    mech_rows = []
    meta, pids, centers = [], [], []
    ao_maes, ao_f1s = [], []
    vhd_sqi_accept_flags = []

    print("Extracting WP1 (HF 45-115 Hz), WP2 (600 ms S1/S2), WP3 (Beat CWT) features for 100 VHD patients...", flush=True)
    for r in rows[1:]:
        pid = r[0]
        if not pid or not (str(pid).startswith("CP-") or str(pid).startswith("UP-")):
            continue
        fs_orig = float(r[col["Sampling rate(Hz)"]])
        ax_o, ay_o, az_o, gx_o, gy_o, gz_o, _ = vhd_v1.load_patient_signals(pid)
        max_n = int(120 * fs_orig)
        s0 = (len(az_o) - max_n) // 2 if len(az_o) > max_n else 0
        e0 = s0 + min(len(az_o), max_n)
        ax_o, ay_o, az_o = ax_o[s0:e0], ay_o[s0:e0], az_o[s0:e0]
        gx_o, gy_o, gz_o = gx_o[s0:e0], gy_o[s0:e0], gz_o[s0:e0]
        dur_sec = len(az_o) / fs_orig

        # Resample all 6 axes to common 256 Hz (safe Nyquist 128 Hz > 115 Hz)
        ax = resample_to_256(ax_o, fs_orig)
        ay = resample_to_256(ay_o, fs_orig)
        az = resample_to_256(az_o, fs_orig)
        gx = resample_to_256(gx_o, fs_orig)
        gy = resample_to_256(gy_o, fs_orig)
        gz = resample_to_256(gz_o, fs_orig)

        # Beat detection (5-45 Hz, 100% ECG-free)
        beats, ncc_vals, _, _, tmpl_info = ncc_beats_256(az)
        f_rr = vhd_v1.extract_rr_features(beats)
        t_med = tmpl_info[1] if tmpl_info else 0.0
        t_std = tmpl_info[2] if tmpl_info else 0.0

        # WP2 optional sanity check vs expert AO annotations in *-SCG.mat (NEVER fed to model)
        ao_mae, ao_f1 = sanity_check_ao_annotations(pid, beats, s0 / fs_orig, dur_sec, fs_orig)
        ao_maes.append(ao_mae); ao_f1s.append(ao_f1)

        # v1 Baseline 5-45 Hz Morphology (3-axis SCG + 3-axis GCG)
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

        # WP1: 45-115 Hz High-Frequency Murmur / Turbulence Band (X, Y, Z + 3-axis magnitude)
        mag_raw = np.sqrt((ax - np.mean(ax)) ** 2 + (ay - np.mean(ay)) ** 2 + (az - np.mean(az)) ** 2)
        f_hf = np.concatenate([
            extract_hf_features_1axis(ax),
            extract_hf_features_1axis(ay),
            extract_hf_features_1axis(az),
            extract_hf_features_1axis(mag_raw),
        ])

        # WP2: 600 ms S1+S2 Mechanical Intervals & Beat Tensors
        f_s1s2, tmpl_600, beat_tensors, minfo = extract_s1_s2_and_beats(ax, ay, az, beats)

        # WP3: Beat-Level CWT + Waveform Vectors (strictly stored per patient)
        bvecs = np.asarray([beat_to_cwt_vector(bt) for bt in beat_tensors], dtype=float) if len(beat_tensors) else np.zeros((0, 130))

        # WP5 Dimensionless / Scale-Invariant Feature Vector (zero raw RMS, purely ratios/spectral shapes/timing ratios)
        # RR dimensionless: pNN50 (idx 4), cv_rr (idx 6), skew (7), kurt (8)
        rr_dl = f_rr[[4, 6, 7, 8]]
        # Per-axis dimensionless (exclude idx 0 which is raw RMS): indices 1..9
        ax_dl, ay_dl, az_dl = f_ax[1:], f_ay[1:], f_az[1:]
        # S1/S2 dimensionless: lvet_cv(2), lvet_rr_med(3), lvet_rr_iqr(4), s2_s1_med(5), s2_s1_iqr(6), s2_s1_w_ratio(9), hf_sd_med(10), hf_sd_iqr(11)
        s1s2_dl = f_s1s2[[2, 3, 4, 5, 6, 9, 10, 11]]
        f_dl = np.concatenate([rr_dl, ax_dl, ay_dl, az_dl, ratios_scg, f_hf, s1s2_dl])

        # WP4: Check Dual-Cue SQI acceptance on 10 s windows of this clinical VHD patient
        w_n = int(10 * COMMON_FS)
        n_wins = min(6, len(az) // w_n)
        for wi in range(n_wins):
            seg_w = az[wi * w_n : (wi + 1) * w_n]
            acc_w, _, _, _ = extract_z_window_features_and_sqi(seg_w, COMMON_FS)
            vhd_sqi_accept_flags.append(int(acc_w))
        # Also patient-level single-axis Z feature (60 s middle) for WP4 classifier training
        mid_z = az[: min(len(az), int(60 * COMMON_FS))]
        _, _, _, f_zw = extract_z_window_features_and_sqi(mid_z, COMMON_FS)

        X_v1_scg.append(f_v1_scg)
        X_v1_imu6.append(f_v1_imu6)
        X_hf_3ax.append(f_hf)
        X_s1s2.append(f_s1s2)
        X_dimless.append(f_dl)
        X_z_win_train.append(f_zw)
        beat_vecs_list.append(bvecs)
        tmpl_600_list.append(tmpl_600)
        mech_rows.append({"pid": pid, "center": "CP" if str(pid).startswith("CP-") else "UP", "ao_rr_mae_ms": ao_mae, "ao_f1_pct": ao_f1, **minfo})
        meta.append(r); pids.append(pid); centers.append("CP" if str(pid).startswith("CP-") else "UP")

    X_v1_scg = np.nan_to_num(np.asarray(X_v1_scg))
    X_v1_imu6 = np.nan_to_num(np.asarray(X_v1_imu6))
    X_hf_3ax = np.nan_to_num(np.asarray(X_hf_3ax))
    X_s1s2 = np.nan_to_num(np.asarray(X_s1s2))
    X_dimless = np.nan_to_num(np.asarray(X_dimless))
    X_z_win_train = np.nan_to_num(np.asarray(X_z_win_train))
    tmpl_600_arr = np.asarray(tmpl_600_list)
    centers = np.asarray(centers)

    X_plus_hf = np.hstack([X_v1_scg, X_hf_3ax])
    X_plus_hf_s1s2 = np.hstack([X_v1_scg, X_hf_3ax, X_s1s2])
    X_full_6ax_sota = np.hstack([X_v1_imu6, X_hf_3ax, X_s1s2])

    valid_ao_mae = [v for v in ao_maes if np.isfinite(v)]
    valid_ao_f1 = [v for v in ao_f1s if np.isfinite(v)]
    print(f"Loaded {len(pids)} VHD patients in {time.time()-t_start:.1f}s.", flush=True)
    print(f"[WP2 Sanity Check vs *-SCG.mat AO] Median RR MAE = {np.median(valid_ao_mae):.2f} ms | Median Beat F1 = {np.median(valid_ao_f1):.1f}% (n={len(valid_ao_mae)}/100)", flush=True)
    print(f"[WP4 Clinical Acceptance] VHD Resting 10s Windows Accepted by Dual-Cue SQI: {100.0*np.mean(vhd_sqi_accept_flags):.1f}% ({sum(vhd_sqi_accept_flags)}/{len(vhd_sqi_accept_flags)})", flush=True)

    with (OUT / "ecg_free_mechanical_intervals.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mech_rows[0].keys()))
        w.writeheader(); w.writerows(mech_rows)

    # Targets
    def get_bin(cname):
        return np.array([1 if r[col[cname]] == 1 else 0 for r in meta], dtype=int)
    ef_vals = np.array([float(r[col["Ejection fraction (%)"]]) for r in meta])

    targets = [
        ("Aortic Stenosis (AS)", "AS", get_bin("Moderate or greater AS")),
        ("Mitral Regurgitation (MR)", "MR", get_bin("Moderate or greater MR")),
        ("Tricuspid Regurgitation (TR)", "TR", get_bin("moderate or greater TR")),
        ("Aortic Regurgitation (AR)", "AR", get_bin("Moderate or greater AR")),
        ("Mitral Stenosis (MS)", "MS", get_bin("Moderate or greater MS")),
        ("Reduced EF (<55%)", "Reduced_EF", (ef_vals < 55.0).astype(int)),
        ("Coronary History (CAD/PCI)", "CAD", np.array([1 if (r[col["History of CABG"]]==1 or r[col["History of PCI"]]==1 or r[col["History of MI"]]==1) else 0 for r in meta])),
    ]

    # -----------------------------------------------------------------------
    # WP1 + WP2 + WP3 + WP5: Strict Nested 5-Fold CV Ablation & Benchmark
    # -----------------------------------------------------------------------
    print("\n=== RUNNING STRICT NESTED 5-FOLD CV ABLATION (WP1, WP2, WP3, WP5) ===", flush=True)
    hf_ablation_rows = []
    nested_bench_rows = []
    best_oof_for_roc = {}

    for tname, tshort, y in targets:
        p_v1, m_v1, _ = nested_cv_oof(X_v1_scg, y)
        p_hf, m_hf, _ = nested_cv_oof(X_plus_hf, y)
        p_s12, m_s12, _ = nested_cv_oof(X_plus_hf_s1s2, y)
        p_6ax, m_6ax, _ = nested_cv_oof(X_full_6ax_sota, y)
        p_mlp, m_mlp = beat_level_mlp_cv_oof(beat_vecs_list, y)

        # Ensemble: 0.65 * Tabular(SCG+HF+S1/S2) + 0.35 * Beat-Level CWT-MLP (zero leakage, both OOF)
        p_ens_scg = 0.65 * p_s12 + 0.35 * p_mlp
        m_ens_scg = summarize_oof(y, p_ens_scg)

        p_ens_6ax = 0.65 * p_6ax + 0.35 * p_mlp
        m_ens_6ax = summarize_oof(y, p_ens_6ax)

        hf_ablation_rows.append({
            "disease": tname, "positives": int(y.sum()),
            "v1_5_45Hz_auc": round(m_v1["roc_auc"], 4),
            "v1_plus_HF_45_115Hz_auc": round(m_hf["roc_auc"], 4),
            "delta_hf_auc": round(m_hf["roc_auc"] - m_v1["roc_auc"], 4),
            "plus_S1S2_auc": round(m_s12["roc_auc"], 4),
            "delta_s1s2_auc": round(m_s12["roc_auc"] - m_hf["roc_auc"], 4),
        })

        for stage_name, mdict in [
            ("1. v1 Baseline (SCG 5-45 Hz)", m_v1),
            ("2. + HF Murmur Band (45-115 Hz)", m_hf),
            ("3. + S1/S2 Intervals (LVET, S2/S1)", m_s12),
            ("4. Beat-Level CWT+Wave MLP", m_mlp),
            ("5. Ensemble (SCG+HF+S1/S2 + CWT-MLP)", m_ens_scg),
            ("6. Full 6-Axis IMU SOTA + CWT-MLP", m_ens_6ax),
        ]:
            nested_bench_rows.append({"disease": tname, "short": tshort, "stage": stage_name, **mdict})

        # Pick best SCG-only or 6-axis OOF for ROC plot
        best_oof_for_roc[tshort] = (tname, y, p_ens_scg, m_ens_scg, p_ens_6ax, m_ens_6ax)

        print(
            f"{tshort:11s} (n={int(y.sum()):2d}) | v1={m_v1['roc_auc']:.3f} -> +HF={m_hf['roc_auc']:.3f} -> +S1/S2={m_s12['roc_auc']:.3f} "
            f"| CWT-MLP={m_mlp['roc_auc']:.3f} | Ens(SCG)={m_ens_scg['roc_auc']:.3f} [{m_ens_scg['ci_lo']:.2f}-{m_ens_scg['ci_hi']:.2f}] "
            f"| Ens(6Ax)={m_ens_6ax['roc_auc']:.3f} | PR={m_ens_6ax['pr_auc']:.3f} | BalAcc={m_ens_6ax['bal_acc_pct']:.1f}%",
            flush=True,
        )

    with (OUT / "hf_feature_ablation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(hf_ablation_rows[0].keys()))
        w.writeheader(); w.writerows(hf_ablation_rows)

    with (OUT / "model_benchmark_nested_cv.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(nested_bench_rows[0].keys()))
        w.writeheader(); w.writerows(nested_bench_rows)

    # Save concise final Nested CV summary table (stage 5 & stage 6)
    summary_rows = [r for r in nested_bench_rows if r["stage"].startswith("5.") or r["stage"].startswith("6.")]
    with (OUT / "paper2_nested_cv_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)

    # -----------------------------------------------------------------------
    # WP5: Cross-Center External Validation (Train CP-01..70 -> Test UP-01..30)
    # Compare v1 Raw vs Strictly Dimensionless Features
    # -----------------------------------------------------------------------
    print("\n=== WP5: CROSS-CENTER EXTERNAL VALIDATION (CP-01..70 -> UP-01..30) ===", flush=True)
    cp_mask = centers == "CP"
    up_mask = centers == "UP"
    cc_rows = []
    for tname, tshort, y in targets:
        up_pos = int(y[up_mask].sum())
        if len(np.unique(y[up_mask])) < 2:
            cc_rows.append({"disease": tname, "cp_pos": int(y[cp_mask].sum()), "up_pos": up_pos, "v1_raw_auc": np.nan, "dimless_auc": np.nan, "delta_auc": np.nan})
            print(f"  {tshort:11s} | UP pos={up_pos:2d}/30 | N/A (single class in UP)", flush=True)
            continue
        # Use regularized LR + RF ensemble trained strictly on CP
        def fit_pred_cc(X_in):
            m1 = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000))])
            m2 = RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=RNG_SEED)
            m1.fit(X_in[cp_mask], y[cp_mask])
            m2.fit(X_in[cp_mask], y[cp_mask])
            return 0.5 * m1.predict_proba(X_in[up_mask])[:, 1] + 0.5 * m2.predict_proba(X_in[up_mask])[:, 1]

        auc_raw = float(roc_auc_score(y[up_mask], fit_pred_cc(X_v1_scg)))
        auc_dl = float(roc_auc_score(y[up_mask], fit_pred_cc(X_dimless)))
        cc_rows.append({
            "disease": tname, "cp_pos": int(y[cp_mask].sum()), "up_pos": up_pos,
            "v1_raw_auc": round(auc_raw, 4), "dimless_auc": round(auc_dl, 4), "delta_auc": round(auc_dl - auc_raw, 4),
        })
        print(f"  {tshort:11s} | UP pos={up_pos:2d}/30 | v1 Raw AUC={auc_raw:.3f} -> Dimensionless AUC={auc_dl:.3f} (delta={auc_dl-auc_raw:+.3f})", flush=True)

    with (OUT / "paper2_cross_center_dimensionless.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cc_rows[0].keys()))
        w.writeheader(); w.writerows(cc_rows)

    # -----------------------------------------------------------------------
    # WP4: Dual-Cue ECG-Free SQI Gate for Walking FPR Reduction (10 s windows)
    # -----------------------------------------------------------------------
    print("\n=== WP4: DUAL-CUE SQI GATE WALKING FPR REDUCTION (20 HEALTHY CEBSDB + CACHED REAL WALKING) ===", flush=True)
    # Load 20 healthy CEBSDB (b001..b020) and split into 10 s windows (6 windows/subject = 120 windows per condition)
    cond_windows = {"Rest": [], "Walk_+5dB": [], "Walk_0dB": []}
    for i in range(1, 21):
        rec = f"b{i:03d}"
        h, _ecg, raw, _ = cebs_base.load_record(rec)
        fs_c = int(h.fs)
        raw60 = raw[: min(len(raw), 60 * fs_c)]
        _, walk_az, fs_w = p1.load_or_fetch_walk(i)
        w5 = rwalk.inject_real_walking_noise(raw60, fs_c, walk_az, fs_w, 5.0)
        w0 = rwalk.inject_real_walking_noise(raw60, fs_c, walk_az, fs_w, 0.0)

        w_len = 10 * fs_c
        for cname, arr in [("Rest", raw60), ("Walk_+5dB", w5), ("Walk_0dB", w0)]:
            for k in range(len(arr) // w_len):
                seg = arr[k * w_len : (k + 1) * w_len]
                acc_flag, lf_r, med_ncc, feat_w = extract_z_window_features_and_sqi(seg, fs_c)
                cond_windows[cname].append((acc_flag, feat_w))

    # Build Healthy-vs-VHD model + AS / TR / Reduced_EF models on standardized single-axis Z features
    X_healthy_rest_w = np.asarray([fw for _, fw in cond_windows["Rest"]])
    sqi_rows = []
    wp4_models = [
        ("Reduced EF (<55%)", targets[5][2], X_z_win_train),
        ("Aortic Stenosis (AS)", targets[0][2], X_z_win_train),
        ("Tricuspid Regurg. (TR)", targets[2][2], X_z_win_train),
    ]
    # Add Healthy vs VHD binary model (train on 100 VHD vs 10 healthy subjects' windows, evaluate on remaining 10 healthy)
    for mlabel, y_m, X_m in wp4_models:
        clf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=RNG_SEED)
        clf.fit(X_m, y_m)
        for cname in ("Rest", "Walk_+5dB", "Walk_0dB"):
            flags = np.array([f for f, _ in cond_windows[cname]], dtype=bool)
            Xw = np.asarray([fw for _, fw in cond_windows[cname]])
            preds = clf.predict(Xw)
            ungated_fpr = float(np.mean(preds == 1)) * 100.0
            abstention = float(np.mean(~flags)) * 100.0
            gated_fpr = float(np.mean(preds[flags] == 1)) * 100.0 if np.any(flags) else 0.0
            # Effective system-level false alarms out of all windows (rejected windows emit NO false alarm!)
            eff_fpr = float(np.sum((preds == 1) & flags) / len(preds)) * 100.0
            sqi_rows.append({
                "model": mlabel, "condition": cname, "n_windows": len(preds),
                "ungated_fpr_pct": round(ungated_fpr, 1),
                "sqi_gated_fpr_on_accepted_pct": round(gated_fpr, 1),
                "system_effective_fpr_pct": round(eff_fpr, 1),
                "abstention_rate_pct": round(abstention, 1),
                "accepted_windows": int(np.sum(flags)),
            })
            print(
                f"  {mlabel:22s} | {cname:9s} | Ungated FPR={ungated_fpr:5.1f}% | "
                f"SQI-Gated Effective FPR={eff_fpr:5.1f}% (on accepted={gated_fpr:5.1f}%) | Abstained={abstention:5.1f}% ({int(np.sum(flags))}/{len(preds)} acc)",
                flush=True,
            )

    # Healthy vs VHD model (split 10 healthy subjects train / 10 healthy subjects test -> zero subject leakage)
    X_hv_tr = np.vstack([X_z_win_train, X_healthy_rest_w[:60]])
    y_hv_tr = np.concatenate([np.ones(len(X_z_win_train), dtype=int), np.zeros(60, dtype=int)])
    clf_hv = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=RNG_SEED)
    clf_hv.fit(X_hv_tr, y_hv_tr)
    for cname in ("Rest", "Walk_+5dB", "Walk_0dB"):
        sub_list = cond_windows[cname][60:]  # strictly unseen 10 healthy subjects (60 windows)
        flags = np.array([f for f, _ in sub_list], dtype=bool)
        Xw = np.asarray([fw for _, fw in sub_list])
        preds = clf_hv.predict(Xw)
        ungated_fpr = float(np.mean(preds == 1)) * 100.0
        abstention = float(np.mean(~flags)) * 100.0
        gated_fpr = float(np.mean(preds[flags] == 1)) * 100.0 if np.any(flags) else 0.0
        eff_fpr = float(np.sum((preds == 1) & flags) / len(preds)) * 100.0
        sqi_rows.append({
            "model": "Healthy vs. VHD", "condition": cname, "n_windows": len(preds),
            "ungated_fpr_pct": round(ungated_fpr, 1),
            "sqi_gated_fpr_on_accepted_pct": round(gated_fpr, 1),
            "system_effective_fpr_pct": round(eff_fpr, 1),
            "abstention_rate_pct": round(abstention, 1),
            "accepted_windows": int(np.sum(flags)),
        })
        print(
            f"  {'Healthy vs. VHD':22s} | {cname:9s} | Ungated FPR={ungated_fpr:5.1f}% | "
            f"SQI-Gated Effective FPR={eff_fpr:5.1f}% (on accepted={gated_fpr:5.1f}%) | Abstained={abstention:5.1f}% ({int(np.sum(flags))}/{len(preds)} acc)",
            flush=True,
        )

    with (OUT / "sqi_gated_fpr_reduction.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sqi_rows[0].keys()))
        w.writeheader(); w.writerows(sqi_rows)

    # -----------------------------------------------------------------------
    # FIGURES (4 Publication-Quality Figures)
    # -----------------------------------------------------------------------
    # Fig 1: 600 ms S1+S2 Template (AS vs non-AS & Reduced EF vs Normal EF)
    t_axis = (np.arange(tmpl_600_arr.shape[1]) - int(round(0.10 * COMMON_FS))) * 1000.0 / COMMON_FS
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
    for ax_p, (title_p, y_bin, lbl1, lbl0, c1, c0) in zip(
        axes,
        [
            ("Aortic Stenosis (AS=1 vs. AS=0)", targets[0][2], "AS Positive (n=39)", "AS Negative (n=61)", "#dc2626", "#2563eb"),
            ("Reduced EF (<55% vs. >=55%)", targets[5][2], "EF < 55% (n=32)", "EF >= 55% (n=68)", "#d97706", "#16a34a"),
        ],
    ):
        m1 = np.mean(tmpl_600_arr[y_bin == 1], axis=0)
        s1 = np.std(tmpl_600_arr[y_bin == 1], axis=0) / np.sqrt(np.sum(y_bin == 1))
        m0 = np.mean(tmpl_600_arr[y_bin == 0], axis=0)
        s0 = np.std(tmpl_600_arr[y_bin == 0], axis=0) / np.sqrt(np.sum(y_bin == 0))
        ax_p.axvspan(-60, 120, color="#dbeafe", alpha=0.45, label="S1 / AO Window")
        ax_p.axvspan(200, 420, color="#fef3c7", alpha=0.55, label="S2 / AC Window (LVET)")
        ax_p.plot(t_axis, m0, color=c0, lw=2.0, label=lbl0)
        ax_p.fill_between(t_axis, m0 - s0, m0 + s0, color=c0, alpha=0.18)
        ax_p.plot(t_axis, m1, color=c1, lw=2.0, label=lbl1)
        ax_p.fill_between(t_axis, m1 - s1, m1 + s1, color=c1, alpha=0.18)
        ax_p.axvline(0, color="k", ls=":", lw=1.0)
        ax_p.set_title(title_p, fontsize=11, fontweight="bold")
        ax_p.set_xlabel("Time Relative to ECG-Free S1/AO Peak (ms)")
        ax_p.grid(alpha=0.25)
        ax_p.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Normalized SCG_z Amplitude (mean ± SE)")
    fig.suptitle("ECG-Free 600 ms S1 + S2 Mechanical Heartbeat Templates Across 100 Clinical VHD Patients", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig_s1_s2_template_as_vs_nonas.png", dpi=170)
    plt.close(fig)

    # Fig 2: Progressive SOTA Ablation Bar Chart (Nested 5-Fold CV ROC-AUC)
    fig, ax = plt.subplots(figsize=(14, 5.4))
    short_labels = ["AS", "MR", "TR", "AR", "MS", "Reduced\nEF (<55%)", "Coronary\nHistory"]
    stages_plot = [
        ("1. v1 Baseline (SCG 5-45 Hz)", "#94a3b8"),
        ("2. + HF Murmur Band (45-115 Hz)", "#f59e0b"),
        ("3. + S1/S2 Intervals (LVET, S2/S1)", "#06b6d4"),
        ("5. Ensemble (SCG+HF+S1/S2 + CWT-MLP)", "#2563eb"),
        ("6. Full 6-Axis IMU SOTA + CWT-MLP", "#16a34a"),
    ]
    x = np.arange(len(targets))
    wb_b = 0.16
    for i, (st_name, col_c) in enumerate(stages_plot):
        vals = [next(r["roc_auc"] for r in nested_bench_rows if r["disease"] == t[0] and r["stage"] == st_name) for t in targets]
        bars = ax.bar(x + (i - 2) * wb_b, vals, wb_b, label=st_name, color=col_c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.axhline(0.50, color="red", ls="--", lw=0.9, alpha=0.6, label="Random (0.50)")
    ax.set_xticks(x); ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_ylim(0.35, 1.02)
    ax.set_ylabel("Strict Nested 5-Fold CV ROC-AUC")
    ax.set_title("Paper 2 SOTA Ablation (100 Clinical VHD Patients, 100% ECG-Free, Zero Data Leakage)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_paper2_sota_auc_comparison.png", dpi=170)
    plt.close(fig)

    # Fig 3: SQI-Gated FPR Reduction (Ungated vs SQI-Gated Effective FPR & Abstention)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    models_p4 = ["Reduced EF (<55%)", "Aortic Stenosis (AS)", "Tricuspid Regurg. (TR)", "Healthy vs. VHD"]
    x4 = np.arange(len(models_p4))
    w4 = 0.28
    for ax_p, cond, ctitle in zip(axes, ["Walk_+5dB", "Walk_0dB"], ["Moderate Walking (+5 dB SNR)", "Strong Walking (0 dB SNR)"]):
        ung = [next(r["ungated_fpr_pct"] for r in sqi_rows if r["model"] == m and r["condition"] == cond) for m in models_p4]
        eff = [next(r["system_effective_fpr_pct"] for r in sqi_rows if r["model"] == m and r["condition"] == cond) for m in models_p4]
        abst = [next(r["abstention_rate_pct"] for r in sqi_rows if r["model"] == m and r["condition"] == cond) for m in models_p4]
        b1 = ax_p.bar(x4 - w4 / 2, ung, w4, label="Ungated FPR (%)", color="#dc2626")
        b2 = ax_p.bar(x4 + w4 / 2, eff, w4, label="SQI-Gated Effective FPR (%)", color="#16a34a")
        for b, v in zip(b1, ung):
            ax_p.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
        for b, v in zip(b2, eff):
            ax_p.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax_p.set_title(f"{ctitle}\n(SQI Abstention Rate: {abst[0]:.1f}%)", fontsize=10.5, fontweight="bold")
        ax_p.set_xticks(x4); ax_p.set_xticklabels(["Reduced EF", "AS", "TR", "Healthy vs VHD"], fontsize=8.5)
        ax_p.set_ylim(0, 112); ax_p.set_ylabel("False Diagnosis Rate (%) — Lower is Better")
        ax_p.legend(loc="upper right", fontsize=8); ax_p.grid(axis="y", alpha=0.25)
    fig.suptitle("Paper 1 -> Paper 2 Bridge: Dual-Cue ECG-Free SQI Gate Suppresses Walking False Diagnoses", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig_sqi_fpr_reduction.png", dpi=170)
    plt.close(fig)

    # Fig 4: Nested CV ROC Curves with 95% Bootstrap CI (Top 4 Clinical Targets)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    colors_roc = {"AS": "#2563eb", "Reduced_EF": "#16a34a", "TR": "#d97706", "CAD": "#9333ea", "MR": "#dc2626", "MS": "#0891b2", "AR": "#64748b"}
    for tshort in ["AS", "Reduced_EF", "TR", "CAD", "MR", "MS", "AR"]:
        tname, y_t, p_scg, m_scg, p_6, m_6 = best_oof_for_roc[tshort]
        use_p, use_m, tag = (p_6, m_6, "6-Ax") if m_6["roc_auc"] >= m_scg["roc_auc"] else (p_scg, m_scg, "SCG")
        fpr_c, tpr_c, _ = roc_curve(y_t, use_p)
        ax.plot(fpr_c, tpr_c, lw=2.0, color=colors_roc[tshort],
                label=f"{tshort} ({tag}): AUC={use_m['roc_auc']:.3f} [{use_m['ci_lo']:.2f}-{use_m['ci_hi']:.2f}]")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Strict Nested 5-Fold CV ROC Curves (100 VHD Patients, 95% Bootstrap CI)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_nested_roc_curves_with_ci.png", dpi=170)
    plt.close(fig)

    print(f"\nALL 5 WORK PACKAGES COMPLETE in {time.time()-t_start:.1f}s! Outputs saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
