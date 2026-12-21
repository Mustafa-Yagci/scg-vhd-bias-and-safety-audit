"""Paper 2 v4 — Multi-Cohort SCG+GCG Validation & Definitive ECG-Free Disease Boundary Map.

Strictly writes ONLY inside:
  denetleme ve düzeltme/makale_2_v4_kesin_sinir/results/

5 Pillars:
  Pillar 1: 4-Cohort ECG-Free Step 4 (Sub-Sample + Viterbi DP) Beat & HRV Validation
            (CEBSDB n=60, VHD-100 n=100, SCG-RHC HF catheterization, SensSmartTech Rest & Post-Ex Tachycardia)
  Pillar 2: VHD-100 Full 6-Axis Kinocardiography (SCG + GCG + dGCG + Resp) & 4-Regime Deconfounding Audit
            across 13 clinical targets (+ continuous AS Mean Gradient Spearman rho)
  Pillar 3: External Heart Failure & Invasive Hemodynamics Cohort (SCG-RHC)
            Zero-shot VHD-100 -> SCG-RHC transfer + Patient-grouped StratifiedGroupKFold on PCWP, PAM, CI, HFrEF, Decomp, AF
  Pillar 4: Real-World Specificity Stress Test — Post-Exercise Sinus Tachycardia (SensSmartTech) & Walking (CEBSDB + SQI v3)
  Pillar 5: Automated 3-Zone Definitive Boundary Table & 6 Publication-Grade 180-DPI Figures
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import openpyxl
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, correlate, find_peaks, hilbert, periodogram, resample, sosfiltfilt, welch
from scipy.stats import kurtosis, skew, spearmanr
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DD_DIR = HERE.parent
ROOT = DD_DIR.parent
RHC_CACHE = HERE / "cache" / "scg_rhc"
SST_CACHE = HERE / "cache" / "senssmarttech"
P1_RES = DD_DIR / "makale_1_scg_rr" / "results"
P2V3_RES = DD_DIR / "makale_2_scg_vhd" / "results"
P1_WALK_CACHE = ROOT / "paper1_sota_results" / "cache"
VHD_DIR = ROOT / "vhd_dataset" / "Public_version_1_0"

OUT = HERE / "results"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Read-only imports of audited helpers
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DD_DIR / "makale_1_scg_rr"))
sys.path.insert(0, str(DD_DIR / "makale_2_scg_vhd"))
sys.path.insert(0, r"E:\AI_RESEARCH_LAB\08_CODE")
import analyze_cebsdb as cebs_base
import paper1_audited_v3 as p1v3
import paper2_audited_v3 as p2v3
import paper2_vhd_sota_upgrade as p2v2
import real_walking_and_external_test as rwalk
import stepwise_scg_improvement as st
import vhd_100_patients_scg_disease_analysis as vhd_v1

COMMON_FS = 256.0
RNG_SEED = 42


def safe_nan_fix(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(arr)):
        med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0
        arr = np.where(np.isfinite(arr), arr, med)
    return arr


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    hi_c = min(hi, nyq * 0.94)
    lo_c = max(0.1, lo)
    sos = butter(order, [lo_c, hi_c], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def step4_wide_hr(raw: np.ndarray, fs: int, f_hi: float = 2.6):
    """Step 4 (Sub-Sample Parabolic + Viterbi DP) supporting wide HR up to ~156 bpm (tachycardia-safe)."""
    dec = max(1, int(round(fs / 500.0)))
    sig_full = bandpass(safe_nan_fix(raw), float(fs), 5.0, 45.0)
    sig = sig_full[::dec]
    fs_d = fs / dec
    if len(sig) < int(3 * fs_d):
        return np.array([]), np.array([])

    env = uniform_filter1d(np.abs(hilbert(sig)), size=max(3, int(round(0.10 * fs_d))), mode="nearest")
    f, p = periodogram(env - np.mean(env), fs=fs_d)
    band = (f >= 0.55) & (f <= f_hi)
    f0 = float(f[band][np.argmax(p[band])]) if band.any() else 1.15
    T0 = 1.0 / max(0.55, min(f_hi, f0))

    min_dist = max(1, int(round(0.55 * T0 * fs_d)))
    prom = 0.22 * float(np.std(env))
    ix, _ = find_peaks(env, distance=min_dist, prominence=prom)
    coarse_beats = ix / fs_d
    if len(coarse_beats) < 5:
        return coarse_beats, np.zeros(len(coarse_beats), dtype=float)

    half_w = int(round(min(0.15, 0.30 * T0) * fs_d))
    segs = []
    for t in coarse_beats:
        c = int(round(t * fs_d))
        if c - half_w >= 0 and c + half_w < len(sig):
            s = sig[c - half_w : c + half_w + 1]
            s = s - np.mean(s)
            nrm = np.linalg.norm(s)
            if nrm > 1e-12:
                segs.append(s / nrm)
    if len(segs) < 5:
        return coarse_beats, np.zeros(len(coarse_beats), dtype=float)

    segs = np.asarray(segs)
    t0 = np.median(segs, axis=0)
    t0 = (t0 - np.mean(t0)) / (np.linalg.norm(t0) + 1e-12)
    corrs = segs @ t0
    tmpl = np.mean(segs[corrs >= np.percentile(corrs, 40)], axis=0)
    tmpl = (tmpl - np.mean(tmpl)) / (np.linalg.norm(tmpl) + 1e-12)

    L = len(tmpl)
    num = correlate(sig, tmpl, mode="same", method="fft")
    sm = uniform_filter1d(sig, size=L, mode="nearest")
    sq = uniform_filter1d(sig * sig, size=L, mode="nearest")
    ncc = num / (np.sqrt(np.maximum(sq - sm * sm, 1e-12) * L) + 1e-12)
    amp_gate = env / (np.percentile(env, 90) + 1e-12)
    sc_curve = np.clip(ncc, 0.0, 1.0) * np.clip(amp_gate, 0.0, 1.5)

    cand_dist = max(1, int(round(0.25 * T0 * fs_d)))
    ix_c, _ = find_peaks(sc_curve, distance=cand_dist, height=0.18, prominence=0.08)
    if len(ix_c) < 3:
        return ix_c / fs_d, np.clip(ncc[ix_c], -1.0, 1.0) if len(ix_c) else np.array([])

    cand_t = np.empty(len(ix_c), dtype=float)
    n_len = len(sc_curve)
    for k, idx in enumerate(ix_c):
        delta = 0.0
        if 0 < idx < n_len - 1:
            yl, yc, yr = sc_curve[idx - 1], sc_curve[idx], sc_curve[idx + 1]
            dp_ = yl - 2.0 * yc + yr
            if abs(dp_) > 1e-12:
                delta = float(np.clip(0.5 * (yl - yr) / dp_, -0.5, 0.5))
        cand_t[k] = (idx + delta) / fs_d

    cand_s = sc_curve[ix_c].astype(float)
    cand_ncc = np.clip(ncc[ix_c], -1.0, 1.0)

    min_dt, max_dt = 0.55 * T0, 1.65 * T0
    lam, restart_pen = 2.2, 1.5
    M = len(cand_t)
    dp = np.full(M, -1e9, dtype=float)
    parent = np.full(M, -1, dtype=int)
    prev_dt = np.full(M, T0, dtype=float)
    for i in range(M):
        best_val = cand_s[i] if (cand_t[i] - cand_t[0] <= max_dt) else (cand_s[i] - restart_pen)
        best_j, best_dt = -1, T0
        for j in range(i - 1, -1, -1):
            dt = cand_t[i] - cand_t[j]
            if dt > max_dt:
                break
            if dt < min_dt:
                continue
            t_loc = 0.5 * (T0 + float(np.clip(prev_dt[j], 0.65 * T0, 1.45 * T0)))
            val = dp[j] + cand_s[i] - lam * ((dt - t_loc) / T0) ** 2
            if val > best_val:
                best_val, best_j, best_dt = val, j, dt
        dp[i], parent[i], prev_dt[i] = best_val, best_j, best_dt

    cur = int(np.argmax(dp))
    chain = []
    while cur >= 0:
        chain.append(cur)
        cur = int(parent[cur])
    chain.reverse()
    sel = np.asarray(chain, dtype=int)
    return cand_t[sel], cand_ncc[sel]


def detect_ecg_r_wide(ecg: np.ndarray, fs: float, min_rr_s: float = 0.30) -> np.ndarray:
    """Detect R-peaks cleanly even during post-exercise sinus tachycardia (up to ~190 bpm)."""
    e = safe_nan_fix(ecg)
    if np.std(e) < 1e-12:
        return np.array([])
    ef = bandpass(e, fs, 5.0, 28.0, order=3)
    if np.percentile(ef, 99.5) < abs(np.percentile(ef, 0.5)):
        ef = -ef
    prom = 0.35 * np.percentile(ef, 99.5)
    pk, _ = find_peaks(ef, distance=int(min_rr_s * fs), prominence=max(prom, 1e-9))
    return pk / fs


def pick_clean_ecg_and_r(ch_list: list[np.ndarray], fs: float, min_rr_s: float = 0.30):
    best_r = np.array([])
    best_score = -1.0
    best_ecg = ch_list[0]
    for ch in ch_list:
        c = safe_nan_fix(ch)
        if np.std(c) < 1e-10:
            continue
        ef = bandpass(c, fs, 5.0, 28.0, order=3)
        k_val = float(abs(kurtosis(ef)))
        r_pk = detect_ecg_r_wide(c, fs, min_rr_s=min_rr_s)
        rr = np.diff(r_pk) if len(r_pk) >= 4 else np.array([])
        plaus = float(np.mean((rr >= 0.30) & (rr <= 1.80))) if len(rr) else 0.0
        sc = k_val * plaus * min(1.0, len(r_pk) / 15.0)
        if sc > best_score:
            best_score = sc
            best_r = r_pk
            best_ecg = c
    return best_ecg, best_r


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


def smed(vals):
    a = []
    for v in vals:
        try:
            fv = float(v)
            if np.isfinite(fv):
                a.append(fv)
        except Exception:
            pass
    return float(np.median(a)) if a else float("nan")


def extract_dimless_3ax_scg(ax: np.ndarray, ay: np.ndarray, az: np.ndarray, beats: np.ndarray, ncc_vals: np.ndarray):
    """Band-matched 5-45 Hz dimensionless 3-axis SCG feature vector for cross-dataset VHD-100 -> SCG-RHC transfer."""
    ax_b = bandpass(safe_nan_fix(ax), COMMON_FS, 5.0, 45.0)
    ay_b = bandpass(safe_nan_fix(ay), COMMON_FS, 5.0, 45.0)
    az_b = bandpass(safe_nan_fix(az), COMMON_FS, 5.0, 45.0)

    def ax_dl(s):
        sn = (s - np.mean(s)) / (np.std(s) + 1e-12)
        env = uniform_filter1d(np.abs(hilbert(sn)), size=max(3, int(round(0.12 * COMMON_FS))), mode="nearest")
        ptp = float(np.percentile(sn, 99) - np.percentile(sn, 1))
        nper = min(len(sn), int(4 * COMMON_FS))
        f, psd = welch(sn, fs=COMMON_FS, nperseg=nper)
        tot = float(np.sum(psd)) + 1e-12
        pl = float(np.sum(psd[(f >= 5) & (f < 15)])) / tot
        pm = float(np.sum(psd[(f >= 15) & (f < 30)])) / tot
        ph = float(np.sum(psd[(f >= 30) & (f <= 45)])) / tot
        cent = float(np.sum(f * psd) / tot)
        pn = psd / tot
        ent = float(-np.sum(pn * np.log2(pn + 1e-12)))
        return np.array([ptp, float(skew(sn)), float(kurtosis(sn)), float(np.std(env) / (np.mean(env) + 1e-12)), pl, pm, ph, cent, ent])

    f_rr = vhd_v1.extract_rr_features(beats)
    rr_dl = np.array([
        f_rr[4],  # pNN50
        f_rr[6],  # CV_RR
        f_rr[7],  # skew RR
        f_rr[8],  # kurt RR
        (f_rr[3] / (f_rr[0] + 1e-9)) if f_rr[0] > 0 else 0.0,  # RMSSD/MeanRR
    ])
    # Axis energy ratios (rotation-safe dimensionless shares)
    ex, ey, ez = float(np.mean(ax_b ** 2)), float(np.mean(ay_b ** 2)), float(np.mean(az_b ** 2))
    et = ex + ey + ez + 1e-12
    ratios = np.array([ex / et, ey / et, ez / et, float(np.median(ncc_vals)) if len(ncc_vals) else 0.0, float(np.std(ncc_vals)) if len(ncc_vals) else 0.0])

    # S1/S2 dimensionless ratios on normalized axes
    az_n = (az_b - np.mean(az_b)) / (np.std(az_b) + 1e-12)
    ax_n = (ax_b - np.mean(ax_b)) / (np.std(ax_b) + 1e-12)
    ay_n = (ay_b - np.mean(ay_b)) / (np.std(ay_b) + 1e-12)
    f_s12, _, _, _ = p2v2.extract_s1_s2_and_beats(ax_n, ay_n, az_n, beats)
    s12_dl = f_s12[[2, 3, 4, 5, 6, 9]]
    return np.nan_to_num(np.concatenate([rr_dl, ax_dl(ax_b), ax_dl(ay_b), ax_dl(az_b), ratios, s12_dl]))


def extract_respiratory_and_kinocardio(ax, ay, az, gx, gy, gz, beats):
    """6-axis Kinocardiography: GCG S1/S2, angular accel d(omega)/dt S1/S2, HF GCG, rot/lin energy, breathing mod."""
    dgx = np.gradient(gx) * COMMON_FS
    dgy = np.gradient(gy) * COMMON_FS
    dgz = np.gradient(gz) * COMMON_FS

    f_gcg_s12, _, _, _ = p2v2.extract_s1_s2_and_beats(gx, gy, gz, beats)
    f_dgcg_s12, _, _, _ = p2v2.extract_s1_s2_and_beats(dgx, dgy, dgz, beats)

    gmag = np.sqrt((gx - np.mean(gx)) ** 2 + (gy - np.mean(gy)) ** 2 + (gz - np.mean(gz)) ** 2)
    f_hf_gcg = np.concatenate([
        p2v2.extract_hf_features_1axis(gx),
        p2v2.extract_hf_features_1axis(gy),
        p2v2.extract_hf_features_1axis(gz),
        p2v2.extract_hf_features_1axis(gmag),
    ])

    # Rotational-to-linear kinetic energy ratios (global, systolic, diastolic)
    ax_b, ay_b, az_b = bandpass(ax, COMMON_FS, 5, 45), bandpass(ay, COMMON_FS, 5, 45), bandpass(az, COMMON_FS, 5, 45)
    gx_b, gy_b, gz_b = bandpass(gx, COMMON_FS, 5, 45), bandpass(gy, COMMON_FS, 5, 45), bandpass(gz, COMMON_FS, 5, 45)
    lin_e = ax_b ** 2 + ay_b ** 2 + az_b ** 2
    rot_e = gx_b ** 2 + gy_b ** 2 + gz_b ** 2
    log_rl_all = float(np.log((np.mean(rot_e) + 1e-12) / (np.mean(lin_e) + 1e-12)))

    sys_rl, dia_rl = [], []
    for t in beats:
        c = int(round(t * COMMON_FS))
        if c >= 0 and c + int(0.48 * COMMON_FS) < len(az_b):
            s_l = np.mean(lin_e[c : c + int(0.28 * COMMON_FS)]) + 1e-12
            s_r = np.mean(rot_e[c : c + int(0.28 * COMMON_FS)]) + 1e-12
            d_l = np.mean(lin_e[c + int(0.28 * COMMON_FS) : c + int(0.48 * COMMON_FS)]) + 1e-12
            d_r = np.mean(rot_e[c + int(0.28 * COMMON_FS) : c + int(0.48 * COMMON_FS)]) + 1e-12
            sys_rl.append(np.log(s_r / s_l))
            dia_rl.append(np.log(d_r / d_l))
    log_rl_sys = float(np.median(sys_rl)) if sys_rl else log_rl_all
    log_rl_dia = float(np.median(dia_rl)) if dia_rl else log_rl_all

    # Respiratory modulation (0.15-0.45 Hz) inspiration vs expiration beat envelope ratio
    resp = bandpass(az, COMMON_FS, 0.15, 0.45, order=2)
    env_z = uniform_filter1d(np.abs(hilbert(az_b)), size=10, mode="nearest")
    env_g = uniform_filter1d(np.sqrt(rot_e), size=10, mode="nearest")
    bi = (beats * COMMON_FS).astype(int)
    bi = bi[(bi > 30) & (bi < len(az_b) - 130)]
    if len(bi) >= 8:
        insp = resp[bi] >= np.median(resp[bi])
        exp = ~insp
        rz = float((np.median(env_z[bi[insp]]) + 1e-9) / (np.median(env_z[bi[exp]]) + 1e-9)) if (any(insp) and any(exp)) else 1.0
        rg = float((np.median(env_g[bi[insp]]) + 1e-9) / (np.median(env_g[bi[exp]]) + 1e-9)) if (any(insp) and any(exp)) else 1.0
    else:
        rz, rg = 1.0, 1.0
    return np.nan_to_num(np.concatenate([f_gcg_s12, f_dgcg_s12, f_hf_gcg, [log_rl_all, log_rl_sys, log_rl_dia, rz, rg]]))


def make_est(k, kind: str, n_feat: int):
    if kind == "LR0.2":
        clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000)
    elif kind == "RF4":
        clf = RandomForestClassifier(n_estimators=160, max_depth=4, class_weight="balanced", random_state=RNG_SEED)
    else:
        clf = ExtraTreesClassifier(n_estimators=160, max_depth=6, class_weight="balanced", random_state=RNG_SEED)
    steps = [("sc", StandardScaler())]
    if k != "all" and isinstance(k, int) and k < n_feat:
        steps.append(("sel", SelectKBest(score_func=f_classif, k=k)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def deconfound_fold(X_tr, X_te, sg_tr, sg_te, age_tr, age_te):
    """Within-subgroup z-score + linear Age residualization fitted STRICTLY on training fold."""
    Xt = X_tr.copy().astype(float)
    Xe = X_te.copy().astype(float)
    g_mu = np.mean(Xt, axis=0)
    g_sd = np.std(Xt, axis=0) + 1e-9
    for sg in np.unique(sg_tr):
        mtr = sg_tr == sg
        mte = sg_te == sg
        if np.sum(mtr) >= 4:
            mu = np.mean(Xt[mtr], axis=0)
            sd = np.std(Xt[mtr], axis=0) + 1e-9
        else:
            mu, sd = g_mu, g_sd
        Xt[mtr] = (Xt[mtr] - mu) / sd
        if np.any(mte):
            Xe[mte] = (Xe[mte] - mu) / sd
    # Linear age residualization using training fold OLS
    a_mu = float(np.nanmean(age_tr))
    atr = np.where(np.isfinite(age_tr), age_tr, a_mu) - a_mu
    ate = np.where(np.isfinite(age_te), age_te, a_mu) - a_mu
    denom = float(np.sum(atr ** 2)) + 1e-9
    beta = (atr[:, None] * Xt).sum(axis=0) / denom
    Xt = Xt - atr[:, None] * beta[None, :]
    Xe = Xe - ate[:, None] * beta[None, :]
    return np.nan_to_num(Xt), np.nan_to_num(Xe)


def nested_cv_generic(X, y, groups=None, deconf_sg=None, deconf_age=None, n_outer=5, n_inner=3):
    n_feat = X.shape[1]
    k_opts = [15, 35, "all"] if n_feat > 35 else ["all"]
    specs = [(f"{kind}_{k}", k, kind) for k in k_opts for kind in ("LR0.2", "RF4", "ET6")]
    if groups is not None:
        outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=RNG_SEED)
        splits = list(outer.split(X, y, groups))
    else:
        outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=RNG_SEED)
        splits = list(outer.split(X, y))

    oof_p = np.zeros(len(y), dtype=float)
    oof_t = np.full(len(y), 0.50, dtype=float)
    for fi, (tr, te) in enumerate(splits):
        Xtr, ytr, Xte = X[tr], y[tr], X[te]
        if deconf_sg is not None and deconf_age is not None:
            Xtr, Xte = deconfound_fold(Xtr, Xte, deconf_sg[tr], deconf_sg[te], deconf_age[tr], deconf_age[te])
        if groups is not None:
            inner_splits = list(StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=RNG_SEED + fi).split(Xtr, ytr, groups[tr]))
        else:
            inner_splits = list(StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=RNG_SEED + fi).split(Xtr, ytr))

        best_auc, best_sp, best_inp = -1.0, specs[0], np.full(len(ytr), 0.5)
        for sp in specs:
            inp = np.zeros(len(ytr), dtype=float)
            ok = True
            for itr, iva in inner_splits:
                if len(np.unique(ytr[itr])) < 2:
                    ok = False; break
                m = make_est(sp[1], sp[2], n_feat)
                m.fit(Xtr[itr], ytr[itr])
                inp[iva] = m.predict_proba(Xtr[iva])[:, 1]
            if ok and len(np.unique(ytr)) == 2:
                sc = roc_auc_score(ytr, inp)
                if sc > best_auc:
                    best_auc, best_sp, best_inp = sc, sp, inp
        mf = make_est(best_sp[1], best_sp[2], n_feat)
        mf.fit(Xtr, ytr)
        oof_p[te] = mf.predict_proba(Xte)[:, 1]
        fpr, tpr, thr = roc_curve(ytr, best_inp)
        oof_t[te] = float(np.clip(thr[int(np.argmax(tpr - fpr))], 0.15, 0.85))

    auc = float(roc_auc_score(y, oof_p))
    lo, hi = bootstrap_auc_ci(y, oof_p)
    pr = float(average_precision_score(y, oof_p))
    pr_yj = (oof_p >= oof_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr_yj, labels=[0, 1]).ravel()
    return oof_p, {
        "auc": auc, "ci_lo": lo, "ci_hi": hi, "pr_auc": pr,
        "bal_acc_yj": 100.0 * float(balanced_accuracy_score(y, pr_yj)),
        "sens_yj": 100.0 * tp / max(1, tp + fn),
        "spec_yj": 100.0 * tn / max(1, tn + fp),
    }


def main():
    t_all = time.time()

    # =========================================================================
    # LOAD & PROCESS SCG-RHC CACHE
    # =========================================================================
    print("=== LOADING SCG-RHC CACHE ===", flush=True)
    rhc_csv_map = {}
    with (RHC_CACHE / "RHC_values.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            phase = str(row.get("RHC Phase", "")).strip()
            sid = str(row.get("Study ID", "")).strip().replace(".", "-")
            if sid and (phase == "Baseline" or sid not in rhc_csv_map):
                rhc_csv_map[sid] = row

    rhc_records = []
    rhc_beat_rows = []
    for npz_p in sorted(RHC_CACHE.glob("TRM*.npz")):
        rec_id = npz_p.stem
        d = np.load(npz_p, allow_pickle=False)
        acc_lat = safe_nan_fix(d["acc_lat"])
        acc_hf = safe_nan_fix(d["acc_hf"])
        acc_dv = safe_nan_fix(d["acc_dv"])
        pecg = safe_nan_fix(d["patch_ecg"])
        lecg = safe_nan_fix(d["ecg_lead"])
        fs = float(d["fs"])
        meta = json.loads(str(d["meta_json"]))

        if len(acc_dv) < int(15 * fs) or np.std(acc_dv) < 1e-6:
            continue

        _, refs = pick_clean_ecg_and_r([pecg, lecg], fs, min_rr_s=0.32)
        refs = refs[refs >= 2.0]
        if len(refs) < 10:
            continue

        beats, nccs = step4_wide_hr(acc_dv, int(fs), f_hi=2.6)
        m_beat, _, _ = p1v3.score_beats_v3(refs, beats, warmup=2.0)

        # ECG-confirmed irregular arrhythmia label (strictly from ECG, NEVER fed as feature)
        rr_ecg = np.diff(refs) * 1000.0
        rr_ecg = rr_ecg[(rr_ecg >= 300.0) & (rr_ecg <= 1800.0)]
        if len(rr_ecg) >= 10:
            drr = np.diff(rr_ecg)
            rmssd_ratio = float(np.sqrt(np.mean(drr ** 2)) / (np.mean(rr_ecg) + 1e-9))
            pnn50 = float(np.mean(np.abs(drr) > 50.0))
            arr_ecg = int(rmssd_ratio >= 0.10 and pnn50 >= 0.25)
        else:
            arr_ecg = 0

        # Clinical labels from RHC_values.csv & JSON
        crow = rhc_csv_map.get(rec_id, {})
        mac = meta.get("maclabMeas", {}) or {}
        def get_num(csv_key, mac_substr):
            v = str(crow.get(csv_key, "")).strip()
            if v and v.lower() not in ("nan", "none", "n/a"):
                try: return float(v)
                except: pass
            for mk, mv in mac.items():
                if mac_substr in mk and mv is not None:
                    try: return float(mv)
                    except: pass
            return np.nan

        cls_str = str(crow.get("Classification", "")).strip().upper()
        hist_str = str(meta.get("history of patient", "")).lower()
        af_hist = int(any(tok in hist_str for tok in ["af/", "af ", "chronic af", "afib", "atrial fib", "aflutter", "atrial arrhythmia"]))
        pcwm = get_num("PCWM", "PCWM")
        pam = get_num("PAM", "PAM")
        ci = get_num("TDCIL/min/m^2", "TDCIL")
        c_decomp = int(float(meta["CDecomp"])) if meta.get("CDecomp") not in (None, "", "nan") else -1
        p_decomp = int(float(meta["PDecomp"])) if meta.get("PDecomp") not in (None, "", "nan") else -1

        # Resample 3 axes to 256 Hz & extract 100% ECG-free dimensionless features
        ax256 = p2v2.resample_to_256(acc_lat, fs)
        ay256 = p2v2.resample_to_256(acc_hf, fs)
        az256 = p2v2.resample_to_256(acc_dv, fs)
        b256, n256 = step4_wide_hr(az256, int(COMMON_FS), f_hi=2.6)
        f_dl3 = extract_dimless_3ax_scg(ax256, ay256, az256, b256, n256)
        f_bm1 = p2v3.extract_band_matched_5_45_z(az256, COMMON_FS)[4]

        rhc_records.append({
            "rec_id": rec_id, "patient_id": rec_id.split("-")[0],
            "cls": cls_str, "af_hist": af_hist, "arr_ecg": arr_ecg,
            "pcwm": pcwm, "pam": pam, "ci": ci,
            "c_decomp": c_decomp, "p_decomp": p_decomp,
            "f_dl3": f_dl3, "f_bm1": f_bm1,
        })
        rhc_beat_rows.append({
            "rec_id": rec_id, "patient_id": rec_id.split("-")[0],
            "f1_150": m_beat["f1_150_pct"], "se_150": m_beat["se_150_pct"], "ppv_150": m_beat["ppv_150_pct"],
            "mae_ms": m_beat["mae_ms"], "r": m_beat["pearson_r"],
            "sdnn_rel_err": m_beat["sdnn_rel_err_pct"], "rmssd_rel_err": m_beat["rmssd_rel_err_pct"],
        })

    print(f"SCG-RHC usable records: {len(rhc_records)} | unique patients: {len({r['patient_id'] for r in rhc_records})}", flush=True)
    print(f"  Beat val: Med F1_150={smed([r['f1_150'] for r in rhc_beat_rows]):.1f}% | Med RR MAE={smed([r['mae_ms'] for r in rhc_beat_rows]):.2f} ms | Med r={smed([r['r'] for r in rhc_beat_rows]):.3f}", flush=True)
    with (OUT / "scg_rhc_beat_validation_per_rec.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rhc_beat_rows[0].keys())); w.writeheader(); w.writerows(rhc_beat_rows)

    # =========================================================================
    # LOAD & PROCESS SENSSMARTTECH CACHE (REST vs POST-EXERCISE TACHYCARDIA)
    # =========================================================================
    print("\n=== LOADING SENSSMARTTECH CACHE ===", flush=True)
    sst_records = []
    sst_beat_rows = []
    for npz_p in sorted(SST_CACHE.glob("subj_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        az = safe_nan_fix(d["az"])
        ei = safe_nan_fix(d["ecg_i"])
        eii = safe_nan_fix(d["ecg_ii"])
        fs = float(d["fs"])
        phase = str(d["phase"])
        subj = int(d["subject"])
        hr_rep = float(d["hr_reported"])

        _, refs = pick_clean_ecg_and_r([ei, eii], fs, min_rr_s=0.30)
        refs = refs[refs >= 1.0]
        if len(refs) < 8:
            continue
        beats, nccs = step4_wide_hr(az, int(fs), f_hi=2.6)
        m_beat, _, _ = p1v3.score_beats_v3(refs, beats, warmup=1.0)
        acc_v2, acc_v3, _lf, _ncc, f_bm1 = p2v3.extract_band_matched_5_45_z(az, fs)
        # Recompute f_bm1 with wide-HR tachycardia-safe Step 4 for post-exercise windows
        az256 = p2v2.resample_to_256(az, fs)
        az_bp = bandpass(az256, COMMON_FS, 5.0, 45.0)
        az_z = (az_bp - np.mean(az_bp)) / (np.std(az_bp) + 1e-12)
        b_w, n_w = step4_wide_hr(az_z, int(COMMON_FS), f_hi=2.6)
        f_rr_w = vhd_v1.extract_rr_features(b_w)
        # Replace first 5 RR ratio features in f_bm1 with wide-HR Step 4 RR ratios
        f_bm1[:5] = [f_rr_w[4], f_rr_w[6], f_rr_w[7], f_rr_w[8], (f_rr_w[3] / (f_rr_w[0] + 1e-9)) if f_rr_w[0] > 0 else 0.0]

        sst_records.append({
            "subject": subj, "phase": phase, "hr_reported": hr_rep,
            "acc_v2": acc_v2, "acc_v3": acc_v3, "f_bm1": f_bm1,
        })
        sst_beat_rows.append({
            "subject": subj, "phase": phase, "hr_reported": hr_rep,
            "f1_150": m_beat["f1_150_pct"], "mae_ms": m_beat["mae_ms"], "r": m_beat["pearson_r"],
            "sdnn_rel_err": m_beat["sdnn_rel_err_pct"],
        })

    for ph, lbl in [("B", "Rest (Before)"), ("A", "Post-Ex Tachy (After)")]:
        sub = [r for r in sst_beat_rows if r["phase"] == ph]
        print(f"  SensSmartTech {lbl:22s}: n={len(sub)} | Med HR={smed([r['hr_reported'] for r in sub]):.1f} bpm | F1_150={smed([r['f1_150'] for r in sub]):.1f}% | MAE={smed([r['mae_ms'] for r in sub]):.2f} ms | r={smed([r['r'] for r in sub]):.3f}", flush=True)

    # =========================================================================
    # PILLAR 1: 4-COHORT BEAT VALIDATION SUMMARY CSV
    # =========================================================================
    with (P1_RES / "cebsdb_60_v3_per_record.csv").open(encoding="utf-8-sig") as f:
        cebs_s4 = [r for r in csv.DictReader(f) if r["method"].startswith("Step 4")]
    with (P2V3_RES / "vhd_100_clinical_beat_validation.csv").open(encoding="utf-8-sig") as f:
        vhd_s4 = list(csv.DictReader(f))

    four_cohort_rows = [
        {"cohort": "CEBSDB (Healthy, n=60)", "n": len(cebs_s4), "fs_hz": "5000", "med_f1_150": round(smed([r["f1_150_pct"] for r in cebs_s4]), 2), "med_mae_ms": round(smed([r["mae_ms"] for r in cebs_s4]), 2), "med_r": round(smed([r["pearson_r"] for r in cebs_s4]), 3), "med_sdnn_err": round(smed([r["sdnn_rel_err_pct"] for r in cebs_s4]), 1)},
        {"cohort": "VHD-100 (Valve Disease)", "n": len(vhd_s4), "fs_hz": "256/512", "med_f1_150": round(smed([r["s4_f1_150"] for r in vhd_s4]), 2), "med_mae_ms": round(smed([r["s4_mae_ms"] for r in vhd_s4]), 2), "med_r": round(smed([r["s4_r"] for r in vhd_s4]), 3), "med_sdnn_err": round(smed([r["s4_sdnn_rel_err"] for r in vhd_s4]), 1)},
        {"cohort": "SCG-RHC (HF Catheter)", "n": len(rhc_beat_rows), "fs_hz": "500", "med_f1_150": round(smed([r["f1_150"] for r in rhc_beat_rows]), 2), "med_mae_ms": round(smed([r["mae_ms"] for r in rhc_beat_rows]), 2), "med_r": round(smed([r["r"] for r in rhc_beat_rows]), 3), "med_sdnn_err": round(smed([r["sdnn_rel_err"] for r in rhc_beat_rows]), 1)},
        {"cohort": "SensSmartTech (Rest)", "n": len([r for r in sst_beat_rows if r["phase"] == "B"]), "fs_hz": "1000", "med_f1_150": round(smed([r["f1_150"] for r in sst_beat_rows if r["phase"] == "B"]), 2), "med_mae_ms": round(smed([r["mae_ms"] for r in sst_beat_rows if r["phase"] == "B"]), 2), "med_r": round(smed([r["r"] for r in sst_beat_rows if r["phase"] == "B"]), 3), "med_sdnn_err": round(smed([r["sdnn_rel_err"] for r in sst_beat_rows if r["phase"] == "B"]), 1)},
        {"cohort": "SensSmartTech (Tachy)", "n": len([r for r in sst_beat_rows if r["phase"] == "A"]), "fs_hz": "1000", "med_f1_150": round(smed([r["f1_150"] for r in sst_beat_rows if r["phase"] == "A"]), 2), "med_mae_ms": round(smed([r["mae_ms"] for r in sst_beat_rows if r["phase"] == "A"]), 2), "med_r": round(smed([r["r"] for r in sst_beat_rows if r["phase"] == "A"]), 3), "med_sdnn_err": round(smed([r["sdnn_rel_err"] for r in sst_beat_rows if r["phase"] == "A"]), 1)},
    ]
    with (OUT / "four_cohort_beat_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(four_cohort_rows[0].keys())); w.writeheader(); w.writerows(four_cohort_rows)

    # =========================================================================
    # PILLAR 2: VHD-100 FULL 6-AXIS KINOCARDIOGRAPHY + 4-REGIME AUDIT (13 TARGETS)
    # =========================================================================
    print("\n=== PILLAR 2: VHD-100 6-AXIS KINOCARDIOGRAPHY & 4-REGIME AUDIT ===", flush=True)
    wb = openpyxl.load_workbook(str(VHD_DIR / "Summary_Pub_Deidentified.xlsx"), data_only=True)
    rows = list(wb[wb.sheetnames[0]].iter_rows(values_only=True))
    col = {h: i for i, h in enumerate(rows[0])}
    data_rows = [r for r in rows[1:] if r[0] and (str(r[0]).startswith("CP-") or str(r[0]).startswith("UP-"))]

    X_scg_v3, X_kcg_full, X_dl3_vhd, X_bm1_vhd = [], [], [], []
    beat_X_all, beat_pid_all = [], []
    subgroups, ages, centers = [], [], []
    meta_vhd, arr_vhd, as_mg_vals = [], [], []

    for p_idx, r in enumerate(data_rows):
        pid = str(r[0]); c = "CP" if pid.startswith("CP-") else "UP"
        fs_o = float(r[col["Sampling rate(Hz)"]])
        age = float(r[col["Age"]]) if r[col["Age"]] is not None else np.nan
        st_s = p2v3.parse_start_seconds(r[col["Start"]])
        ax_o, ay_o, az_o, gx_o, gy_o, gz_o, ecg_o, _ = p2v3.load_patient_signals_corrected(pid)
        dur_s = p2v3.parse_duration_seconds(r[col["Duration"]], len(az_o) / fs_o - st_s)
        a_i, b_i = max(0, int(round(st_s * fs_o))), min(len(az_o), int(round((st_s + dur_s) * fs_o)))
        ax_w, ay_w, az_w = ax_o[a_i:b_i], ay_o[a_i:b_i], az_o[a_i:b_i]
        gx_w, gy_w, gz_w = gx_o[a_i:b_i], gy_o[a_i:b_i], gz_o[a_i:b_i]
        ecg_w = ecg_o[a_i:b_i] if ecg_o is not None else np.zeros_like(az_w)
        mn = int(120 * fs_o)
        s0 = (len(az_w) - mn) // 2 if len(az_w) > mn else 0
        ax = p2v2.resample_to_256(ax_w[s0:s0 + mn], fs_o)
        ay = p2v2.resample_to_256(ay_w[s0:s0 + mn], fs_o)
        az = p2v2.resample_to_256(az_w[s0:s0 + mn], fs_o)
        gx = p2v2.resample_to_256(gx_w[s0:s0 + mn], fs_o)
        gy = p2v2.resample_to_256(gy_w[s0:s0 + mn], fs_o)
        gz = p2v2.resample_to_256(gz_w[s0:s0 + mn], fs_o)
        ecg = p2v2.resample_to_256(ecg_w[s0:s0 + mn], fs_o)

        beats, nccs = p1v3.step4_viterbi_parabolic_ncc(az, int(COMMON_FS))
        exp_rr = p2v3.load_expert_rr_int(pid, "ECG", ch=0)
        _, _, _, ar_lbl, _ = p2v3.compute_ecg_arrhythmia_metrics(ecg, exp_rr)

        f_rr = vhd_v1.extract_rr_features(beats)
        f_ax = vhd_v1.extract_axis_morph_features(ax, COMMON_FS)
        f_ay = vhd_v1.extract_axis_morph_features(ay, COMMON_FS)
        f_az = vhd_v1.extract_axis_morph_features(az, COMMON_FS)
        f_gx = vhd_v1.extract_axis_morph_features(gx, COMMON_FS)
        f_gy = vhd_v1.extract_axis_morph_features(gy, COMMON_FS)
        f_gz = vhd_v1.extract_axis_morph_features(gz, COMMON_FS)
        mag_s = np.sqrt((ax - np.mean(ax)) ** 2 + (ay - np.mean(ay)) ** 2 + (az - np.mean(az)) ** 2)
        f_hf_s = np.concatenate([p2v2.extract_hf_features_1axis(ax), p2v2.extract_hf_features_1axis(ay), p2v2.extract_hf_features_1axis(az), p2v2.extract_hf_features_1axis(mag_s)])
        f_s12_s, _, bt_s, _ = p2v2.extract_s1_s2_and_beats(ax, ay, az, beats)
        f_kcg = extract_respiratory_and_kinocardio(ax, ay, az, gx, gy, gz, beats)

        fv3 = np.nan_to_num(np.concatenate([f_rr, f_ax, f_ay, f_az, f_gx, f_gy, f_gz, f_hf_s, f_s12_s]))
        fkcg = np.nan_to_num(np.concatenate([fv3, f_kcg]))
        f_dl3 = extract_dimless_3ax_scg(ax, ay, az, beats, nccs)
        f_bm1 = p2v3.extract_band_matched_5_45_z(az[: min(len(az), int(60 * COMMON_FS))], COMMON_FS)[4]

        for bvec in bt_s[:15]:
            beat_X_all.append(bvec[2][::4])
            beat_pid_all.append(p_idx)

        X_scg_v3.append(fv3); X_kcg_full.append(fkcg); X_dl3_vhd.append(f_dl3); X_bm1_vhd.append(f_bm1)
        subgroups.append(f"{c}_{int(fs_o)}"); ages.append(age); centers.append(c)
        meta_vhd.append(r); arr_vhd.append(ar_lbl)
        mg = r[col["Aortic valve area Mean gradient(mmHg)"]]
        as_mg_vals.append(float(mg) if mg is not None else np.nan)

    X_scg_v3 = np.asarray(X_scg_v3); X_kcg_full = np.asarray(X_kcg_full)
    X_dl3_vhd = np.asarray(X_dl3_vhd); X_bm1_vhd = np.asarray(X_bm1_vhd)
    subgroups = np.asarray(subgroups); ages = np.asarray(ages, dtype=float); centers = np.asarray(centers)
    arr_vhd = np.asarray(arr_vhd, dtype=int)
    beat_X_all = np.asarray(beat_X_all); beat_pid_all = np.asarray(beat_pid_all)

    def get_bin(k): return np.array([1 if r[col[k]] == 1 else 0 for r in meta_vhd], dtype=int)
    ef_v = np.array([float(r[col["Ejection fraction (%)"]]) for r in meta_vhd])
    lvidd_v = np.array([float(r[col["Left ventricular end diastolic dimension (mm)"]]) for r in meta_vhd])
    ivs_v = np.array([float(r[col["IVS (mm)"]]) for r in meta_vhd])
    lvpw_v = np.array([float(r[col["LVPW (mm)"]]) for r in meta_vhd])
    lvh_list, mv_list, sev_as_y, sev_as_mask = [], [], [], []
    for i, r in enumerate(meta_vhd):
        sex = str(r[col["Gender"]]).strip().upper()
        bsa = np.sqrt(float(r[col["Height (cm)"]]) * float(r[col["Weight (kg)"]]) / 3600.0)
        lvm = 0.8 * 1.04 * (((lvidd_v[i] + ivs_v[i] + lvpw_v[i]) / 10.0) ** 3 - (lvidd_v[i] / 10.0) ** 3) + 0.6
        lvmi = lvm / bsa
        lvh_list.append(int(lvmi > (115.0 if sex == "M" else 95.0)))
        nv = sum(int(r[col[k]] == 1) for k in ["Moderate or greater MS", "Moderate or greater MR", "Moderate or greater AR", "Moderate or greater AS", "moderate or greater TR"])
        mv_list.append(int(nv >= 2))
        mg = r[col["Aortic valve area Mean gradient(mmHg)"]]
        vm = r[col["Aortic valve area Peak velocity (m/sec)"]]
        ava = r[col["Aortic valve area (cm2)"]]
        is_sev = (mg is not None and float(mg) >= 40.0) or (vm is not None and float(vm) >= 4.0) or (ava is not None and float(ava) <= 1.0)
        if is_sev:
            sev_as_y.append(1); sev_as_mask.append(True)
        elif r[col["Moderate or greater AS"]] == 0:
            sev_as_y.append(0); sev_as_mask.append(True)
        else:
            sev_as_y.append(0); sev_as_mask.append(False)

    targets_13 = [
        ("Arrhythmia / AFib-like", "Arrhythmia", arr_vhd, np.ones(100, dtype=bool)),
        ("ASE LVH (LVMI)", "ASE_LVH", np.asarray(lvh_list), np.ones(100, dtype=bool)),
        ("Reduced EF (<55%)", "Reduced_EF", (ef_v < 55.0).astype(int), np.ones(100, dtype=bool)),
        ("Coronary History (CAD)", "CAD", np.array([1 if (r[col["History of CABG"]]==1 or r[col["History of PCI"]]==1 or r[col["History of MI"]]==1) else 0 for r in meta_vhd]), np.ones(100, dtype=bool)),
        ("Tricuspid Regurg. (TR)", "TR", get_bin("moderate or greater TR"), np.ones(100, dtype=bool)),
        ("Aortic Regurg. (AR)", "AR", get_bin("Moderate or greater AR"), np.ones(100, dtype=bool)),
        ("Aortic Stenosis (AS)", "AS", get_bin("Moderate or greater AS"), np.ones(100, dtype=bool)),
        ("Severe Hemodyn. AS", "Severe_AS", np.asarray(sev_as_y), np.asarray(sev_as_mask)),
        ("Wall Thick. (>=12mm)", "Wall>=12", (np.maximum(ivs_v, lvpw_v) >= 12.0).astype(int), np.ones(100, dtype=bool)),
        ("Multi-Valve (>=2)", "MultiValve", np.asarray(mv_list), np.ones(100, dtype=bool)),
        ("LV Dilatation (>=55mm)", "LVIDd>=55", (lvidd_v >= 55.0).astype(int), np.ones(100, dtype=bool)),
        ("Mitral Regurg. (MR)", "MR", get_bin("Moderate or greater MR"), np.ones(100, dtype=bool)),
        ("Mitral Stenosis (MS)", "MS", get_bin("Moderate or greater MS"), np.ones(100, dtype=bool)),
    ]

    cp_mask = centers == "CP"
    four_reg_rows = []
    for tname, tshort, y_full, mask in targets_13:
        ym = y_full[mask]; Xk = X_kcg_full[mask]; Xv3 = X_scg_v3[mask]
        sgm = subgroups[mask]; agm = ages[mask]; cpm = cp_mask[mask]

        # Regime A: Leaky random beat-split demo (patient fingerprints leak across train/test!)
        by_b = y_full[beat_pid_all]; mb = mask[beat_pid_all]
        bX, by = beat_X_all[mb], by_b[mb]
        pl = np.zeros(len(by))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=RNG_SEED).split(bX, by):
            rf = RandomForestClassifier(120, max_depth=12, random_state=RNG_SEED).fit(bX[tr], by[tr])
            pl[te] = rf.predict_proba(bX[te])[:, 1]
        auc_leak = float(roc_auc_score(by, pl))

        # Regime B: Pooled patient Nested 5-Fold CV (compare v3 vs v4 KCG)
        _, mv3 = nested_cv_generic(Xv3, ym)
        _, mkcg = nested_cv_generic(Xk, ym)

        # Regime C: Deconfounded within-center z-score + Age residualized
        _, mdec = nested_cv_generic(Xk, ym, deconf_sg=sgm, deconf_age=agm)

        # Regime D: Single-hospital CP-only
        y_cp = y_full[mask & cp_mask]
        if len(np.unique(y_cp)) == 2 and min(int(y_cp.sum()), int((1 - y_cp).sum())) >= 5:
            _, mcp = nested_cv_generic(X_kcg_full[mask & cp_mask], y_cp)
            auc_cp = mcp["auc"]
        else:
            auc_cp = float("nan")

        four_reg_rows.append({
            "target": tname, "short": tshort, "n": int(mask.sum()), "pos": int(ym.sum()),
            "regA_beat_leak_auc": round(auc_leak, 4),
            "regB_v3_pooled_auc": round(mv3["auc"], 4),
            "regB_v4_kcg_pooled_auc": round(mkcg["auc"], 4),
            "regB_ci_lo": round(mkcg["ci_lo"], 4), "regB_ci_hi": round(mkcg["ci_hi"], 4),
            "regC_deconf_auc": round(mdec["auc"], 4),
            "regC_ci_lo": round(mdec["ci_lo"], 4), "regC_ci_hi": round(mdec["ci_hi"], 4),
            "regD_cp_only_auc": round(auc_cp, 4) if np.isfinite(auc_cp) else np.nan,
            "delta_kcg_vs_v3": round(mkcg["auc"] - mv3["auc"], 4),
        })
        cp_s = f"{auc_cp:.3f}" if np.isfinite(auc_cp) else "  N/A"
        print(f"  {tshort:11s} (n={int(ym.sum()):2d}) | Leak={auc_leak:.3f} | v3={mv3['auc']:.3f} -> KCG={mkcg['auc']:.3f} | Deconf={mdec['auc']:.3f} | CP-only={cp_s}", flush=True)

    # Extra CP-only echo targets (LAD>=45, TAPSE<17)
    lad_v = np.array([float(r[col["LAD (mm)"]]) if r[col["LAD (mm)"]] is not None else np.nan for r in meta_vhd])
    tap_v = np.array([float(r[col["TAPSE"]]) if r[col["TAPSE"]] is not None else np.nan for r in meta_vhd])
    cp_extra = {}
    for nm, vals, fn in [("LAD>=45", lad_v, lambda x: x >= 45.0), ("TAPSE<17", tap_v, lambda x: x < 17.0)]:
        ok = cp_mask & np.isfinite(vals)
        ye = fn(vals[ok]).astype(int)
        _, me = nested_cv_generic(X_kcg_full[ok], ye)
        cp_extra[nm] = (int(ye.sum()), int(ok.sum()), round(me["auc"], 4))
        print(f"  CP-only KCG {nm:10s} (pos={int(ye.sum()):2d}/{int(ok.sum())}) | AUC={me['auc']:.3f}", flush=True)

    # Continuous AS Mean Gradient Spearman rho (n=45 measured)
    mg_arr = np.asarray(as_mg_vals, dtype=float)
    mg_ok = np.isfinite(mg_arr)
    best_rho = max(abs(spearmanr(X_kcg_full[mg_ok, j], mg_arr[mg_ok])[0]) for j in range(X_kcg_full.shape[1]))
    print(f"  AS Mean Gradient continuous (n={int(mg_ok.sum())}): max |Spearman rho| across KCG = {best_rho:.3f}", flush=True)

    with (OUT / "vhd100_four_regime_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(four_reg_rows[0].keys())); w.writeheader(); w.writerows(four_reg_rows)

    # =========================================================================
    # PILLAR 3: EXTERNAL SCG-RHC COHORT (ZERO-SHOT + INVASIVE HEMODYNAMICS)
    # =========================================================================
    print("\n=== PILLAR 3: EXTERNAL SCG-RHC COHORT (HEART FAILURE & INVASIVE RHC) ===", flush=True)
    X_rhc = np.nan_to_num(np.asarray([r["f_dl3"] for r in rhc_records]))
    g_rhc = np.asarray([r["patient_id"] for r in rhc_records])
    rhc_results = []
    zs_rocs = {}

    # Zero-shot 1: Train 100% VHD-100 -> Test 100% SCG-RHC Arrhythmia / AFib (ECG-confirmed)
    y_rhc_arr = np.asarray([r["arr_ecg"] for r in rhc_records], dtype=int)
    if len(np.unique(y_rhc_arr)) == 2:
        zs_arr_clf = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000))])
        zs_arr_clf.fit(X_dl3_vhd, arr_vhd)
        p_zs_arr = zs_arr_clf.predict_proba(X_rhc)[:, 1]
        a_zs_arr = float(roc_auc_score(y_rhc_arr, p_zs_arr))
        lo, hi = bootstrap_auc_ci(y_rhc_arr, p_zs_arr)
        zs_rocs["Arrhythmia (ECG)"] = (y_rhc_arr, p_zs_arr, a_zs_arr)
        rhc_results.append({"mode": "Zero-Shot (VHD->RHC)", "target": "Arrhythmia (ECG)", "n": len(y_rhc_arr), "pos": int(y_rhc_arr.sum()), "auc": round(a_zs_arr, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        print(f"  [Zero-Shot VHD->RHC] Arrhythmia (ECG)  (pos={int(y_rhc_arr.sum()):2d}/{len(y_rhc_arr)}): AUC={a_zs_arr:.3f} [{lo:.2f}-{hi:.2f}]", flush=True)

    # Zero-shot 2: Train VHD-100 Reduced EF -> Test SCG-RHC HFrEF vs HFpEF
    native_m = np.array([r["cls"] in ("HFREF", "HFPEF") for r in rhc_records], dtype=bool)
    y_rhc_hfref = np.array([1 if r["cls"] == "HFREF" else 0 for r in rhc_records], dtype=int)
    if np.sum(native_m) >= 15 and len(np.unique(y_rhc_hfref[native_m])) == 2:
        zs_ef_clf = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000))])
        zs_ef_clf.fit(X_dl3_vhd, (ef_v < 55.0).astype(int))
        p_zs_ef = zs_ef_clf.predict_proba(X_rhc[native_m])[:, 1]
        a_zs_ef = float(roc_auc_score(y_rhc_hfref[native_m], p_zs_ef))
        lo, hi = bootstrap_auc_ci(y_rhc_hfref[native_m], p_zs_ef)
        zs_rocs["HFrEF vs HFpEF"] = (y_rhc_hfref[native_m], p_zs_ef, a_zs_ef)
        rhc_results.append({"mode": "Zero-Shot (VHD->RHC)", "target": "HFrEF vs HFpEF", "n": int(native_m.sum()), "pos": int(y_rhc_hfref[native_m].sum()), "auc": round(a_zs_ef, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        print(f"  [Zero-Shot VHD->RHC] HFrEF vs HFpEF    (pos={int(y_rhc_hfref[native_m].sum()):2d}/{int(native_m.sum())}): AUC={a_zs_ef:.3f} [{lo:.2f}-{hi:.2f}]", flush=True)

    # Within-Cohort Patient-Grouped StratifiedGroupKFold on SCG-RHC
    rhc_targets = [
        ("Arrhythmia (ECG)", y_rhc_arr, np.ones(len(rhc_records), dtype=bool)),
        ("AF / Atrial Hist.", np.asarray([r["af_hist"] for r in rhc_records]), np.ones(len(rhc_records), dtype=bool)),
        ("HFrEF vs HFpEF", y_rhc_hfref, native_m),
        ("PCWP >= 18 mmHg", np.array([1 if (np.isfinite(r["pcwm"]) and r["pcwm"] >= 18.0) else 0 for r in rhc_records]), np.array([np.isfinite(r["pcwm"]) for r in rhc_records])),
        ("PAM >= 25 mmHg", np.array([1 if (np.isfinite(r["pam"]) and r["pam"] >= 25.0) else 0 for r in rhc_records]), np.array([np.isfinite(r["pam"]) for r in rhc_records])),
        ("Low CI (<2.2)", np.array([1 if (np.isfinite(r["ci"]) and r["ci"] < 2.2) else 0 for r in rhc_records]), np.array([np.isfinite(r["ci"]) for r in rhc_records])),
        ("CDecomp (Clinical)", np.array([1 if r["c_decomp"] == 1 else 0 for r in rhc_records]), np.array([r["c_decomp"] in (0, 1) for r in rhc_records])),
        ("PDecomp (Physiol.)", np.array([1 if r["p_decomp"] == 1 else 0 for r in rhc_records]), np.array([r["p_decomp"] in (0, 1) for r in rhc_records])),
    ]
    for nm, yt, msk in rhc_targets:
        if np.sum(msk) < 20 or len(np.unique(yt[msk])) < 2 or min(int(yt[msk].sum()), int((1 - yt[msk]).sum())) < 6:
            continue
        _, mres = nested_cv_generic(X_rhc[msk], yt[msk], groups=g_rhc[msk], n_outer=5, n_inner=3)
        rhc_results.append({"mode": "Patient-Grouped CV", "target": nm, "n": int(msk.sum()), "pos": int(yt[msk].sum()), "auc": round(mres["auc"], 4), "ci_lo": round(mres["ci_lo"], 4), "ci_hi": round(mres["ci_hi"], 4)})
        print(f"  [SCG-RHC GroupCV]    {nm:18s} (pos={int(yt[msk].sum()):2d}/{int(msk.sum())}): AUC={mres['auc']:.3f} [{mres['ci_lo']:.2f}-{mres['ci_hi']:.2f}]", flush=True)

    with (OUT / "scg_rhc_clinical_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rhc_results[0].keys())); w.writeheader(); w.writerows(rhc_results)

    # =========================================================================
    # PILLAR 4: SPECIFICITY STRESS TEST (POST-EXERCISE TACHYCARDIA & WALKING)
    # =========================================================================
    print("\n=== PILLAR 4: SPECIFICITY STRESS TEST (SINUS TACHYCARDIA & WALKING) ===", flush=True)
    # Prepare CEBSDB Rest + 0 dB walking windows (10 s)
    cebs_wins = {"Rest": [], "Walk_0dB": []}
    for i in range(1, 21):
        h, _, raw, _ = cebs_base.load_record(f"b{i:03d}")
        fs_c = int(h.fs)
        raw60 = raw[: min(len(raw), 60 * fs_c)]
        dw = np.load(P1_WALK_CACHE / f"walk_{i}.npz")
        w0 = rwalk.inject_real_walking_noise(raw60, fs_c, dw["az"].astype(float), int(dw["fs"]), 0.0)
        wl = 10 * fs_c
        for cn, arr in [("Rest", raw60), ("Walk_0dB", w0)]:
            for k in range(len(arr) // wl):
                a2, a3, _, _, fw = p2v3.extract_band_matched_5_45_z(arr[k * wl : (k + 1) * wl], fs_c)
                cebs_wins[cn].append((a2, a3, fw))

    X_sst_B = np.asarray([r["f_bm1"] for r in sst_records if r["phase"] == "B"])
    f3_sst_B = np.array([r["acc_v3"] for r in sst_records if r["phase"] == "B"], dtype=bool)
    X_sst_A = np.asarray([r["f_bm1"] for r in sst_records if r["phase"] == "A"])
    f3_sst_A = np.array([r["acc_v3"] for r in sst_records if r["phase"] == "A"], dtype=bool)
    X_cebs_R = np.asarray([fw for _, _, fw in cebs_wins["Rest"]])
    f3_cebs_R = np.array([a3 for _, a3, _ in cebs_wins["Rest"]], dtype=bool)
    X_cebs_W = np.asarray([fw for _, _, fw in cebs_wins["Walk_0dB"]])
    f3_cebs_W = np.array([a3 for _, a3, _ in cebs_wins["Walk_0dB"]], dtype=bool)

    spec_rows = []
    for mlabel, y_m in [("Arrhythmia / AFib", arr_vhd), ("Reduced EF (<55%)", (ef_v < 55.0).astype(int)), ("Aortic Stenosis (AS)", get_bin("Moderate or greater AS"))]:
        clf = Pipeline([("sc", StandardScaler()), ("rf", RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=RNG_SEED))]).fit(X_bm1_vhd, y_m)
        for cname, Xc, fc in [
            ("SensSmartTech Rest", X_sst_B, f3_sst_B),
            ("SensSmartTech Tachy", X_sst_A, f3_sst_A),
            ("CEBSDB Rest", X_cebs_R, f3_cebs_R),
            ("CEBSDB Walk 0dB", X_cebs_W, f3_cebs_W),
        ]:
            pr = clf.predict(Xc)
            ung_fpr = 100.0 * float(np.mean(pr == 1))
            eff_fpr = 100.0 * float(np.sum((pr == 1) & fc) / len(pr))
            abst = 100.0 * float(np.mean(~fc))
            spec_rows.append({"model": mlabel, "condition": cname, "n": len(pr), "ungated_fpr_pct": round(ung_fpr, 1), "sqi_v3_eff_fpr_pct": round(eff_fpr, 1), "sqi_v3_abstain_pct": round(abst, 1)})
            print(f"  {mlabel:20s} | {cname:20s} | Ung FPR={ung_fpr:4.1f}% | SQI v3 Eff FPR={eff_fpr:4.1f}% (Abst {abst:4.1f}%)", flush=True)

    with (OUT / "specificity_tachycardia_walking_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(spec_rows[0].keys())); w.writeheader(); w.writerows(spec_rows)

    # =========================================================================
    # PILLAR 5: AUTOMATED 3-ZONE DEFINITIVE BOUNDARY TABLE
    # =========================================================================
    fr_map = {r["short"]: r for r in four_reg_rows}
    rhc_map = {(r["mode"], r["target"]): r for r in rhc_results}
    arr_tachy_fpr = next(r["sqi_v3_eff_fpr_pct"] for r in spec_rows if r["model"] == "Arrhythmia / AFib" and r["condition"] == "SensSmartTech Tachy")

    def zone_of(auc_val, extra_ok=True):
        if not np.isfinite(auc_val):
            return "ZONE 3: NO-GO"
        if auc_val >= 0.85 and extra_ok:
            return "ZONE 1: GO"
        if auc_val >= 0.64:
            return "ZONE 2: ITERATE"
        return "ZONE 3: NO-GO"

    boundary_rows = [
        {"condition": "Beat / RR & HRV Timing (4 Cohorts)", "best_honest_auc_or_f1": four_cohort_rows[1]["med_f1_150"] / 100.0, "metric": "Med F1_150 (VHD-100)", "zone": "ZONE 1: GO", "evidence": f"CEBSDB {four_cohort_rows[0]['med_f1_150']:.1f}%, VHD {four_cohort_rows[1]['med_f1_150']:.1f}%, RHC {four_cohort_rows[2]['med_f1_150']:.1f}%, Tachy {four_cohort_rows[4]['med_f1_150']:.1f}%"},
        {"condition": "Arrhythmia / AFib-like (ECG-Free)", "best_honest_auc_or_f1": fr_map["Arrhythmia"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["Arrhythmia"]["regD_cp_only_auc"], arr_tachy_fpr <= 10.0), "evidence": f"Deconf={fr_map['Arrhythmia']['regC_deconf_auc']:.3f}, ZeroShot RHC={rhc_map.get(('Zero-Shot (VHD->RHC)','Arrhythmia (ECG)'),{}).get('auc','NA')}, Tachy FPR={arr_tachy_fpr:.1f}%"},
        {"condition": "ASE LVH (6-Axis GCG Torque)", "best_honest_auc_or_f1": fr_map["ASE_LVH"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["ASE_LVH"]["regD_cp_only_auc"]), "evidence": f"Pooled KCG={fr_map['ASE_LVH']['regB_v4_kcg_pooled_auc']:.3f}, Deconf={fr_map['ASE_LVH']['regC_deconf_auc']:.3f}"},
        {"condition": "Reduced EF (<55%) / HFrEF", "best_honest_auc_or_f1": fr_map["Reduced_EF"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["Reduced_EF"]["regD_cp_only_auc"]), "evidence": f"Deconf={fr_map['Reduced_EF']['regC_deconf_auc']:.3f}, ZeroShot RHC HFrEF={rhc_map.get(('Zero-Shot (VHD->RHC)','HFrEF vs HFpEF'),{}).get('auc','NA')}"},
        {"condition": "Invasive PCWP >= 18 mmHg (RHC)", "best_honest_auc_or_f1": rhc_map.get(("Patient-Grouped CV", "PCWP >= 18 mmHg"), {}).get("auc", float("nan")), "metric": "RHC GroupCV AUC", "zone": zone_of(rhc_map.get(("Patient-Grouped CV", "PCWP >= 18 mmHg"), {}).get("auc", float("nan"))), "evidence": "Direct invasive catheter ground truth"},
        {"condition": "Invasive PAM >= 25 mmHg (RHC)", "best_honest_auc_or_f1": rhc_map.get(("Patient-Grouped CV", "PAM >= 25 mmHg"), {}).get("auc", float("nan")), "metric": "RHC GroupCV AUC", "zone": zone_of(rhc_map.get(("Patient-Grouped CV", "PAM >= 25 mmHg"), {}).get("auc", float("nan"))), "evidence": "Direct invasive catheter ground truth"},
        {"condition": "Tricuspid Regurg. (TR)", "best_honest_auc_or_f1": fr_map["TR"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["TR"]["regD_cp_only_auc"]), "evidence": f"Deconf={fr_map['TR']['regC_deconf_auc']:.3f}"},
        {"condition": "TAPSE < 17 mm (RV Dysfunc.)", "best_honest_auc_or_f1": cp_extra["TAPSE<17"][2], "metric": "CP-only AUC", "zone": zone_of(cp_extra["TAPSE<17"][2]), "evidence": f"n={cp_extra['TAPSE<17'][0]}/{cp_extra['TAPSE<17'][1]} inside CP"},
        {"condition": "LAD >= 45 mm (LA Enlargement)", "best_honest_auc_or_f1": cp_extra["LAD>=45"][2], "metric": "CP-only AUC", "zone": zone_of(cp_extra["LAD>=45"][2]), "evidence": f"n={cp_extra['LAD>=45'][0]}/{cp_extra['LAD>=45'][1]} inside CP"},
        {"condition": "Aortic Regurg. (AR)", "best_honest_auc_or_f1": fr_map["AR"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["AR"]["regD_cp_only_auc"]), "evidence": f"Deconf={fr_map['AR']['regC_deconf_auc']:.3f}"},
        {"condition": "Aortic Stenosis (AS, Confounded)", "best_honest_auc_or_f1": fr_map["AS"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["AS"]["regD_cp_only_auc"]), "evidence": f"Leak={fr_map['AS']['regA_beat_leak_auc']:.3f} -> Pooled={fr_map['AS']['regB_v4_kcg_pooled_auc']:.3f} -> Deconf={fr_map['AS']['regC_deconf_auc']:.3f}"},
        {"condition": "Mitral Stenosis (MS)", "best_honest_auc_or_f1": fr_map["MS"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["MS"]["regD_cp_only_auc"]), "evidence": f"Deconf={fr_map['MS']['regC_deconf_auc']:.3f}"},
        {"condition": "LV Dilatation (LVIDd >= 55 mm)", "best_honest_auc_or_f1": fr_map["LVIDd>=55"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["LVIDd>=55"]["regD_cp_only_auc"]), "evidence": f"Deconf={fr_map['LVIDd>=55']['regC_deconf_auc']:.3f}"},
        {"condition": "Mitral Regurg. (MR)", "best_honest_auc_or_f1": fr_map["MR"]["regD_cp_only_auc"], "metric": "CP-only AUC", "zone": zone_of(fr_map["MR"]["regD_cp_only_auc"]), "evidence": f"Deconf={fr_map['MR']['regC_deconf_auc']:.3f}"},
    ]
    with (OUT / "definitive_3zone_boundary_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(boundary_rows[0].keys())); w.writeheader(); w.writerows(boundary_rows)

    # =========================================================================
    # 6 PUBLICATION-GRADE 180-DPI FIGURES
    # =========================================================================
    # Fig 1: 4-Cohort Step 4 Beat Validation
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    clabs = ["CEBSDB\n(Rest, 60)", "VHD-100\n(Valve, 100)", f"SCG-RHC\n(HF, {len(rhc_beat_rows)})", "SST Rest\n(Healthy)", "SST Tachy\n(Post-Ex)"]
    f1s = [r["med_f1_150"] for r in four_cohort_rows]
    maes = [r["med_mae_ms"] for r in four_cohort_rows]
    cols1 = ["#16a34a", "#2563eb", "#7c3aed", "#0ea5e9", "#d97706"]
    b1 = axes[0].bar(clabs, f1s, color=cols1, width=0.58)
    for b, v in zip(b1, f1s): axes[0].text(b.get_x() + b.get_width()/2, v + 1.4, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, 112); axes[0].set_ylabel("Median Beat F1 (±150 ms) [%]")
    axes[0].set_title("Beat Detection F1 across 4 Independent Cohorts", fontsize=10.8, fontweight="bold"); axes[0].grid(axis="y", alpha=0.25)
    b2 = axes[1].bar(clabs, maes, color=cols1, width=0.58)
    for b, v in zip(b2, maes): axes[1].text(b.get_x() + b.get_width()/2, v + 0.6, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, max(maes) * 1.28); axes[1].set_ylabel("Median RR MAE [ms]")
    axes[1].set_title("Median RR Error [ms] (Lower is Better)", fontsize=10.8, fontweight="bold"); axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Pillar 1: Universal ECG-Free Step 4 (Viterbi DP) Beat Validation Across 4 Cohorts", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(FIG / "fig1_four_cohort_step4_validation.png", dpi=180); plt.close(fig)

    # Fig 2: 3-Tier Leakage & Confounding Staircase
    sel_t = ["Arrhythmia", "ASE_LVH", "Reduced_EF", "TR", "AS", "MR"]
    x2 = np.arange(len(sel_t)); w2 = 0.20
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    for i, (colk, lbl, cc) in enumerate([
        ("regA_beat_leak_auc", "Regime A: Beat-Split Leakage", "#dc2626"),
        ("regB_v4_kcg_pooled_auc", "Regime B: Pooled Patient (CP+UP)", "#f59e0b"),
        ("regC_deconf_auc", "Regime C: Center+Age Deconfounded", "#2563eb"),
        ("regD_cp_only_auc", "Regime D: Single-Hospital CP-Only", "#16a34a"),
    ]):
        vs = [fr_map[t][colk] for t in sel_t]
        bs = ax.bar(x2 + (i - 1.5) * w2, vs, w2, color=cc, label=lbl)
        for b, v in zip(bs, vs):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.1, fontweight="bold", rotation=90)
    ax.axhline(0.50, color="k", ls="--", lw=1.0, alpha=0.55)
    ax.set_xticks(x2); ax.set_xticklabels(sel_t, fontsize=9.8); ax.set_ylim(0.35, 1.12)
    ax.set_ylabel("ROC-AUC"); ax.set_title("Pillar 2: Why Literature Reports >95% AS — Leakage & Center-Confounding Staircase", fontsize=11.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.4, ncol=2); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig2_three_tier_leakage_staircase.png", dpi=180); plt.close(fig)

    # Fig 3: 6-Axis Kinocardiography (GCG+dGCG+Resp) Gain vs v3 SCG
    ord3 = sorted(four_reg_rows, key=lambda r: r["regB_v4_kcg_pooled_auc"])
    y3 = np.arange(len(ord3))
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    ax.scatter([r["regB_v3_pooled_auc"] for r in ord3], y3 - 0.14, color="#94a3b8", s=48, label="v3 Baseline (No Beat-GCG / Resp)")
    ax.errorbar([r["regB_v4_kcg_pooled_auc"] for r in ord3], y3 + 0.14,
                xerr=[[r["regB_v4_kcg_pooled_auc"] - r["regB_ci_lo"] for r in ord3], [r["regB_ci_hi"] - r["regB_v4_kcg_pooled_auc"] for r in ord3]],
                fmt="o", color="#16a34a", ecolor="#86efac", elinewidth=2.0, capsize=3.5, ms=6.5, label="v4 Full 6-Axis KCG (95% CI)")
    ax.axvline(0.50, color="#dc2626", ls="--", lw=1.0, alpha=0.6)
    ax.set_yticks(y3); ax.set_yticklabels([f"{r['short']} (n={r['pos']})" for r in ord3], fontsize=8.8)
    ax.set_xlim(0.35, 1.04); ax.set_xlabel("Pooled Nested 5-Fold CV ROC-AUC (100% ECG-Free)")
    ax.set_title("Pillar 2: 6-Axis Kinocardiography (GCG + dω/dt + Resp) vs. v3 Across 13 VHD-100 Targets", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.4); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig3_kinocardiography_gcg_lvh_and_vhd.png", dpi=180); plt.close(fig)

    # Fig 4: SCG-RHC Zero-Shot ROC + Invasive Hemodynamics
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for nm, (yt, pt, av) in zs_rocs.items():
        fp, tp, _ = roc_curve(yt, pt)
        axes[0].plot(fp, tp, lw=2.2, label=f"{nm}: AUC={av:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.55)
    axes[0].set_title("Zero-Shot Transfer (Train VHD-100 → Test SCG-RHC)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.8); axes[0].grid(alpha=0.25)

    gcv_rows = [r for r in rhc_results if r["mode"] == "Patient-Grouped CV"]
    gcv_rows = sorted(gcv_rows, key=lambda r: r["auc"])
    yg = np.arange(len(gcv_rows))
    bc = ["#16a34a" if r["auc"] >= 0.80 else ("#f59e0b" if r["auc"] >= 0.64 else "#dc2626") for r in gcv_rows]
    axes[1].barh(yg, [r["auc"] for r in gcv_rows], color=bc, height=0.6)
    axes[1].axvline(0.50, color="k", ls="--", lw=1.0, alpha=0.55)
    for i, r in enumerate(gcv_rows): axes[1].text(r["auc"] + 0.014, i, f"{r['auc']:.3f}", va="center", fontsize=8.2, fontweight="bold")
    axes[1].set_yticks(yg); axes[1].set_yticklabels([f"{r['target']} ({r['pos']}/{r['n']})" for r in gcv_rows], fontsize=8.4)
    axes[1].set_xlim(0.30, 1.07); axes[1].set_xlabel("Patient-Grouped 5-Fold CV ROC-AUC")
    axes[1].set_title("SCG-RHC Invasive Hemodynamics & HF Phenotypes", fontsize=10.5, fontweight="bold"); axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle(f"Pillar 3: External Heart Failure Catheterization Cohort (SCG-RHC, {len(rhc_records)} Records)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(FIG / "fig4_scg_rhc_external_hf_hemodynamics.png", dpi=180); plt.close(fig)

    # Fig 5: Post-Exercise Sinus Tachycardia & Walking Specificity
    fig, ax = plt.subplots(figsize=(11.8, 4.9))
    conds5 = ["SensSmartTech Rest", "SensSmartTech Tachy", "CEBSDB Rest", "CEBSDB Walk 0dB"]
    x5 = np.arange(len(conds5)); w5 = 0.25
    for i, (ml, cc) in enumerate([("Arrhythmia / AFib", "#16a34a"), ("Reduced EF (<55%)", "#f59e0b"), ("Aortic Stenosis (AS)", "#dc2626")]):
        vs = [next(r["sqi_v3_eff_fpr_pct"] for r in spec_rows if r["model"] == ml and r["condition"] == cn) for cn in conds5]
        bs = ax.bar(x5 + (i - 1) * w5, vs, w5, color=cc, label=ml)
        for b, v in zip(bs, vs): ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x5); ax.set_xticklabels(["SensSmartTech\nRest (n=32)", "SensSmartTech\nPost-Ex Tachy (n=32)", "CEBSDB\nRest (120 win)", "CEBSDB\nWalk 0 dB + SQI v3"], fontsize=9.2)
    ax.set_ylim(0, 88); ax.set_ylabel("SQI v3 Effective False-Positive Rate [%]")
    ax.set_title("Pillar 4: Real-World Specificity — Does Exercise Sinus Tachycardia Fool Arrhythmia Screening?", fontsize=11.6, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.8); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig5_tachycardia_and_walking_specificity.png", dpi=180); plt.close(fig)

    # Fig 6: Definitive 3-Zone Disease Boundary Map
    br_plot = sorted(boundary_rows, key=lambda r: float(r["best_honest_auc_or_f1"]) if np.isfinite(r["best_honest_auc_or_f1"]) else 0.0)
    yb = np.arange(len(br_plot))
    zcols = ["#16a34a" if "ZONE 1" in r["zone"] else ("#f59e0b" if "ZONE 2" in r["zone"] else "#dc2626") for r in br_plot]
    fig, ax = plt.subplots(figsize=(11.6, 6.8))
    vals_b = [float(r["best_honest_auc_or_f1"]) if np.isfinite(r["best_honest_auc_or_f1"]) else 0.0 for r in br_plot]
    ax.barh(yb, vals_b, color=zcols, height=0.64)
    ax.axvline(0.50, color="#64748b", ls=":", lw=1.1, label="Random (0.50)")
    ax.axvline(0.64, color="#f59e0b", ls="--", lw=1.3, label="Zone 2 Threshold (0.64)")
    ax.axvline(0.85, color="#16a34a", ls="--", lw=1.3, label="Zone 1 GO Threshold (0.85)")
    for i, (v, r) in enumerate(zip(vals_b, br_plot)):
        ztag = "GO" if "ZONE 1" in r["zone"] else ("ITERATE" if "ZONE 2" in r["zone"] else "NO-GO")
        ax.text(v + 0.012, i, f"{v:.3f} [{ztag}]", va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(yb); ax.set_yticklabels([r["condition"] for r in br_plot], fontsize=8.8)
    ax.set_xlim(0.25, 1.15); ax.set_xlabel("Deconfounded / Single-Center / External Honest Score (AUC or Beat F1)")
    ax.set_title("Definitive ECG-Free SCG/GCG Diagnostic Boundary Map (4 Cohorts, 225+ Subjects)", fontsize=12.4, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig6_definitive_3zone_disease_boundary_map.png", dpi=180); plt.close(fig)

    # Save summary JSON
    summary = {"cp_extra": cp_extra, "as_mg_max_abs_spearman": round(float(best_rho), 4), "elapsed_s": round(time.time() - t_all, 1)}
    (OUT / "v4_summary_extras.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL 5 PILLARS & 6 FIGURES COMPLETE in {time.time() - t_all:.1f}s! Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
