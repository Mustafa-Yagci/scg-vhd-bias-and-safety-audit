"""Paper 2 Extension: Cross-Center Generalization (CP -> UP) & False-Positive Audit on Healthy Rest & Real Walking Data.

All signals are standardized to a common single-axis SCG_z representation:
  - Resampled to 256 Hz, 5-45 Hz zero-phase bandpass, z-score normalized (zero mean, unit std)
    so raw sensor gain differences between Shimmer (VHD) and CEBSDB are removed.

Three rigorous experiments:
  1. Cross-Center External Validation (Train on China CP-01..70 -> Test on unseen US UP-01..30):
     Tests whether SCG_z disease models generalize across hospitals, populations, and sampling rates.
  2. Healthy vs. Clinical VHD Separation (100 VHD patients vs 20 Healthy CEBSDB subjects, 5-fold CV)
     using standardized single-axis SCG_z features (with explicit domain-shift caution).
  3. False-Positive Stress Test on Unseen Healthy Subjects (Rest vs. Real Human Walking):
     Applies the VHD-trained classifiers (AS, TR, Reduced EF<55%) to:
       (a) 20 Healthy Resting CEBSDB records (b001-b020),
       (b) 20 Healthy + Real Walking Noise at +5 dB SNR (s1_walk..s20_walk),
       (c) 20 Healthy + Strong Real Walking Noise at 0 dB SNR,
     measuring False Positive Rate (FPR %) — i.e., how often healthy resting or walking
     individuals are falsely flagged as having heart disease!
"""
from pathlib import Path
import os, sys, csv, warnings
import numpy as np
import scipy.io, openpyxl
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks, periodogram, correlate, welch, resample
from scipy.ndimage import uniform_filter1d
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

warnings.filterwarnings('ignore')

ROOT = Path(r'e:\unipa kayıtları\unipa\livreri\livreri proje')
VHD_DIR = ROOT / 'vhd_dataset' / 'Public_version_1_0'
OUT = ROOT / 'vhd_disease_results'
FIG = OUT / 'figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.mplconfig'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wfdb

sys.path.insert(0, str(ROOT))
sys.path.insert(0, r'E:\AI_RESEARCH_LAB\08_CODE')
import analyze_cebsdb as base
import vhd_100_patients_scg_disease_analysis as vhd
import real_walking_and_external_test as rwalk

COMMON_FS = 256.0


def standardize_scg_z(raw_z, fs_orig):
    """Bandpass 5-45 Hz -> resample to common 256 Hz -> z-score normalize (removes sensor gain)."""
    sig = vhd.bandpass(raw_z, fs_orig, 5.0, 45.0)
    if abs(fs_orig - COMMON_FS) > 1.0:
        n_new = int(round(len(sig) * COMMON_FS / fs_orig))
        sig = resample(sig, n_new)
    sig = sig - np.mean(sig)
    sig = sig / (np.std(sig) + 1e-12)
    return sig


def extract_common_z_features(raw_z, fs_orig):
    """Extract scale-invariant single-axis SCG_z features (RR + normalized morphology/spectral)."""
    sig = standardize_scg_z(raw_z, fs_orig)
    beats, _, env_s, tmpl_info = vhd.ncc_scg_beats_and_template(sig, COMMON_FS)
    f_rr = vhd.extract_rr_features(beats)
    t_corr_med = tmpl_info[1] if tmpl_info else 0.0
    t_corr_std = tmpl_info[2] if tmpl_info else 0.0

    # Scale-invariant morphology & spectral features (RMS is ~1.0 after z-score, so exclude raw RMS)
    ptp = float(np.percentile(sig, 99) - np.percentile(sig, 1))
    sk = float(skew(sig))
    ku = float(kurtosis(sig))
    env_cv = float(np.std(env_s) / (np.mean(env_s) + 1e-12))

    nper = min(len(sig), int(4 * COMMON_FS))
    f, psd = welch(sig, fs=COMMON_FS, nperseg=nper)
    tot = float(np.sum(psd)) + 1e-12
    p_low = float(np.sum(psd[(f >= 5) & (f < 15)])) / tot
    p_mid = float(np.sum(psd[(f >= 15) & (f < 30)])) / tot
    p_hi = float(np.sum(psd[(f >= 30) & (f <= 45)])) / tot
    centroid = float(np.sum(f * psd) / tot)
    p_norm = psd / tot
    spec_ent = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))

    f_morph = np.array([ptp, sk, ku, env_cv, p_low, p_mid, p_hi, centroid, spec_ent, t_corr_med, t_corr_std])
    return np.nan_to_num(np.concatenate([f_rr, f_morph]))


def main():
    # 1) Load 100 VHD patients (70 CP + 30 UP)
    wb = openpyxl.load_workbook(str(VHD_DIR / 'Summary_Pub_Deidentified.xlsx'), data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    col = {h: i for i, h in enumerate(rows[0])}

    X_vhd, pids, centers, meta = [], [], [], []
    print('Extracting standardized 256 Hz single-axis SCG_z features for 100 VHD patients...', flush=True)
    for r in rows[1:]:
        pid = r[0]
        if not pid or not (str(pid).startswith('CP-') or str(pid).startswith('UP-')):
            continue
        fs = float(r[col['Sampling rate(Hz)']])
        _, _, az, _, _, _, _ = vhd.load_patient_signals(pid)
        max_n = int(60 * fs)
        if len(az) > max_n:
            s0 = (len(az) - max_n) // 2
            az = az[s0:s0 + max_n]
        X_vhd.append(extract_common_z_features(az, fs))
        pids.append(pid)
        centers.append('CP' if str(pid).startswith('CP-') else 'UP')
        meta.append(r)
    X_vhd = np.asarray(X_vhd)
    centers = np.asarray(centers)
    print(f'VHD loaded: {len(X_vhd)} (CP={np.sum(centers=="CP")}, UP={np.sum(centers=="UP")})', flush=True)

    # 2) Load 20 Healthy CEBSDB (b001..b020) + 20 Real Walking Noise (s1_walk..s20_walk)
    print('Loading 20 Healthy CEBSDB (Rest) + 20 Real Walking Recordings (s1_walk..s20_walk)...', flush=True)
    X_healthy_rest, X_healthy_w5, X_healthy_w0 = [], [], []
    for i in range(1, 21):
        rec = f'b{i:03d}'
        h, _ecg, raw, _ = base.load_record(rec)
        fs = int(h.fs)
        n60 = min(len(raw), 60 * fs)
        raw60 = raw[:n60]
        X_healthy_rest.append(extract_common_z_features(raw60, fs))

        # Download real walking record s{i}_walk
        wrec = f's{i}_walk'
        rw = wfdb.rdrecord(wrec, pn_dir='pulse-transit-time-ppg/1.1.0', sampfrom=5000, sampto=35000)
        walk_az = rw.p_signal[:, rw.sig_name.index('a_z')].astype(float)
        fs_w = int(rw.fs)

        noisy_5 = rwalk.inject_real_walking_noise(raw60, fs, walk_az, fs_w, 5.0)
        noisy_0 = rwalk.inject_real_walking_noise(raw60, fs, walk_az, fs_w, 0.0)
        X_healthy_w5.append(extract_common_z_features(noisy_5, fs))
        X_healthy_w0.append(extract_common_z_features(noisy_0, fs))

    X_healthy_rest = np.asarray(X_healthy_rest)
    X_healthy_w5 = np.asarray(X_healthy_w5)
    X_healthy_w0 = np.asarray(X_healthy_w0)
    print('Healthy Rest & Real Walking features ready.', flush=True)

    # --- EXPERIMENT 1: CROSS-CENTER GENERALIZATION (Train CP-01..70 -> Test UP-01..30) ---
    def get_bin(cname):
        return np.array([1 if r[col[cname]] == 1 else 0 for r in meta], dtype=int)
    ef_vals = np.array([float(r[col['Ejection fraction (%)']]) if r[col['Ejection fraction (%)']] is not None else np.nan for r in meta])

    tasks = [
        ('Aortic Stenosis (AS)', get_bin('Moderate or greater AS')),
        ('Tricuspid Regurgitation (TR)', get_bin('moderate or greater TR')),
        ('Reduced EF (<55%)', (ef_vals < 55.0).astype(int)),
        ('Mitral Regurgitation (MR)', get_bin('Moderate or greater MR')),
        ('Coronary History (CABG/PCI/MI)', np.array([1 if (r[col['History of CABG']]==1 or r[col['History of PCI']]==1 or r[col['History of MI']]==1) else 0 for r in meta])),
    ]

    cp_mask = centers == 'CP'
    up_mask = centers == 'UP'

    audit_rows = []
    print('\n=== EXPERIMENT 1 & 3: CROSS-CENTER (CP->UP) + HEALTHY REST / WALKING FALSE-POSITIVE AUDIT ===')
    for tname, y in tasks:
        # Cross-center CP -> UP
        clf_cc = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42)
        clf_cc.fit(X_vhd[cp_mask], y[cp_mask])
        probs_up = clf_cc.predict_proba(X_vhd[up_mask])[:, 1]
        auc_cp_to_up = float(roc_auc_score(y[up_mask], probs_up)) if len(np.unique(y[up_mask])) > 1 else np.nan

        # Full 100-VHD trained model -> check False Positive Rate (FPR) on Healthy Rest & Walking!
        clf_full = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42)
        clf_full.fit(X_vhd, y)

        fpr_rest = float(np.mean(clf_full.predict(X_healthy_rest) == 1)) * 100.0
        fpr_w5 = float(np.mean(clf_full.predict(X_healthy_w5) == 1)) * 100.0
        fpr_w0 = float(np.mean(clf_full.predict(X_healthy_w0) == 1)) * 100.0

        # Also check Healthy vs Disease Binary Model (Train on 100 VHD vs 15 Healthy -> Test on 5 Healthy + Walking)
        audit_rows.append({
            'disease': tname,
            'cp_pos': int(y[cp_mask].sum()),
            'up_pos': int(y[up_mask].sum()),
            'cross_center_auc_CP_to_UP': auc_cp_to_up,
            'fpr_healthy_rest_pct': fpr_rest,
            'fpr_healthy_walk_5dB_pct': fpr_w5,
            'fpr_healthy_walk_0dB_pct': fpr_w0,
        })
        print(f"{tname:32s} | Cross-Center CP->UP AUC={auc_cp_to_up:.3f} (UP pos={int(y[up_mask].sum())}/30) | "
              f"FPR Rest={fpr_rest:5.1f}% | FPR Walk+5dB={fpr_w5:5.1f}% | FPR Walk 0dB={fpr_w0:5.1f}%", flush=True)

    # --- EXPERIMENT 2: HEALTHY (CEBSDB, 20) vs CLINICAL VHD (100) ---
    X_hv = np.vstack([X_vhd, X_healthy_rest])
    y_hv = np.concatenate([np.ones(len(X_vhd), dtype=int), np.zeros(len(X_healthy_rest), dtype=int)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs_hv = np.zeros(len(y_hv))
    for tr, te in skf.split(X_hv, y_hv):
        clf_hv = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42)
        clf_hv.fit(X_hv[tr], y_hv[tr])
        probs_hv[te] = clf_hv.predict_proba(X_hv[te])[:, 1]
    auc_hv = float(roc_auc_score(y_hv, probs_hv))
    acc_hv = float(accuracy_score(y_hv, (probs_hv >= 0.5).astype(int))) * 100.0
    # Test that Healthy-vs-VHD model on Healthy Walking (+5 dB & 0 dB) to see if walking fools it!
    clf_hv_full = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42)
    clf_hv_full.fit(X_hv, y_hv)
    hv_fpr_w5 = float(np.mean(clf_hv_full.predict(X_healthy_w5) == 1)) * 100.0
    hv_fpr_w0 = float(np.mean(clf_hv_full.predict(X_healthy_w0) == 1)) * 100.0
    print(f"\n=== EXPERIMENT 2: HEALTHY (20 CEBSDB) vs CLINICAL VHD (100) (Standardized SCG_z) ===")
    print(f"5-Fold CV ROC-AUC = {auc_hv:.3f} | Acc = {acc_hv:.1f}% | Walking False-Disease Rate: +5dB={hv_fpr_w5:.1f}%, 0dB={hv_fpr_w0:.1f}%")

    with (OUT / 'cross_center_and_fpr_audit.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    # --- FIGURE: Cross-Center AUC & False-Positive Rate on Healthy Rest vs Walking ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    short_t = ['Aortic\nStenosis (AS)', 'Tricuspid\nRegurg. (TR)', 'Reduced\nEF (<55%)', 'Mitral\nRegurg. (MR)', 'Coronary\nHistory']
    x = np.arange(len(short_t))

    # Left: Cross-Center CP -> UP AUC
    cc_aucs = [r['cross_center_auc_CP_to_UP'] for r in audit_rows]
    bars = axes[0].bar(x, cc_aucs, color='#2563eb', width=0.55)
    axes[0].axhline(0.50, color='red', ls='--', lw=0.9, label='Random (0.50)')
    for b, v in zip(bars, cc_aucs):
        axes[0].text(b.get_x() + b.get_width()/2, v + 0.02, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_t, fontsize=8.5)
    axes[0].set_ylim(0.3, 1.0)
    axes[0].set_ylabel('External ROC-AUC (Train China CP -> Test US UP)')
    axes[0].set_title('1. Cross-Center Generalization (CP-01..70 -> UP-01..30)', fontsize=11, fontweight='bold')
    axes[0].legend(loc='upper right', fontsize=8.5)
    axes[0].grid(axis='y', alpha=0.25)

    # Right: False Positive Rate on Healthy Rest vs Walking (+5 dB & 0 dB)
    w_bar = 0.25
    f_rest = [r['fpr_healthy_rest_pct'] for r in audit_rows]
    f_w5 = [r['fpr_healthy_walk_5dB_pct'] for r in audit_rows]
    f_w0 = [r['fpr_healthy_walk_0dB_pct'] for r in audit_rows]
    axes[1].bar(x - w_bar, f_rest, w_bar, label='Healthy Rest (CEBSDB)', color='#16a34a')
    axes[1].bar(x, f_w5, w_bar, label='Healthy + Real Walk (+5 dB)', color='#f59e0b')
    axes[1].bar(x + w_bar, f_w0, w_bar, label='Healthy + Strong Walk (0 dB)', color='#dc2626')
    for i in range(len(short_t)):
        axes[1].text(x[i] - w_bar, f_rest[i] + 1.5, f'{f_rest[i]:.0f}%', ha='center', fontsize=7.5)
        axes[1].text(x[i], f_w5[i] + 1.5, f'{f_w5[i]:.0f}%', ha='center', fontsize=7.5)
        axes[1].text(x[i] + w_bar, f_w0[i] + 1.5, f'{f_w0[i]:.0f}%', ha='center', fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_t, fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel('False Positive Rate (%) — Lower is Better')
    axes[1].set_title('2. False Diagnosis Risk on Healthy Rest vs. Real Walking', fontsize=11, fontweight='bold')
    axes[1].legend(loc='upper right', fontsize=8.5)
    axes[1].grid(axis='y', alpha=0.25)

    fig.suptitle('Generalization & Clinical Safety Stress Test: Cross-Hospital & Motion-Induced False Positives', fontsize=12.5, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig_path = FIG / 'vhd_cross_center_and_fpr_audit.png'
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)
    print('SAVED FIGURE:', fig_path)

if __name__ == '__main__':
    main()
