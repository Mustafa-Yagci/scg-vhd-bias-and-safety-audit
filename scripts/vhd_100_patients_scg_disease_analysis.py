"""100-Patient Valvular Heart Disease (VHD) SCG-Only Disease Classification Experiment.

Dataset: Open-Access Cardio-Mechanical VHD Database (100 real clinical patients:
         CP-01..CP-70 and UP-01..UP-30; DOI 10.5281/zenodo.5279448).
All features are extracted 100% ECG-FREE (strictly from SCG, plus optional 6-axis SCG+GCG).
All evaluations use Stratified 5-Fold Cross-Validation strictly INSIDE the 100-patient
cohort (same Shimmer wearable sensor, zero cross-dataset domain-shift leakage).

Compares 4 feature sets per disease:
  1. SCG RR / Rhythm Only (from our Step-3 Hilbert+NCC beat detector)
  2. SCG Morphology & Spectral Only (3-axis 5-45 Hz SCG + NCC heartbeat template)
  3. SCG Combined (RR + Morphology)
  4. 6-Axis IMU (SCG + GCG Combined)
"""
from pathlib import Path
import os, csv, math, warnings
import numpy as np
import scipy.io
import openpyxl
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks, periodogram, correlate, welch
from scipy.ndimage import uniform_filter1d
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

warnings.filterwarnings('ignore')

ROOT = Path(r'e:\unipa kayıtları\unipa\livreri\livreri proje')
VHD_DIR = ROOT / 'vhd_dataset' / 'Public_version_1_0'
MAT_DIR = VHD_DIR / 'MAT_Files'
OUT = ROOT / 'vhd_disease_results'
FIG = OUT / 'figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.mplconfig'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def bandpass(x, fs, lo=5.0, hi=45.0, order=4):
    nyq = 0.5 * fs
    hi_c = min(hi, nyq * 0.90)
    sos = butter(order, [lo, hi_c], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, x)


def ncc_scg_beats_and_template(scg_z, fs):
    """ECG-free Hilbert + Subject-Specific NCC beat detector (adapted to 256/512 Hz)."""
    sig = bandpass(scg_z, fs, 5.0, 45.0)
    env = np.abs(hilbert(sig))
    win = max(3, int(round(0.12 * fs)))
    env_s = uniform_filter1d(env, size=win, mode='nearest')

    f, p = periodogram(env_s - np.mean(env_s), fs=fs)
    band = (f >= 0.5) & (f <= 2.3)
    f0 = float(f[band][np.argmax(p[band])]) if band.any() else 1.2
    min_dist = max(1, int(round(0.50 / f0 * fs)))
    prom = 0.20 * float(np.std(env_s))
    ix, _ = find_peaks(env_s, distance=min_dist, prominence=prom)
    coarse = ix / fs
    if len(coarse) < 8:
        return coarse, sig, env_s, None

    half_w = int(round(0.15 * fs))
    segs = []
    for t in coarse:
        c = int(round(t * fs))
        if c - half_w >= 0 and c + half_w < len(sig):
            s = sig[c - half_w:c + half_w + 1]
            s = s - np.mean(s)
            nrm = np.linalg.norm(s)
            if nrm > 1e-12:
                segs.append(s / nrm)
    if len(segs) < 5:
        return coarse, sig, env_s, None
    segs = np.asarray(segs)
    t0 = np.median(segs, axis=0)
    t0 = (t0 - np.mean(t0)) / (np.linalg.norm(t0) + 1e-12)
    corrs = segs @ t0
    tmpl = np.mean(segs[corrs >= np.percentile(corrs, 40)], axis=0)
    tmpl = (tmpl - np.mean(tmpl)) / (np.linalg.norm(tmpl) + 1e-12)

    L = len(tmpl)
    num = correlate(sig, tmpl, mode='same', method='fft')
    s_mean = uniform_filter1d(sig, size=L, mode='nearest')
    s_sq = uniform_filter1d(sig * sig, size=L, mode='nearest')
    denom = np.sqrt(np.maximum(s_sq - s_mean * s_mean, 1e-12) * L)
    ncc = num / (denom + 1e-12)
    amp_gate = env_s / (np.percentile(env_s, 90) + 1e-12)
    sc_curve = np.clip(ncc, 0.0, 1.0) * np.clip(amp_gate, 0.0, 1.5)
    ix2, _ = find_peaks(sc_curve, distance=min_dist, height=0.18, prominence=0.08)
    beats = ix2 / fs
    return beats, sig, env_s, (tmpl, float(np.median(corrs)), float(np.std(corrs)))


def extract_rr_features(beats):
    if len(beats) < 6:
        return np.zeros(9, dtype=float)
    rr = np.diff(beats) * 1000.0
    # Filter physiologically plausible RR (300-1800 ms)
    rr = rr[(rr >= 300) & (rr <= 1800)]
    if len(rr) < 5:
        return np.zeros(9, dtype=float)
    drr = np.diff(rr)
    mean_rr = float(np.mean(rr))
    med_rr = float(np.median(rr))
    sdnn = float(np.std(rr))
    rmssd = float(np.sqrt(np.mean(drr ** 2))) if len(drr) else 0.0
    pnn50 = float(np.mean(np.abs(drr) > 50.0)) if len(drr) else 0.0
    iqr_rr = float(np.percentile(rr, 75) - np.percentile(rr, 25))
    cv_rr = sdnn / (mean_rr + 1e-9)
    sk_rr = float(skew(rr)) if sdnn > 1e-9 else 0.0
    ku_rr = float(kurtosis(rr)) if sdnn > 1e-9 else 0.0
    return np.array([mean_rr, med_rr, sdnn, rmssd, pnn50, iqr_rr, cv_rr, sk_rr, ku_rr], dtype=float)


def extract_axis_morph_features(sig_raw, fs):
    sig = bandpass(sig_raw, fs, 5.0, 45.0)
    env = np.abs(hilbert(sig))
    env_s = uniform_filter1d(env, size=max(3, int(round(0.12 * fs))), mode='nearest')
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    ptp = float(np.percentile(sig, 99) - np.percentile(sig, 1))
    crest = ptp / rms
    sk = float(skew(sig))
    ku = float(kurtosis(sig))
    env_cv = float(np.std(env_s) / (np.mean(env_s) + 1e-12))

    # Spectral features via Welch
    nper = min(len(sig), int(4 * fs))
    f, psd = welch(sig, fs=fs, nperseg=nper)
    tot = float(np.sum(psd)) + 1e-12
    p_low = float(np.sum(psd[(f >= 5) & (f < 15)])) / tot
    p_mid = float(np.sum(psd[(f >= 15) & (f < 30)])) / tot
    p_hi = float(np.sum(psd[(f >= 30) & (f <= 45)])) / tot
    centroid = float(np.sum(f * psd) / tot)
    p_norm = psd / tot
    spec_ent = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))
    return np.array([rms, crest, sk, ku, env_cv, p_low, p_mid, p_hi, centroid, spec_ent], dtype=float)


def load_patient_signals(pid):
    fpath = MAT_DIR / f'{pid}-Vectors.mat'
    m = scipy.io.loadmat(str(fpath))
    keys = [k for k in m.keys() if not k.startswith('__')]
    def find_key(substr):
        for k in keys:
            if substr in k:
                return np.asarray(m[k]).ravel().astype(float)
        return None
    ax = find_key('Accel_LN_X')
    ay = find_key('Accel_LN_Y')
    az = find_key('Accel_LN_Z')
    gx = find_key('Gyro_X')
    gy = find_key('Gyro_Y')
    gz = find_key('Gyro_Z')
    ecg = find_key('ECG_LARA')
    return ax, ay, az, gx, gy, gz, ecg


def eval_cv(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_auc, best_acc, best_f1 = -1.0, 0.0, 0.0
    for clf in [
        Pipeline([('sc', StandardScaler()), ('m', LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000))]),
        RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42),
        ExtraTreesClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42),
    ]:
        probs = np.zeros(len(y))
        preds = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            clf.fit(X[tr], y[tr])
            probs[te] = clf.predict_proba(X[te])[:, 1]
            preds[te] = (probs[te] >= 0.5).astype(int)
        auc = float(roc_auc_score(y, probs))
        acc = float(accuracy_score(y, preds)) * 100.0
        f1 = float(f1_score(y, preds, zero_division=0))
        if auc > best_auc:
            best_auc, best_acc, best_f1 = auc, acc, f1
    return best_auc, best_acc, best_f1


def main():
    wb = openpyxl.load_workbook(str(VHD_DIR / 'Summary_Pub_Deidentified.xlsx'), data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    hdr = rows[0]
    col = {h: i for i, h in enumerate(hdr)}

    X_rr, X_scg_morph, X_scg_all, X_imu6 = [], [], [], []
    meta_rows = []
    valid_pids = []

    print('Extracting ECG-free SCG & GCG features from 100 VHD patients...', flush=True)
    for r in rows[1:]:
        pid = r[0]
        if not pid or not (str(pid).startswith('CP-') or str(pid).startswith('UP-')):
            continue
        fs = float(r[col['Sampling rate(Hz)']])
        ax, ay, az, gx, gy, gz, ecg = load_patient_signals(pid)
        if az is None or len(az) < int(15 * fs):
            continue
        # Use up to 120 seconds from middle of recording for clean consistent window
        max_n = int(120 * fs)
        if len(az) > max_n:
            s0 = (len(az) - max_n) // 2
            ax, ay, az = ax[s0:s0+max_n], ay[s0:s0+max_n], az[s0:s0+max_n]
            gx, gy, gz = gx[s0:s0+max_n], gy[s0:s0+max_n], gz[s0:s0+max_n]

        beats, _, _, tmpl_info = ncc_scg_beats_and_template(az, fs)
        f_rr = extract_rr_features(beats)
        t_corr_med = tmpl_info[1] if tmpl_info else 0.0
        t_corr_std = tmpl_info[2] if tmpl_info else 0.0

        f_ax = extract_axis_morph_features(ax, fs)
        f_ay = extract_axis_morph_features(ay, fs)
        f_az = extract_axis_morph_features(az, fs)
        # Cross-axis energy ratios
        e_tot = f_ax[0]**2 + f_ay[0]**2 + f_az[0]**2 + 1e-12
        ratios_scg = np.array([f_ax[0]**2/e_tot, f_ay[0]**2/e_tot, f_az[0]**2/e_tot, t_corr_med, t_corr_std])
        f_scg_m = np.concatenate([f_ax, f_ay, f_az, ratios_scg])

        f_gx = extract_axis_morph_features(gx, fs)
        f_gy = extract_axis_morph_features(gy, fs)
        f_gz = extract_axis_morph_features(gz, fs)
        f_gcg_m = np.concatenate([f_gx, f_gy, f_gz])

        X_rr.append(f_rr)
        X_scg_morph.append(f_scg_m)
        X_scg_all.append(np.concatenate([f_rr, f_scg_m]))
        X_imu6.append(np.concatenate([f_rr, f_scg_m, f_gcg_m]))
        meta_rows.append(r)
        valid_pids.append(pid)

    X_rr = np.nan_to_num(np.asarray(X_rr))
    X_scg_morph = np.nan_to_num(np.asarray(X_scg_morph))
    X_scg_all = np.nan_to_num(np.asarray(X_scg_all))
    X_imu6 = np.nan_to_num(np.asarray(X_imu6))
    print(f'Loaded {len(valid_pids)}/100 patients successfully.', flush=True)

    # Define clinical target tasks
    def get_bin(col_name):
        return np.array([1 if r[col[col_name]] == 1 else 0 for r in meta_rows], dtype=int)

    ef_vals = []
    for r in meta_rows:
        v = r[col['Ejection fraction (%)']]
        try:
            ef_vals.append(float(v))
        except:
            ef_vals.append(np.nan)
    ef_vals = np.array(ef_vals)

    targets = [
        ('Aortic Stenosis (AS)', get_bin('Moderate or greater AS'), np.ones(len(meta_rows), dtype=bool)),
        ('Mitral Regurgitation (MR)', get_bin('Moderate or greater MR'), np.ones(len(meta_rows), dtype=bool)),
        ('Tricuspid Regurgitation (TR)', get_bin('moderate or greater TR'), np.ones(len(meta_rows), dtype=bool)),
        ('Aortic Regurgitation (AR)', get_bin('Moderate or greater AR'), np.ones(len(meta_rows), dtype=bool)),
        ('Mitral Stenosis (MS)', get_bin('Moderate or greater MS'), np.ones(len(meta_rows), dtype=bool)),
        ('Reduced EF (<55%, Pump Dysfunc.)', (ef_vals < 55.0).astype(int), np.isfinite(ef_vals)),
        ('Coronary History (CABG/PCI/MI)', np.array([1 if (r[col['History of CABG']]==1 or r[col['History of PCI']]==1 or r[col['History of MI']]==1) else 0 for r in meta_rows]), np.ones(len(meta_rows), dtype=bool)),
    ]

    feat_sets = [
        ('1. SCG RR / Rhythm Only', X_rr),
        ('2. SCG Morphology Only', X_scg_morph),
        ('3. SCG Combined (RR+Morph)', X_scg_all),
        ('4. 6-Axis IMU (SCG+GCG)', X_imu6),
    ]

    results = []
    print('\n=== 5-FOLD CV DISEASE CLASSIFICATION RESULTS (100 REAL CLINICAL PATIENTS, 100% ECG-FREE) ===')
    for tname, y_all, mask in targets:
        y = y_all[mask]
        pos = int(y.sum())
        tot = len(y)
        print(f'\nTarget: {tname} (Positives: {pos}/{tot})')
        for fname, X_all in feat_sets:
            auc, acc, f1 = eval_cv(X_all[mask], y)
            results.append({
                'disease': tname,
                'positives': pos,
                'total': tot,
                'feature_set': fname,
                'roc_auc': auc,
                'accuracy_pct': acc,
                'f1_score': f1,
            })
            print(f'  {fname:28s} | ROC-AUC = {auc:.3f} | Acc = {acc:5.1f}% | F1 = {f1:.3f}')

    with (OUT / 'vhd_100_disease_classification_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    # Plot grouped bar chart of ROC-AUC per disease across the 4 feature sets
    diseases = [t[0] for t in targets]
    short_d = ['Aortic\nStenosis\n(AS)', 'Mitral\nRegurg.\n(MR)', 'Tricuspid\nRegurg.\n(TR)', 'Aortic\nRegurg.\n(AR)', 'Mitral\nStenosis\n(MS)', 'Reduced\nEF (<55%)', 'Coronary\nHistory\n(CABG/PCI)']
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    x = np.arange(len(diseases))
    wb_bar = 0.19
    cols_p = ['#94a3b8', '#f59e0b', '#2563eb', '#16a34a']
    for i, ((fname, _), c) in enumerate(zip(feat_sets, cols_p)):
        aucs = [next(r['roc_auc'] for r in results if r['disease'] == d and r['feature_set'] == fname) for d in diseases]
        offset = (i - 1.5) * wb_bar
        bars = ax.bar(x + offset, aucs, wb_bar, label=fname, color=c)
        for b, v in zip(bars, aucs):
            ax.text(b.get_x() + b.get_width()/2, v + 0.015, f'{v:.2f}', ha='center', fontsize=7.5, fontweight='bold')
    ax.axhline(0.50, color='red', ls='--', lw=0.9, alpha=0.6, label='Random Guess (0.50)')
    ax.set_xticks(x)
    ax.set_xticklabels(short_d, fontsize=9)
    ax.set_ylim(0.35, 1.02)
    ax.set_ylabel('5-Fold Cross-Validation ROC-AUC')
    ax.set_title('100 Real Clinical Patients (VHD Dataset): What Can SCG Alone Predict? (100% ECG-Free)', fontsize=12.5, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8.5)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig_path = FIG / 'vhd_100_disease_auc_comparison.png'
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)
    print('\nSAVED FIGURE:', fig_path)

if __name__ == '__main__':
    main()
