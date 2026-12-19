"""Comprehensive Code & Real-Data Audit for Paper 2 (Zero Synthetic Noise).

Answers four core scientific audit questions:
1. Resting-state detection across ALL 7 diseases (100 VHD patients, 5-fold CV):
   Reports exact TP/Pos (Sensitivity), TN/Neg (Specificity), Accuracy, F1, and ROC-AUC
   separately for all 4 feature sets AND all 3 ML models (LogReg, RandomForest, ExtraTrees)
   without silent classifier cherry-picking.
2. Zero-simulation False Positive Rate (FPR %) audit on 126 REAL recordings:
   - True Chest SCG (PhysioNet CEBSDB, 60 records):
       * Basal Rest (b001..b020, n=20)
       * Listening to Music (m001..m020, n=20)
       * Post-Music Rest (p001..p020, n=20)
   - Real Unmixed Activity IMU (PhysioNet pulse-transit-time-ppg, 66 records; finger-clip IMU):
       * Real Sitting (s1_sit..s22_sit, n=22)
       * Real Walking (s1_walk..s22_walk, n=22)
       * Real Running (s1_run..s22_run, n=22)
3. Compares FPR across all 3 SCG-only feature methods (M1: RR Only, M2: Morphology Only,
   M3: Combined RR+Morphology) and all 3 ML classifiers (LogReg, RF, ExtraTrees) for all 7 diseases.
"""
from pathlib import Path
import os, sys, csv, warnings
import numpy as np
import scipy.io, openpyxl
from scipy.signal import welch, resample
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix
import wfdb

warnings.filterwarnings('ignore')

ROOT = Path(r'e:\unipa kayıtları\unipa\livreri\livreri proje')
VHD_DIR = ROOT / 'vhd_dataset' / 'Public_version_1_0'
OUT = ROOT / 'vhd_disease_results'
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT))
import vhd_100_patients_scg_disease_analysis as vhd

COMMON_FS = 256.0


def standardize_scg_z(raw_z, fs_orig):
    sig = vhd.bandpass(raw_z, fs_orig, 5.0, 45.0)
    if abs(fs_orig - COMMON_FS) > 1.0:
        n_new = int(round(len(sig) * COMMON_FS / fs_orig))
        sig = resample(sig, n_new)
    sig = sig - np.mean(sig)
    sig = sig / (np.std(sig) + 1e-12)
    return sig


def extract_z_split_features(raw_z, fs_orig):
    """Return (f_rr [9], f_morph [11], f_comb [20]) on standardized 256 Hz single-axis SCG_z."""
    sig = standardize_scg_z(raw_z, fs_orig)
    beats, _, env_s, tmpl_info = vhd.ncc_scg_beats_and_template(sig, COMMON_FS)
    f_rr = vhd.extract_rr_features(beats)
    t_corr_med = tmpl_info[1] if tmpl_info else 0.0
    t_corr_std = tmpl_info[2] if tmpl_info else 0.0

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

    f_morph = np.array([ptp, sk, ku, env_cv, p_low, p_mid, p_hi, centroid, spec_ent, t_corr_med, t_corr_std], dtype=float)
    f_rr = np.nan_to_num(f_rr)
    f_morph = np.nan_to_num(f_morph)
    return f_rr, f_morph, np.concatenate([f_rr, f_morph])


def make_models():
    return [
        ('LogReg', Pipeline([('sc', StandardScaler()), ('m', LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000))])),
        ('RF', RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42)),
        ('ExtraTrees', ExtraTreesClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42)),
    ]


def eval_cv_detailed(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for mname, clf in make_models():
        probs = np.zeros(len(y))
        preds = np.zeros(len(y), dtype=int)
        for tr, te in skf.split(X, y):
            clf.fit(X[tr], y[tr])
            probs[te] = clf.predict_proba(X[te])[:, 1]
            preds[te] = (probs[te] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
        auc = float(roc_auc_score(y, probs))
        acc = float(accuracy_score(y, preds)) * 100.0
        sens = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
        f1 = float(f1_score(y, preds, zero_division=0))
        rows.append({
            'model': mname, 'roc_auc': auc, 'acc_pct': acc,
            'sens_pct': sens, 'spec_pct': spec, 'f1': f1,
            'tp': int(tp), 'pos': int(tp + fn), 'tn': int(tn), 'neg': int(tn + fp),
        })
    return rows


def load_cebs_group(prefix, n=20):
    arr_rr, arr_m, arr_c = [], [], []
    for i in range(1, n + 1):
        rec = f'{prefix}{i:03d}'
        try:
            rd = wfdb.rdrecord(rec, pn_dir='cebsdb', sampfrom=0, sampto=300000)
            sig_names = [s.upper() for s in rd.sig_name]
            scg_idx = next(j for j, s in enumerate(sig_names) if 'SCG' in s)
            raw = rd.p_signal[:, scg_idx].astype(float)
            fs = float(rd.fs)
            fr, fm, fc = extract_z_split_features(raw, fs)
            arr_rr.append(fr); arr_m.append(fm); arr_c.append(fc)
        except Exception as e:
            print(f'  [WARN] Skip {rec}: {e}', flush=True)
    return np.asarray(arr_rr), np.asarray(arr_m), np.asarray(arr_c)


def load_ptt_group(activity, n=22):
    arr_rr, arr_m, arr_c = [], [], []
    for i in range(1, n + 1):
        rec = f's{i}_{activity}'
        try:
            rd = wfdb.rdrecord(rec, pn_dir='pulse-transit-time-ppg/1.1.0', sampfrom=5000, sampto=35000)
            az_idx = rd.sig_name.index('a_z')
            raw = rd.p_signal[:, az_idx].astype(float)
            fs = float(rd.fs)
            fr, fm, fc = extract_z_split_features(raw, fs)
            arr_rr.append(fr); arr_m.append(fm); arr_c.append(fc)
        except Exception as e:
            print(f'  [WARN] Skip {rec}: {e}', flush=True)
    return np.asarray(arr_rr), np.asarray(arr_m), np.asarray(arr_c)


def main():
    # --- 1. Load 100 VHD patients ---
    wb = openpyxl.load_workbook(str(VHD_DIR / 'Summary_Pub_Deidentified.xlsx'), data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    col = {h: i for i, h in enumerate(rows[0])}

    # Both multi-axis (for Part A resting detection) and standardized single-axis Z (for Part B real-data FPR)
    X3_rr, X3_morph, X3_comb, X6_imu = [], [], [], []
    Xz_rr, Xz_morph, Xz_comb = [], [], []
    meta = []

    print('1) Loading 100 VHD patients...', flush=True)
    for r in rows[1:]:
        pid = r[0]
        if not pid or not (str(pid).startswith('CP-') or str(pid).startswith('UP-')):
            continue
        fs = float(r[col['Sampling rate(Hz)']])
        ax, ay, az, gx, gy, gz, _ = vhd.load_patient_signals(pid)
        max_n = int(60 * fs)
        if len(az) > max_n:
            s0 = (len(az) - max_n) // 2
            ax, ay, az = ax[s0:s0+max_n], ay[s0:s0+max_n], az[s0:s0+max_n]
            gx, gy, gz = gx[s0:s0+max_n], gy[s0:s0+max_n], gz[s0:s0+max_n]

        # Multi-axis features (same as Paper 2 main experiment)
        beats, _, _, tmpl_info = vhd.ncc_scg_beats_and_template(az, fs)
        f_rr = vhd.extract_rr_features(beats)
        t_med = tmpl_info[1] if tmpl_info else 0.0
        t_std = tmpl_info[2] if tmpl_info else 0.0
        f_ax = vhd.extract_axis_morph_features(ax, fs)
        f_ay = vhd.extract_axis_morph_features(ay, fs)
        f_az = vhd.extract_axis_morph_features(az, fs)
        e_tot = f_ax[0]**2 + f_ay[0]**2 + f_az[0]**2 + 1e-12
        ratios = np.array([f_ax[0]**2/e_tot, f_ay[0]**2/e_tot, f_az[0]**2/e_tot, t_med, t_std])
        f_sm = np.concatenate([f_ax, f_ay, f_az, ratios])
        f_gm = np.concatenate([vhd.extract_axis_morph_features(gx, fs),
                               vhd.extract_axis_morph_features(gy, fs),
                               vhd.extract_axis_morph_features(gz, fs)])
        X3_rr.append(f_rr)
        X3_morph.append(f_sm)
        X3_comb.append(np.concatenate([f_rr, f_sm]))
        X6_imu.append(np.concatenate([f_rr, f_sm, f_gm]))

        # Standardized single-axis Z features (cross-dataset compatible)
        zr, zm, zc = extract_z_split_features(az, fs)
        Xz_rr.append(zr); Xz_morph.append(zm); Xz_comb.append(zc)
        meta.append(r)

    X3_rr = np.nan_to_num(np.asarray(X3_rr))
    X3_morph = np.nan_to_num(np.asarray(X3_morph))
    X3_comb = np.nan_to_num(np.asarray(X3_comb))
    X6_imu = np.nan_to_num(np.asarray(X6_imu))
    Xz_rr = np.asarray(Xz_rr); Xz_morph = np.asarray(Xz_morph); Xz_comb = np.asarray(Xz_comb)

    def get_bin(cname):
        return np.array([1 if r[col[cname]] == 1 else 0 for r in meta], dtype=int)
    ef_vals = np.array([float(r[col['Ejection fraction (%)']]) for r in meta])

    targets = [
        ('AS', get_bin('Moderate or greater AS')),
        ('MR', get_bin('Moderate or greater MR')),
        ('TR', get_bin('moderate or greater TR')),
        ('AR', get_bin('Moderate or greater AR')),
        ('MS', get_bin('Moderate or greater MS')),
        ('Reduced_EF', (ef_vals < 55.0).astype(int)),
        ('CAD_History', np.array([1 if (r[col['History of CABG']]==1 or r[col['History of PCI']]==1 or r[col['History of MI']]==1) else 0 for r in meta])),
    ]

    # --- PART A: Resting State Detailed Confusion Matrix (TP/Pos, TN/Neg) ---
    print('\n=== PART A: RESTING-STATE DETECTION ON 100 VHD PATIENTS (ALL 3 ML MODELS SEPARATELY) ===', flush=True)
    part_a_rows = []
    feat_sets_a = [('M1_RR', X3_rr), ('M2_Morph', X3_morph), ('M3_Combined', X3_comb), ('M4_6Axis_IMU', X6_imu)]
    for tname, y in targets:
        print(f'\n--- {tname} (Pos={int(y.sum())}/100) ---', flush=True)
        for fname, X in feat_sets_a:
            res_list = eval_cv_detailed(X, y)
            for rr in res_list:
                part_a_rows.append({'disease': tname, 'method': fname, **rr})
                if fname in ('M3_Combined', 'M4_6Axis_IMU'):
                    print(f"  {fname:12s} | {rr['model']:10s} | AUC={rr['roc_auc']:.3f} | Acc={rr['acc_pct']:5.1f}% | "
                          f"TP={rr['tp']:2d}/{rr['pos']:2d} ({rr['sens_pct']:5.1f}%) | TN={rr['tn']:2d}/{rr['neg']:2d} ({rr['spec_pct']:5.1f}%)", flush=True)

    with (OUT / 'partA_resting_detailed_audit.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(part_a_rows[0].keys()))
        w.writeheader(); w.writerows(part_a_rows)

    # --- PART B: Load 126 REAL UNMIXED RECORDINGS ---
    print('\n2) Loading 60 REAL Chest SCG records (CEBSDB: Basal Rest, Music, Post-Music)...', flush=True)
    real_groups = {
        'CEBS_Rest(b)': load_cebs_group('b', 20),
        'CEBS_Music(m)': load_cebs_group('m', 20),
        'CEBS_PostMusic(p)': load_cebs_group('p', 20),
    }
    print('3) Loading 66 REAL Activity IMU records (PTT-PPG: Sit, Walk, Run — zero synthetic mixing)...', flush=True)
    real_groups['PTT_Sit'] = load_ptt_group('sit', 22)
    real_groups['PTT_Walk'] = load_ptt_group('walk', 22)
    real_groups['PTT_Run'] = load_ptt_group('run', 22)

    for gname, (gr, gm, gc) in real_groups.items():
        print(f'  Loaded {gname:18s}: n={len(gc)}', flush=True)

    # Evaluate FPR across ALL 3 SCG-only methods (M1_RR, M2_Morph, M3_Comb) x ALL 3 ML models x ALL 7 diseases x ALL 6 real groups
    print('\n=== PART B: REAL-DATA FALSE POSITIVE RATE (FPR %) BY METHOD, MODEL & ACTIVITY ===', flush=True)
    part_b_rows = []
    z_methods = [('M1_RR', 0, Xz_rr), ('M2_Morph', 1, Xz_morph), ('M3_Combined', 2, Xz_comb)]

    for tname, y in targets:
        for mlabel, idx, Xtr in z_methods:
            for clf_name, clf in make_models():
                clf.fit(Xtr, y)
                row = {'disease': tname, 'method': mlabel, 'model': clf_name}
                for gname, gtuple in real_groups.items():
                    Xte = gtuple[idx]
                    fpr = float(np.mean(clf.predict(Xte) == 1)) * 100.0
                    row[gname] = round(fpr, 1)
                part_b_rows.append(row)

    with (OUT / 'partB_real_data_fpr_by_method_and_model.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(part_b_rows[0].keys()))
        w.writeheader(); w.writerows(part_b_rows)

    # Print concise summary averaged across the 3 ML models for each Method x Disease
    print('\n--- MEAN FPR (%) ACROSS 3 ML MODELS (LogReg, RF, ExtraTrees) ---')
    gnames = list(real_groups.keys())
    header = f"{'Disease':11s} | {'Method':11s} | " + " | ".join(f"{g:17s}" for g in gnames)
    print(header)
    print('-' * len(header))
    for tname, _ in targets:
        for mlabel, _, _ in z_methods:
            sub = [r for r in part_b_rows if r['disease'] == tname and r['method'] == mlabel]
            vals = [np.mean([r[g] for r in sub]) for g in gnames]
            print(f"{tname:11s} | {mlabel:11s} | " + " | ".join(f"{v:16.1f}%" for v in vals))

    # Print overall mean FPR by Method (across all 7 diseases & 3 models)
    print('\n--- OVERALL MEAN FPR (%) BY METHOD (ALL 7 DISEASES x 3 ML MODELS) ---')
    for mlabel, _, _ in z_methods:
        sub = [r for r in part_b_rows if r['method'] == mlabel]
        vals = [np.mean([r[g] for r in sub]) for g in gnames]
        print(f"{mlabel:11s} | " + " | ".join(f"{g}={v:5.1f}%" for g, v in zip(gnames, vals)))

    # Print overall mean FPR by ML Model (across all 7 diseases & 3 methods)
    print('\n--- OVERALL MEAN FPR (%) BY ML MODEL (ALL 7 DISEASES x 3 METHODS) ---')
    for clf_name in ('LogReg', 'RF', 'ExtraTrees'):
        sub = [r for r in part_b_rows if r['model'] == clf_name]
        vals = [np.mean([r[g] for r in sub]) for g in gnames]
        print(f"{clf_name:11s} | " + " | ".join(f"{g}={v:5.1f}%" for g, v in zip(gnames, vals)))

    print('\nSAVED:', OUT / 'partA_resting_detailed_audit.csv')
    print('SAVED:', OUT / 'partB_real_data_fpr_by_method_and_model.csv')


if __name__ == '__main__':
    main()
