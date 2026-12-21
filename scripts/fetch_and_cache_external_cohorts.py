"""Multi-threaded fetcher & cacher for SCG-RHC and SensSmartTech PhysioNet cohorts.

Saves ONLY inside:
  denetleme ve düzeltme/makale_2_v4_kesin_sinir/cache/
Skips already-cached files so re-runs are fast and idempotent.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import io
import json
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import wfdb

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
RHC_CACHE = HERE / "cache" / "scg_rhc"
SST_CACHE = HERE / "cache" / "senssmarttech"
RHC_CACHE.mkdir(parents=True, exist_ok=True)
SST_CACHE.mkdir(parents=True, exist_ok=True)

RHC_BASE = "https://physionet.org/files/scg-rhc-wearable-database/1.0.0/"
SST_BASE = "https://physionet.org/files/senssmarttech/1.0.0/"


def http_get_text(url: str, retries: int = 3) -> str:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Python-wfdb/research"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.read().decode("utf-8-sig", errors="ignore")
        except Exception as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last}")


def fetch_one_rhc(rec_path: str) -> tuple[str, bool, str]:
    rec_name = rec_path.split("/")[-1].strip()
    out_npz = RHC_CACHE / f"{rec_name}.npz"
    if out_npz.exists():
        return rec_name, True, "cached"

    last_err = ""
    for attempt in range(3):
        try:
            meta_txt = http_get_text(f"{RHC_BASE}processed_data/{rec_name}.json", retries=2)
            meta = json.loads(meta_txt)

            hdr = wfdb.rdheader(rec_name, pn_dir="scg-rhc-wearable-database/1.0.0/processed_data")
            sig_names = list(hdr.sig_name)
            fs = float(hdr.fs)
            sig_len = int(hdr.sig_len)

            def find_idx(candidates):
                for c in candidates:
                    if c in sig_names:
                        return sig_names.index(c)
                return None

            i_lat = find_idx(["patch_ACC_lat"])
            i_hf = find_idx(["patch_ACC_hf"])
            i_dv = find_idx(["patch_ACC_dv"])
            i_pecg = find_idx(["patch_ECG"])
            i_leadi = find_idx(["ECG_lead_I", "ECG_lead_II"])

            if i_dv is None:
                return rec_name, False, f"no patch_ACC_dv in {sig_names}"

            sel = [i for i in (i_lat, i_hf, i_dv, i_pecg, i_leadi) if i is not None]
            sel_unique = sorted(set(sel))

            win = int(60 * fs)
            s0 = min(max(int(10 * fs), sig_len // 5), max(0, sig_len - win))
            s1 = min(sig_len, s0 + win)
            if s1 - s0 < int(20 * fs):
                s0 = 0
                s1 = sig_len

            rec = wfdb.rdrecord(
                rec_name,
                pn_dir="scg-rhc-wearable-database/1.0.0/processed_data",
                sampfrom=s0,
                sampto=s1,
                channels=sel_unique,
            )
            arr_map = {ch: rec.p_signal[:, k].astype(np.float64) for k, ch in enumerate(sel_unique)}
            acc_dv = arr_map[i_dv]

            # If selected window is flat, retry at midpoint
            if (not np.any(np.isfinite(acc_dv)) or np.nanstd(acc_dv) < 1e-5) and sig_len > 2 * win:
                s0 = sig_len // 2
                s1 = min(sig_len, s0 + win)
                rec = wfdb.rdrecord(
                    rec_name,
                    pn_dir="scg-rhc-wearable-database/1.0.0/processed_data",
                    sampfrom=s0,
                    sampto=s1,
                    channels=sel_unique,
                )
                arr_map = {ch: rec.p_signal[:, k].astype(np.float64) for k, ch in enumerate(sel_unique)}
                acc_dv = arr_map[i_dv]

            acc_lat = arr_map[i_lat] if i_lat is not None else np.zeros_like(acc_dv)
            acc_hf = arr_map[i_hf] if i_hf is not None else np.zeros_like(acc_dv)
            pecg = arr_map[i_pecg] if i_pecg is not None else np.zeros_like(acc_dv)
            ecg_ref = arr_map[i_leadi] if i_leadi is not None else np.zeros_like(acc_dv)

            np.savez_compressed(
                out_npz,
                acc_lat=acc_lat,
                acc_hf=acc_hf,
                acc_dv=acc_dv,
                patch_ecg=pecg,
                ecg_lead=ecg_ref,
                fs=np.float64(fs),
                meta_json=json.dumps(meta),
            )
            return rec_name, True, f"ok fs={int(fs)} n={len(acc_dv)}"
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))
    return rec_name, False, last_err


def fetch_one_sst(item: dict) -> tuple[str, bool, str]:
    tag = f"subj_{int(item['subject']):02d}_{item['phase']}"
    out_npz = SST_CACHE / f"{tag}.npz"
    if out_npz.exists():
        return tag, True, "cached"

    last_err = ""
    for attempt in range(3):
        try:
            r_acc = wfdb.rdrecord(item["acc_name"], pn_dir="senssmarttech/1.0.0/WFDB")
            r_ecg = wfdb.rdrecord(item["ecg_name"], pn_dir="senssmarttech/1.0.0/WFDB", channels=[0, 1])
            az = r_acc.p_signal[:, 0].astype(np.float64)
            ecg_i = r_ecg.p_signal[:, 0].astype(np.float64)
            ecg_ii = r_ecg.p_signal[:, 1].astype(np.float64)
            np.savez_compressed(
                out_npz,
                az=az,
                ecg_i=ecg_i,
                ecg_ii=ecg_ii,
                fs=np.float64(r_acc.fs),
                subject=np.int64(item["subject"]),
                phase=item["phase"],
                age=np.float64(item["age"]),
                gender=item["gender"],
                bmi=np.float64(item["bmi"]),
                hr_reported=np.float64(item["hr"]),
                acc_name=item["acc_name"],
            )
            return tag, True, f"ok hr={item['hr']:.1f}"
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))
    return tag, False, last_err


def main():
    t0 = time.time()
    # --- 1. SCG-RHC ---
    print("=== [1/2] Fetching SCG-RHC metadata & records ===", flush=True)
    recs_txt = http_get_text(f"{RHC_BASE}RECORDS")
    (RHC_CACHE / "RECORDS").write_text(recs_txt, encoding="utf-8")
    rhc_csv_txt = http_get_text(f"{RHC_BASE}meta_information/RHC_values.csv")
    (RHC_CACHE / "RHC_values.csv").write_text(rhc_csv_txt, encoding="utf-8")
    rhc_recs = [l.strip() for l in recs_txt.splitlines() if l.strip()]
    print(f"SCG-RHC total records listed: {len(rhc_recs)}", flush=True)

    rhc_ok, rhc_fail = [], []
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_one_rhc, rp): rp for rp in rhc_recs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            name, ok, msg = fut.result()
            (rhc_ok if ok else rhc_fail).append((name, msg))
            if i % 15 == 0 or not ok or i == len(rhc_recs):
                print(f"  SCG-RHC [{i:2d}/{len(rhc_recs)}] {name}: {'OK' if ok else 'FAIL'} ({msg})", flush=True)

    uniq_rhc_pts = sorted({n.split("-")[0] for n, _ in rhc_ok})
    print(f"SCG-RHC cached: {len(rhc_ok)}/{len(rhc_recs)} records | {len(uniq_rhc_pts)} unique patients | fail={len(rhc_fail)}", flush=True)

    # --- 2. SensSmartTech ---
    print("\n=== [2/2] Fetching SensSmartTech metadata & Before/After pairs ===", flush=True)
    demo_txt = http_get_text(f"{SST_BASE}Demographics.csv")
    (SST_CACHE / "Demographics.csv").write_text(demo_txt, encoding="utf-8")

    # Skip title line, read header row
    lines = [l for l in demo_txt.splitlines() if l.strip()]
    header_idx = next(i for i, l in enumerate(lines) if l.startswith("File number,"))
    reader = list(csv.DictReader(lines[header_idx:]))
    by_subj: dict[int, list[dict]] = {}
    for row in reader:
        try:
            subj = int(str(row["Subject number"]).strip())
            phase = str(row["Before (B)  / after (A) activity"]).strip().upper()
            hr = float(str(row["Median heart rate (bpm)"]).strip())
            age = float(str(row["Age (year)"]).strip())
            bmi = float(str(row["Body-mass index"]).strip())
            gender = str(row["Gender"]).strip()
            acc_name = str(row["ACC"]).strip()
            ecg_name = str(row["ECG"]).strip()
            if phase in ("B", "A") and acc_name and ecg_name:
                by_subj.setdefault(subj, []).append({
                    "subject": subj, "phase": phase, "hr": hr,
                    "age": age, "bmi": bmi, "gender": gender,
                    "acc_name": acc_name, "ecg_name": ecg_name,
                })
        except Exception:
            continue

    selected = []
    for subj in sorted(by_subj.keys()):
        bs = [x for x in by_subj[subj] if x["phase"] == "B"]
        as_ = [x for x in by_subj[subj] if x["phase"] == "A"]
        if bs:
            med_hr = float(np.median([x["hr"] for x in bs]))
            selected.append(min(bs, key=lambda x: abs(x["hr"] - med_hr)))
        if as_:
            # Highest post-exercise HR for true sinus tachycardia test
            selected.append(max(as_, key=lambda x: x["hr"]))

    print(f"SensSmartTech subjects: {len(by_subj)} | selected B/A recordings: {len(selected)}", flush=True)
    sst_ok, sst_fail = [], []
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_one_sst, it): it for it in selected}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            name, ok, msg = fut.result()
            (sst_ok if ok else sst_fail).append((name, msg))
            if i % 16 == 0 or not ok or i == len(selected):
                print(f"  SST [{i:2d}/{len(selected)}] {name}: {'OK' if ok else 'FAIL'} ({msg})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)
    print(f"FINAL CACHE COUNTS -> SCG-RHC: {len(rhc_ok)}/{len(rhc_recs)} ({len(uniq_rhc_pts)} pts) | SensSmartTech: {len(sst_ok)}/{len(selected)}", flush=True)
    if rhc_fail:
        print("SCG-RHC failures:", rhc_fail[:10])
    if sst_fail:
        print("SST failures:", sst_fail[:10])


if __name__ == "__main__":
    main()
