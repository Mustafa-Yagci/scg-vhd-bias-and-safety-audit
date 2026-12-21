"""Build cleaned IEEE Turkish PDF (no GO/ITERATE/NO-GO, no Zone/Bölge 1-2-3, no blue lines)
AND Overleaf-ready IEEEtran ZIP packages for BOTH Turkish (TR) and English (EN).

Writes ONLY inside:
  denetleme ve düzeltme/makale_2_final_ieee_pdf/
"""
from __future__ import annotations

import csv
import html
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DD = HERE.parent
V3_RES = DD / "makale_2_scg_vhd" / "results"
V3_FIG = DD / "makale_2_scg_vhd" / "overleaf_tr" / "figures"
V4_RES = DD / "makale_2_v4_kesin_sinir" / "results"
V4_FIG = V4_RES / "figures"
FIG_OUT = HERE / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

BASE_FIGURES = [
    (V3_FIG / "fig_s1_s2_template_as_vs_nonas.png", "fig_s1_s2_template_as_vs_nonas.png"),
    (V4_FIG / "fig1_four_cohort_step4_validation.png", "fig1_four_cohort_step4_validation.png"),
    (V3_FIG / "fig_hardware_and_center_audit_v3.png", "fig_hardware_and_center_audit_v3.png"),
    (V4_FIG / "fig2_three_tier_leakage_staircase.png", "fig2_three_tier_leakage_staircase.png"),
    (V4_FIG / "fig3_kinocardiography_gcg_lvh_and_vhd.png", "fig3_kinocardiography_gcg_lvh_and_vhd.png"),
    (V3_FIG / "fig_youden_and_new_targets_v3.png", "fig_youden_and_new_targets_v3.png"),
    (V4_FIG / "fig4_scg_rhc_external_hf_hemodynamics.png", "fig4_scg_rhc_external_hf_hemodynamics.png"),
    (V4_FIG / "fig5_tachycardia_and_walking_specificity.png", "fig5_tachycardia_and_walking_specificity.png"),
]

BD_TR_NAMES = {
    "Beat / RR & HRV Timing (4 Cohorts)": "Atım-Atım RR & HRV Zamanlaması (4 Kohort)",
    "Arrhythmia / AFib-like (ECG-Free)": "Aktif Aritmi / AFib-Benzeri Ritim (ECG'siz)",
    "Wall Thickening (IVS/LVPW >= 12 mm)": "LV Duvar Kalınlaşması (IVS/LVPW >= 12 mm)",
    "TAPSE < 17 mm (RV Dysfunction)": "Sağ Ventrikül Disfonksiyonu (TAPSE < 17 mm)",
    "Reduced EF (<55%) / HFrEF": "Düşük Pompa Gücü (EF < %55 / HFrEF)",
    "Severe Hemodynamic AS (MG>=40/AVA<=1)": "Şiddetli Hemodinamik AS (MG>=40 / AVA<=1)",
    "Tricuspid Regurg. (TR)": "Triküspit Yetmezliği (TR)",
    "Invasive PAM >= 25 mmHg (RHC Snapshot)": "İnvaziv PAM >= 25 mmHg (Tek Anlık)",
    "LAD >= 45 mm (LA Enlargement)": "Sol Atriyum Büyümesi (LAD >= 45 mm)",
    "Invasive PCWP >= 18 mmHg (RHC Snapshot)": "İnvaziv PCWP >= 18 mmHg (Tek Anlık)",
    "LV Dilatation (LVIDd >= 55 mm)": "Sol Ventrikül Genişlemesi (LVIDd >= 55 mm)",
    "Aortic Regurg. (AR)": "Aort Yetmezliği (AR)",
    "Mitral Stenosis (MS)": "Mitral Darlık (MS)",
    "BSA-Indexed ASE LVH (BMI Damped)": "BSA İndeksli ASE LVH (BMI Sönümlemeli)",
    "Mitral Regurg. (MR)": "Mitral Yetmezlik (MR)",
    "Moderate+ AS (Center Confounded)": "Orta ve Üstü AS (Merkez Karıştırıcılı)",
}


def read_csv(p: Path):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def e(s: str) -> str:
    return html.escape(str(s))


def tex_esc(s: str) -> str:
    s = str(s)
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
    s = s.replace(">=", r"$\ge$").replace("<=", r"$\le$").replace("<", r"$<$").replace(">", r"$>$")
    return s


def make_clean_boundary_figure(bd_rows, out_path: Path, lang: str = "TR"):
    """Regenerate Figure 9 with zero GO/ITERATE/NO-GO or Zone/Bölge 1-2-3 labels."""
    labels = []
    vals = []
    colors = []
    tags = []

    for r in bd_rows:
        v = float(r["best_honest_auc_or_f1"])
        vals.append(v)
        if lang == "TR":
            labels.append(BD_TR_NAMES.get(r["condition"], r["condition"]))
        else:
            labels.append(r["condition"])

        if v >= 0.85:
            colors.append("#15803d")  # academic forest green
            tags.append("Güvenilir" if lang == "TR" else "Validated")
        elif v >= 0.64:
            colors.append("#b45309")  # muted amber/ochre
            tags.append("Koşullu" if lang == "TR" else "Preliminary")
        else:
            colors.append("#b91c1c")  # muted crimson
            tags.append("Yetersiz" if lang == "TR" else "Insufficient")

    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    ax.barh(y, vals, color=colors, height=0.68, edgecolor="none", alpha=0.92)

    for yi, v, tag in zip(y, vals, tags):
        ax.text(v + 0.012, yi, f"{v:.3f} ({tag})", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#111827")

    ax.axvline(0.50, color="#6b7280", linestyle=":", linewidth=1.2,
               label="Rastgele Eşik (0.50)" if lang == "TR" else "Random Chance (0.50)")
    ax.axvline(0.64, color="#b45309", linestyle="--", linewidth=1.2,
               label="Koşullu Ön Sinyal Eşiği (0.64)" if lang == "TR" else "Preliminary Signal Threshold (0.64)")
    ax.axvline(0.85, color="#15803d", linestyle="--", linewidth=1.2,
               label="Güvenilir Tespit Eşiği (0.85)" if lang == "TR" else "Validated Detection Threshold (0.85)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlim(0.25, 1.15)
    ax.set_xlabel(
        "Dürüst Değerlendirme Skoru (Tek Hastane / Dış Kohort AUC veya Medyan F1)"
        if lang == "TR" else
        "Honest Evaluation Score (Single-Center / External Cohort AUC or Median F1)",
        fontsize=9.2, fontweight="bold"
    )
    ax.set_title(
        "ECG'siz SCG/GCG Kesin Tanı Sınırı Haritası (4 Kohort, 225 Denek)"
        if lang == "TR" else
        "ECG-Free SCG/GCG Diagnostic Boundary Map (4 Cohorts, 225 Subjects)",
        fontsize=10.2, fontweight="bold", pad=10
    )
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#d1d5db")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


REFERENCES_BIB = r"""@article{Inan2015,
  author  = {Inan, Omer T. and Migeotte, Pierre-Fran\c{c}ois and Park, Kwang-Suk and Etemadi, Mozziyar and Tavakolian, Kouhyar and Casanella, Ramon and Zanetti, John M. and Tank, Jens and Funtova, Irina and Prisk, G. Kim and Di Rienzo, Marco},
  title   = {Ballistocardiography and seismocardiography: A review of recent advances},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  volume  = {19},
  number  = {4},
  pages   = {1414--1427},
  year    = {2015},
  doi     = {10.1109/JBHI.2014.2361732}
}

@article{Taebi2019,
  author  = {Taebi, Amirtaha and Solar, Brian E. and Bomar, Andrew J. and Sandler, Richard H. and Mansy, Hansen A.},
  title   = {Recent advances in seismocardiography},
  journal = {Vibration},
  volume  = {2},
  number  = {1},
  pages   = {64--86},
  year    = {2019},
  doi     = {10.3390/vibration2010005}
}

@article{Shandhi2019,
  author  = {Shandhi, Md Mobashir Hasan and Hersek, Sinan and Fan, Joanna and Sander, Emily and De Marco, Teresa and Heller, J. Alex and Etemadi, Mozziyar and Klein, Liviu and Inan, Omer T.},
  title   = {Performance analysis of gyroscope and accelerometer sensors for seismocardiography-based wearable pre-ejection period estimation},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  volume  = {23},
  number  = {6},
  pages   = {2365--2374},
  year    = {2019},
  doi     = {10.1109/JBHI.2019.2895775}
}

@article{Romano2024,
  author  = {Romano, Chiara and Presti, Daniela Lo and Schena, Emiliano and Massaroni, Carlo and Formica, Domenico},
  title   = {Classification of aortic stenosis patients via ECG-independent multi-site measurements of cardiac-induced accelerations and angular velocities at the skin level},
  journal = {IEEE Open Journal of Engineering in Medicine and Biology},
  volume  = {5},
  pages   = {867--876},
  year    = {2024},
  doi     = {10.1109/OJEMB.2024.3402151}
}

@article{Singh2025,
  author  = {Singh, M. J. and Sharma, L. N. and Dandapat, S.},
  title   = {{HVDNet}: An interpretable deep learning framework for heart valve disease classification using tri-axial seismocardiogram signals},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  volume  = {74},
  pages   = {1--11},
  year    = {2025},
  doi     = {10.1109/TIM.2025.3540129}
}

@article{Pykari2026,
  author  = {Pyk\"{a}ri, J. and others},
  title   = {Severe aortic stenosis detection using seismocardiography},
  journal = {Open Heart},
  volume  = {13},
  pages   = {e003563},
  year    = {2026},
  doi     = {10.1136/openhrt-2025-003563}
}

@article{Korsgaard2025,
  author  = {Korsgaard, E. and others},
  title   = {Deep learning-based beat-to-beat delineation of heart sounds and fiducial points in seismocardiography},
  journal = {Frontiers in Digital Health},
  volume  = {7},
  pages   = {1699611},
  year    = {2025},
  doi     = {10.3389/fdgth.2025.1699611}
}

@inproceedings{GarciaGonzalez2013,
  author    = {Garc\'{i}a-Gonz\'{a}lez, Miguel A. and Argelag\'{o}s-Palau, Ariadna and Fern\'{a}ndez-Chimeno, Mireya and Ramos-Castro, Juan},
  title     = {A comparison of heartbeat detectors for the seismocardiogram},
  booktitle = {Computing in Cardiology},
  volume    = {40},
  pages     = {461--464},
  year      = {2013},
  note      = {CEBSDB, PhysioNet doi: 10.13026/C2KW23}
}

@misc{Mehrgardt2022,
  author       = {Mehrgardt, Philip and Khushi, Matloob and Poon, Simon and Withana, Anusha},
  title        = {Pulse Transit Time {PPG} Dataset},
  howpublished = {PhysioNet},
  year         = {2022},
  doi          = {10.13026/jpan-6n92}
}

@article{Skoric2024,
  author  = {Skoric, James and D'Mello, Yannick and Plant, David V.},
  title   = {A wavelet-based approach for motion artifact reduction in ambulatory seismocardiography},
  journal = {IEEE Journal of Translational Engineering in Health and Medicine},
  year    = {2024},
  doi     = {10.1109/JTEHM.2024.3368291}
}

@article{Yang2021,
  author  = {Yang, Chenxi and Ojha, B. D. and Aranoff, N. D. and Green, P. and Tavassolian, N.},
  title   = {An open-access database for the evaluation of cardio-mechanical signals from patients with valvular heart diseases},
  journal = {Frontiers in Physiology},
  volume  = {12},
  pages   = {750221},
  year    = {2021},
  note    = {Zenodo doi: 10.5281/zenodo.5279448}
}

@article{Shandhi2022,
  author  = {Shandhi, Md Mobashir Hasan and Fan, Joanna and Heller, J. Alex and Etemadi, Mozziyar and Klein, Liviu and Inan, Omer T.},
  title   = {Estimation of changes in intracardiac hemodynamics using wearable seismocardiography and machine learning in patients with heart failure: A feasibility study},
  journal = {IEEE Transactions on Biomedical Engineering},
  volume  = {69},
  number  = {8},
  pages   = {2443--2455},
  year    = {2022},
  doi     = {10.1109/TBME.2022.3147066}
}

@article{Lazovic2025,
  author  = {Lazovi\'{c}, A. and others},
  title   = {{SensSmartTech} database of cardiovascular signals synchronously recorded by an electrocardiograph, phonocardiograph, photoplethysmograph and accelerometer},
  journal = {Scientific Data},
  year    = {2025},
  doi     = {10.1038/s41597-025-05781-4},
  note    = {PhysioNet 2024, doi: 10.13026/fy9p-n277}
}

@article{Parlato2025,
  author  = {Parlato, S. and others},
  title   = {Automated template matching for {ECG}-free heartbeat detection in seismocardiogram signals},
  journal = {Physical and Engineering Sciences in Medicine},
  volume  = {48},
  number  = {2},
  pages   = {649--664},
  year    = {2025},
  doi     = {10.1007/s13246-025-01531-3}
}

@article{Pustozerov2024,
  author  = {Pustozerov, Evgenii and Kulau, Ulf and Albrecht, Urs-Vito},
  title   = {Automated heart rate detection in seismocardiograms using electrocardiogram-based algorithms---A feasibility study},
  journal = {Bioengineering},
  volume  = {11},
  number  = {6},
  pages   = {596},
  year    = {2024},
  doi     = {10.3390/bioengineering11060596}
}

@article{Agam2026,
  author  = {Agam, A. and others},
  title   = {A feasibility study evaluating seismocardiography for the detection of heart failure},
  journal = {PLOS Digital Health},
  volume  = {5},
  number  = {9},
  pages   = {e0001685},
  year    = {2026},
  doi     = {10.1371/journal.pdig.0001685}
}
"""


def build_tr_pdf(fc_rows, hw_rows, fr_rows, rhc_rows, sp_rows, bd_rows):
    """Build clean Turkish IEEE PDF with NO GO/ITERATE/NO-GO, NO Zone/Bölge 1-2-3, and NO blue lines."""
    fc_tr_names = {
        "CEBSDB (Healthy, n=60)": "CEBSDB (Sağlıklı İstirahat/Müzik)",
        "VHD-100 (Valve Disease)": "VHD-100 (Kalp Kapak Hastaları)",
        "SCG-RHC (HF Catheter)": "SCG-RHC (KY Kateterizasyon)",
        "SensSmartTech (Rest)": "SensSmartTech (İstirahat)",
        "SensSmartTech (Tachy)": "SensSmartTech (Egzersiz Taşikardisi)",
    }
    rows_fc_html = "\n".join(
        f"<tr><td>{e(fc_tr_names.get(r['cohort'], r['cohort']))}</td>"
        f"<td class='num'>{e(r['n'])}</td><td class='num'>{e(r['fs_hz'])}</td>"
        f"<td class='num'><b>{float(r['med_f1_150']):.1f}%</b></td>"
        f"<td class='num'>{float(r['med_mae_ms']):.2f} ms</td>"
        f"<td class='num'>{float(r['med_r']):.3f}</td>"
        f"<td class='num'>{float(r['med_sdnn_err']):.1f}%</td></tr>"
        for r in fc_rows
    )

    rows_hw_html = "\n".join(
        f"<tr><td><code>{e(h['subgroup'])}</code></td><td class='num'>{e(h['n'])}</td>"
        f"<td class='num'>{e(h['age_mean'])} &plusmn; {e(h['age_sd'])}</td>"
        f"<td class='num'><b>{float(h['rms_5_45_median']):.4f}</b></td>"
        f"<td class='num'>{float(h['hf_over_card_median']):.3f}</td></tr>"
        for h in hw_rows
    )

    fr_tr_names = {
        "Arrhythmia": "Aktif Aritmi / AFib-benzeri",
        "ASE_LVH": "ASE LVH (BMI/BSA İndeksli)",
        "Reduced_EF": "Düşük Pompa Gücü (EF < %55)",
        "CAD": "Koroner Arter Öyküsü (CAD)",
        "TR": "Triküspit Yetmezliği (TR)",
        "AR": "Aort Yetmezliği (AR)",
        "AS": "Orta ve Üstü Aort Darlığı (AS)",
        "Severe_AS": "Şiddetli Hemodinamik AS",
        "Wall>=12": "Duvar Kalınlaşması (≥12 mm)",
        "MultiValve": "Çoklu Kapak Hastalığı (≥2)",
        "LVIDd>=55": "LV Genişlemesi (LVIDd ≥ 55 mm)",
        "MR": "Mitral Yetmezlik (MR)",
        "MS": "Mitral Darlık (MS)",
    }
    rows_fr_html = []
    for r in fr_rows:
        cp_v = f"{float(r['regD_cp_only_auc']):.3f}" if r["regD_cp_only_auc"] not in ("", "nan", "NaN") else "&mdash;"
        bold = r["short"] in ("Arrhythmia", "Wall>=12", "Reduced_EF", "Severe_AS", "AS")
        tr_cls = " class='hl'" if r["short"] == "Arrhythmia" else ""
        nm = fr_tr_names.get(r["short"], r["short"])
        rows_fr_html.append(
            f"<tr{tr_cls}><td>{'<b>'+e(nm)+'</b>' if bold else e(nm)}</td>"
            f"<td class='num'>{e(r['pos'])}/{e(r['n'])}</td>"
            f"<td class='num'>{float(r['regA_beat_leak_auc']):.3f}</td>"
            f"<td class='num'>{float(r['regB_v3_pooled_auc']):.3f}</td>"
            f"<td class='num'>{float(r['regB_v4_kcg_pooled_auc']):.3f}</td>"
            f"<td class='num'>{float(r['regC_deconf_auc']):.3f}</td>"
            f"<td class='num'><b>{cp_v}</b></td></tr>"
        )
    rows_fr_html = "\n".join(rows_fr_html)

    rhc_tr_names = {
        "Arrhythmia (ECG)": "Aktif Aritmi / AFib (ECG Onaylı)",
        "HFrEF vs HFpEF": "HFrEF vs. HFpEF (Doğal Kalpler)",
        "AF / Atrial Hist.": "Geçmiş Dosya AF Öyküsü",
        "PCWP >= 18 mmHg": "İnvaziv PCWP ≥ 18 mmHg",
        "PAM >= 25 mmHg": "İnvaziv PAM ≥ 25 mmHg",
        "Low CI (<2.2)": "Düşük Kardiyak İndeks (< 2.2)",
        "CDecomp (Clinical)": "Klinik Dekompansasyon (CDecomp)",
        "PDecomp (Physiol.)": "Fizyolojik Dekompansasyon (PDecomp)",
    }
    rows_rhc_html = "\n".join(
        f"<tr><td>{'Sıfır-Eğitim (VHD→RHC)' if 'Zero-Shot' in r['mode'] else 'RHC Hasta-Gruplu CV'}</td>"
        f"<td>{e(rhc_tr_names.get(r['target'], r['target']))}</td>"
        f"<td class='num'>{e(r['pos'])}/{e(r['n'])}</td>"
        f"<td class='num'><b>{float(r['auc']):.3f}</b> [{float(r['ci_lo']):.2f}&ndash;{float(r['ci_hi']):.2f}]</td></tr>"
        for r in rhc_rows
    )

    sp_m_tr = {
        "Arrhythmia / AFib": "Aritmi / AFib",
        "Reduced EF (<55%)": "Düşük EF (< %55)",
        "Aortic Stenosis (AS)": "Aort Darlığı (AS)",
    }
    sp_c_tr = {
        "SensSmartTech Rest": "SensSmartTech İstirahat",
        "SensSmartTech Tachy": "SensSmartTech Taşikardi (142 bpm)",
        "CEBSDB Rest": "CEBSDB İstirahat",
        "CEBSDB Walk 0dB": "CEBSDB Yürüyüş (0 dB)",
    }
    rows_sp_html = "\n".join(
        f"<tr><td>{e(sp_m_tr.get(r['model'], r['model']))}</td>"
        f"<td>{e(sp_c_tr.get(r['condition'], r['condition']))}</td>"
        f"<td class='num'>{float(r['ungated_fpr_pct']):.1f}%</td>"
        f"<td class='num'><b>{float(r['sqi_v3_eff_fpr_pct']):.1f}%</b></td>"
        f"<td class='num'>{float(r['sqi_v3_abstain_pct']):.1f}%</td></tr>"
        for r in sp_rows
    )

    rows_bd_html = []
    for r in bd_rows:
        v = float(r["best_honest_auc_or_f1"])
        if v >= 0.85:
            status = "<b>Güvenilir Tespit</b>"
        elif v >= 0.64:
            status = "<i>Koşullu Ön Sinyal</i>"
        else:
            status = "Tek Kayıttan Yetersiz"
        nm = BD_TR_NAMES.get(r["condition"], r["condition"]).replace(">=", "≥").replace("<=", "≤")
        rows_bd_html.append(
            f"<tr><td>{e(nm)}</td>"
            f"<td>{e(r['metric'])}</td>"
            f"<td class='num'><b>{v:.3f}</b></td>"
            f"<td>{status}</td></tr>"
        )
    rows_bd_html = "\n".join(rows_bd_html)

    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>ECG'siz Göğüs Mekanokardiyografisinin Kesin Tanı Sınırı — IEEE Final Makalesi</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 13mm 18mm 13mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 8.5pt;
      color: #222;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Georgia, serif;
    font-size: 9.2pt;
    line-height: 1.32;
    color: #111;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  .header-block {{
    text-align: center;
    margin-bottom: 10pt;
    padding-bottom: 8pt;
    border-bottom: 1pt solid #111;
  }}
  h1.paper-title {{
    font-size: 16.5pt;
    font-weight: bold;
    line-height: 1.18;
    margin: 0 0 6pt 0;
    color: #000;
  }}
  .author {{
    font-size: 10.5pt;
    font-weight: bold;
    margin: 2pt 0;
  }}
  .affil {{
    font-size: 9pt;
    font-style: italic;
    color: #333;
    margin: 0;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 5.5mm;
    column-fill: balance;
  }}
  .span-all {{
    column-span: all;
    margin: 7pt 0;
  }}
  .abstract-box {{
    padding: 4pt 0 6pt 0;
    margin-bottom: 8pt;
    border-bottom: 0.6pt solid #999;
    font-size: 8.8pt;
    line-height: 1.3;
    break-inside: avoid;
  }}
  .abstract-box b.lbl {{
    font-style: italic;
    color: #000;
  }}
  .keywords {{
    font-size: 8.4pt;
    margin-top: 4pt;
    color: #111;
  }}
  h2 {{
    font-size: 10pt;
    font-weight: bold;
    text-transform: uppercase;
    text-align: center;
    letter-spacing: 0.3pt;
    margin: 10pt 0 4pt 0;
    color: #000;
    border-bottom: 0.6pt solid #999;
    padding-bottom: 1.5pt;
    break-inside: avoid;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.3pt;
    font-weight: bold;
    font-style: italic;
    margin: 7pt 0 2.5pt 0;
    color: #111;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 4.5pt 0;
    text-indent: 9pt;
  }}
  ul, ol {{
    margin: 3pt 0 5pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 2.5pt;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.1pt;
    background: #f3f4f6;
    padding: 0.5pt 2pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    line-height: 1.22;
    margin: 4pt 0 6pt 0;
    break-inside: avoid;
  }}
  table caption {{
    font-size: 8.2pt;
    font-weight: bold;
    text-transform: uppercase;
    margin-bottom: 3pt;
    color: #000;
    text-align: center;
  }}
  th {{
    background: #f3f4f6;
    border-top: 1.1pt solid #000;
    border-bottom: 0.7pt solid #000;
    padding: 2.5pt 3pt;
    text-align: left;
    font-weight: bold;
  }}
  td {{
    border-bottom: 0.4pt solid #d1d5db;
    padding: 2pt 3pt;
    vertical-align: top;
    text-align: left;
  }}
  tr:last-child td {{
    border-bottom: 1.1pt solid #000;
  }}
  td.num, th.num {{ text-align: right; white-space: nowrap; }}
  tr.hl {{ background: #f3f4f6; }}
  figure {{
    margin: 6pt 0;
    padding: 4pt;
    border: 0.5pt solid #d1d5db;
    background: #ffffff;
    break-inside: avoid;
  }}
  figure img {{
    display: block;
    width: 100%;
    height: auto;
    margin: 0 auto 4pt auto;
  }}
  figcaption {{
    font-size: 8.1pt;
    font-weight: bold;
    color: #000;
    text-align: left;
    margin-bottom: 3pt;
  }}
  .fig-explain {{
    font-size: 7.9pt;
    line-height: 1.28;
    color: #1f2937;
    background: #f9fafb;
    border-top: 0.5pt solid #d1d5db;
    padding: 3.5pt 5pt;
    text-align: justify;
  }}
  .fig-explain b {{ color: #000; }}
  .callout {{
    background: #f9fafb;
    border: 0.6pt solid #9ca3af;
    padding: 5pt 7pt;
    margin: 5pt 0;
    font-size: 8.4pt;
    break-inside: avoid;
  }}
  .refs {{
    font-size: 7.8pt;
    line-height: 1.26;
  }}
  .refs p {{
    text-indent: -15pt;
    padding-left: 15pt;
    margin-bottom: 2.5pt;
  }}
</style>
</head>
<body>

<div class="header-block">
  <h1 class="paper-title">Bir Göğüs İvmeölçeri ve Jiroskobu ECG Olmadan Hangi Kalp Hastalıklarını Tespit Edebilir? 4 Bağımsız Kohortta (225 Denek) Kapsamlı Denetim, Kesin Tanı Sınırı ve Geliştirme Yol Haritası</h1>
  <div class="author">Mustafa Yağcı</div>
  <div class="affil">Mühendislik Bölümü, Università degli Studi di Palermo (UNIPA), Palermo, İtalya</div>
</div>

<div class="two-col">

<div class="abstract-box">
  <b class="lbl">Özet&mdash;</b>Göğse takılan küçük bir hareket sensörü &mdash; doğrusal titreşimleri ölçen sismokardiyografi (SCG) ve göğsün dönme hareketini ölçen jirokardiyografi (GCG) &mdash; yapışkan elektrokardiyografi (ECG) elektrotları olmadan hangi kalp hastalıklarını gerçekten yakalayabilir, hangilerinde ise fiziksel sınırına çarpar? Bu kapsamlı final çalışmasında, literatürde sıkça görülen veri sızıntısı ve hastane karıştırıcısı tuzaklarını tamamen temizleyerek <b>4 bağımsız açık erişimli veri setinde toplam 225 benzersiz deneği (307 kayıt)</b> inceledik: (1) <b>CEBSDB</b> (20 sağlıklı gönüllü, 60 kayıt + yürüyüş stres testi), (2) <b>VHD-100</b> (iki hastaneden 100 gerçek kalp kapak hastası, eksen düzeltmeli 6-eksen SCG+GCG), (3) <b>SCG-RHC</b> (73 kalp yetmezliği hastasında invaziv kateter basınçlarıyla 83 kayıt) ve (4) <b>SensSmartTech</b> (32 sağlıklı gönüllüde istirahat ve 142.2 bpm egzersiz sonrası sinüs taşikardisi). Tüm çıkarım modellerimiz <b>%100 ECG'siz</b> çalışmış, ECG ve eko/kateter ölçümleri yalnızca hakem etiket olarak kullanılmıştır. Sonuçlarımız incelenen kalp hastalıklarını üç net performans düzeyine ayırmaktadır: <b>Güvenilir Tespit (&ge;0.85):</b> atım-atım RR/HRV zamanlaması (göğüs sensörlerinde %96.5&ndash;%100.0 F1) ve <b>aktif düzensiz Aritmi / AFib-benzeri ritim taraması</b> (tek hastane <code>CP-only</code> AUC = <b>0.961</b>, arındırılmış <b>0.984</b>, sıfır-eğitimli dış hastane <code>VHD→SCG-RHC</code> <b>0.770</b>, 142 bpm egzersiz taşikardisinde <b>%0.0 yanlış alarm</b> ve 0 dB yürüyüşte <b>%0.8 yanlış alarm</b>). <b>Koşullu Ön Sinyal (0.64&ndash;0.84):</b> sol ventrikül duvar kalınlaşması (&ge;12 mm: <b>0.732</b>), sağ ventrikül disfonksiyonu (<code>TAPSE &lt; 17 mm</code>: <b>0.710</b>), düşük pompa gücü (<code>EF &lt; %55</code>: <b>0.708</b>) ve şiddetli hemodinamik aort darlığı (<b>0.650</b>). <b>Tek Anlık Kayıttan Yetersiz (&lt;0.64):</b> orta derece kapak kaçak/darlıkları (<code>MR</code> 0.448, <code>MS</code> 0.499, <code>AR</code> 0.526, karıştırıcılı <code>AS</code> 0.348) ile kalibrasyonsuz tek-anlık kateter basınçları (<code>PCWP</code> 0.620, <code>PAM</code> 0.628). Çalışmanın sonunda, koşullu ve yetersiz kalan hedeflerin nasıl iyileştirilebileceğine dair somut mühendislik ve klinik eğitim yol haritası (eğitimde eş zamanlı ECG+Eko kullanımı, kişi içi bazal değişim takibi, yaş/cihaz eşleştirilmiş veri ve akustik PCG füzyonu) sunulmaktadır.
  <div class="keywords"><b>Anahtar Kelimeler:</b> Sismokardiyografi (SCG), jirokardiyografi (GCG), kinokardiyografi, aritmi taraması, kalp kapak hastalıkları, sağ kalp kateterizasyonu, SensSmartTech, veri sızıntısı, tanı sınırı.</div>
</div>

<h2>I. Giriş ve Sıfırdan Temel Kavramlar</h2>
<p>Bir kalp atışını iki basit parça gibi düşünebiliriz: <b>ECG (Elektrokardiyografi)</b> kalbe &ldquo;kasıl!&rdquo; emrini veren elektriksel kıvılcımı ölçer. <b>SCG (Sismokardiyografi)</b> ise bu emirden saniyenin onda biri kadar sonra göğüs duvarında oluşan minik mekanik sarsıntıyı bir ivmeölçerle hisseder [1], [2]. Yanına bir jiroskop eklendiğinde kalbin göğüs duvarına verdiği dönme/burulma hareketi de kaydedilir; buna <b>GCG (Jirokardiyografi)</b>, ikisinin birleşimine ise <b>6-eksen Kinokardiyografi (KCG)</b> denir [3].</p>

<p>Son yıllarda yapay zekâ destekli bazı SCG makaleleri aort darlığı (AS) ve kalp kapak hastalıklarında %95&ndash;%99 gibi çok yüksek doğruluklar bildirdi [4]&ndash;[7]. Ancak bir mühendis ve klinisyen açısından şu soru kritik önem taşır: <i>&ldquo;Bu yüksek skorlar gerçekten kalbin mekanik fiziğinden mi geliyor, yoksa aynı hastanın atımlarını hem eğitime hem teste koymak (veri sızıntısı) ya da iki farklı hastaneyi karıştırmak gibi gizli tuzaklardan mı kaynaklanıyor?&rdquo;</i> Bu makalede, sıfırdan başlayan bir okuyucunun bile her adımı rahatça izleyebileceği sade bir dille, 4 bağımsız veri seti üzerinde tüm deneylerimizi ortaya koyuyor ve ECG olmadan göğüs sensörünün <b>kesin tanı sınırını</b> çiziyoruz.</p>

<table>
  <caption>Tablo I: Makaledeki Temel Kısaltmalar Sözlüğü</caption>
  <thead><tr><th>Kısaltma</th><th>Anlamı (Sade Açıklama)</th></tr></thead>
  <tbody>
    <tr><td><b>SCG / GCG</b></td><td>Göğüsteki doğrusal (ivmeölçer) / açısal (jiroskop) kalp titreşimi</td></tr>
    <tr><td><b>RR / HRV</b></td><td>İki kalp atışı arası süre (ms) ve bu sürenin doğal değişkenliği</td></tr>
    <tr><td><b>SQI v3</b></td><td>5 kontrollü sinyal kalite kapısı (gürültülü pencereyi otomatik eler)</td></tr>
    <tr><td><b>AUC</b></td><td>Ayırt etme skoru (0.50 = yazı-tura, 1.00 = kusursuz ayrım)</td></tr>
    <tr><td><b>FPR</b></td><td>Yanlış pozitif oranı (sağlıklı kişiye yanlışlıkla &ldquo;hasta&rdquo; deme oranı)</td></tr>
    <tr><td><b>AS / MR / TR / AR / MS</b></td><td>Aort darlığı, Mitral/Triküspit/Aort yetmezliği, Mitral darlık</td></tr>
    <tr><td><b>EF / HFrEF</b></td><td>Ejeksiyon fraksiyonu (kalbin pompalama yüzdesi) / Düşük EF'li KY</td></tr>
    <tr><td><b>TAPSE / LAD / LVIDd</b></td><td>Sağ ventrikül hareketi / Sol atriyum çapı / Sol ventrikül iç çapı</td></tr>
    <tr><td><b>PAM / PCWP / CI</b></td><td>Kateterle ölçülen akciğer damarı basıncı / dolum basıncı / kalp debisi</td></tr>
  </tbody>
</table>

<h2>II. Dört Bağımsız Veri Seti ve Yakalanan Kritik Hatalar</h2>
<p>Tek bir veri setine bağlı kalmamak için <b>toplam 225 benzersiz insanı (307 kayıt)</b> kapsayan dört açık erişimli kohortu birleştirdik:</p>
<ol>
  <li><b>CEBSDB (20 sağlıklı gönüllü, 60 kayıt, 5000 Hz) [8]:</b> Sırtüstü istirahat (<code>b001&ndash;b020</code>), müzik (<code>m001&ndash;m020</code>) ve müzik sonrası (<code>p001&ndash;p020</code>) göğüs SCG kayıtları. Yürüyüş gürültüsü testi için ayrıca PhysioNet'ten 20 gerçek yürüyüş kaydı (<code>s1_walk&ndash;s20_walk</code>, sol işaret parmağı IMU vekili) kullanıldı [9], [10].</li>
  <li><b>VHD-100 (100 kalp kapak hastası, 256/512 Hz) [11]:</b> İki ayrı hastaneden toplanan 6-eksen Shimmer3 IMU verileri: 70 hasta <code>CP</code> (Çin/Columbia, 256 Hz) ve 30 hasta <code>UP</code> (ABD, 21'i 256 Hz, 9'u 512 Hz).</li>
  <li><b>SCG-RHC (73 kalp yetmezliği hastası, 83 kayıt, 500 Hz) [12]:</b> İnvaziv sağ kalp kateterizasyonu sırasında juguler çentik (üst göğüs) altına takılan 3-eksen yama ile ölçülmüş SCG + gerçek kateter basınçları (<code>PAM</code>, <code>PCWP</code>, <code>CI</code>) ve <code>HFrEF/HFpEF</code> etiketleri.</li>
  <li><b>SensSmartTech (32 sağlıklı gönüllü, 64 eşli kayıt, 1000 Hz) [13]:</b> Belgrad Vinča Enstitüsü tarafından PhysioNet'te yayımlanan açık veri setidir. 32 sağlıklı kişide göğüste V3&ndash;V4 arasına konulan ivmeölçerle hem <b>egzersiz öncesi istirahat</b> (medyan 87.8 bpm) hem de <b>egzersiz sonrası hızlı sinüs taşikardisi</b> (medyan <b>142.2 bpm</b>, 152.3 bpm'e kadar) eş zamanlı ECG ile kaydedilmiştir. Bizim çalışmamızda SensSmartTech, <i>&ldquo;sağlıklı bir insanın kalbi spor sonrası 142 bpm ile hızlı attığında modelimiz bunu yanlışlıkla AFib/aritmi sanıyor mu?&rdquo;</i> sorusunu test eden gerçek dünya stres testidir.</li>
</ol>

<h3>Kod Denetiminde Yakalanan 3 Kritik VHD-100 Hatası</h3>
<p>VHD-100 ham MATLAB dosyalarını satır satır incelediğimizde, daha önceki analizleri bozan üç somut veri hatasını yakalayıp düzelttik: (1) Resmi <code>Mat_Convert_CP.m</code> dönüştürücüsüne göre <code>CP-01..CP-38</code> hastalarında <code>ax, ay, gx, gy</code> eksenleri ters işaretliydi; tamamı doğru yöne çevrildi. (2) Önceki metinlerde 30 <code>UP</code> hastasının tamamı 512 Hz sanılıyordu; gerçekte <code>UP-01..21</code> <b>256 Hz</b>, yalnızca <code>UP-22..30</code> (9 hasta) <b>512 Hz</b>'dir ve bu 9 hastada 5&ndash;45 Hz medyan genlik (RMS) <b>2.1 kat sıçramaktadır</b> (Tablo II). (3) Her hastada önce Excel'deki işaretli <code>[Start, Start+Duration]</code> geçerli penceresi kesildi ve <code>UP-28</code>'de eksik olan <code>ECG_LARA</code> yerine <code>ECG_LLLA</code> yedeği kullanıldı. Ayrıca 100/100 hastada okunabilir uzman <code>RR_int</code> dizileri doğrulandı.</p>

<table>
  <caption>Tablo II: VHD-100 Gerçek Örnekleme Hızı ve Donanım Sıçraması</caption>
  <thead><tr><th>Alt Grup</th><th class="num">Hasta</th><th class="num">Yaş (Yıl)</th><th class="num">Med. RMS (5&ndash;45 Hz)</th><th class="num">HF/Card</th></tr></thead>
  <tbody>
    {rows_hw_html}
  </tbody>
</table>

<h2>III. Kullandığımız Son Yöntemler (Adım Adım)</h2>
<p>Tüm adımlar <b>%100 ECG'siz</b> çalışır; yani test aşamasında sensör sadece göğüs hareketine bakar:</p>
<ul>
  <li><b>Adım 1 &mdash; Aşama 4 Vuruş Dedektörü (Alt-Örneklem Parabolik + Viterbi DP) [14], [15]:</b> 5&ndash;45 Hz filtreyle nefes kayması silinir, Hilbert enerji zarfıyla kaba atımlar bulunur, kişinin kendi 300 ms kalp atışı şablonu çıkarılıp sinyal boyunca kaydırılır (NCC). Önceki açgözlü yöntem zor hastalarda S1 ve S2 tepeleri arasında zıplarken, yeni <b>Viterbi Dinamik Programlama (DP)</b> ritim açısından en tutarlı tek vuruş zincirini seçer ve 3 noktalı parabolle milisaniye-altı hassasiyet verir. Egzersiz taşikardisini kesmemek için üst frekans sınırı 2.6 Hz (156 bpm) yapılmıştır.</li>
  <li><b>Adım 2 &mdash; Tam 6-Eksen Kinokardiyografi (KCG) Özellikleri:</b> Doğrusal ivmeölçerin (<code>ax, ay, az</code>) yanına jiroskop (<code>gx, gy, gz</code>) ve açısal ivme (<i>d&omega;/dt</i>) eklenerek 600 ms S1+S2 zaman/genlik oranları (Şekil 1), 45&ndash;115 Hz yüksek frekanslı üfürüm/türbülans bandı, sistolik/diyastolik dönme-doğrusal kinetik enerji oranları ve 0.15&ndash;0.45 Hz göğüs solunumu (nefes alma/verme) oranları çıkarıldı.</li>
  <li><b>Adım 3 &mdash; Sıfır Sızıntılı Doğrulama, SelectKBest ve Youden-<i>J</i>:</b> Aynı hastanın farklı kayıtları asla eğitim ve teste bölünmedi (<code>VHD-100</code>'de hasta bazlı, <code>SCG-RHC</code>'de hasta kimliği <code>TRMxxx</code> gruplu İç İçe 5-Katlı Çapraz Doğrulama). Aşırı özellik şişmesini önlemek için eğitim katında <code>SelectKBest</code>, dengesiz hastalıklarda sabit 0.50 eşik körlüğünü kırmak için yine yalnızca eğitim katından <b>Youden-<i>J</i></b> eşiği ayarlandı.</li>
  <li><b>Adım 4 &mdash; 5 Kontrollü SQI v3 Güvenlik Kapısı:</b> Her 10 saniyelik pencere 5 kuraldan geçirilir (en az 5 atım, medyan NCC &ge; 0.84 ve <i>p</i><sub>25</sub> &ge; 0.68, düşük hareket oranı &le; 1.85, CV<sub>RR</sub> &le; 0.25, ardışık geçerli RR &ge; %75). Kalitesiz pencereye tahmin üretmek yerine sistem <b>&ldquo;ölçüm gürültülü, bekle&rdquo; (red/abstention)</b> der.</li>
</ul>

<figure class="span-all">
  <img src="figures/fig_s1_s2_template_as_vs_nonas.png" alt="600 ms S1+S2 Kalp Atışı Şablonu">
  <figcaption>Şekil 1: 100 VHD hastasında ECG kullanmadan çıkarılan 600 ms S1+S2 ortalama kalp atışı şablonları (sol: Aort Darlığı olanlar vs. olmayanlar; sağ: Düşük EF vs. Normal EF).</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Yatay eksen bir kalp atışının milisaniye cinsinden zamanını, dikey eksen ise göğüs duvarındaki sarsıntı şiddetini gösterir. Mavi taralı bölge kalbin kanı pompalarken kapağını açtığı ilk sarsıntıyı (<b>S1</b>), sarı taralı bölge ise pompalama bitip kapağın kapandığı ikinci sarsıntıyı (<b>S2</b>) temsil eder. Kırmızı ve mavi eğrilerin S1&ndash;S2 aralığında hafifçe ayrışması, kalp mekaniğinin hastalıkla değiştiğini gösterir; ancak gölgeli hata bantlarının üst üste binmesi tek başına şekle bakarak her hastayı kusursuz ayırmanın neden zor olduğunu da açıkça ortaya koyar.</div>
</figure>

<h2>IV. Tüm Deneyler ve Hastalık Hastalık Sonuçlar</h2>

<h3>A. Sütun 1: 4 Kohortta (225 Denek) ECG'siz Vuruş Başarısı</h3>
<p>Öncelikle Aşama 4 dedektörümüzün 4 farklı kohortta kalp atışlarını ECG'siz ne kadar doğru bulduğunu ölçtük (Tablo III, Şekil 2). Göğüs ortası sensörlerde istirahatte <b>%100.0 F1</b> (2.08&ndash;2.27 ms), 142 bpm egzersiz taşikardisinde <b>%99.3 F1</b> (7.12 ms) ve 100 kapak hastasında <b>%96.5 F1</b> (10.74 ms) elde edildi. Aktif kateterizasyon laboratuvarında üst göğse takılan <code>SCG-RHC</code> yamasında ise F1 dürüstçe <b>%80.0</b> (29.06 ms) oldu.</p>

<table>
  <caption>Tablo III: 4 Bağımsız Kohortta ECG'siz Aşama 4 Vuruş Doğrulaması</caption>
  <thead><tr><th>Kohort</th><th class="num">n</th><th class="num">f<sub>s</sub></th><th class="num">F1<sub>150</sub></th><th class="num">MAE</th><th class="num">r</th><th class="num">SDNN</th></tr></thead>
  <tbody>
    {rows_fc_html}
  </tbody>
</table>

<figure class="span-all">
  <img src="figures/fig1_four_cohort_step4_validation.png" alt="4 Kohort Aşama 4 Doğrulaması">
  <figcaption>Şekil 2: Dört bağımsız kohortta (307 kayıt, 225 denek) Aşama 4 dedektörünün vuruş yakalama başarısı (sol, yüksek daha iyi) ve medyan RR zamanlama hatası (sağ, düşük daha iyi).</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Soldaki çubuklar algoritmanın gerçek ECG kalp atışlarının yüzde kaçını doğru yakaladığını, sağdaki çubuklar ise atışlar arası sürede kaç milisaniye yanıldığını gösterir. Sağlıklı istirahat (CEBSDB ve SensSmartTech) neredeyse %100 kusursuzdur (~2 ms hata). Kalp hızı egzersizle 142 bpm'e fırladığında bile (turuncu çubuk) vuruşların %99.3'ü yakalanır. Mor çubuk (SCG-RHC) ise ameliyathane/kateter ortamında ve üst göğüs yerleşiminde gürültünün hatayı 29 ms'ye çıkardığını dürüstçe gösterir.</div>
</figure>

<h3>B. Sütun 2: Sızıntı Merdiveni ve Hastalık Hastalık VHD-100 Sonuçları</h3>
<p>Literatürdeki %97&ndash;%99 kapak başarısı iddialarının nereden geldiğini kanıtlamak için VHD-100'deki 13 klinik hedefi <b>4 ayrı rejimde</b> test ettik (Tablo IV, Şekil 3&ndash;5): <b>Rejim A</b> aynı hastanın atımlarını rastgele böler (vuruş sızıntısı); <b>Rejim B</b> hastaları ayırır ama iki hastaneyi (<code>CP+UP</code>) karıştırır; <b>Rejim C</b> her eğitim katında hastane alt grubu ve yaş etkisini matematiksel olarak arındırır; <b>Rejim D</b> ise yalnızca tek hastane (<code>CP-only</code>, 70 hasta) içinde sıfır cihaz/hastane kaymasıyla ölçüm yapar.</p>

<figure class="span-all">
  <img src="figures/fig_hardware_and_center_audit_v3.png" alt="Donanım RMS Sıçraması ve CP-Only Denetimi">
  <figcaption>Şekil 3: VHD-100'deki gizli donanım/hastane karıştırıcısı &mdash; sol: yalnızca UP-22..30 (512 Hz) hastalarında görülen 2.1 kat RMS sıçraması; sağ: tek hastane CP-only içinde gerçek AUC skorları.</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Soldaki kırmızı çubuk, 512 Hz ile kaydedilen 9 ABD hastasının sinyal şiddetinin diğer tüm hastalardan iki kat yüksek olduğunu gösterir. Üstelik ABD hastalarının tamamı (30/30) yaşlı Aort Darlığı hastasıdır (~83 yaş). Yapay zekâ iki hastaneyi karıştırınca hastalığı değil, bu sinyal şiddeti ve yaş farkını ezberler (hastane ayırt etme AUC = 0.992!). Sağdaki yatay çubuklar tek hastaneye (CP) indiğimizde gerçeği gösterir: yalnızca <b>Aritmi (yeşil, 0.955)</b> dimdik ayakta kalırken, Aort Darlığı (kırmızı) yazı-tura seviyesine iner.</div>
</figure>

<table class="span-all">
  <caption>Tablo IV: VHD-100 Üzerinde 4 Rejimli Sızıntı/Karıştırıcı Denetimi ve 6-Eksen Kinokardiyografi (13 Hedef, %100 ECG'siz)</caption>
  <thead>
    <tr>
      <th>Klinik Hedef / Hastalık</th>
      <th class="num">Poz./n</th>
      <th class="num">Rej. A (Vuruş Sız.)</th>
      <th class="num">Rej. B (v3 Toplu)</th>
      <th class="num">Rej. B (v4 KCG)</th>
      <th class="num">Rej. C (Arındırılmış)</th>
      <th class="num">Rej. D (CP-Only)</th>
    </tr>
  </thead>
  <tbody>
    {rows_fr_html}
  </tbody>
</table>

<figure class="span-all">
  <img src="figures/fig2_three_tier_leakage_staircase.png" alt="4 Rejimli Sızıntı Merdiveni">
  <figcaption>Şekil 4: Literatürdeki &gt;%95 Aort Darlığı balonunu açıklayan 4 rejimli sızıntı ve karıştırıcı merdiveni (Kırmızı: Vuruş sızıntısı &rarr; Turuncu: Toplu CP+UP &rarr; Mavi: Arındırılmış &rarr; Yeşil: Tek Hastane CP-Only).</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Her hastalık için yan yana 4 çubuk vardır. En soldaki <b>kırmızı çubukların</b> tamamının 0.97&ndash;0.99 olması çok öğreticidir: eğer bir hastanın kalp atışlarını rastgele eğitim ve teste bölerseniz, yapay zekâ hastanın göğüs kafesini parmak izi gibi tanır ve her hastalıkta %98 alır! <code>AS</code> grubunda kırmızı (0.97) &rarr; turuncu (0.85) &rarr; yeşil (0.35) merdiveni gerçeği gösterir. Buna karşılık en soldaki <b>Aritmi</b> grubunda dört çubuğun dördü de (0.98&ndash;0.96) zirvede kalır; yani başarısı hile değil, tamamen gerçektir.</div>
</figure>

<figure class="span-all">
  <img src="figures/fig3_kinocardiography_gcg_lvh_and_vhd.png" alt="6-Eksen Kinokardiyografi Sonuçları">
  <figcaption>Şekil 5: 13 VHD-100 hedefinde v3 başlangıç (gri nokta) ile tam 6-eksen Kinokardiyografi (yeşil nokta ve %95 güven aralığı) karşılaştırması.</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Yatay eksen ayırt etme gücünü (AUC), dikey kesikli kırmızı çizgi ise 0.50 yazı-tura sınırını gösterir. Bir hedefin yeşil yatay çubuğu (güven aralığı) kırmızı çizgiyi kesiyorsa o sonuç istatistiksel olarak güvenilir değildir (alt sıralardaki MultiValve, MS, MR gibi). En üstteki Aritmi, Şiddetli AS ve CAD hedeflerinde ise yeşil çubuklar 0.50'nin çok sağındadır; ancak AS ve CAD'de hastane/yaş farkı olduğu için mutlaka Tablo IV'teki <code>CP-only</code> sütunuyla birlikte okunmalıdır.</div>
</figure>

<figure class="span-all">
  <img src="figures/fig_youden_and_new_targets_v3.png" alt="Youden-J Kalibrasyonu Etkisi">
  <figcaption>Şekil 6: Sabit 0.50 karar eşiği (gri) ile kat içi Youden-<i>J</i> eşik kalibrasyonunun (mavi/yeşil) duyarlılık ve dengeli doğruluk üzerindeki etkisi.</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Pozitif hasta sayısı az olduğunda (örneğin Düşük EF sadece 32/100 hasta), standart 0.50 eşiği hastaların çoğunu kaçırır (Düşük EF duyarlılığı sadece %28.1'di). Yalnızca eğitim verisinden hesaplanan <b>Youden-<i>J</i></b> eşiği kullanıldığında Düşük EF'de hasta yakalama oranı iki katına (<b>%56.2</b>'ye), Aort Darlığı'nda ise <b>%51.3'ten %74.4'e</b> çıkar.</div>
</figure>

<h3>Hastalık Hastalık Özet Değerlendirme (16 Hedef)</h3>
<ul>
  <li><b>Aktif Aritmi / AFib-benzeri Ritim (43/100):</b> En sağlam hedef. <code>CP-only = 0.961</code>, arındırılmış <code>0.984</code>, dış merkez <code>CP&rarr;UP = 0.949</code>.</li>
  <li><b>LV Duvar Kalınlaşması &ge;12 mm (38/100):</b> Tek hastane <code>CP-only = 0.732</code>, arındırılmış <code>0.654</code>. Kalınlaşan kas duvarı göğüste gerçek mekanik iz bırakır.</li>
  <li><b>Sağ Ventrikül Disfonksiyonu (<code>TAPSE &lt; 17 mm</code>, 9/65 CP):</b> 6-eksen jiroskop eklenince <code>CP-only</code> 0.651'den <b>0.710</b>'a yükseldi.</li>
  <li><b>Düşük Pompa Gücü (<code>EF &lt; %55</code>, 32/100):</b> <code>CP-only = 0.708</code>, dış <code>CP&rarr;UP = 0.727</code>; fakat farklı sensöre geçince yanlış alarm yüksek.</li>
  <li><b>Şiddetli Hemodinamik AS (<code>MG&ge;40 / AVA&le;1</code>):</b> Arındırılmış <b>0.871</b>, <code>CP-only = 0.650</code>; sürekli kapak gradyanıyla korelasyon <code>|&rho;| = 0.471</code>.</li>
  <li><b>Orta ve Üstü AS (39/100):</b> Toplu skoru <code>0.850</code> görünse de <code>CP-only = 0.348</code>'e çöker (ağır hastane/yaş karıştırıcısı).</li>
  <li><b>Triküspit Yetmezliği (TR, 40/100) &amp; Sol Atriyum Büyümesi (<code>LAD&ge;45</code>, 48/70):</b> <code>CP-only = 0.639</code> ve <code>0.623</code> (sınır altı zayıf sinyal).</li>
  <li><b>Aort Yetmezliği (AR), Mitral Darlık (MS), Mitral Yetmezlik (MR), LV Genişlemesi (<code>LVIDd&ge;55</code>), Çoklu Kapak ve BSA İndeksli <code>ASE LVH</code>:</b> Tek hastane skorları <b>0.448&ndash;0.558</b> aralığında kalmıştır; tek göğüs sensörüyle ayrılamamaktadır.</li>
  <li><b>Koroner Arter Öyküsü (CAD, 27/100):</b> Arındırılmış skor <code>0.882</code> olsa da <code>CP</code>'de sadece 4/70 hasta olduğu için tek hastane testi yapılamamış, <code>CP&rarr;UP</code> aktarımı <b>0.342&ndash;0.472</b> ile başarısız olmuştur.</li>
</ul>

<h3>C. Sütun 3: Dış Kalp Yetmezliği Kohortu (SCG-RHC)</h3>
<p>Algoritmalarımızı hiç görmedikleri ikinci bir hastane ve farklı göğüs bölgesinde (73 kalp yetmezliği hastası, 83 kateter kaydı) sınadık (Tablo V, Şekil 7) [12], [16]. Yalnızca VHD-100 üzerinde eğitilen aritmi modeli, hiç yeniden eğitilmeden (<b>sıfır-eğitim</b>) <code>SCG-RHC</code>'de aktif aritmiyi <b>AUC = 0.770</b> ile yakaladı (kohort içi hasta-gruplu CV: <b>0.798</b>). Buna karşılık kayıt anında normal ritimde olan hastaların geçmiş dosya AF öyküsü <b>0.520</b> çıktı; çünkü SCG geçmiş dosyayı değil, o anki ritmi görür. Tek bir kalibrasyonsuz kayıttan kateter basınçlarını (<code>PAM &ge; 25</code>: <b>0.628</b>, <code>PCWP &ge; 18</code>: <b>0.620</b>, <code>CI &lt; 2.2</code>: <b>0.510</b>) ve <code>HFrEF vs. HFpEF</code> ayrımını (<b>0.591&ndash;0.613</b>) tahmin etmek ise yetersiz kaldı. Bu sonuç Shandhi vd.'nin [12] fiziksel kuralını ve güncel kalp yetmezliği SCG fizibilite çalışmalarını [16] doğrular: SCG hastalar arası mutlak basıncı değil, <i>aynı hastanın zaman içindeki basınç değişimini (&Delta;PCWP)</i> ölçer.</p>

<table>
  <caption>Tablo V: Dış SCG-RHC Kohortu Doğrulama Sonuçları (83 Kayıt / 73 Hasta)</caption>
  <thead><tr><th>Test Modu</th><th>Klinik Hedef</th><th class="num">Poz./n</th><th class="num">ROC-AUC [%95 GA]</th></tr></thead>
  <tbody>
    {rows_rhc_html}
  </tbody>
</table>

<figure class="span-all">
  <img src="figures/fig4_scg_rhc_external_hf_hemodynamics.png" alt="SCG-RHC Dış Doğrulama">
  <figcaption>Şekil 7: Bağımsız dış kalp yetmezliği kohortu (SCG-RHC) &mdash; sol: VHD-100'den hiç yeniden eğitmeden sıfır-eğitimli aktarım ROC eğrileri; sağ: hasta-gruplu 5-katlı CV ile invaziv kateter basınçları.</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Solda mavi eğrinin sol üst köşeye yaklaşması, bir hastanede eğitilen Aritmi modelinin başka bir hastanede farklı sensör takan kalp yetmezliği hastalarında bile çalıştığını (AUC = 0.770) gösterir. Sağdaki çubuklarda ise yalnızca aktif Aritmi (turuncu, 0.798) güçlüdür; kırmızı çubuklar (invaziv basınçlar PAM, PCWP, düşük kalp debisi CI ve geçmiş AF öyküsü) tek bir kalibrasyonsuz kayıttan güvenilir eşik okunamadığını gösterir.</div>
</figure>

<h3>D. Sütun 4: Egzersiz Taşikardisi ve Yürüyüş Yanlış Alarm Testi</h3>
<p>Sağlıklı bir insan koşup nabzı 142 bpm'e çıktığında (<code>SensSmartTech</code>) veya yürürken (<code>CEBSDB 0 dB</code>) modellerimizin yanlış alarm verip vermediğini ölçtük (Tablo VI, Şekil 8). <b>Aritmi / AFib</b> taraması 5 kontrollü <code>SQI v3</code> kapısıyla <code>SensSmartTech</code> istirahatte <b>%0.0</b>, 142 bpm egzersiz taşikardisinde <b>%0.0</b> ve 0 dB yürüyüşte yalnızca <b>%0.8</b> yanlış alarm verdi. Oysa dalga şekline dayalı <code>Düşük EF</code> (%68.8) ve <code>AS</code> (%54.2) modelleri farklı sensörde istirahatte bile yüksek yanlış alarm üretti.</p>

<table>
  <caption>Tablo VI: Egzersiz Taşikardisi ve Yürüyüşte Yanlış Pozitif Oranı (FPR)</caption>
  <thead><tr><th>Model</th><th>Koşul</th><th class="num">Kapısız</th><th class="num">SQI v3</th><th class="num">Red</th></tr></thead>
  <tbody>
    {rows_sp_html}
  </tbody>
</table>

<figure class="span-all">
  <img src="figures/fig5_tachycardia_and_walking_specificity.png" alt="Taşikardi ve Yürüyüş Özgüllük Testi">
  <figcaption>Şekil 8: Gerçek dünya yanlış alarm testi &mdash; egzersiz sonrası 142 bpm sinüs taşikardisi (SensSmartTech) ve 0 dB yürüyüşte (CEBSDB) SQI v3 kapısının etkin yanlış pozitif oranları.</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Bu grafikte çubuklar ne kadar <b>kısa</b> ise sistem o kadar güvenilirdir (yanlış alarm azdır). Yeşil çubuklar (Aritmi / AFib) neredeyse görünmeyecek kadar sıfıra yapışıktır: sağlıklı kişi spor yapıp nabzı 142 bpm'e çıksa da (%0.0), yürüse de (%0.8) sistem yanlışlıkla &ldquo;aritmi var&rdquo; demez. Buna karşılık turuncu (Düşük EF) ve kırmızı (AS) çubukların istirahatte bile %54&ndash;%69'a çıkması, bu modellerin cihaz değişimine dayanıklı olmadığını kanıtlar.</div>
</figure>

<h2>V. Kesinleşenler ve Kesinleşemeyenler: Tanı Sınırı ve Fiziksel Nedenleri</h2>
<p>Dört kohort ve 225 denekten çıkan kesin tanı sınırı Tablo VII ve Şekil 9'da özetlenmiştir:</p>

<table class="span-all">
  <caption>Tablo VII: 4 Kohort / 225 Denek İçin ECG'siz SCG/GCG Kesin Tanı Sınırı Haritası (16 Klinik Hedef)</caption>
  <thead><tr><th>Klinik Durum / Hastalık</th><th>Dürüst Değerlendirme Metriği</th><th class="num">Skor</th><th>Değerlendirme Sonucu</th></tr></thead>
  <tbody>
    {rows_bd_html}
  </tbody>
</table>

<figure class="span-all">
  <img src="figures/fig9_diagnostic_boundary_TR.png" alt="Kesin Tanı Sınırı Haritası">
  <figcaption>Şekil 9: 16 klinik hedef ve 225 benzersiz denekte %100 ECG'siz göğüs mekanokardiyografisi için kesin tanı sınırı haritası (Yeşil: Güvenilir Tespit &ge; 0.85; Turuncu: Koşullu Ön Sinyal 0.64&ndash;0.84; Kırmızı: Tek Kayıttan Yetersiz &lt; 0.64).</figcaption>
  <div class="fig-explain"><b>Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):</b> Makalenin tüm özetini tek bakışta veren sonuç haritasıdır. En üstteki iki <b>yeşil çubuk</b> (Atım/HRV zamanlaması ve Aktif Aritmi/AFib) 0.85 yeşil kesikli çizgiyi rahatça geçerek ECG'siz güvenle tespit edilebilen alanı gösterir. Ortadaki dört <b>turuncu çubuk</b> (Duvar kalınlaşması, TAPSE, Düşük EF, Şiddetli AS) gerçek fiziksel sinyal taşıyan ancak klinik tanı için ek geliştirmeye ihtiyaç duyan koşullu gruptur. Alttaki <b>kırmızı çubuklar</b> ise tek bir kalibrasyonsuz göğüs sensörü kaydıyla güvenilir tanı konulamayan durumları gösterir.</div>
</figure>

<h3>Bu Sonuçların Fiziksel Nedenleri</h3>
<p><b>1) Ritim ve Aritmi neden kesin çalıştı?</b> Çünkü kalp atışları arasındaki süre (RR) <i>milisaniye</i> birimindedir ve oranları boyutsuzdur. Sensörün markası, kazancı, kişinin kilosu ya da göğüs yağ dokusu değişse bile iki atış arasındaki zaman aralığı bozulmaz. Bu yüzden model bir hastaneden diğerine, istirahatten 142 bpm egzersiz taşikardisine sorunsuz taşınır.</p>
<p><b>2) Yapısal hastalıklar neden koşullu veya yetersiz kaldı?</b> Kapak kaçakları (MR, AR, TR), darlıklar (AS, MS) ve intrakardiyak basınçlar (PCWP, PAM) zamanlamadan çok <i>dalga şekline ve titreşim genliğine</i> yansır. Göğüs kafesi anatomisi, vücut kitle indeksi (BMI), sensörün 2 cm yukarı/aşağı yapışması ve cihazın örnekleme/kazanç farkı (<code>UP_512</code>'deki 2.1&times; sıçrama gibi) bu dalga şeklini hastalıktan daha fazla değiştirir. Dolayısıyla kalibrasyonsuz tek bir kayıttan farklı insanları kıyaslamak fiziksel olarak tavan yapar.</p>

<h2>VI. Diğer Sonuçların Daha İyi Çıkması İçin Neler Yapılmalı?</h2>
<div class="callout">
  <b>Temel İlke:</b> Koşullu ve tek kayıttan yetersiz kalan hedeflerin (<code>EF</code>, <code>LVH/Duvar</code>, <code>TAPSE</code>, <code>AS</code>, <code>PCWP</code>) kalibrasyonsuz tek bir SCG kaydıyla güvenilir tanısı bugün mümkün değildir. Bu hedeflerde performansı yükseltmek için <b>4 somut adım</b> gereklidir:
</div>
<ol>
  <li><b>Eğitim ve İlk Kalibrasyon Aşamasında Eş Zamanlı ECG + Ekokardiyografi / Kateter Referansı:</b> Günlük giyilebilir kullanımda cihaz %100 ECG'siz kalmaya devam eder; ancak yapay zekâ modellerinin <i>eğitim</i> ve hastaya özel <i>başlangıç kalibrasyonu</i> sırasında mutlaka eş zamanlı ECG (elektromekanik ön-ejeksiyon süresi PEP ve kesin R-tepeleri için) ile ekokardiyografi/kateter etiketleriyle eğitilmesi şarttır.</li>
  <li><b>Tek Anlık Ölçüm Yerine Kişi İçi Bazal Takip (&Delta;-Takibi):</b> Farklı göğüs kalınlıklarına sahip iki insanı tek kayıttan kıyaslamak yerine, her hastanın kendi sağlıklı/stabil istirahat SCG+GCG şablonu kaydedilmeli ve haftalar içindeki <i>kişi içi sapmalar</i> (<code>&Delta;PCWP</code>, <code>&Delta;LVET</code>, <code>&Delta;S2/S1</code>) izlenmelidir [12].</li>
  <li><b>Çok Merkezli, Yaş- ve Cihaz-Eşleştirilmiş Dengeli Kohortlar:</b> VHD-100'de olduğu gibi bir hastaneye tüm yaşlı AS hastalarını, diğerine genç mitral hastalarını toplamak yerine; aynı sensör, aynı örnekleme hızı ve yaş-eşleştirilmiş kontrol gruplarıyla en az 300&ndash;500 hastalık veri setleri oluşturulmalıdır (Pykäri vd. [6] şiddetli AS için bu yöntemi kullanmıştır).</li>
  <li><b>Donanım Füzyonu (6-Eksen SCG+GCG + Akustik PCG + Çok Noktalı Yerleşim):</b> Kapak üfürümlerinin enerjisi 50&ndash;500 Hz bandındadır; 256 Hz ivmeölçer Nyquist sınırı nedeniyle bunun üstünü göremez. 6-eksen IMU'ya yüksek frekanslı bir mikrofon/PCG kanalı ve göğüste 2&ndash;3 standart anatomik nokta (Romano vd. [4]) eklemek yapısal kapak ayrımını doğrudan güçlendirecektir.</li>
</ol>

<h2>VII. Sonuç</h2>
<p>Dört bağımsız kohortta (225 benzersiz denek, 307 kayıt) yürüttüğümüz bu denetim, ECG'siz göğüs mekanokardiyografisinin gerçek sınırını netleştirdi: <b>atım-atım HRV takibi ve aktif Aritmi/AFib taraması</b> farklı cihazlarda, egzersiz taşikardisinde (%0.0 FPR) ve yürüyüşte (%0.8 FPR) bugünden güvenle çalışmaktadır. <b>Duvar kalınlaşması (&ge;12 mm), sağ ventrikül (<code>TAPSE</code>), düşük <code>EF</code> ve şiddetli <code>AS</code></b> aynı cihaz içinde umut verici ön mekanik izler taşımaktadır. Buna karşılık <b>izole orta kapak hastalıkları (<code>MR</code>, <code>MS</code>, <code>AR</code>, orta <code>AS</code>) ve tek-anlık kateter basınçları</b> için ekokardiyografi, eğitimde eş zamanlı ECG/eko kalibrasyonu ve kişi içi bazal takip zorunludur.</p>

<h2>Kaynaklar</h2>
<div class="refs">
  <p>[1] O. T. Inan et al., &ldquo;Ballistocardiography and seismocardiography: A review of recent advances,&rdquo; <i>IEEE J. Biomed. Health Inform.</i>, vol. 19, no. 4, pp. 1414&ndash;1427, 2015, doi: 10.1109/JBHI.2014.2361732.</p>
  <p>[2] A. Taebi et al., &ldquo;Recent advances in seismocardiography,&rdquo; <i>Vibration</i>, vol. 2, no. 1, pp. 64&ndash;86, 2019, doi: 10.3390/vibration2010005.</p>
  <p>[3] M. M. H. Shandhi et al., &ldquo;Performance analysis of gyroscope and accelerometer sensors for seismocardiography-based wearable pre-ejection period estimation,&rdquo; <i>IEEE J. Biomed. Health Inform.</i>, vol. 23, no. 6, pp. 2365&ndash;2374, 2019, doi: 10.1109/JBHI.2019.2895775.</p>
  <p>[4] C. Romano et al., &ldquo;Classification of aortic stenosis patients via ECG-independent multi-site measurements of cardiac-induced accelerations and angular velocities at the skin level,&rdquo; <i>IEEE Open J. Eng. Med. Biol.</i>, vol. 5, pp. 867&ndash;876, 2024, doi: 10.1109/OJEMB.2024.3402151.</p>
  <p>[5] M. J. Singh, L. N. Sharma, and S. Dandapat, &ldquo;HVDNet: An interpretable deep learning framework for heart valve disease classification using tri-axial seismocardiogram signals,&rdquo; <i>IEEE Trans. Instrum. Meas.</i>, vol. 74, pp. 1&ndash;11, 2025, doi: 10.1109/TIM.2025.3540129.</p>
  <p>[6] J. Pykäri et al., &ldquo;Severe aortic stenosis detection using seismocardiography,&rdquo; <i>Open Heart</i>, vol. 13, p. e003563, 2026, doi: 10.1136/openhrt-2025-003563.</p>
  <p>[7] E. Korsgaard et al., &ldquo;Deep learning-based beat-to-beat delineation of heart sounds and fiducial points in seismocardiography,&rdquo; <i>Frontiers in Digital Health</i>, vol. 7, p. 1699611, 2025, doi: 10.3389/fdgth.2025.1699611.</p>
  <p>[8] M. A. García-González et al., &ldquo;A comparison of heartbeat detectors for the seismocardiogram,&rdquo; in <i>Computing in Cardiology</i>, vol. 40, pp. 461&ndash;464, 2013 (CEBSDB, PhysioNet doi: 10.13026/C2KW23).</p>
  <p>[9] P. Mehrgardt, M. Khushi, S. Poon, and A. Withana, &ldquo;Pulse Transit Time PPG Dataset,&rdquo; <i>PhysioNet</i>, 2022, doi: 10.13026/jpan-6n92.</p>
  <p>[10] J. Skoric, Y. D'Mello, and D. V. Plant, &ldquo;A wavelet-based approach for motion artifact reduction in ambulatory seismocardiography,&rdquo; <i>IEEE J. Transl. Eng. Health Med.</i>, 2024, doi: 10.1109/JTEHM.2024.3368291.</p>
  <p>[11] C. Yang et al., &ldquo;An open-access database for the evaluation of cardio-mechanical signals from patients with valvular heart diseases,&rdquo; <i>Frontiers in Physiology</i>, vol. 12, p. 750221, 2021 (Zenodo doi: 10.5281/zenodo.5279448).</p>
  <p>[12] M. M. H. Shandhi et al., &ldquo;Estimation of changes in intracardiac hemodynamics using wearable seismocardiography and machine learning in patients with heart failure: A feasibility study,&rdquo; <i>IEEE Trans. Biomed. Eng.</i>, vol. 69, no. 8, pp. 2443&ndash;2455, 2022, doi: 10.1109/TBME.2022.3147066.</p>
  <p>[13] A. Lazović et al., &ldquo;SensSmartTech database of cardiovascular signals synchronously recorded by an electrocardiograph, phonocardiograph, photoplethysmograph and accelerometer,&rdquo; <i>PhysioNet</i>, 2024, doi: 10.13026/fy9p-n277 (<i>Scientific Data</i>, 2025, doi: 10.1038/s41597-025-05781-4).</p>
  <p>[14] S. Parlato et al., &ldquo;Automated template matching for ECG-free heartbeat detection in seismocardiogram signals,&rdquo; <i>Phys. Eng. Sci. Med.</i>, vol. 48, no. 2, pp. 649&ndash;664, 2025, doi: 10.1007/s13246-025-01531-3.</p>
  <p>[15] E. Pustozerov, U. Kulau, and U.-V. Albrecht, &ldquo;Automated heart rate detection in seismocardiograms using electrocardiogram-based algorithms&mdash;A feasibility study,&rdquo; <i>Bioengineering</i>, vol. 11, no. 6, p. 596, 2024, doi: 10.3390/bioengineering11060596.</p>
  <p>[16] A. Agam et al., &ldquo;A feasibility study evaluating seismocardiography for the detection of heart failure,&rdquo; <i>PLOS Digital Health</i>, vol. 5, no. 9, p. e0001685, 2026, doi: 10.1371/journal.pdig.0001685.</p>
</div>

</div>
</body>
</html>
"""

    html_path = HERE / "SCG_Makale2_Final_IEEE_TR.html"
    pdf_path = HERE / "SCG_Makale2_Final_IEEE_TR.pdf"
    html_path.write_text(html_doc, encoding="utf-8")

    # Sanity check: zero banned terms or blue hex codes
    for banned in ["Bölge 1", "Bölge 2", "Bölge 3", "BÖLGE 1", "BÖLGE 2", "BÖLGE 3", "ITERATE", "NO-GO", "(GO)", "#1d4ed8", "#0284c7", "#0369a1"]:
        if banned in html_doc:
            raise AssertionError(f"Banned token found in HTML: {banned}")

    file_url = html_path.resolve().as_uri()
    cmd = [
        str(CHROME_EXE),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome PDF failed (rc={res.returncode}): {res.stderr}")
    print(f"CLEAN TR PDF RENDERED: {pdf_path.name} ({pdf_path.stat().st_size:,} bytes)")


def build_overleaf_tr(fc_rows, hw_rows, fr_rows, rhc_rows, sp_rows, bd_rows):
    out_dir = HERE / "overleaf_final_TR"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for _, name in BASE_FIGURES:
        shutil.copy2(FIG_OUT / name, fig_dir / name)
    shutil.copy2(FIG_OUT / "fig9_diagnostic_boundary_TR.png", fig_dir / "fig9_diagnostic_boundary_TR.png")

    fc_tr_names = {
        "CEBSDB (Healthy, n=60)": "CEBSDB (Sağlıklı İstirahat/Müzik)",
        "VHD-100 (Valve Disease)": "VHD-100 (Kalp Kapak Hastaları)",
        "SCG-RHC (HF Catheter)": "SCG-RHC (KY Kateterizasyon)",
        "SensSmartTech (Rest)": "SensSmartTech (İstirahat)",
        "SensSmartTech (Tachy)": "SensSmartTech (Egzersiz Taşikardisi)",
    }
    rows_fc = "\n".join(
        f"{tex_esc(fc_tr_names.get(r['cohort'], r['cohort']))} & {r['n']} & {r['fs_hz']} & "
        f"\\textbf{{{float(r['med_f1_150']):.1f}\\%}} & {float(r['med_mae_ms']):.2f} ms & "
        f"{float(r['med_r']):.3f} & {float(r['med_sdnn_err']):.1f}\\% \\\\"
        for r in fc_rows
    )

    rows_hw = "\n".join(
        f"\\texttt{{{tex_esc(h['subgroup'])}}} & {h['n']} & {h['age_mean']} $\\pm$ {h['age_sd']} & "
        f"\\textbf{{{float(h['rms_5_45_median']):.4f}}} & {float(h['hf_over_card_median']):.3f} \\\\"
        for h in hw_rows
    )

    fr_tr_names = {
        "Arrhythmia": "Aktif Aritmi / AFib-benzeri",
        "ASE_LVH": "ASE LVH (BMI/BSA İndeksli)",
        "Reduced_EF": "Düşük Pompa Gücü (EF < 55%)",
        "CAD": "Koroner Arter Öyküsü (CAD)",
        "TR": "Triküspit Yetmezliği (TR)",
        "AR": "Aort Yetmezliği (AR)",
        "AS": "Orta ve Üstü Aort Darlığı (AS)",
        "Severe_AS": "Şiddetli Hemodinamik AS",
        "Wall>=12": "Duvar Kalınlaşması (>=12 mm)",
        "MultiValve": "Çoklu Kapak Hastalığı (>=2)",
        "LVIDd>=55": "LV Genişlemesi (LVIDd >= 55 mm)",
        "MR": "Mitral Yetmezlik (MR)",
        "MS": "Mitral Darlık (MS)",
    }
    rows_fr = []
    for r in fr_rows:
        cp_v = f"{float(r['regD_cp_only_auc']):.3f}" if r["regD_cp_only_auc"] not in ("", "nan", "NaN") else "---"
        nm = tex_esc(fr_tr_names.get(r["short"], r["short"]))
        if r["short"] in ("Arrhythmia", "Wall>=12", "Reduced_EF", "Severe_AS", "AS"):
            nm = f"\\textbf{{{nm}}}"
        rows_fr.append(
            f"{nm} & {r['pos']}/{r['n']} & {float(r['regA_beat_leak_auc']):.3f} & "
            f"{float(r['regB_v3_pooled_auc']):.3f} & {float(r['regB_v4_kcg_pooled_auc']):.3f} & "
            f"{float(r['regC_deconf_auc']):.3f} & \\textbf{{{cp_v}}} \\\\"
        )
    rows_fr = "\n".join(rows_fr)

    rhc_tr_names = {
        "Arrhythmia (ECG)": "Aktif Aritmi / AFib (ECG Onaylı)",
        "HFrEF vs HFpEF": "HFrEF vs. HFpEF (Doğal Kalpler)",
        "AF / Atrial Hist.": "Geçmiş Dosya AF Öyküsü",
        "PCWP >= 18 mmHg": "İnvaziv PCWP >= 18 mmHg",
        "PAM >= 25 mmHg": "İnvaziv PAM >= 25 mmHg",
        "Low CI (<2.2)": "Düşük Kardiyak İndeks (< 2.2)",
        "CDecomp (Clinical)": "Klinik Dekompansasyon (CDecomp)",
        "PDecomp (Physiol.)": "Fizyolojik Dekompansasyon (PDecomp)",
    }
    rows_rhc = "\n".join(
        f"{'Sıfır-Eğitim (VHD$\\rightarrow$RHC)' if 'Zero-Shot' in r['mode'] else 'RHC Hasta-Gruplu CV'} & "
        f"{tex_esc(rhc_tr_names.get(r['target'], r['target']))} & {r['pos']}/{r['n']} & "
        f"\\textbf{{{float(r['auc']):.3f}}} [{float(r['ci_lo']):.2f}--{float(r['ci_hi']):.2f}] \\\\"
        for r in rhc_rows
    )

    sp_m_tr = {
        "Arrhythmia / AFib": "Aritmi / AFib",
        "Reduced EF (<55%)": "Düşük EF (< 55%)",
        "Aortic Stenosis (AS)": "Aort Darlığı (AS)",
    }
    sp_c_tr = {
        "SensSmartTech Rest": "SensSmartTech İstirahat",
        "SensSmartTech Tachy": "SensSmartTech Taşikardi (142 bpm)",
        "CEBSDB Rest": "CEBSDB İstirahat",
        "CEBSDB Walk 0dB": "CEBSDB Yürüyüş (0 dB)",
    }
    rows_sp = "\n".join(
        f"{tex_esc(sp_m_tr.get(r['model'], r['model']))} & {tex_esc(sp_c_tr.get(r['condition'], r['condition']))} & "
        f"{float(r['ungated_fpr_pct']):.1f}\\% & \\textbf{{{float(r['sqi_v3_eff_fpr_pct']):.1f}\\%}} & "
        f"{float(r['sqi_v3_abstain_pct']):.1f}\\% \\\\"
        for r in sp_rows
    )

    rows_bd = []
    for r in bd_rows:
        v = float(r["best_honest_auc_or_f1"])
        if v >= 0.85:
            status = r"\textbf{Güvenilir Tespit}"
        elif v >= 0.64:
            status = r"\textit{Koşullu Ön Sinyal}"
        else:
            status = "Tek Kayıttan Yetersiz"
        nm = tex_esc(BD_TR_NAMES.get(r["condition"], r["condition"]))
        rows_bd.append(f"{nm} & {tex_esc(r['metric'])} & \\textbf{{{v:.3f}}} & {status} \\\\")
    rows_bd = "\n".join(rows_bd)

    tex = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{cite}}
\usepackage{{url}}

\title{{Bir Göğüs İvmeölçeri ve Jiroskobu ECG Olmadan Hangi Kalp Hastalıklarını Tespit Edebilir? 4 Bağımsız Kohortta (225 Denek) Kapsamlı Denetim, Kesin Tanı Sınırı ve Geliştirme Yol Haritası}}

\author{{Mustafa~Yağcı%
\thanks{{M. Yağcı, Mühendislik Bölümü, Università degli Studi di Palermo (UNIPA), Palermo, İtalya.}}}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Göğse takılan küçük bir hareket sensörü --- doğrusal titreşimleri ölçen sismokardiyografi (SCG) ve göğsün dönme hareketini ölçen jirokardiyografi (GCG) --- yapışkan elektrokardiyografi (ECG) elektrotları olmadan hangi kalp hastalıklarını gerçekten yakalayabilir, hangilerinde ise fiziksel sınırına çarpar? Bu kapsamlı final çalışmasında, literatürde sıkça görülen veri sızıntısı ve hastane karıştırıcısı tuzaklarını tamamen temizleyerek \textbf{{4 bağımsız açık erişimli veri setinde toplam 225 benzersiz deneği (307 kayıt)}} inceledik: (1) \textbf{{CEBSDB}} (20 sağlıklı gönüllü, 60 kayıt + yürüyüş stres testi), (2) \textbf{{VHD-100}} (iki hastaneden 100 gerçek kalp kapak hastası, eksen düzeltmeli 6-eksen SCG+GCG), (3) \textbf{{SCG-RHC}} (73 kalp yetmezliği hastasında invaziv kateter basınçlarıyla 83 kayıt) ve (4) \textbf{{SensSmartTech}} (32 sağlıklı gönüllüde istirahat ve 142.2~bpm egzersiz sonrası sinüs taşikardisi). Tüm çıkarım modellerimiz \textbf{{\%100 ECG'siz}} çalışmış, ECG ve eko/kateter ölçümleri yalnızca hakem etiket olarak kullanılmıştır. Sonuçlarımız incelenen kalp hastalıklarını üç net performans düzeyine ayırmaktadır: \textbf{{Güvenilir Tespit ($\ge 0.85$):}} atım-atım RR/HRV zamanlaması (göğüs sensörlerinde \%96.5--\%100.0 F1) ve \textbf{{aktif düzensiz Aritmi / AFib-benzeri ritim taraması}} (tek hastane \texttt{{CP-only}} AUC = \textbf{{0.961}}, arındırılmış \textbf{{0.984}}, sıfır-eğitimli dış hastane \texttt{{VHD$\rightarrow$SCG-RHC}} \textbf{{0.770}}, 142~bpm egzersiz taşikardisinde \textbf{{\%0.0 yanlış alarm}} ve 0~dB yürüyüşte \textbf{{\%0.8 yanlış alarm}}). \textbf{{Koşullu Ön Sinyal ($0.64$--$0.84$):}} sol ventrikül duvar kalınlaşması ($\ge 12$~mm: \textbf{{0.732}}), sağ ventrikül disfonksiyonu (\texttt{{TAPSE $<$ 17~mm}}: \textbf{{0.710}}), düşük pompa gücü (\texttt{{EF $<$ \%55}}: \textbf{{0.708}}) ve şiddetli hemodinamik aort darlığı (\textbf{{0.650}}). \textbf{{Tek Anlık Kayıttan Yetersiz ($< 0.64$):}} orta derece kapak kaçak/darlıkları (\texttt{{MR}} 0.448, \texttt{{MS}} 0.499, \texttt{{AR}} 0.526, karıştırıcılı \texttt{{AS}} 0.348) ile kalibrasyonsuz tek-anlık kateter basınçları (\texttt{{PCWP}} 0.620, \texttt{{PAM}} 0.628). Çalışmanın sonunda, koşullu ve yetersiz kalan hedeflerin nasıl iyileştirilebileceğine dair somut mühendislik ve klinik eğitim yol haritası (eğitimde eş zamanlı ECG+Eko kullanımı, kişi içi bazal değişim takibi, yaş/cihaz eşleştirilmiş veri ve akustik PCG füzyonu) sunulmaktadır.
\end{{abstract}}

\begin{{IEEEkeywords}}
Sismokardiyografi (SCG), jirokardiyografi (GCG), kinokardiyografi, aritmi taraması, kalp kapak hastalıkları, sağ kalp kateterizasyonu, SensSmartTech, veri sızıntısı, tanı sınırı.
\end{{IEEEkeywords}}

\section{{Giriş ve Sıfırdan Temel Kavramlar}}
Bir kalp atışını iki basit parça gibi düşünebiliriz: \textbf{{ECG (Elektrokardiyografi)}} kalbe ``kasıl!'' emrini veren elektriksel kıvılcımı ölçer. \textbf{{SCG (Sismokardiyografi)}} ise bu emirden saniyenin onda biri kadar sonra göğüs duvarında oluşan minik mekanik sarsıntıyı bir ivmeölçerle hisseder~\cite{{Inan2015,Taebi2019}}. Yanına bir jiroskop eklendiğinde kalbin göğüs duvarına verdiği dönme/burulma hareketi de kaydedilir; buna \textbf{{GCG (Jirokardiyografi)}}, ikisinin birleşimine ise \textbf{{6-eksen Kinokardiyografi (KCG)}} denir~\cite{{Shandhi2019}}.

Son yıllarda yapay zekâ destekli bazı SCG makaleleri aort darlığı (AS) ve kalp kapak hastalıklarında \%95--\%99 gibi çok yüksek doğruluklar bildirdi~\cite{{Romano2024,Singh2025,Pykari2026,Korsgaard2025}}. Ancak bir mühendis ve klinisyen açısından şu soru kritik önem taşır: \textit{{``Bu yüksek skorlar gerçekten kalbin mekanik fiziğinden mi geliyor, yoksa aynı hastanın atımlarını hem eğitime hem teste koymak (veri sızıntısı) ya da iki farklı hastaneyi karıştırmak gibi gizli tuzaklardan mı kaynaklanıyor?''}} Bu makalede, sıfırdan başlayan bir okuyucunun bile her adımı rahatça izleyebileceği sade bir dille, 4 bağımsız veri seti üzerinde tüm deneylerimizi ortaya koyuyor ve ECG olmadan göğüs sensörünün \textbf{{kesin tanı sınırını}} çiziyoruz. Tablo~\ref{{tab:abbr}} makaledeki temel kısaltmaları özetlemektedir.

\begin{{table}}[t]
\centering
\caption{{Makaledeki Temel Kısaltmalar Sözlüğü}}
\label{{tab:abbr}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{ll}}
\toprule
\textbf{{Kısaltma}} & \textbf{{Anlamı (Sade Açıklama)}} \\
\midrule
\textbf{{SCG / GCG}} & Göğüsteki doğrusal (ivmeölçer) / açısal (jiroskop) kalp titreşimi \\
\textbf{{RR / HRV}} & İki kalp atışı arası süre (ms) ve bu sürenin doğal değişkenliği \\
\textbf{{SQI v3}} & 5 kontrollü sinyal kalite kapısı (gürültülü pencereyi otomatik eler) \\
\textbf{{AUC}} & Ayırt etme skoru (0.50 = yazı-tura, 1.00 = kusursuz ayrım) \\
\textbf{{FPR}} & Yanlış pozitif oranı (sağlıklı kişiye yanlışlıkla ``hasta'' deme oranı) \\
\textbf{{AS/MR/TR/AR/MS}} & Aort darlığı, Mitral/Triküspit/Aort yetmezliği, Mitral darlık \\
\textbf{{EF / HFrEF}} & Ejeksiyon fraksiyonu (pompalama yüzdesi) / Düşük EF'li KY \\
\textbf{{TAPSE/LAD/LVIDd}} & Sağ ventrikül hareketi / Sol atriyum çapı / Sol ventrikül çapı \\
\textbf{{PAM / PCWP / CI}} & Kateterle ölçülen akciğer basıncı / dolum basıncı / kalp debisi \\
\bottomrule
\end{{tabular}}}}
\end{{table}}

\section{{Dört Bağımsız Veri Seti ve Yakalanan Kritik Hatalar}}
Tek bir veri setine bağlı kalmamak için \textbf{{toplam 225 benzersiz insanı (307 kayıt)}} kapsayan dört açık erişimli kohortu birleştirdik:
\begin{{enumerate}}
  \item \textbf{{CEBSDB (20 sağlıklı gönüllü, 60 kayıt, 5000~Hz)~\cite{{GarciaGonzalez2013}}:}} Sırtüstü istirahat (\texttt{{b001--b020}}), müzik (\texttt{{m001--m020}}) ve müzik sonrası (\texttt{{p001--p020}}) göğüs SCG kayıtları. Yürüyüş gürültüsü testi için ayrıca PhysioNet'ten 20 gerçek yürüyüş kaydı (\texttt{{s1\_walk--s20\_walk}}, sol işaret parmağı IMU vekili) kullanıldı~\cite{{Mehrgardt2022,Skoric2024}}.
  \item \textbf{{VHD-100 (100 kalp kapak hastası, 256/512~Hz)~\cite{{Yang2021}}:}} İki ayrı hastaneden toplanan 6-eksen Shimmer3 IMU verileri: 70 hasta \texttt{{CP}} (Çin/Columbia, 256~Hz) ve 30 hasta \texttt{{UP}} (ABD, 21'i 256~Hz, 9'u 512~Hz).
  \item \textbf{{SCG-RHC (73 kalp yetmezliği hastası, 83 kayıt, 500~Hz)~\cite{{Shandhi2022}}:}} İnvaziv sağ kalp kateterizasyonu sırasında juguler çentik (üst göğüs) altına takılan 3-eksen yama ile ölçülmüş SCG + gerçek kateter basınçları (\texttt{{PAM}}, \texttt{{PCWP}}, \texttt{{CI}}) ve \texttt{{HFrEF/HFpEF}} etiketleri.
  \item \textbf{{SensSmartTech (32 sağlıklı gönüllü, 64 eşli kayıt, 1000~Hz)~\cite{{Lazovic2025}}:}} Belgrad Vinča Enstitüsü tarafından PhysioNet'te yayımlanan açık veri setidir. 32 sağlıklı kişide göğüste V3--V4 arasına konulan ivmeölçerle hem \textbf{{egzersiz öncesi istirahat}} (medyan 87.8~bpm) hem de \textbf{{egzersiz sonrası hızlı sinüs taşikardisi}} (medyan \textbf{{142.2~bpm}}, 152.3~bpm'e kadar) eş zamanlı ECG ile kaydedilmiştir. Çalışmamızda SensSmartTech, \textit{{``sağlıklı bir insanın kalbi spor sonrası 142~bpm ile hızlı attığında modelimiz bunu yanlışlıkla AFib/aritmi sanıyor mu?''}} sorusunu test eden gerçek dünya stres testidir.
\end{{enumerate}}

\subsection{{Kod Denetiminde Yakalanan 3 Kritik VHD-100 Hatası}}
VHD-100 ham MATLAB dosyalarını satır satır incelediğimizde, daha önceki analizleri bozan üç somut veri hatasını yakalayıp düzelttik: (1) Resmi \texttt{{Mat\_Convert\_CP.m}} dönüştürücüsüne göre \texttt{{CP-01..CP-38}} hastalarında \texttt{{ax, ay, gx, gy}} eksenleri ters işaretliydi; tamamı doğru yöne çevrildi. (2) Önceki metinlerde 30 \texttt{{UP}} hastasının tamamı 512~Hz sanılıyordu; gerçekte \texttt{{UP-01..21}} \textbf{{256~Hz}}, yalnızca \texttt{{UP-22..30}} (9 hasta) \textbf{{512~Hz}}'dir ve bu 9 hastada 5--45~Hz medyan genlik (RMS) \textbf{{2.1 kat sıçramaktadır}} (Tablo~\ref{{tab:hw}}). (3) Her hastada önce Excel'deki işaretli \texttt{{[Start, Start+Duration]}} geçerli penceresi kesildi ve \texttt{{UP-28}}'de eksik olan \texttt{{ECG\_LARA}} yerine \texttt{{ECG\_LLLA}} yedeği kullanıldı. Ayrıca 100/100 hastada okunabilir uzman \texttt{{RR\_int}} dizileri doğrulandı.

\begin{{table}}[t]
\centering
\caption{{VHD-100 Gerçek Örnekleme Hızı ve Donanım Sıçraması}}
\label{{tab:hw}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{Alt Grup}} & \textbf{{Hasta}} & \textbf{{Yaş (Yıl)}} & \textbf{{Med. RMS (5--45 Hz)}} & \textbf{{HF/Card}} \\
\midrule
{rows_hw}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\section{{Kullandığımız Son Yöntemler (Adım Adım)}}
Tüm adımlar \textbf{{\%100 ECG'siz}} çalışır; yani test aşamasında sensör sadece göğüs hareketine bakar:
\begin{{itemize}}
  \item \textbf{{Adım 1 --- Aşama 4 Vuruş Dedektörü (Alt-Örneklem Parabolik + Viterbi DP)~\cite{{Parlato2025,Pustozerov2024}}:}} 5--45~Hz filtreyle nefes kayması silinir, Hilbert enerji zarfıyla kaba atımlar bulunur, kişinin kendi 300~ms kalp atışı şablonu çıkarılıp sinyal boyunca kaydırılır (NCC). Önceki açgözlü yöntem zor hastalarda S1 ve S2 tepeleri arasında zıplarken, yeni \textbf{{Viterbi Dinamik Programlama (DP)}} ritim açısından en tutarlı tek vuruş zincirini seçer ve 3 noktalı parabolle milisaniye-altı hassasiyet verir. Egzersiz taşikardisini kesmemek için üst frekans sınırı 2.6~Hz (156~bpm) yapılmıştır.
  \item \textbf{{Adım 2 --- Tam 6-Eksen Kinokardiyografi (KCG) Özellikleri:}} Doğrusal ivmeölçerin (\texttt{{ax, ay, az}}) yanına jiroskop (\texttt{{gx, gy, gz}}) ve açısal ivme ($d\omega/dt$) eklenerek 600~ms S1+S2 zaman/genlik oranları (Şekil~\ref{{fig:tpl}}), 45--115~Hz yüksek frekanslı üfürüm/türbülans bandı, sistolik/diyastolik dönme-doğrusal kinetik enerji oranları ve 0.15--0.45~Hz göğüs solunumu oranları çıkarıldı.
  \item \textbf{{Adım 3 --- Sıfır Sızıntılı Doğrulama, SelectKBest ve Youden-$J$:}} Aynı hastanın farklı kayıtları asla eğitim ve teste bölünmedi (\texttt{{VHD-100}}'de hasta bazlı, \texttt{{SCG-RHC}}'de hasta kimliği \texttt{{TRMxxx}} gruplu İç İçe 5-Katlı Çapraz Doğrulama). Aşırı özellik şişmesini önlemek için eğitim katında \texttt{{SelectKBest}}, dengesiz hastalıklarda sabit 0.50 eşik körlüğünü kırmak için yine yalnızca eğitim katından \textbf{{Youden-$J$}} eşiği ayarlandı.
  \item \textbf{{Adım 4 --- 5 Kontrollü SQI v3 Güvenlik Kapısı:}} Her 10 saniyelik pencere 5 kuraldan geçirilir (en az 5 atım, medyan NCC $\ge 0.84$ ve $p_{{25}} \ge 0.68$, düşük hareket oranı $\le 1.85$, $\mathrm{{CV}}_{{\mathrm{{RR}}}} \le 0.25$, ardışık geçerli RR $\ge \%75$). Kalitesiz pencereye tahmin üretmek yerine sistem \textbf{{``ölçüm gürültülü, bekle'' (red/abstention)}} der.
\end{{itemize}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig_s1_s2_template_as_vs_nonas.png}}
\caption{{100 VHD hastasında ECG kullanmadan çıkarılan 600~ms S1+S2 ortalama kalp atışı şablonları (sol: Aort Darlığı olanlar vs. olmayanlar; sağ: Düşük EF vs. Normal EF). \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Yatay eksen bir kalp atışının milisaniye cinsinden zamanını, dikey eksen ise göğüs duvarındaki sarsıntı şiddetini gösterir. Mavi taralı bölge kalbin kanı pompalarken kapağını açtığı ilk sarsıntıyı (S1), sarı taralı bölge ise pompalama bitip kapağın kapandığı ikinci sarsıntıyı (S2) temsil eder. Kırmızı ve mavi eğrilerin S1--S2 aralığında hafifçe ayrışması, kalp mekaniğinin hastalıkla değiştiğini gösterir; ancak gölgeli hata bantlarının üst üste binmesi tek başına şekle bakarak her hastayı kusursuz ayırmanın neden zor olduğunu da açıkça ortaya koyar.}}
\label{{fig:tpl}}
\end{{figure*}}

\section{{Tüm Deneyler ve Hastalık Hastalık Sonuçlar}}

\subsection{{Sütun 1: 4 Kohortta (225 Denek) ECG'siz Vuruş Başarısı}}
Öncelikle Aşama 4 dedektörümüzün 4 farklı kohortta kalp atışlarını ECG'siz ne kadar doğru bulduğunu ölçtük (Tablo~\ref{{tab:fc}}, Şekil~\ref{{fig:fc}}). Göğüs ortası sensörlerde istirahatte \textbf{{\%100.0 F1}} (2.08--2.27~ms), 142~bpm egzersiz taşikardisinde \textbf{{\%99.3 F1}} (7.12~ms) ve 100 kapak hastasında \textbf{{\%96.5 F1}} (10.74~ms) elde edildi. Aktif kateterizasyon laboratuvarında üst göğse takılan \texttt{{SCG-RHC}} yamasında ise F1 dürüstçe \textbf{{\%80.0}} (29.06~ms) oldu.

\begin{{table}}[t]
\centering
\caption{{4 Bağımsız Kohortta ECG'siz Aşama 4 Vuruş Doğrulaması}}
\label{{tab:fc}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrr}}
\toprule
\textbf{{Kohort}} & \textbf{{$n$}} & \textbf{{$f_s$}} & \textbf{{$\mathrm{{F1}}_{{150}}$}} & \textbf{{MAE}} & \textbf{{$r$}} & \textbf{{SDNN}} \\
\midrule
{rows_fc}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig1_four_cohort_step4_validation.png}}
\caption{{Dört bağımsız kohortta (307 kayıt, 225 denek) Aşama 4 dedektörünün vuruş yakalama başarısı (sol, yüksek daha iyi) ve medyan RR zamanlama hatası (sağ, düşük daha iyi). \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Soldaki çubuklar algoritmanın gerçek ECG kalp atışlarının yüzde kaçını doğru yakaladığını, sağdaki çubuklar ise atışlar arası sürede kaç milisaniye yanıldığını gösterir. Sağlıklı istirahat (CEBSDB ve SensSmartTech) neredeyse \%100 kusursuzdur ($\approx 2$~ms hata). Kalp hızı egzersizle 142~bpm'e fırladığında bile (turuncu çubuk) vuruşların \%99.3'ü yakalanır. Mor çubuk (SCG-RHC) ise ameliyathane/kateter ortamında ve üst göğüs yerleşiminde gürültünün hatayı 29~ms'ye çıkardığını dürüstçe gösterir.}}
\label{{fig:fc}}
\end{{figure*}}

\subsection{{Sütun 2: Sızıntı Merdiveni ve Hastalık Hastalık VHD-100 Sonuçları}}
Literatürdeki \%97--\%99 kapak başarısı iddialarının nereden geldiğini kanıtlamak için VHD-100'deki 13 klinik hedefi \textbf{{4 ayrı rejimde}} test ettik (Tablo~\ref{{tab:fr}}, Şekil~\ref{{fig:hw}}--\ref{{fig:kcg}}): \textbf{{Rejim A}} aynı hastanın atımlarını rastgele böler (vuruş sızıntısı); \textbf{{Rejim B}} hastaları ayırır ama iki hastaneyi (\texttt{{CP+UP}}) karıştırır; \textbf{{Rejim C}} her eğitim katında hastane alt grubu ve yaş etkisini matematiksel olarak arındırır; \textbf{{Rejim D}} ise yalnızca tek hastane (\texttt{{CP-only}}, 70 hasta) içinde sıfır cihaz/hastane kaymasıyla ölçüm yapar.

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig_hardware_and_center_audit_v3.png}}
\caption{{VHD-100'deki gizli donanım/hastane karıştırıcısı --- sol: yalnızca UP-22..30 (512~Hz) hastalarında görülen 2.1 kat RMS sıçraması; sağ: tek hastane CP-only içinde gerçek AUC skorları. \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Soldaki kırmızı çubuk, 512~Hz ile kaydedilen 9 ABD hastasının sinyal şiddetinin diğer tüm hastalardan iki kat yüksek olduğunu gösterir. Üstelik ABD hastalarının tamamı (30/30) yaşlı Aort Darlığı hastasıdır ($\approx 83$ yaş). Yapay zekâ iki hastaneyi karıştırınca hastalığı değil, bu sinyal şiddeti ve yaş farkını ezberler (hastane ayırt etme AUC = 0.992). Sağdaki yatay çubuklar tek hastaneye (CP) indiğimizde gerçeği gösterir: yalnızca Aritmi (yeşil, 0.955) dimdik ayakta kalırken, Aort Darlığı (kırmızı) yazı-tura seviyesine iner.}}
\label{{fig:hw}}
\end{{figure*}}

\begin{{table*}}[t]
\centering
\caption{{VHD-100 Üzerinde 4 Rejimli Sızıntı/Karıştırıcı Denetimi ve 6-Eksen Kinokardiyografi (13 Hedef, \%100 ECG'siz)}}
\label{{tab:fr}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
\textbf{{Klinik Hedef / Hastalık}} & \textbf{{Poz./$n$}} & \textbf{{Rej. A (Vuruş Sız.)}} & \textbf{{Rej. B (v3 Toplu)}} & \textbf{{Rej. B (v4 KCG)}} & \textbf{{Rej. C (Arındırılmış)}} & \textbf{{Rej. D (CP-Only)}} \\
\midrule
{rows_fr}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig2_three_tier_leakage_staircase.png}}
\caption{{Literatürdeki $>\%95$ Aort Darlığı balonunu açıklayan 4 rejimli sızıntı ve karıştırıcı merdiveni (Kırmızı: Vuruş sızıntısı $\rightarrow$ Turuncu: Toplu CP+UP $\rightarrow$ Mavi: Arındırılmış $\rightarrow$ Yeşil: Tek Hastane CP-Only). \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Her hastalık için yan yana 4 çubuk vardır. En soldaki kırmızı çubukların tamamının 0.97--0.99 olması çok öğreticidir: eğer bir hastanın kalp atışlarını rastgele eğitim ve teste bölerseniz, yapay zekâ hastanın göğüs kafesini parmak izi gibi tanır ve her hastalıkta \%98 alır. \texttt{{AS}} grubunda kırmızı (0.97) $\rightarrow$ turuncu (0.85) $\rightarrow$ yeşil (0.35) merdiveni gerçeği gösterir. Buna karşılık en soldaki Aritmi grubunda dört çubuğun dördü de (0.98--0.96) zirvede kalır; yani başarısı hile değil, tamamen gerçektir.}}
\label{{fig:stair}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig3_kinocardiography_gcg_lvh_and_vhd.png}}
\caption{{13 VHD-100 hedefinde v3 başlangıç (gri nokta) ile tam 6-eksen Kinokardiyografi (yeşil nokta ve \%95 güven aralığı) karşılaştırması. \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Yatay eksen ayırt etme gücünü (AUC), dikey kesikli kırmızı çizgi ise 0.50 yazı-tura sınırını gösterir. Bir hedefin yeşil yatay çubuğu (güven aralığı) kırmızı çizgiyi kesiyorsa o sonuç istatistiksel olarak güvenilir değildir (alt sıralardaki MultiValve, MS, MR gibi). En üstteki Aritmi, Şiddetli AS ve CAD hedeflerinde ise yeşil çubuklar 0.50'nin çok sağındadır; ancak AS ve CAD'de hastane/yaş farkı olduğu için mutlaka Tablo~\ref{{tab:fr}}'teki \texttt{{CP-only}} sütunuyla birlikte okunmalıdır.}}
\label{{fig:kcg}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig_youden_and_new_targets_v3.png}}
\caption{{Sabit 0.50 karar eşiği (gri) ile kat içi Youden-$J$ eşik kalibrasyonunun (mavi/yeşil) duyarlılık ve dengeli doğruluk üzerindeki etkisi. \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Pozitif hasta sayısı az olduğunda (örneğin Düşük EF sadece 32/100 hasta), standart 0.50 eşiği hastaların çoğunu kaçırır (Düşük EF duyarlılığı sadece \%28.1'di). Yalnızca eğitim verisinden hesaplanan Youden-$J$ eşiği kullanıldığında Düşük EF'de hasta yakalama oranı iki katına (\%56.2'ye), Aort Darlığı'nda ise \%51.3'ten \%74.4'e çıkar.}}
\label{{fig:youden}}
\end{{figure*}}

\subsubsection{{Hastalık Hastalık Özet Değerlendirme (16 Hedef)}}
\begin{{itemize}}
  \item \textbf{{Aktif Aritmi / AFib-benzeri Ritim (43/100):}} En sağlam hedef. \texttt{{CP-only = 0.961}}, arındırılmış \texttt{{0.984}}, dış merkez \texttt{{CP$\rightarrow$UP = 0.949}}.
  \item \textbf{{LV Duvar Kalınlaşması $\ge 12$~mm (38/100):}} Tek hastane \texttt{{CP-only = 0.732}}, arındırılmış \texttt{{0.654}}. Kalınlaşan kas duvarı göğüste gerçek mekanik iz bırakır.
  \item \textbf{{Sağ Ventrikül Disfonksiyonu (\texttt{{TAPSE $<$ 17~mm}}, 9/65 CP):}} 6-eksen jiroskop eklenince \texttt{{CP-only}} 0.651'den \textbf{{0.710}}'a yükseldi.
  \item \textbf{{Düşük Pompa Gücü (\texttt{{EF $<$ \%55}}, 32/100):}} \texttt{{CP-only = 0.708}}, dış \texttt{{CP$\rightarrow$UP = 0.727}}; fakat farklı sensöre geçince yanlış alarm yüksek.
  \item \textbf{{Şiddetli Hemodinamik AS (\texttt{{MG $\ge$ 40 / AVA $\le$ 1}}):}} Arındırılmış \textbf{{0.871}}, \texttt{{CP-only = 0.650}}; sürekli kapak gradyanıyla korelasyon $|\rho| = 0.471$.
  \item \textbf{{Orta ve Üstü AS (39/100):}} Toplu skoru \texttt{{0.850}} görünse de \texttt{{CP-only = 0.348}}'e çöker (ağır hastane/yaş karıştırıcısı).
  \item \textbf{{Triküspit Yetmezliği (TR, 40/100) ve Sol Atriyum Büyümesi (\texttt{{LAD $\ge$ 45}}, 48/70):}} \texttt{{CP-only = 0.639}} ve \texttt{{0.623}} (sınır altı zayıf sinyal).
  \item \textbf{{Aort Yetmezliği (AR), Mitral Darlık (MS), Mitral Yetmezlik (MR), LV Genişlemesi (\texttt{{LVIDd $\ge$ 55}}), Çoklu Kapak ve BSA İndeksli \texttt{{ASE LVH}}:}} Tek hastane skorları \textbf{{0.448--0.558}} aralığında kalmıştır; tek göğüs sensörüyle ayrılamamaktadır.
  \item \textbf{{Koroner Arter Öyküsü (CAD, 27/100):}} Arındırılmış skor \texttt{{0.882}} olsa da \texttt{{CP}}'de sadece 4/70 hasta olduğu için tek hastane testi yapılamamış, \texttt{{CP$\rightarrow$UP}} aktarımı \textbf{{0.342--0.472}} ile başarısız olmuştur.
\end{{itemize}}

\subsection{{Sütun 3: Dış Kalp Yetmezliği Kohortu (SCG-RHC)}}
Algoritmalarımızı hiç görmedikleri ikinci bir hastane ve farklı göğüs bölgesinde (73 kalp yetmezliği hastası, 83 kateter kaydı) sınadık (Tablo~\ref{{tab:rhc}}, Şekil~\ref{{fig:rhc}})~\cite{{Shandhi2022,Agam2026}}. Yalnızca VHD-100 üzerinde eğitilen aritmi modeli, hiç yeniden eğitilmeden (\textbf{{sıfır-eğitim}}) \texttt{{SCG-RHC}}'de aktif aritmiyi \textbf{{AUC = 0.770}} ile yakaladı (kohort içi hasta-gruplu CV: \textbf{{0.798}}). Buna karşılık kayıt anında normal ritimde olan hastaların geçmiş dosya AF öyküsü \textbf{{0.520}} çıktı; çünkü SCG geçmiş dosyayı değil, o anki ritmi görür. Tek bir kalibrasyonsuz kayıttan kateter basınçlarını (\texttt{{PAM $\ge$ 25}}: \textbf{{0.628}}, \texttt{{PCWP $\ge$ 18}}: \textbf{{0.620}}, \texttt{{CI $<$ 2.2}}: \textbf{{0.510}}) ve \texttt{{HFrEF vs. HFpEF}} ayrımını (\textbf{{0.591--0.613}}) tahmin etmek ise yetersiz kaldı. Bu sonuç Shandhi vd.'nin~\cite{{Shandhi2022}} fiziksel kuralını ve güncel kalp yetmezliği SCG fizibilite çalışmalarını~\cite{{Agam2026}} doğrular: SCG hastalar arası mutlak basıncı değil, \textit{{aynı hastanın zaman içindeki basınç değişimini ($\Delta\mathrm{{PCWP}}$)}} ölçer.

\begin{{table}}[t]
\centering
\caption{{Dış SCG-RHC Kohortu Doğrulama Sonuçları (83 Kayıt / 73 Hasta)}}
\label{{tab:rhc}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{llrr}}
\toprule
\textbf{{Test Modu}} & \textbf{{Klinik Hedef}} & \textbf{{Poz./$n$}} & \textbf{{ROC-AUC [\%95 GA]}} \\
\midrule
{rows_rhc}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig4_scg_rhc_external_hf_hemodynamics.png}}
\caption{{Bağımsız dış kalp yetmezliği kohortu (SCG-RHC) --- sol: VHD-100'den hiç yeniden eğitmeden sıfır-eğitimli aktarım ROC eğrileri; sağ: hasta-gruplu 5-katlı CV ile invaziv kateter basınçları. \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Solda mavi eğrinin sol üst köşeye yaklaşması, bir hastanede eğitilen Aritmi modelinin başka bir hastanede farklı sensör takan kalp yetmezliği hastalarında bile çalıştığını (AUC = 0.770) gösterir. Sağdaki çubuklarda ise yalnızca aktif Aritmi (turuncu, 0.798) güçlüdür; kırmızı çubuklar (invaziv basınçlar PAM, PCWP, düşük kalp debisi CI ve geçmiş AF öyküsü) tek bir kalibrasyonsuz kayıttan güvenilir eşik okunamadığını gösterir.}}
\label{{fig:rhc}}
\end{{figure*}}

\subsection{{Sütun 4: Egzersiz Taşikardisi ve Yürüyüş Yanlış Alarm Testi}}
Sağlıklı bir insan koşup nabzı 142~bpm'e çıktığında (\texttt{{SensSmartTech}}) veya yürürken (\texttt{{CEBSDB 0~dB}}) modellerimizin yanlış alarm verip vermediğini ölçtük (Tablo~\ref{{tab:sp}}, Şekil~\ref{{fig:sp}}). \textbf{{Aritmi / AFib}} taraması 5 kontrollü \texttt{{SQI v3}} kapısıyla \texttt{{SensSmartTech}} istirahatte \textbf{{\%0.0}}, 142~bpm egzersiz taşikardisinde \textbf{{\%0.0}} ve 0~dB yürüyüşte yalnızca \textbf{{\%0.8}} yanlış alarm verdi. Oysa dalga şekline dayalı \texttt{{Düşük EF}} (\%68.8) ve \texttt{{AS}} (\%54.2) modelleri farklı sensörde istirahatte bile yüksek yanlış alarm üretti.

\begin{{table}}[t]
\centering
\caption{{Egzersiz Taşikardisi ve Yürüyüşte Yanlış Pozitif Oranı (FPR)}}
\label{{tab:sp}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{llrrr}}
\toprule
\textbf{{Model}} & \textbf{{Koşul}} & \textbf{{Kapısız}} & \textbf{{SQI v3}} & \textbf{{Red}} \\
\midrule
{rows_sp}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig5_tachycardia_and_walking_specificity.png}}
\caption{{Gerçek dünya yanlış alarm testi --- egzersiz sonrası 142~bpm sinüs taşikardisi (SensSmartTech) ve 0~dB yürüyüşte (CEBSDB) SQI v3 kapısının etkin yanlış pozitif oranları. \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Bu grafikte çubuklar ne kadar kısa ise sistem o kadar güvenilirdir (yanlış alarm azdır). Yeşil çubuklar (Aritmi / AFib) neredeyse görünmeyecek kadar sıfıra yapışıktır: sağlıklı kişi spor yapıp nabzı 142~bpm'e çıksa da (\%0.0), yürüse de (\%0.8) sistem yanlışlıkla ``aritmi var'' demez. Buna karşılık turuncu (Düşük EF) ve kırmızı (AS) çubukların istirahatte bile \%54--\%69'a çıkması, bu modellerin cihaz değişimine dayanıklı olmadığını kanıtlar.}}
\label{{fig:sp}}
\end{{figure*}}

\section{{Kesinleşenler ve Kesinleşemeyenler: Tanı Sınırı ve Fiziksel Nedenleri}}
Dört kohort ve 225 denekten çıkan kesin tanı sınırı Tablo~\ref{{tab:bd}} ve Şekil~\ref{{fig:bd}}'de özetlenmiştir.

\begin{{table*}}[t]
\centering
\caption{{4 Kohort / 225 Denek İçin ECG'siz SCG/GCG Kesin Tanı Sınırı Haritası (16 Klinik Hedef)}}
\label{{tab:bd}}
\begin{{tabular}}{{llrl}}
\toprule
\textbf{{Klinik Durum / Hastalık}} & \textbf{{Dürüst Değerlendirme Metriği}} & \textbf{{Skor}} & \textbf{{Değerlendirme Sonucu}} \\
\midrule
{rows_bd}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig9_diagnostic_boundary_TR.png}}
\caption{{16 klinik hedef ve 225 benzersiz denekte \%100 ECG'siz göğüs mekanokardiyografisi için kesin tanı sınırı haritası (Yeşil: Güvenilir Tespit $\ge 0.85$; Turuncu: Koşullu Ön Sinyal $0.64$--$0.84$; Kırmızı: Tek Kayıttan Yetersiz $< 0.64$). \textbf{{Bu Grafik Ne Anlatıyor? (Sıfırdan Anlatım):}} Makalenin tüm özetini tek bakışta veren sonuç haritasıdır. En üstteki iki yeşil çubuk (Atım/HRV zamanlaması ve Aktif Aritmi/AFib) 0.85 yeşil kesikli çizgiyi rahatça geçerek ECG'siz güvenle tespit edilebilen alanı gösterir. Ortadaki dört turuncu çubuk (Duvar kalınlaşması, TAPSE, Düşük EF, Şiddetli AS) gerçek fiziksel sinyal taşıyan ancak klinik tanı için ek geliştirmeye ihtiyaç duyan koşullu gruptur. Alttaki kırmızı çubuklar ise tek bir kalibrasyonsuz göğüs sensörü kaydıyla güvenilir tanı konulamayan durumları gösterir.}}
\label{{fig:bd}}
\end{{figure*}}

\subsection{{Bu Sonuçların Fiziksel Nedenleri}}
\textbf{{1) Ritim ve Aritmi neden kesin çalıştı?}} Çünkü kalp atışları arasındaki süre (RR) \textit{{milisaniye}} birimindedir ve oranları boyutsuzdur. Sensörün markası, kazancı, kişinin kilosu ya da göğüs yağ dokusu değişse bile iki atış arasındaki zaman aralığı bozulmaz. Bu yüzden model bir hastaneden diğerine, istirahatten 142~bpm egzersiz taşikardisine sorunsuz taşınır.

\textbf{{2) Yapısal hastalıklar neden koşullu veya yetersiz kaldı?}} Kapak kaçakları (MR, AR, TR), darlıklar (AS, MS) ve intrakardiyak basınçlar (PCWP, PAM) zamanlamadan çok \textit{{dalga şekline ve titreşim genliğine}} yansır. Göğüs kafesi anatomisi, vücut kitle indeksi (BMI), sensörün 2~cm yukarı/aşağı yapışması ve cihazın örnekleme/kazanç farkı (\texttt{{UP\_512}}'deki $2.1\times$ sıçrama gibi) bu dalga şeklini hastalıktan daha fazla değiştirir. Dolayısıyla kalibrasyonsuz tek bir kayıttan farklı insanları kıyaslamak fiziksel olarak tavan yapar.

\section{{Diğer Sonuçların Daha İyi Çıkması İçin Neler Yapılmalı?}}
Koşullu ve tek kayıttan yetersiz kalan hedeflerin (\texttt{{EF}}, \texttt{{LVH/Duvar}}, \texttt{{TAPSE}}, \texttt{{AS}}, \texttt{{PCWP}}) kalibrasyonsuz tek bir SCG kaydıyla güvenilir tanısı bugün mümkün değildir. Bu hedeflerde performansı yükseltmek için \textbf{{4 somut adım}} gereklidir:
\begin{{enumerate}}
  \item \textbf{{Eğitim ve İlk Kalibrasyon Aşamasında Eş Zamanlı ECG + Ekokardiyografi / Kateter Referansı:}} Günlük giyilebilir kullanımda cihaz \%100 ECG'siz kalmaya devam eder; ancak yapay zekâ modellerinin \textit{{eğitim}} ve hastaya özel \textit{{başlangıç kalibrasyonu}} sırasında mutlaka eş zamanlı ECG (elektromekanik ön-ejeksiyon süresi PEP ve kesin R-tepeleri için) ile ekokardiyografi/kateter etiketleriyle eğitilmesi şarttır.
  \item \textbf{{Tek Anlık Ölçüm Yerine Kişi İçi Bazal Takip ($\Delta$-Takibi):}} Farklı göğüs kalınlıklarına sahip iki insanı tek kayıttan kıyaslamak yerine, her hastanın kendi sağlıklı/stabil istirahat SCG+GCG şablonu kaydedilmeli ve haftalar içindeki \textit{{kişi içi sapmalar}} ($\Delta\mathrm{{PCWP}}$, $\Delta\mathrm{{LVET}}$, $\Delta\mathrm{{S2/S1}}$) izlenmelidir~\cite{{Shandhi2022}}.
  \item \textbf{{Çok Merkezli, Yaş- ve Cihaz-Eşleştirilmiş Dengeli Kohortlar:}} VHD-100'de olduğu gibi bir hastaneye tüm yaşlı AS hastalarını, diğerine genç mitral hastalarını toplamak yerine; aynı sensör, aynı örnekleme hızı ve yaş-eşleştirilmiş kontrol gruplarıyla en az 300--500 hastalık veri setleri oluşturulmalıdır (Pykäri vd.~\cite{{Pykari2026}} şiddetli AS için bu yöntemi kullanmıştır).
  \item \textbf{{Donanım Füzyonu (6-Eksen SCG+GCG + Akustik PCG + Çok Noktalı Yerleşim):}} Kapak üfürümlerinin enerjisi 50--500~Hz bandındadır; 256~Hz ivmeölçer Nyquist sınırı nedeniyle bunun üstünü göremez. 6-eksen IMU'ya yüksek frekanslı bir mikrofon/PCG kanalı ve göğüste 2--3 standart anatomik nokta (Romano vd.~\cite{{Romano2024}}) eklemek yapısal kapak ayrımını doğrudan güçlendirecektir.
\end{{enumerate}}

\section{{Sonuç}}
Dört bağımsız kohortta (225 benzersiz denek, 307 kayıt) yürüttüğümüz bu denetim, ECG'siz göğüs mekanokardiyografisinin gerçek sınırını netleştirdi: \textbf{{atım-atım HRV takibi ve aktif Aritmi/AFib taraması}} farklı cihazlarda, egzersiz taşikardisinde (\%0.0 FPR) ve yürüyüşte (\%0.8 FPR) bugünden güvenle çalışmaktadır. \textbf{{Duvar kalınlaşması ($\ge 12$~mm), sağ ventrikül (\texttt{{TAPSE}}), düşük \texttt{{EF}} ve şiddetli \texttt{{AS}}}} aynı cihaz içinde umut verici ön mekanik izler taşımaktadır. Buna karşılık \textbf{{izole orta kapak hastalıkları (\texttt{{MR}}, \texttt{{MS}}, \texttt{{AR}}, orta \texttt{{AS}}) ve tek-anlık kateter basınçları}} için ekokardiyografi, eğitimde eş zamanlı ECG/eko kalibrasyonu ve kişi içi bazal takip zorunludur.

\bibliographystyle{{IEEEtran}}
\bibliography{{references}}
\end{{document}}
"""

    (out_dir / "main.tex").write_text(tex, encoding="utf-8")
    (out_dir / "references.bib").write_text(REFERENCES_BIB, encoding="utf-8")

    zip_path = HERE / "overleaf_makale2_final_TR.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out_dir).as_posix())
    print(f"OVERLEAF TR ZIP BUILT: {zip_path.name} ({zip_path.stat().st_size:,} bytes)")


def build_overleaf_en(fc_rows, hw_rows, fr_rows, rhc_rows, sp_rows, bd_rows):
    out_dir = HERE / "overleaf_final_EN"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for _, name in BASE_FIGURES:
        shutil.copy2(FIG_OUT / name, fig_dir / name)
    shutil.copy2(FIG_OUT / "fig9_diagnostic_boundary_EN.png", fig_dir / "fig9_diagnostic_boundary_EN.png")

    rows_fc = "\n".join(
        f"{tex_esc(r['cohort'])} & {r['n']} & {r['fs_hz']} & "
        f"\\textbf{{{float(r['med_f1_150']):.1f}\\%}} & {float(r['med_mae_ms']):.2f} ms & "
        f"{float(r['med_r']):.3f} & {float(r['med_sdnn_err']):.1f}\\% \\\\"
        for r in fc_rows
    )

    rows_hw = "\n".join(
        f"\\texttt{{{tex_esc(h['subgroup'])}}} & {h['n']} & {h['age_mean']} $\\pm$ {h['age_sd']} & "
        f"\\textbf{{{float(h['rms_5_45_median']):.4f}}} & {float(h['hf_over_card_median']):.3f} \\\\"
        for h in hw_rows
    )

    fr_en_names = {
        "Arrhythmia": "Active Arrhythmia / AFib-like",
        "ASE_LVH": "ASE LVH (BMI/BSA Indexed)",
        "Reduced_EF": "Reduced EF (< 55%)",
        "CAD": "Coronary Artery Disease (CAD)",
        "TR": "Tricuspid Regurgitation (TR)",
        "AR": "Aortic Regurgitation (AR)",
        "AS": "Moderate+ Aortic Stenosis (AS)",
        "Severe_AS": "Severe Hemodynamic AS",
        "Wall>=12": "Wall Thickening (>= 12 mm)",
        "MultiValve": "Multi-Valve Disease (>= 2)",
        "LVIDd>=55": "LV Dilatation (LVIDd >= 55 mm)",
        "MR": "Mitral Regurgitation (MR)",
        "MS": "Mitral Stenosis (MS)",
    }
    rows_fr = []
    for r in fr_rows:
        cp_v = f"{float(r['regD_cp_only_auc']):.3f}" if r["regD_cp_only_auc"] not in ("", "nan", "NaN") else "---"
        nm = tex_esc(fr_en_names.get(r["short"], r["short"]))
        if r["short"] in ("Arrhythmia", "Wall>=12", "Reduced_EF", "Severe_AS", "AS"):
            nm = f"\\textbf{{{nm}}}"
        rows_fr.append(
            f"{nm} & {r['pos']}/{r['n']} & {float(r['regA_beat_leak_auc']):.3f} & "
            f"{float(r['regB_v3_pooled_auc']):.3f} & {float(r['regB_v4_kcg_pooled_auc']):.3f} & "
            f"{float(r['regC_deconf_auc']):.3f} & \\textbf{{{cp_v}}} \\\\"
        )
    rows_fr = "\n".join(rows_fr)

    rows_rhc = "\n".join(
        f"{'Zero-Shot (VHD$\\rightarrow$RHC)' if 'Zero-Shot' in r['mode'] else 'RHC Patient-Grouped CV'} & "
        f"{tex_esc(r['target'])} & {r['pos']}/{r['n']} & "
        f"\\textbf{{{float(r['auc']):.3f}}} [{float(r['ci_lo']):.2f}--{float(r['ci_hi']):.2f}] \\\\"
        for r in rhc_rows
    )

    rows_sp = "\n".join(
        f"{tex_esc(r['model'])} & {tex_esc(r['condition'])} & "
        f"{float(r['ungated_fpr_pct']):.1f}\\% & \\textbf{{{float(r['sqi_v3_eff_fpr_pct']):.1f}\\%}} & "
        f"{float(r['sqi_v3_abstain_pct']):.1f}\\% \\\\"
        for r in sp_rows
    )

    rows_bd = []
    for r in bd_rows:
        v = float(r["best_honest_auc_or_f1"])
        if v >= 0.85:
            status = r"\textbf{Validated Detection}"
        elif v >= 0.64:
            status = r"\textit{Preliminary Signal}"
        else:
            status = "Single-Snapshot Insufficient"
        rows_bd.append(f"{tex_esc(r['condition'])} & {tex_esc(r['metric'])} & \\textbf{{{v:.3f}}} & {status} \\\\")
    rows_bd = "\n".join(rows_bd)

    tex = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{cite}}
\usepackage{{url}}

\title{{Which Heart Diseases Can a Chest Accelerometer and Gyroscope Detect Without ECG? A 4-Cohort (225-Subject) Audit, Definitive Diagnostic Boundary, and Engineering Roadmap}}

\author{{Mustafa~Ya\u{{g}}c\i%
\thanks{{M. Ya\u{{g}}c\i\ is with the Department of Engineering, Universit\`a degli Studi di Palermo (UNIPA), Palermo, Italy.}}}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Which cardiac diseases can a small chest-mounted motion sensor --- combining linear seismocardiography (SCG) and rotational gyrocardiography (GCG) --- reliably detect without adhesive electrocardiography (ECG) electrodes, and where does it hit a fundamental physical ceiling? In this comprehensive study, we eliminate beat-level data leakage and cross-hospital hardware confounding across \textbf{{4 independent open-access cohorts totaling 225 unique subjects (307 recordings)}}: (1) \textbf{{CEBSDB}} (20 healthy volunteers, 60 recordings + real walking stress test), (2) \textbf{{VHD-100}} (100 valvular heart disease patients from two hospitals, axis-corrected 6-axis SCG+GCG), (3) \textbf{{SCG-RHC}} (73 heart failure patients undergoing invasive right-heart catheterization, 83 recordings), and (4) \textbf{{SensSmartTech}} (32 healthy subjects recorded at rest and during 142.2~bpm post-exercise sinus tachycardia). All inference pipelines operate \textbf{{100\% ECG-free}}, using ECG, echocardiography, and catheterization strictly as ground-truth labels. Our results separate cardiac targets into three clear performance tiers: \textbf{{Validated Detection ($\ge 0.85$):}} beat-to-beat RR/HRV timing (96.5\%--100.0\% F1 on mid-chest sensors) and \textbf{{active irregular Arrhythmia / AFib-like rhythm screening}} (single-hospital \texttt{{CP-only}} AUC = \textbf{{0.961}}, deconfounded \textbf{{0.984}}, zero-shot external \texttt{{VHD$\rightarrow$SCG-RHC}} \textbf{{0.770}}, \textbf{{0.0\% false alarms}} during 142~bpm exercise tachycardia, and \textbf{{0.8\% false alarms}} during 0~dB walking). \textbf{{Preliminary Signal ($0.64$--$0.84$):}} left-ventricular wall thickening ($\ge 12$~mm: \textbf{{0.732}}), right-ventricular dysfunction (\texttt{{TAPSE $<$ 17~mm}}: \textbf{{0.710}}), reduced ejection fraction (\texttt{{EF $<$ 55\%}}: \textbf{{0.708}}), and severe hemodynamic aortic stenosis (\textbf{{0.650}}). \textbf{{Single-Snapshot Insufficient ($< 0.64$):}} moderate valvular regurgitations/stenoses (\texttt{{MR}} 0.448, \texttt{{MS}} 0.499, \texttt{{AR}} 0.526, center-confounded \texttt{{AS}} 0.348) and uncalibrated cross-patient catheter pressures (\texttt{{PCWP}} 0.620, \texttt{{PAM}} 0.628). Finally, we present a concrete four-step roadmap explaining how the remaining targets can be improved via simultaneous ECG and echocardiography during model training and initial calibration, within-subject baseline ($\Delta$) tracking, age/device-matched cohorts, and acoustic PCG fusion.
\end{{abstract}}

\begin{{IEEEkeywords}}
Seismocardiography (SCG), gyrocardiography (GCG), kinocardiography, arrhythmia screening, valvular heart disease, right-heart catheterization, SensSmartTech, data leakage, diagnostic boundary.
\end{{IEEEkeywords}}

\section{{Introduction and Plain-Language Foundations}}
Every heartbeat consists of two coupled physical events: \textbf{{ECG (Electrocardiography)}} measures the electrical spark that tells the heart muscle to contract, whereas \textbf{{SCG (Seismocardiography)}} uses a tiny chest accelerometer to feel the subtle mechanical vibration arriving roughly a tenth of a second later~\cite{{Inan2015,Taebi2019}}. Adding a gyroscope captures the rotational twisting motion of the chest wall --- known as \textbf{{GCG (Gyrocardiography)}} --- and combining all six axes forms \textbf{{6-axis Kinocardiography (KCG)}}~\cite{{Shandhi2019}}.

Several recent machine-learning SCG studies have reported 95\%--99\% accuracy for aortic stenosis (AS) and valvular heart disease~\cite{{Romano2024,Singh2025,Pykari2026,Korsgaard2025}}. For engineers and clinicians, however, one question is paramount: \textit{{``Do those headline scores reflect true cardiac mechanics, or hidden artifacts such as splitting the same patient's heartbeats across train and test sets (data leakage) or mixing two hospitals with different sensors and age distributions?''}} Written in clear, accessible language so even a first-time reader can follow every experiment, this paper audits 4 independent cohorts (225 subjects) and establishes the \textbf{{honest ECG-free diagnostic boundary}} of chest mechanocardiography. Table~\ref{{tab:abbr}} summarizes the key abbreviations used throughout the paper.

\begin{{table}}[t]
\centering
\caption{{Plain-Language Glossary of Key Abbreviations}}
\label{{tab:abbr}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{ll}}
\toprule
\textbf{{Term}} & \textbf{{Plain-Language Meaning}} \\
\midrule
\textbf{{SCG / GCG}} & Linear (accelerometer) / rotational (gyroscope) chest heart vibration \\
\textbf{{RR / HRV}} & Time between consecutive heartbeats (ms) and its natural variability \\
\textbf{{SQI v3}} & 5-check signal quality gate (automatically abstains on noisy windows) \\
\textbf{{AUC}} & Discrimination score (0.50 = coin flip, 1.00 = perfect separation) \\
\textbf{{FPR}} & False-positive rate (healthy subject mistakenly flagged as diseased) \\
\textbf{{AS/MR/TR/AR/MS}} & Aortic stenosis, Mitral/Tricuspid/Aortic regurgitation, Mitral stenosis \\
\textbf{{EF / HFrEF}} & Ejection fraction (pumping percentage) / Heart failure with reduced EF \\
\textbf{{TAPSE/LAD/LVIDd}} & Right-ventricular motion / Left-atrial diameter / LV internal diameter \\
\textbf{{PAM / PCWP / CI}} & Catheter pulmonary pressure / wedge filling pressure / cardiac index \\
\bottomrule
\end{{tabular}}}}
\end{{table}}

\section{{Four Independent Cohorts and Critical Audit Fixes}}
To avoid conclusions tied to a single dataset or hospital, we combined \textbf{{225 unique subjects (307 recordings)}} across four open-access cohorts:
\begin{{enumerate}}
  \item \textbf{{CEBSDB (20 healthy volunteers, 60 recordings, 5000~Hz)~\cite{{GarciaGonzalez2013}}:}} Supine rest (\texttt{{b001--b020}}), music (\texttt{{m001--m020}}), and post-music (\texttt{{p001--p020}}) sternal SCG recordings. For real-world walking stress testing, we added 20 real human walking recordings (\texttt{{s1\_walk--s20\_walk}}, left index-finger IMU proxy) from PhysioNet~\cite{{Mehrgardt2022,Skoric2024}}.
  \item \textbf{{VHD-100 (100 valvular heart disease patients, 256/512~Hz)~\cite{{Yang2021}}:}} Two-hospital 6-axis Shimmer3 IMU recordings: 70 patients from \texttt{{CP}} (China/Columbia, 256~Hz) and 30 from \texttt{{UP}} (USA, 21 at 256~Hz and 9 at 512~Hz).
  \item \textbf{{SCG-RHC (73 heart failure patients, 83 recordings, 500~Hz)~\cite{{Shandhi2022}}:}} Upper-chest (sternal notch) 3-axis SCG recorded during invasive right-heart catheterization with direct hemodynamic measurements (\texttt{{PAM}}, \texttt{{PCWP}}, \texttt{{CI}}) and \texttt{{HFrEF/HFpEF}} phenotypes.
  \item \textbf{{SensSmartTech (32 healthy volunteers, 64 paired recordings, 1000~Hz)~\cite{{Lazovic2025}}:}} Open PhysioNet dataset collected at the Vin\v{{c}}a Institute (Belgrade). A chest accelerometer positioned between V3 and V4 recorded both \textbf{{pre-exercise rest}} (median 87.8~bpm) and \textbf{{post-exercise sinus tachycardia}} (median \textbf{{142.2~bpm}}, up to 152.3~bpm) synchronously with ECG. In our study, SensSmartTech serves as a real-world specificity stress test answering: \textit{{``When a healthy heart beats rapidly at 142~bpm after exercise, does our arrhythmia detector falsely trigger an AFib alarm?''}}
\end{{enumerate}}

\subsection{{Three Critical VHD-100 Loader Bugs Caught During Code Audit}}
Line-by-line inspection of the raw VHD-100 MATLAB files uncovered three material bugs that we corrected before modeling: (1) Per the official \texttt{{Mat\_Convert\_CP.m}} script, axes \texttt{{ax, ay, gx, gy}} were inverted for \texttt{{CP-01..CP-38}}; all 38 records were flipped to consistent polarity. (2) Earlier analyses assumed all 30 \texttt{{UP}} patients were sampled at 512~Hz; in reality, \texttt{{UP-01..21}} are \textbf{{256~Hz}} and only \texttt{{UP-22..30}} (9 patients) are \textbf{{512~Hz}}, exhibiting a \textbf{{2.1$\times$ median 5--45~Hz RMS jump}} (Table~\ref{{tab:hw}}). (3) Each patient was sliced strictly to the Excel-annotated \texttt{{[Start, Start+Duration]}} window, with \texttt{{ECG\_LLLA}} fallback for \texttt{{UP-28}} where \texttt{{ECG\_LARA}} is absent, yielding verified reference beats on 100/100 patients.

\begin{{table}}[t]
\centering
\caption{{VHD-100 True Sampling Rates and Hardware Amplitude Shift}}
\label{{tab:hw}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{Subgroup}} & \textbf{{Patients}} & \textbf{{Age (Years)}} & \textbf{{Med. RMS (5--45 Hz)}} & \textbf{{HF/Card}} \\
\midrule
{rows_hw}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\section{{Final ECG-Free Methodology (Step by Step)}}
Every inference stage runs \textbf{{100\% ECG-free}}, observing only chest motion:
\begin{{itemize}}
  \item \textbf{{Step 1 --- Stage-4 Beat Detector (Sub-Sample Parabolic + Viterbi DP)~\cite{{Parlato2025,Pustozerov2024}}:}} A 5--45~Hz bandpass removes respiratory drift, a Hilbert energy envelope locates coarse beats, and each subject's own 300~ms template is cross-correlated across the recording (NCC). Rather than greedy peak picking (which can jump between S1 and S2 in diseased hearts), \textbf{{Viterbi Dynamic Programming (DP)}} selects the globally rhythm-consistent beat chain with 3-point parabolic sub-sample refinement. The upper rate bound is set to 2.6~Hz (156~bpm) to preserve exercise tachycardia.
  \item \textbf{{Step 2 --- Full 6-Axis Kinocardiography (KCG) Features:}} Alongside linear acceleration (\texttt{{ax, ay, az}}), we extract gyroscope (\texttt{{gx, gy, gz}}) and angular acceleration ($d\omega/dt$) features: 600~ms S1+S2 timing/amplitude ratios (Fig.~\ref{{fig:tpl}}), 45--115~Hz high-frequency murmur/turbulence energy, systolic/diastolic rotational-to-linear kinetic energy ratios, and 0.15--0.45~Hz respiratory modulation.
  \item \textbf{{Step 3 --- Zero-Leakage Validation, SelectKBest, and Youden-$J$:}} Recordings from the same subject are never split across train and test sets (patient-level nested 5-fold CV on \texttt{{VHD-100}}; subject-ID \texttt{{TRMxxx}} grouped CV on \texttt{{SCG-RHC}}). Feature selection (\texttt{{SelectKBest}}) and \textbf{{Youden-$J$}} decision thresholds are fitted strictly inside each training fold.
  \item \textbf{{Step 4 --- Five-Check SQI v3 Safety Gate:}} Every 10~s window must pass five quality checks ($\ge 5$ beats, median NCC $\ge 0.84$ and $p_{{25}} \ge 0.68$, low-frequency motion ratio $\le 1.85$, $\mathrm{{CV}}_{{\mathrm{{RR}}}} \le 0.25$, consecutive valid RR $\ge 75\%$). Noisy windows trigger \textbf{{safe abstention}} rather than a false alarm.
\end{{itemize}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig_s1_s2_template_as_vs_nonas.png}}
\caption{{ECG-free 600~ms S1+S2 ensemble heartbeat templates across 100 clinical VHD patients (left: Aortic Stenosis vs. non-AS; right: Reduced EF vs. Normal EF). \textbf{{What Does This Figure Show? (Plain-Language Guide):}} The horizontal axis shows time in milliseconds across a single heartbeat, and the vertical axis shows chest vibration intensity. The blue shaded region marks the first mechanical burst when the heart contracts and opens its outlet valve (S1), while the yellow region marks the second burst when pumping finishes and the valve closes (S2). Notice that while the average red and blue curves separate slightly, their wide shaded error bands overlap heavily --- illustrating visually why waveform shape alone struggles to separate every individual patient cleanly.}}
\label{{fig:tpl}}
\end{{figure*}}

\section{{Experiments and Disease-by-Disease Results}}

\subsection{{Pillar 1: Universal ECG-Free Beat Validation Across 4 Cohorts}}
First, we tested how accurately our Stage-4 detector recovers heartbeats without ECG across all 4 cohorts (Table~\ref{{tab:fc}}, Fig.~\ref{{fig:fc}}). On mid-chest sensors, it achieves \textbf{{100.0\% F1}} at rest (2.08--2.27~ms MAE), \textbf{{99.3\% F1}} during 142~bpm exercise tachycardia (7.12~ms), and \textbf{{96.5\% F1}} across 100 clinical valve patients (10.74~ms). On the upper-chest catheterization patch (\texttt{{SCG-RHC}}), median F1 is honestly \textbf{{80.0\%}} (29.06~ms).

\begin{{table}}[t]
\centering
\caption{{ECG-Free Stage-4 Beat Validation Across 4 Independent Cohorts}}
\label{{tab:fc}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrr}}
\toprule
\textbf{{Cohort}} & \textbf{{$n$}} & \textbf{{$f_s$}} & \textbf{{$\mathrm{{F1}}_{{150}}$}} & \textbf{{MAE}} & \textbf{{$r$}} & \textbf{{SDNN}} \\
\midrule
{rows_fc}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig1_four_cohort_step4_validation.png}}
\caption{{ECG-free Stage-4 beat detection F1 (left, higher is better) and median RR timing error (right, lower is better) across 4 independent cohorts (307 recordings, 225 unique subjects). \textbf{{What Does This Figure Show? (Plain-Language Guide):}} The left bars show what percentage of true ECG heartbeats our chest-motion algorithm caught, and the right bars show how many milliseconds off its beat-to-beat timing was. Resting healthy subjects (CEBSDB and SensSmartTech) are virtually perfect ($\approx 100\%$, $\approx 2$~ms error). Even when heart rate surges to 142~bpm after exercise (orange bar), 99.3\% of beats are still captured. The purple bar (SCG-RHC) transparently shows how catheter-lab noise and upper-chest placement increase timing error to 29~ms.}}
\label{{fig:fc}}
\end{{figure*}}

\subsection{{Pillar 2: Four-Regime Leakage Staircase and VHD-100 Audit}}
To prove where published 97\%--99\% valvular accuracy claims originate, we evaluated all 13 VHD-100 targets under \textbf{{4 evaluation regimes}} (Table~\ref{{tab:fr}}, Fig.~\ref{{fig:hw}}--\ref{{fig:kcg}}): \textbf{{Regime A}} splits beats randomly from the same patient (beat leakage); \textbf{{Regime B}} keeps patients separate but pools both hospitals (\texttt{{CP+UP}}); \textbf{{Regime C}} mathematically removes hospital subgroup and age bias inside each training fold; and \textbf{{Regime D}} evaluates strictly inside a single hospital (\texttt{{CP-only}}, $n=70$) with zero hardware or center shift.

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig_hardware_and_center_audit_v3.png}}
\caption{{Hidden hardware and hospital confounding in VHD-100 --- left: 2.1$\times$ RMS amplitude jump restricted to UP-22..30 (512~Hz); right: honest single-hospital CP-only AUC scores. \textbf{{What Does This Figure Show? (Plain-Language Guide):}} The tall red bar on the left reveals that the 9 US patients recorded at 512~Hz have twice the vibration amplitude of everyone else, and all 30 US patients are elderly Aortic Stenosis cases ($\approx 83$ years old). When both hospitals are pooled, a classifier learns the sensor/age signature (hospital discrimination AUC = 0.992) instead of the valve disease. Moving inside one hospital (CP-only, right panel) reveals the truth: Arrhythmia (green, 0.955) stays rock-solid while Aortic Stenosis (red) drops to chance level.}}
\label{{fig:hw}}
\end{{figure*}}

\begin{{table*}}[t]
\centering
\caption{{Four-Regime Leakage/Confounding Audit and 6-Axis Kinocardiography Across 13 VHD-100 Targets (100\% ECG-Free)}}
\label{{tab:fr}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
\textbf{{Clinical Target}} & \textbf{{Pos./$n$}} & \textbf{{Reg. A (Beat Leak)}} & \textbf{{Reg. B (v3 Pooled)}} & \textbf{{Reg. B (v4 KCG)}} & \textbf{{Reg. C (Deconf.)}} & \textbf{{Reg. D (CP-Only)}} \\
\midrule
{rows_fr}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig2_three_tier_leakage_staircase.png}}
\caption{{Four-regime leakage and confounding staircase explaining published $>95\%$ AS claims (Red: Beat Leakage $\rightarrow$ Orange: Pooled CP+UP $\rightarrow$ Blue: Deconfounded $\rightarrow$ Green: Single-Hospital CP-Only). \textbf{{What Does This Figure Show? (Plain-Language Guide):}} Each disease has four bars side by side. Notice that every red bar reaches 0.97--0.99: when heartbeats from the same person appear in both training and test sets, the model simply memorizes each patient's chest fingerprint. For \texttt{{AS}}, the staircase drops dramatically from 0.97 (red) $\rightarrow$ 0.85 (orange) $\rightarrow$ 0.35 (green). For \texttt{{Arrhythmia}} on the far left, however, all four bars remain at 0.96--0.99, proving its signal is genuinely physiological.}}
\label{{fig:stair}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig3_kinocardiography_gcg_lvh_and_vhd.png}}
\caption{{Comparison of v3 baseline (gray dots) versus full 6-axis Kinocardiography (green dots with 95\% confidence intervals) across all 13 VHD-100 targets. \textbf{{What Does This Figure Show? (Plain-Language Guide):}} The horizontal axis measures discrimination power (AUC) and the vertical dashed red line marks 0.50 (coin flip). Whenever a target's green horizontal bar crosses the red line, the result is statistically indistinguishable from chance (such as MultiValve, MS, and MR at the bottom). Targets far to the right (Arrhythmia, Severe AS, CAD) must still be cross-checked against the single-hospital \texttt{{CP-only}} column in Table~\ref{{tab:fr}} to rule out hospital/age confounding.}}
\label{{fig:kcg}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig_youden_and_new_targets_v3.png}}
\caption{{Effect of fixed 0.50 probability threshold (gray) versus strictly in-fold Youden-$J$ threshold calibration (blue/green) on sensitivity and balanced accuracy. \textbf{{What Does This Figure Show? (Plain-Language Guide):}} When positive cases are a minority (e.g., only 32/100 patients have Reduced EF), a default 0.50 cutoff misses most patients (only 28.1\% sensitivity). Calibrating the cutoff strictly inside the training fold via Youden-$J$ doubles Reduced EF detection to 56.2\% and lifts AS sensitivity from 51.3\% to 74.4\%.}}
\label{{fig:youden}}
\end{{figure*}}

\subsubsection{{Disease-by-Disease Summary (16 Targets)}}
\begin{{itemize}}
  \item \textbf{{Active Arrhythmia / AFib-like Rhythm (43/100):}} Strongest target. \texttt{{CP-only = 0.961}}, deconfounded \texttt{{0.984}}, cross-center \texttt{{CP$\rightarrow$UP = 0.949}}.
  \item \textbf{{LV Wall Thickening $\ge 12$~mm (38/100):}} Single-hospital \texttt{{CP-only = 0.732}}, deconfounded \texttt{{0.654}}. Thickened myocardium leaves a measurable mechanical signature.
  \item \textbf{{Right-Ventricular Dysfunction (\texttt{{TAPSE $<$ 17~mm}}, 9/65 CP):}} Adding 6-axis gyroscope features lifted \texttt{{CP-only}} from 0.651 to \textbf{{0.710}}.
  \item \textbf{{Reduced Pumping Function (\texttt{{EF $<$ 55\%}}, 32/100):}} \texttt{{CP-only = 0.708}}, cross-center \texttt{{CP$\rightarrow$UP = 0.727}}, but cross-sensor resting FPR remains high.
  \item \textbf{{Severe Hemodynamic AS (\texttt{{MG $\ge$ 40 / AVA $\le$ 1}}):}} Deconfounded \textbf{{0.871}}, \texttt{{CP-only = 0.650}}, with continuous gradient correlation $|\rho| = 0.471$.
  \item \textbf{{Moderate+ AS (39/100):}} Appears strong when pooled (\texttt{{0.850}}) but collapses to \texttt{{0.348}} inside \texttt{{CP-only}} due to severe center/age confounding.
  \item \textbf{{Tricuspid Regurgitation (TR, 40/100) and LA Enlargement (\texttt{{LAD $\ge$ 45}}, 48/70):}} \texttt{{CP-only = 0.639}} and \texttt{{0.623}} (sub-threshold weak signal).
  \item \textbf{{AR, MS, MR, LV Dilatation (\texttt{{LVIDd $\ge$ 55}}), Multi-Valve, and BSA-Indexed \texttt{{ASE LVH}}:}} Single-hospital AUCs fall in \textbf{{0.448--0.558}}; not separable from an uncalibrated single chest snapshot.
  \item \textbf{{Coronary Artery Disease History (CAD, 27/100):}} Despite a deconfounded pooled score of \texttt{{0.882}}, \texttt{{CP}} contains only 4/70 positive cases and \texttt{{CP$\rightarrow$UP}} transfer fails at \textbf{{0.342--0.472}}.
\end{{itemize}}

\subsection{{Pillar 3: External Heart Failure Catheterization Cohort (SCG-RHC)}}
We next evaluated our models on a completely unseen hospital and upper-chest sensor site (73 heart failure patients, 83 catheterization recordings; Table~\ref{{tab:rhc}}, Fig.~\ref{{fig:rhc}})~\cite{{Shandhi2022,Agam2026}}. Trained solely on VHD-100 with \textbf{{zero retraining}}, the arrhythmia model achieved \textbf{{AUC = 0.770}} on active arrhythmia in \texttt{{SCG-RHC}} (within-cohort patient-grouped CV: \textbf{{0.798}}). By contrast, historical chart AFib among patients in normal sinus rhythm during recording scored \textbf{{0.520}}, confirming that SCG detects active rhythm rather than past medical history. Estimating absolute invasive pressures from a single uncalibrated snapshot (\texttt{{PAM $\ge$ 25}}: \textbf{{0.628}}, \texttt{{PCWP $\ge$ 18}}: \textbf{{0.620}}, \texttt{{CI $<$ 2.2}}: \textbf{{0.510}}) and \texttt{{HFrEF vs. HFpEF}} (\textbf{{0.591--0.613}}) proved insufficient, corroborating Shandhi et al.~\cite{{Shandhi2022}} and recent heart-failure SCG feasibility work~\cite{{Agam2026}}: SCG tracks \textit{{within-subject longitudinal pressure changes ($\Delta\mathrm{{PCWP}}$)}} rather than cross-patient absolute thresholds.

\begin{{table}}[t]
\centering
\caption{{External SCG-RHC Cohort Validation (83 Recordings / 73 Patients)}}
\label{{tab:rhc}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{llrr}}
\toprule
\textbf{{Mode}} & \textbf{{Clinical Target}} & \textbf{{Pos./$n$}} & \textbf{{ROC-AUC [95\% CI]}} \\
\midrule
{rows_rhc}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig4_scg_rhc_external_hf_hemodynamics.png}}
\caption{{Independent external heart failure cohort (SCG-RHC) --- left: zero-shot transfer ROC curves from VHD-100 with zero retraining; right: patient-grouped 5-fold CV for invasive catheter pressures and HF phenotypes. \textbf{{What Does This Figure Show? (Plain-Language Guide):}} On the left, the blue curve arching toward the top-left corner shows that an Arrhythmia model trained in one hospital still works on heart failure patients wearing a different sensor in another hospital (AUC = 0.770). On the right, only active Arrhythmia (orange, 0.798) stands out clearly; the red bars (catheter pressures PAM, PCWP, low cardiac index CI, and past AF history) show that a single uncalibrated snapshot cannot reliably read invasive pressures across different people.}}
\label{{fig:rhc}}
\end{{figure*}}

\subsection{{Pillar 4: Exercise Sinus Tachycardia and Real Walking Specificity}}
We tested whether rapid healthy heartbeats after exercise (\texttt{{SensSmartTech}}, 142~bpm) or walking (\texttt{{CEBSDB 0~dB}}) trigger false alarms (Table~\ref{{tab:sp}}, Fig.~\ref{{fig:sp}}). Under the 5-check \texttt{{SQI v3}} gate, \textbf{{Arrhythmia / AFib}} screening yielded \textbf{{0.0\%}} false alarms at rest, \textbf{{0.0\%}} during 142~bpm exercise tachycardia, and only \textbf{{0.8\%}} during 0~dB walking. Conversely, waveform-based \texttt{{Reduced EF}} (68.8\%) and \texttt{{AS}} (54.2\%) models suffered high false-alarm rates even on resting healthy subjects recorded with a different sensor.

\begin{{table}}[t]
\centering
\caption{{False-Positive Rate (FPR) Under Exercise Tachycardia and Walking}}
\label{{tab:sp}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{llrrr}}
\toprule
\textbf{{Model}} & \textbf{{Condition}} & \textbf{{Ungated}} & \textbf{{SQI v3}} & \textbf{{Abstain}} \\
\midrule
{rows_sp}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig5_tachycardia_and_walking_specificity.png}}
\caption{{Real-world specificity stress test --- effective SQI v3 false-positive rates during 142~bpm post-exercise sinus tachycardia (SensSmartTech) and 0~dB walking (CEBSDB). \textbf{{What Does This Figure Show? (Plain-Language Guide):}} Shorter bars mean a safer, more trustworthy detector (fewer false alarms). The green bars (Arrhythmia / AFib) are practically flat at zero: even when a healthy person exercises up to 142~bpm (0.0\%) or walks (0.8\%), the system does not falsely cry ``arrhythmia.'' In contrast, the tall orange (Reduced EF) and red (AS) bars reaching 54\%--69\% at rest prove that morphology-based models do not generalize across different sensors without calibration.}}
\label{{fig:sp}}
\end{{figure*}}

\section{{Confirmed vs. Unconfirmed Targets: Diagnostic Boundary and Physical Reasons}}
Table~\ref{{tab:bd}} and Fig.~\ref{{fig:bd}} synthesize the definitive ECG-free diagnostic boundary across all 4 cohorts and 225 unique subjects.

\begin{{table*}}[t]
\centering
\caption{{Definitive ECG-Free SCG/GCG Diagnostic Boundary Across 4 Cohorts / 225 Subjects (16 Clinical Targets)}}
\label{{tab:bd}}
\begin{{tabular}}{{llrl}}
\toprule
\textbf{{Clinical Condition / Target}} & \textbf{{Honest Evaluation Metric}} & \textbf{{Score}} & \textbf{{Assessment Outcome}} \\
\midrule
{rows_bd}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig9_diagnostic_boundary_EN.png}}
\caption{{Definitive 100\% ECG-free chest mechanocardiography diagnostic boundary across 16 clinical targets and 225 unique subjects (Green: Validated Detection $\ge 0.85$; Amber: Preliminary Signal $0.64$--$0.84$; Red: Single-Snapshot Insufficient $< 0.64$). \textbf{{What Does This Figure Show? (Plain-Language Guide):}} This chart summarizes the entire paper in one glance. The top two green bars (Beat/HRV timing and Active Arrhythmia/AFib) clear the 0.85 threshold and work reliably today without ECG. The middle four amber bars (Wall thickening, TAPSE, Reduced EF, Severe AS) contain genuine mechanical signal but require further engineering before clinical deployment. The bottom red bars show conditions that cannot be reliably diagnosed from a single uncalibrated chest recording.}}
\label{{fig:bd}}
\end{{figure*}}

\subsection{{Physical Reasons Behind This Boundary}}
\textbf{{1) Why do rhythm and arrhythmia succeed universally?}} Because inter-beat intervals (RR) are measured in \textit{{milliseconds}} and their regularity ratios are dimensionless. Changing sensor brand, gain, body mass index, or subcutaneous tissue thickness does not alter the timing between two heartbeats. Consequently, arrhythmia screening transfers cleanly across hospitals and survives 142~bpm exercise tachycardia.

\textbf{{2) Why do structural valve and pressure targets hit a ceiling?}} Regurgitations (MR, AR, TR), stenoses (AS, MS), and intracardiac pressures (PCWP, PAM) alter \textit{{waveform morphology and vibration amplitude}} rather than beat-to-beat timing. Chest wall anatomy, BMI, a 2~cm shift in sensor placement, and hardware gain/sampling differences (such as the $2.1\times$ \texttt{{UP\_512}} shift) perturb amplitude and waveform shape more strongly than moderate disease does, imposing a physical ceiling on uncalibrated single-snapshot screening across different people.

\section{{How Can the Remaining Targets Be Improved?}}
For the preliminary and single-snapshot insufficient targets (\texttt{{EF}}, \texttt{{LVH/Wall}}, \texttt{{TAPSE}}, \texttt{{AS}}, \texttt{{PCWP}}), reliable clinical diagnosis from one uncalibrated SCG recording is not achievable today. Improving performance requires \textbf{{four concrete engineering and clinical steps}}:
\begin{{enumerate}}
  \item \textbf{{Simultaneous ECG + Echocardiography / Catheterization During Training and Initial Calibration:}} Daily wearable inference remains 100\% ECG-free, but model \textit{{training}} and patient-specific \textit{{initial calibration}} should incorporate simultaneous ECG (for true pre-ejection period PEP and R-peak anchoring) alongside gold-standard echocardiography or catheterization labels.
  \item \textbf{{Within-Subject Longitudinal Baseline ($\Delta$) Tracking Instead of Cross-Patient Snapshots:}} Rather than comparing two people with different chest anatomies from a single recording, each patient's own stable resting SCG+GCG template should be stored so algorithms monitor \textit{{within-subject deviations}} ($\Delta\mathrm{{PCWP}}$, $\Delta\mathrm{{LVET}}$, $\Delta\mathrm{{S2/S1}}$) over weeks~\cite{{Shandhi2022}}.
  \item \textbf{{Multi-Center, Age- and Device-Matched Balanced Cohorts:}} Instead of pooling elderly AS patients from one hospital with younger mitral patients from another, prospective datasets of 300--500+ subjects should use identical sensors, identical sampling rates, and age-matched controls (as demonstrated by Pyk\"ari et al.~\cite{{Pykari2026}} for severe AS).
  \item \textbf{{Hardware Fusion (6-Axis SCG+GCG + Acoustic PCG + Multi-Site Placement):}} Valvular murmurs carry substantial energy in the 50--500~Hz band, above the Nyquist limit of 256~Hz accelerometers. Fusing a 6-axis IMU with an acoustic PCG microphone and 2--3 standardized anatomical chest sites (Romano et al.~\cite{{Romano2024}}) directly strengthens structural valve discrimination.
\end{{enumerate}}

\section{{Conclusion}}
Across four independent cohorts (225 unique subjects, 307 recordings), our audit defines the honest capability of ECG-free chest mechanocardiography: \textbf{{beat-to-beat HRV tracking and active Arrhythmia/AFib screening}} generalize across hospitals and achieve near-zero false alarms during 142~bpm exercise tachycardia (0.0\% FPR) and walking (0.8\% FPR). \textbf{{LV wall thickening ($\ge 12$~mm), RV dysfunction (\texttt{{TAPSE}}), reduced \texttt{{EF}}, and severe \texttt{{AS}}}} exhibit promising within-device mechanical signals. Conversely, \textbf{{isolated moderate valve lesions (\texttt{{MR}}, \texttt{{MS}}, \texttt{{AR}}, moderate \texttt{{AS}}) and single-snapshot catheter pressures}} require echocardiography, ECG/echo-anchored training and calibration, and within-subject baseline tracking.

\bibliographystyle{{IEEEtran}}
\bibliography{{references}}
\end{{document}}
"""

    (out_dir / "main.tex").write_text(tex, encoding="utf-8")
    (out_dir / "references.bib").write_text(REFERENCES_BIB, encoding="utf-8")

    zip_path = HERE / "overleaf_makale2_final_EN.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out_dir).as_posix())
    print(f"OVERLEAF EN ZIP BUILT: {zip_path.name} ({zip_path.stat().st_size:,} bytes)")


def main():
    # Copy base 8 figures
    for src, name in BASE_FIGURES:
        if not src.exists():
            raise FileNotFoundError(f"Missing figure: {src}")
        (FIG_OUT / name).write_bytes(src.read_bytes())

    fc_rows = read_csv(V4_RES / "four_cohort_beat_validation.csv")
    fr_rows = read_csv(V4_RES / "vhd100_four_regime_audit.csv")
    rhc_rows = read_csv(V4_RES / "scg_rhc_clinical_validation.csv")
    sp_rows = read_csv(V4_RES / "specificity_tachycardia_walking_audit.csv")
    bd_rows = read_csv(V4_RES / "definitive_3zone_boundary_table.csv")
    hw_rows = read_csv(V3_RES / "hardware_subgroup_breakdown_v3.csv")

    # Regenerate clean Figure 9 (TR and EN) with ZERO GO/ITERATE/NO-GO or Zone/Bölge 1-2-3 labels
    make_clean_boundary_figure(bd_rows, FIG_OUT / "fig9_diagnostic_boundary_TR.png", lang="TR")
    make_clean_boundary_figure(bd_rows, FIG_OUT / "fig9_diagnostic_boundary_EN.png", lang="EN")
    print("Clean Figure 9 (TR & EN) generated.")

    build_tr_pdf(fc_rows, hw_rows, fr_rows, rhc_rows, sp_rows, bd_rows)
    build_overleaf_tr(fc_rows, hw_rows, fr_rows, rhc_rows, sp_rows, bd_rows)
    build_overleaf_en(fc_rows, hw_rows, fr_rows, rhc_rows, sp_rows, bd_rows)


if __name__ == "__main__":
    main()
