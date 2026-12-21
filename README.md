# Which Heart Diseases Can a Chest Accelerometer & Gyroscope Detect Without ECG?

**A 4-Cohort (225-Subject, 307-Recording) Audit, Definitive Diagnostic Boundary, and Engineering Roadmap**

- **Full Paper (IEEE 8-Page PDF):** [`paper/ECG_Free_SCG_GCG_Diagnostic_Boundary_IEEE.pdf`](paper/ECG_Free_SCG_GCG_Diagnostic_Boundary_IEEE.pdf)
- **Author:** Mustafa Yağcı — Department of Engineering, Università degli Studi di Palermo (UNIPA)

---

## Bu Proje Ne Anlatıyor? (Arkadaşa Anlatır Gibi Özet)

Kalp atarken göğsümüzde iki şey olur: önce kalbe *"kasıl!"* diyen elektrik kıvılcımı çıkar (**ECG** bunu ölçer), saniyenin onda biri kadar sonra da göğüs duvarında minik bir mekanik sarsıntı oluşur (**SCG** ivmeölçerle bu sarsıntıyı, **GCG** ise jiroskopla göğsün hafif dönme hareketini ölçer).

Son yıllarda birçok yapay zekâ çalışması *"göğüs sensörüyle ECG olmadan aort darlığını ve kapak hastalıklarını %95–%99 doğrulukla yakaladık"* diye başlıklar attı. Biz de şunu merak ettik: **Bu skorlar gerçekten kalbin mekaniğinden mi geliyor, yoksa arka planda veri sızıntısı (aynı hastanın atımlarını hem eğitime hem teste koymak) veya iki farklı hastaneyi/cihazı karıştırmak gibi gizli tuzaklar mı var?**

Bunu dürüstçe ortaya koymak için **4 bağımsız açık erişimli veri setinde toplam 225 benzersiz insanı (307 kayıt)** sıfır sızıntıyla, **%100 ECG kullanmadan** test ettik:
1. **CEBSDB** (20 sağlıklı gönüllü, 60 istirahat/müzik kaydı + 20 gerçek yürüyüş stres testi)
2. **VHD-100** (iki farklı hastaneden 100 gerçek kalp kapak hastası, eksen düzeltmeli 6-eksen SCG+GCG)
3. **SCG-RHC** (73 kalp yetmezliği hastası, invaziv sağ kalp kateterizasyonu basınçlarıyla 83 kayıt)
4. **SensSmartTech** (32 sağlıklı gönüllü; istirahat ve egzersiz sonrası **142.2 bpm** hızlı sinüs taşikardisi)

**Kısa Sonuç:**
- **Bugünden güvenle çalışanlar (≥ 0.85):** Atım-atım kalp hızı/HRV zamanlaması (%96.5–%100 F1) ve **aktif düzensiz Aritmi / AFib-benzeri ritim taraması** (tek hastane AUC **0.961**, dış hastane sıfır-eğitim **0.770**, 142 bpm egzersiz taşikardisinde **%0.0 yanlış alarm**, yürüyüşte **%0.8 yanlış alarm**).
- **Gerçek mekanik iz var ama tek başına yetmiyor (0.64–0.84):** Sol ventrikül duvar kalınlaşması (**0.732**), sağ ventrikül disfonksiyonu TAPSE (**0.710**), düşük pompa gücü EF < %55 (**0.708**) ve şiddetli aort darlığı (**0.650**).
- **Tek bir kalibrasyonsuz kayıttan güvenilir yakalanamayanlar (< 0.64):** Orta derece kapak kaçak/darlıkları (`MR` 0.448, `MS` 0.499, `AR` 0.526, merkez karıştırıcılı `AS` 0.348) ve hastalar arası mutlak kateter basınçları (`PCWP` 0.620, `PAM` 0.628).

---

## Grafik Grafik Tüm Bulgular (Sade ve Temiz Anlatım)

### 1. Kalp Atışının Mekanik Şablonu (S1 ve S2 Sarsıntıları)
![S1+S2 Ensemble Templates](results/figures/fig_s1_s2_template_as_vs_nonas.png)

> **Bu grafik ne söylüyor?**  
> 100 kapak hastasının ECG'siz çıkardığımız 600 ms'lik ortalama kalp atışı fotoğrafı. Mavi bölge kalbin kanı pompalarken kapağını açtığı ilk sarsıntıyı (**S1**), sarı bölge ise pompalama bitip kapağın kapandığı ikinci sarsıntıyı (**S2**) gösteriyor. Kırmızı ve mavi ortalama çizgiler hafifçe ayrışıyor ama etraflarındaki gölgeli bantlar birbirinin içine çok giriyor. Yani *sadece dalganın şekline bakarak* her hastayı tek seferde ayırmanın neden zor olduğunu daha en baştan gözle görüyoruz.

---

### 2. Dört Farklı Veri Setinde ECG Olmadan Kalp Atışı Yakalama Başarısı
![Four-Cohort Beat Validation](results/figures/fig1_four_cohort_step4_validation.png)

> **Bu grafik ne söylüyor?**  
> Soldaki çubuklar algoritmamızın gerçek ECG atımlarının yüzde kaçını yakaladığını, sağdaki çubuklar ise milisaniye cinsinden zamanlama hatasını gösteriyor. Sağlıklı istirahatte (CEBSDB ve SensSmartTech) neredeyse **%100** kusursuz (~2 ms hata). Kişi spor yapıp nabzı **142 bpm**'e fırladığında bile (turuncu çubuk) vuruşların **%99.3**'ünü yakalıyoruz. Mor çubuk (`SCG-RHC`) ise ameliyathane/kateter gürültüsü ve sensörün üst göğüste olmasının hatayı nasıl 29 ms'ye çıkardığını dürüstçe gösteriyor.

---

### 3. VHD-100'de Yakaladığımız Gizli Donanım ve Hastane Tuzağı
![Hardware and Center Confounding Audit](results/figures/fig_hardware_and_center_audit_v3.png)

> **Bu grafik ne söylüyor?**  
> Ham MATLAB dosyalarını satır satır incelediğimizde çok kritik bir şey yakaladık: soldaki uzun kırmızı çubuk, 512 Hz ile kaydedilen 9 ABD hastasının sinyal şiddetinin diğer herkesten **2.1 kat yüksek** olduğunu gösteriyor. Üstelik ABD hastalarının tamamı (~83 yaş) Aort Darlığı hastası. İki hastaneyi karıştırdığında yapay zekâ hastalığı değil, *"bu sinyal hangi hastaneden / kaç yaşından geliyor"* bilgisini ezberliyor (hastane ayırt etme AUC = 0.992). Sağdaki grafik tek hastaneye (`CP-only`) indiğimizde gerçeği gösteriyor: **Aritmi** (yeşil) dimdik ayakta kalırken, Aort Darlığı (kırmızı) yazı-tura seviyesine düşüyor.

---

### 4. Literatürdeki %95+ Aort Darlığı Balonunu Açıklayan "Sızıntı Merdiveni"
![Four-Regime Leakage Staircase](results/figures/fig2_three_tier_leakage_staircase.png)

> **Bu grafik ne söylüyor?**  
> Her hastalık için yan yana 4 çubuk var. En soldaki **kırmızı çubukların** tamamı 0.97–0.99: çünkü aynı insanın kalp atışlarını eğitim ve teste karıştırırsan model o insanın göğüs kafesini parmak izi gibi ezberliyor. `AS` (Aort Darlığı) grubuna bak: kırmızı (**0.97**) → turuncu (**0.85**, iki hastane karışık) → yeşil (**0.35**, tek hastane). Merdiven gibi çöküyor. Ama en soldaki **Aritmi** grubunda dört çubuğun dördü de (**0.96–0.99**) tepede kalıyor; yani başarısı tamamen gerçek.

---

### 5. 6-Eksen Kinokardiyografi (Jiroskop Ekleyince Ne Değişti?)
![6-Axis Kinocardiography Comparison](results/figures/fig3_kinocardiography_gcg_lvh_and_vhd.png)

> **Bu grafik ne söylüyor?**  
> İvmeölçerin yanına jiroskop ve açısal ivme ekleyip tüm 13 VHD-100 hedefini %95 güven aralıklarıyla test ettik. Kırmızı kesikli çizgi **0.50** (yazı-tura). Yeşil çubuğu bu çizgiyi kesen hastalıklar (`MultiValve`, `MS`, `MR`) istatistiksel olarak rastgeleden ayrılmıyor. Jiroskop en çok sağ ventrikül (`TAPSE`) ve düşük `EF` tarafında gerçek mekanik katkı sağlıyor.

---

### 6. Sınıf Dengesizliğinde Youden-J Eşik Kalibrasyonu
![In-Fold Youden-J Calibration](results/figures/fig_youden_and_new_targets_v3.png)

> **Bu grafik ne söylüyor?**  
> Hasta sayısı az olduğunda (örneğin Düşük EF sadece 32/100 kişi) standart 0.50 karar eşiği gerçek hastaların çoğunu kaçırıyor (%28.1 duyarlılık). Karar eşiğini yalnızca eğitim verisi içinde **Youden-J** ile ayarladığımızda Düşük EF yakalama oranı iki katına (**%56.2**), Aort Darlığı ise %51.3'ten **%74.4**'e çıkıyor.

---

### 7. Hiç Görmediği Başka Bir Hastanede Kalp Yetmezliği Testi (SCG-RHC)
![External SCG-RHC Validation](results/figures/fig4_scg_rhc_external_hf_hemodynamics.png)

> **Bu grafik ne söylüyor?**  
> VHD-100'de eğittiğimiz Aritmi modelini hiç yeniden eğitmeden (**sıfır-eğitim**) başka bir hastanede, üst göğse farklı sensör takmış 73 kalp yetmezliği hastasına verdik. Sol grafikteki mavi eğri modelin hâlâ çalıştığını gösteriyor (**AUC = 0.770**, kohort içi **0.798**). Sağ grafikte ise kırmızı çubuklar net bir fiziksel ders veriyor: tek bir kalibrasyonsuz kayıttan hastanın invaziv kateter basıncını (`PAM`, `PCWP`, `CI`) veya geçmiş dosya AF öyküsünü (`0.520`) okuyamıyoruz; SCG geçmişi değil *o anki aktif ritmi* görüyor.

---

### 8. Gerçek Dünya Stres Testi: 142 bpm Koşu Sonrası Nabız ve Yürüyüş
![Exercise Tachycardia and Walking Specificity](results/figures/fig5_tachycardia_and_walking_specificity.png)

> **Bu grafik ne söylüyor?**  
> Burada çubuk ne kadar kısaysa sistem o kadar güvenilir (yanlış alarm yok). **Yeşil çubuklar (Aritmi / AFib)** neredeyse sıfıra yapışık: sağlıklı biri spor yapıp nabzı **142 bpm**'e çıksa bile (**%0.0**) veya 0 dB gürültüyle yürüse bile (**%0.8**) 5 kontrollü `SQI v3` kalite kapısı sayesinde sistem yanlışlıkla *"aritmi var"* demiyor. Buna karşılık turuncu (`Düşük EF`) ve kırmızı (`AS`) çubukların farklı sensörde istirahatte bile %54–%69 yanlış alarm vermesi, dalga şekline dayalı modellerin kalibrasyonsuz taşınamadığını kanıtlıyor.

---

### 9. Büyük Özet: ECG'siz Göğüs Sensörünün Kesin Tanı Sınırı Haritası
![Definitive Diagnostic Boundary Map](results/figures/fig9_diagnostic_boundary_EN.png)

> **Bu grafik ne söylüyor?**  
> Tüm makalenin tek bakışta özeti.  
> - **Yeşil (≥ 0.85 — Bugünden Güvenilir):** Kalp atışı/HRV zamanlaması ve aktif Aritmi/AFib taraması. Neden? Çünkü zamanlama milisaniye cinsindendir; sensör markası, kişinin kilosu ya da göğüs kalınlığı iki atım arasındaki süreyi bozmaz.  
> - **Turuncu (0.64–0.84 — Ön Sinyal Var):** Duvar kalınlaşması, TAPSE, Düşük EF ve şiddetli AS. Gerçek fiziksel iz var ama klinik kullanım için eğitimde eş zamanlı ECG+Eko kalibrasyonu ve kişi içi bazal (`Δ`) takibi gerekiyor.  
> - **Kırmızı (< 0.64 — Tek Anlık Kayıttan Yetersiz):** İzole orta derece kapak hastalıkları ve kalibrasyonsuz kateter basınçları; anatomi ve sensör yerleşimi bu sinyallerin üstünü bastırıyor.

---

## Repository Structure

```text
scg-vhd-100-center-audit-sqi/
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
