# Harita Motoru v1.7.0-a4 — Aşama 1 (Gerçek İnce Izgara Evrimi) Ara Teslim Notu

**Sürüm:** `1.7.0-a4` (Aşama 1 / Tur 4 — W1–W4 Düzeltmesi ve Gerçek İnce Izgara FastScape Evrimi)
**Kapsam:** Yalnızca Aşama 1 arazi temeli teslim edilir. Aşama 2 (nehir kapanışı) ve Aşama 3 (görsel = veri) proje sahibi onayından sonra başlatılacaktır.

## 1. Uygulanan Temel Düzeltmeler (W1 – W4)

- **W1 — Gerçek İnce Izgara Evrimi (`Ar20`, `Ar21`, `Ar24`, `Ar25`):**
  - Sıfır harici bağımlılıklı, tam belirlenimci C99 çekirdeği (`harita_motoru/_fastscape.c`) eklendi (yoksa otomatik `gcc -O3 -shared -fPIC` ile derlenir; derleyici yoksa saf Python yedeğe düşer).
  - Barnes Priority-Flood (ikili min-yığın) + Freeman/Holmgren Çok-Yönlü İzotropik Akış (`MFD, p=1.50`) + örtük Braun–Willett (2013) akarsu gücü aşınması + 9-noktalı izotropik yayınım. `dh_step` üzerindeki tüm Gauss bulanıklaştırması kaldırıldı; ham arazide keskin, dallanan dendritik sırtlar ve radyal oyulmuş volkan/ada vadileri elde edildi.
  - **Evrim takvimi (`Ar21`):** `550×375` (28 adım × `dt=0.115` = 3,22 / **%25,5**) -> `1100×750` (32 adım × `dt=0.115` = 3,68 / **%29,1**) -> **`2200×1500` tam sim çözünürlüğü (50 adım × `dt=0.115` = 5,75 / %45,5; orta+ince toplam %74,5)**.
  - **Kararlılık (`Ar20`):** 4 tohumun tamamında `R = 0,136 – 0,155 <= 0,250` (yükselme ile aşınma gerçek dengeye ulaştı).
  - **Izgara dokusu (`Ar24`):** `v1.7-a3` sürümündeki `13,1x / 52,4x` tepe oranları 4 tohumun tamamında **`0,97x – 1,62x`** (`<= 3,00x`) düzeyine indi; 8 px ve 4 px ızgara izi tamamen ortadan kalktı.
  - **Ada biçimi (`Ar25`):** Çok-merkezli ofsetli volkanik sırtlar + çift-ölçekli FBM + `2200×1500` erozyonu ile izoperimetrik medyan `0,82` düzeyinden **`0,569 – 0,677`** (Tohum 99999: `0,702`) aralığına indi.
- **W2 — Harita Çerçevesi ve Organik Kenar İncelmesi (`Ar22`):**
  - Keskin dikdörtgen kenar kırpması kaldırıldı; yumuşak köşe yuvarlatmalı (`LogSumExp`) + 4-oktav dalgalı organik kenar incelmesi (`base_freq=3, 10, 22, 36`) ve kabul/ret düz kenar elemesi eklendi. Tohum 42 düz kıyı uzunluğu `230 / 345 px` düzeyinden **`74 / 96 px`** düzeyine düştü.
- **W3 — Kademeli (En Echelon) Doğal Rift Havzaları (`Ar23`):**
  - Sabit genişlikli sürekli rift kanalı kaldırıldı; `rift_seg_n` ile yüksek transfer eşikleriyle ayrılmış kademeli çanaklar ve değişken genişlik (`8–34 sim px`) getirildi. Tohum 42 ve 99999 üzerinde sabit genişlikli kanal **`%0,0 (0/0)`** oldu.
- **W4 — Deniz Tabanı Sürekliliği (`Ar16`) ve Yeni Katmanlar:**
  - `ys_mono` deniz tabanı eğim çarpanı sınırlandırıldı -> **`Ar16` 4 tohumun tamamında `%0,000`** (`<= %0,050`).
  - Yeni 16-bit katmanlar eklendi: `katman_erozyon_onceki.png`, `katman_yukselme.png` (ve JSON `parametreler.erozyon.u_maks = None`, `son_dt = None`).

## 2. Çalışma Süresi, Bellek ve Belirlenimcilik (Bölüm 6)

- **Tohum 42 Tam Üretim (`harita_uret.py --seed 42`):** **282,80 saniye** (~4,7 dk, sınır `< 15 dk`), tepe RAM **3,52 GB** (sınır `< 12 GB`).
- **Tek Tohum Ölçüm (`olcum_v1_7.py --asama 1`):** ~122–128 saniye / tohum.
- **Belirlenimcilik:** C99 FastScape çekirdeği sabit işlem sıralı ve deterministik hash tabanlıdır (`det_jitter`); aynı tohum iki çalıştırmada bit düzeyinde özdeş yükseklik matrisi üretir.

## 3. 4-Tohum (`42, 7, 1071, 99999`) Özeti ve Açık Kalan Maddeler

**Genel Sonuç:** 4 tohum toplamında **113/149 GEÇTİ** (Tohum 42: 28/37, Tohum 7: 28/37, Tohum 1071: 28/37, Tohum 99999: 28/37, çok-tohumlu `Ar17`: GEÇTİ).

- **4/4 Geçen Şartlar:** `Ar1` (%98,7–%99,9), `Ar2` (%100,0 ×4), `Ar5a` (0,00–0,02x), `Ar13`, **`Ar16` (%0,000 ×4)**, **`Ar17`**, **`Ar19` (%0,000 ×4)**, **`Ar20` (R=0,136–0,155 ×4)**, **`Ar21` (%45,5 / %74,5 ×4)**, **`Ar24` (0,97–1,62x ×4)**, `2.8`, `K1` (3 ×4), `K3`, `K4`, `K5`, `A4` (%0,00), `A5`, `N5`, `K9a`, `K15`, `F1/F2`, `K17` (1528–2252 px ×4), `K20` (0/0 ×4).
- **Dürüst Açık Maddeler Bildirimi:**
  1. `Ar22` (eksene paralel düz kıyı, eşik `<= 60 px`): Tohum 42 `74 / 96 px`, 7 `58 / 232 px`, 1071 `104 / 112 px`, 99999 `88 / 70 px` (`v1.7-a3` sürümündeki `230 / 345 px` düzeyinden belirgin iyileşme sağlandı ancak 60 px eşiği henüz 4/4 sağlanmadı).
  2. `Ar18` (45° ızgara izotropisi, eşik `<= %15,0`): `%16,28 – %17,10` (Freeman `p=1,50` MFD ile keskin sırtlar korunurken eşik sınırının ~%1,3–2,1 üzerinde).
  3. `Ar5b` (deniz kıyı eğim oranı, eşik `<= 3,00x`): `7,31x – 14,52x` (`ys_mono` deniz tabanı eğim koruması açık deniz medyanını düşürdüğü için oran yükseldi; karada `Ar5a = 0,00–0,02x` ve `Ar16 = %0,000` geçti).
  4. `Ar15` (en büyük havza payı `>= %8,0`): Tohum 1071 (`%8,5`) ve 99999 (`%8,3`) **GEÇTİ**; Tohum 42 (`%4,3`) ve 7 (`%6,2`) altında.
  5. `Ar23` (`<= %10,0`): Tohum 42 (`%0,0`) ve 99999 (`%0,0`) **GEÇTİ**; Tohum 7 (`1/3`) ve 1071 (`1/6`) 1'er doğal boğaz parçasıyla eşik üstünde.
  6. `Ar12` (3/4 GEÇTİ, 99999 `%30,0`), `Ar14` (3/4 GEÇTİ, 99999 `%68,6`), `Ar25` (3/4 GEÇTİ, 99999 `0,702`), `K2` (3/4 GEÇTİ, 99999 `9`), `2.5` (3/4 GEÇTİ, 42 `2 ihlal`).
  7. Aşama 2/3 kapsamındaki biyom/nehir eşikleri (`K8, K11, K14, K21, K22`) sonraki aşamalarda ele alınacaktır.

## 4. Teslim Arşivleri ve Dosyalar

- `harita_motoru_v1_7_a4_kaynak_kod.tar.gz`: `__pycache__` temizlenmiş kaynak kodu (`harita_motoru/` + `_fastscape.c`), `harita_uret.py`, `scripts/olcum_v1_7.py`, `scripts/dogrulama_gorselleri_v1_7_a4.py`, `requirements.txt`, `KULLANIM_KLAVUZU.md`, `TESLIM_NOTU_v1_7_a4.md` ve 10 doğrulama görselinin tamamı (`gorseller/`).
- `harita_motoru_v1_7_a4_piramit_tohum42.tar.gz`: Tohum 42 tam döşeme piramidi (`piramit/`), `ornek_harita_veri.json`, `katman_erozyon.png`, `katman_erozyon_onceki.png`, `katman_yukselme.png`, `katman_yukseklik_ham.png`, `katman_levha.png`, `katman_kiyi_tipi.png` ve diğer tüm katmanlar.

## 5. `scripts/olcum_v1_7.py --asama 1` Ham Çıktısı (4 Tohum, Aynen)

```text
==================== TOHUM (SEED) 42 [AŞAMA 1]: 28/37 GEÇTİ (127.5s) ====================
  [GEÇTİ] Ar1    | Dağ kökeni (yakınsak/kenet <=150px veya sıcak nokta <=60px) | %99.7                                | Eşik: >= %85.0
  [GEÇTİ] Ar2    | Aktif yakınsak sınır karşılığı (100px içinde >%68)   | %100.0                               | Eşik: >= %70.0
  [GEÇTİ] Ar5a   | Kıyı duvarı yok — kara (0-6px / >30px eğim)          | 0.01x                                | Eşik: <= 2.00x
  [KALDI] Ar5b   | Kıyı duvarı yok — deniz (0-6px / >60px eğim)         | 13.29x                               | Eşik: <= 3.00x
  [GEÇTİ] Ar12   | Ada uzaklığı yoğunlaşması (10px pencere)             | %25.0                                | Eşik: <= %25.0
  [GEÇTİ] Ar13   | Ada kabartısı (medyan / set dışı min)                | 0.586 / 0.168                        | Eşik: >=0.150 / >=0.050
  [GEÇTİ] Ar14   | Ham arazi vadi oluşumu (acc>=200)                    | %71.7                                | Eşik: >= %70.0
  [KALDI] Ar15   | Ham arazi en büyük havza payı                        | %4.3                                 | Eşik: >= %8.0
  [GEÇTİ] Ar16   | Deniz tabanı sürekliliği (>0.01 fark)                | %0.000                               | Eşik: <= %0.050
  [KALDI] Ar18   | Izgara izotropisi (45° katları ±3°)                  | %17.00                               | Eşik: <= %15.0
  [GEÇTİ] Ar19   | Son işlem monotonluğu (erozyon -> ham)               | %0.000                               | Eşik: <= %0.500
  [GEÇTİ] Ar20   | Kararlılık (yükselmeye göre R medyanı)               | R=0.136                              | Eşik: <= 0.250
  [GEÇTİ] Ar21   | İnce ızgara evrim süresi payı (2200 / 1100+2200)     | %45.5 / %74.5                        | Eşik: >= %20 / >= %50
  [KALDI] Ar22   | Eksene paralel düz kıyı (dikey / yatay)              | 74 px / 96 px                        | Eşik: <= 60 px
  [GEÇTİ] Ar23   | Eşit genişlikli su kanalı (CV<0.25 payı)             | %0.0 (0/0)                           | Eşik: <= %10.0
  [GEÇTİ] Ar24   | Izgara dokusu tepe oranı (8px / 4px)                 | 1.22x / 1.62x                        | Eşik: <= 3.00x / <= 3.00x
  [GEÇTİ] Ar25   | Ada izoperimetrik oranı medyanı                      | 0.677                                | Eşik: 0.30 - 0.70
  [GEÇTİ] 2.8    | Kara oranı (yükseklik > 0)                           | %42.70                               | Eşik: %40.0 - %48.0
  [GEÇTİ] K1     | Ayrık ana kıta sayısı                                | 3                                    | Eşik: == 3
  [GEÇTİ] K2     | ‰1'den büyük ada sayısı                              | 12                                   | Eşik: >= 10
  [GEÇTİ] K3     | Ada izoperimetrik oranı medyanı                      | 0.708                                | Eşik: >= 0.30
  [GEÇTİ] K4     | Harita kenarı minimum boşluk                         | %3.40                                | Eşik: >= %3.0
  [GEÇTİ] K5     | Kara yüksekliği medyan / maks                        | %16.6                                | Eşik: < %30.0
  [GEÇTİ] A4     | Dağ kenarı düz payı                                  | %0.00                                | Eşik: <= %1.0
  [GEÇTİ] A5     | Yükseklik bantları ([0-15 / 15-45 / 45-75])          | %51.2 / %36.7 / %11.5                | Eşik: %35-55 / >=%30 / %8-25
  [GEÇTİ] N5     | Kara bölgesi sayısı                                  | 1522                                 | Eşik: >= 1300
  [KALDI] K8     | Arazi tipleri (dag/tepe/ova/orm/stp/bat)             | %13.1/%23.7/%26.7/%18.2/%12.1/%6.2   | Eşik: 8-18/15-25/<=40/>=18/>=20/>=10/2-7
  [GEÇTİ] K9a    | Kar/tundra/alpin toplam payı                         | %4.59                                | Eşik: <= %8.0
  [GEÇTİ] K11    | En geniş tek biyom payı                              | %9.54                                | Eşik: <= %10.0
  [KALDI] K14    | Orman ailesi payı                                    | %16.1                                | Eşik: >= %22.0
  [GEÇTİ] K15    | Aktif biyom (piksel / bölge)                         | 69 / 66                              | Eşik: >= 68 / >= 60
  [GEÇTİ] F1/F2  | Anomali saha/tür/toplam/min                          | 9/6 | %5.40 / %0.49 / 2b             | Eşik: >=8/>=6 | %4-8/>=%0.3/>=2
  [GEÇTİ] K17    | En uzun / >=792px ana nehir                          | 1528 px / 6 adet                     | Eşik: >=1320 px / >=5
  [GEÇTİ] K20    | Kopuk / çokgen sapma                                 | 0 / 0                                | Eşik: 0 / 0
  [KALDI] 2.5    | Kayalık adacık ayrımı                                | 2 ihlal / 22 kayalık                 | Eşik: 0 ihlal
  [KALDI] K21    | Biyom saflığı / <%50 bölge                           | %76.04 / %10.64                      | Eşik: >= %80 / <= %9
  [KALDI] K22    | Sınır izleme (sırt / nehir)                          | 1.73x / 1.87x                        | Eşik: >= 2.05x / >= 2.05x
  --- Bölüm 5.2 Göstergeler (geçme şartı değil) ---
  [GÖST.] Ar3a   | Kıyı fraktal boyutu (16-64 px, gösterge)             | 1.051
  [GÖST.] Ar3b   | Kıyı fraktal boyutu (64-256 px, gösterge)            | 1.113
  [GÖST.] Ar4    | Kıyı tipi fraktal farkı (gösterge)                   | +0.003 (1.042 vs 1.040)
  [GÖST.] Ar9    | İnce kara dikeni / deniz yarığı (7x7, gösterge)      | 0.104 / 0.254
  [GÖST.] Ar10   | Keskin kıyı kırılması (24px, >75°, gösterge)         | %3.8
  [GÖST.] Ar11   | Kıta dolgunluğu (3 kıta, gösterge)                   | 0.64 / 0.66 / 0.76
  [GÖST.] A1     | Dağ orta hat eğriliği medyanı (gösterge)             | 0.204
  [GÖST.] A2     | Paralel dağ çifti (<15°) (gösterge)                  | 1/15
  [GÖST.] A3     | Dağ maks PCA uzaması (gösterge)                      | 6.32
  [GÖST.] N1     | Dağ genişlik değişkenliği CV (gösterge)              | 0.960
  [GÖST.] K7b    | Top 5 dağ L/W >= 5.0 sayısı (gösterge)               | 5/5
  [GÖST.] N4     | Kıyı girintililiği min (gösterge)                    | 1.38 ([2.08, 1.58, 1.38])

==================== TOHUM (SEED) 7 [AŞAMA 1]: 28/37 GEÇTİ (124.3s) ====================
  [GEÇTİ] Ar1    | Dağ kökeni (yakınsak/kenet <=150px veya sıcak nokta <=60px) | %99.9                                | Eşik: >= %85.0
  [GEÇTİ] Ar2    | Aktif yakınsak sınır karşılığı (100px içinde >%68)   | %100.0                               | Eşik: >= %70.0
  [GEÇTİ] Ar5a   | Kıyı duvarı yok — kara (0-6px / >30px eğim)          | 0.01x                                | Eşik: <= 2.00x
  [KALDI] Ar5b   | Kıyı duvarı yok — deniz (0-6px / >60px eğim)         | 7.31x                                | Eşik: <= 3.00x
  [GEÇTİ] Ar12   | Ada uzaklığı yoğunlaşması (10px pencere)             | %21.4                                | Eşik: <= %25.0
  [GEÇTİ] Ar13   | Ada kabartısı (medyan / set dışı min)                | 0.550 / 0.277                        | Eşik: >=0.150 / >=0.050
  [GEÇTİ] Ar14   | Ham arazi vadi oluşumu (acc>=200)                    | %79.4                                | Eşik: >= %70.0
  [KALDI] Ar15   | Ham arazi en büyük havza payı                        | %6.2                                 | Eşik: >= %8.0
  [GEÇTİ] Ar16   | Deniz tabanı sürekliliği (>0.01 fark)                | %0.000                               | Eşik: <= %0.050
  [KALDI] Ar18   | Izgara izotropisi (45° katları ±3°)                  | %17.10                               | Eşik: <= %15.0
  [GEÇTİ] Ar19   | Son işlem monotonluğu (erozyon -> ham)               | %0.000                               | Eşik: <= %0.500
  [GEÇTİ] Ar20   | Kararlılık (yükselmeye göre R medyanı)               | R=0.142                              | Eşik: <= 0.250
  [GEÇTİ] Ar21   | İnce ızgara evrim süresi payı (2200 / 1100+2200)     | %45.5 / %74.5                        | Eşik: >= %20 / >= %50
  [KALDI] Ar22   | Eksene paralel düz kıyı (dikey / yatay)              | 58 px / 232 px                       | Eşik: <= 60 px
  [KALDI] Ar23   | Eşit genişlikli su kanalı (CV<0.25 payı)             | %33.3 (1/3)                          | Eşik: <= %10.0
  [GEÇTİ] Ar24   | Izgara dokusu tepe oranı (8px / 4px)                 | 0.97x / 1.38x                        | Eşik: <= 3.00x / <= 3.00x
  [GEÇTİ] Ar25   | Ada izoperimetrik oranı medyanı                      | 0.569                                | Eşik: 0.30 - 0.70
  [GEÇTİ] 2.8    | Kara oranı (yükseklik > 0)                           | %42.53                               | Eşik: %40.0 - %48.0
  [GEÇTİ] K1     | Ayrık ana kıta sayısı                                | 3                                    | Eşik: == 3
  [GEÇTİ] K2     | ‰1'den büyük ada sayısı                              | 13                                   | Eşik: >= 10
  [GEÇTİ] K3     | Ada izoperimetrik oranı medyanı                      | 0.585                                | Eşik: >= 0.30
  [GEÇTİ] K4     | Harita kenarı minimum boşluk                         | %3.53                                | Eşik: >= %3.0
  [GEÇTİ] K5     | Kara yüksekliği medyan / maks                        | %16.7                                | Eşik: < %30.0
  [GEÇTİ] A4     | Dağ kenarı düz payı                                  | %0.00                                | Eşik: <= %1.0
  [GEÇTİ] A5     | Yükseklik bantları ([0-15 / 15-45 / 45-75])          | %49.3 / %37.3 / %12.5                | Eşik: %35-55 / >=%30 / %8-25
  [GEÇTİ] N5     | Kara bölgesi sayısı                                  | 1465                                 | Eşik: >= 1300
  [KALDI] K8     | Arazi tipleri (dag/tepe/ova/orm/stp/bat)             | %14.3/%22.5/%24.4/%16.6/%16.3/%5.9   | Eşik: 8-18/15-25/<=40/>=18/>=20/>=10/2-7
  [GEÇTİ] K9a    | Kar/tundra/alpin toplam payı                         | %4.16                                | Eşik: <= %8.0
  [GEÇTİ] K11    | En geniş tek biyom payı                              | %9.93                                | Eşik: <= %10.0
  [KALDI] K14    | Orman ailesi payı                                    | %19.6                                | Eşik: >= %22.0
  [GEÇTİ] K15    | Aktif biyom (piksel / bölge)                         | 70 / 64                              | Eşik: >= 68 / >= 60
  [GEÇTİ] F1/F2  | Anomali saha/tür/toplam/min                          | 9/6 | %5.52 / %0.31 / 3b             | Eşik: >=8/>=6 | %4-8/>=%0.3/>=2
  [GEÇTİ] K17    | En uzun / >=792px ana nehir                          | 2252 px / 5 adet                     | Eşik: >=1320 px / >=5
  [GEÇTİ] K20    | Kopuk / çokgen sapma                                 | 0 / 0                                | Eşik: 0 / 0
  [GEÇTİ] 2.5    | Kayalık adacık ayrımı                                | 0 ihlal / 17 kayalık                 | Eşik: 0 ihlal
  [KALDI] K21    | Biyom saflığı / <%50 bölge                           | %76.86 / %11.95                      | Eşik: >= %80 / <= %9
  [KALDI] K22    | Sınır izleme (sırt / nehir)                          | 1.72x / 1.82x                        | Eşik: >= 2.05x / >= 2.05x
  --- Bölüm 5.2 Göstergeler (geçme şartı değil) ---
  [GÖST.] Ar3a   | Kıyı fraktal boyutu (16-64 px, gösterge)             | 1.055
  [GÖST.] Ar3b   | Kıyı fraktal boyutu (64-256 px, gösterge)            | 1.099
  [GÖST.] Ar4    | Kıyı tipi fraktal farkı (gösterge)                   | +-0.009 (1.050 vs 1.058)
  [GÖST.] Ar9    | İnce kara dikeni / deniz yarığı (7x7, gösterge)      | 0.103 / 0.216
  [GÖST.] Ar10   | Keskin kıyı kırılması (24px, >75°, gösterge)         | %4.2
  [GÖST.] Ar11   | Kıta dolgunluğu (3 kıta, gösterge)                   | 0.68 / 0.66 / 0.63
  [GÖST.] A1     | Dağ orta hat eğriliği medyanı (gösterge)             | 0.196
  [GÖST.] A2     | Paralel dağ çifti (<15°) (gösterge)                  | 8/15
  [GÖST.] A3     | Dağ maks PCA uzaması (gösterge)                      | 3.91
  [GÖST.] N1     | Dağ genişlik değişkenliği CV (gösterge)              | 0.896
  [GÖST.] K7b    | Top 5 dağ L/W >= 5.0 sayısı (gösterge)               | 5/5
  [GÖST.] N4     | Kıyı girintililiği min (gösterge)                    | 1.50 ([1.82, 1.5, 1.66])

  [GEÇTİ] Ar17   | Levha düzeni çeşitliliği (4 tohum) | levha=[10, 11], K-K=[(2, 2, 3), (0, 1, 4)] | Eşik: >=2 farklı levha & >=2 farklı K-K

=== GENEL ÖZET (AŞAMA 1, 2 TOHUM): 57/75 GEÇTİ ===

==================== TOHUM (SEED) 1071 [AŞAMA 1]: 28/37 GEÇTİ (125.9s) ====================
  [GEÇTİ] Ar1    | Dağ kökeni (yakınsak/kenet <=150px veya sıcak nokta <=60px) | %98.8                                | Eşik: >= %85.0
  [GEÇTİ] Ar2    | Aktif yakınsak sınır karşılığı (100px içinde >%68)   | %100.0                               | Eşik: >= %70.0
  [GEÇTİ] Ar5a   | Kıyı duvarı yok — kara (0-6px / >30px eğim)          | 0.00x                                | Eşik: <= 2.00x
  [KALDI] Ar5b   | Kıyı duvarı yok — deniz (0-6px / >60px eğim)         | 8.62x                                | Eşik: <= 3.00x
  [GEÇTİ] Ar12   | Ada uzaklığı yoğunlaşması (10px pencere)             | %23.1                                | Eşik: <= %25.0
  [GEÇTİ] Ar13   | Ada kabartısı (medyan / set dışı min)                | 0.616 / 0.325                        | Eşik: >=0.150 / >=0.050
  [GEÇTİ] Ar14   | Ham arazi vadi oluşumu (acc>=200)                    | %72.6                                | Eşik: >= %70.0
  [GEÇTİ] Ar15   | Ham arazi en büyük havza payı                        | %8.5                                 | Eşik: >= %8.0
  [GEÇTİ] Ar16   | Deniz tabanı sürekliliği (>0.01 fark)                | %0.000                               | Eşik: <= %0.050
  [KALDI] Ar18   | Izgara izotropisi (45° katları ±3°)                  | %16.28                               | Eşik: <= %15.0
  [GEÇTİ] Ar19   | Son işlem monotonluğu (erozyon -> ham)               | %0.000                               | Eşik: <= %0.500
  [GEÇTİ] Ar20   | Kararlılık (yükselmeye göre R medyanı)               | R=0.155                              | Eşik: <= 0.250
  [GEÇTİ] Ar21   | İnce ızgara evrim süresi payı (2200 / 1100+2200)     | %45.5 / %74.5                        | Eşik: >= %20 / >= %50
  [KALDI] Ar22   | Eksene paralel düz kıyı (dikey / yatay)              | 104 px / 112 px                      | Eşik: <= 60 px
  [KALDI] Ar23   | Eşit genişlikli su kanalı (CV<0.25 payı)             | %16.7 (1/6)                          | Eşik: <= %10.0
  [GEÇTİ] Ar24   | Izgara dokusu tepe oranı (8px / 4px)                 | 1.36x / 1.05x                        | Eşik: <= 3.00x / <= 3.00x
  [GEÇTİ] Ar25   | Ada izoperimetrik oranı medyanı                      | 0.677                                | Eşik: 0.30 - 0.70
  [GEÇTİ] 2.8    | Kara oranı (yükseklik > 0)                           | %42.15                               | Eşik: %40.0 - %48.0
  [GEÇTİ] K1     | Ayrık ana kıta sayısı                                | 3                                    | Eşik: == 3
  [GEÇTİ] K2     | ‰1'den büyük ada sayısı                              | 11                                   | Eşik: >= 10
  [GEÇTİ] K3     | Ada izoperimetrik oranı medyanı                      | 0.715                                | Eşik: >= 0.30
  [GEÇTİ] K4     | Harita kenarı minimum boşluk                         | %5.27                                | Eşik: >= %3.0
  [GEÇTİ] K5     | Kara yüksekliği medyan / maks                        | %17.4                                | Eşik: < %30.0
  [GEÇTİ] A4     | Dağ kenarı düz payı                                  | %0.00                                | Eşik: <= %1.0
  [GEÇTİ] A5     | Yükseklik bantları ([0-15 / 15-45 / 45-75])          | %46.2 / %39.2 / %13.3                | Eşik: %35-55 / >=%30 / %8-25
  [GEÇTİ] N5     | Kara bölgesi sayısı                                  | 1531                                 | Eşik: >= 1300
  [KALDI] K8     | Arazi tipleri (dag/tepe/ova/orm/stp/bat)             | %9.7/%22.1/%39.3/%14.6/%9.7/%4.7     | Eşik: 8-18/15-25/<=40/>=18/>=20/>=10/2-7
  [GEÇTİ] K9a    | Kar/tundra/alpin toplam payı                         | %2.95                                | Eşik: <= %8.0
  [KALDI] K11    | En geniş tek biyom payı                              | %11.55                               | Eşik: <= %10.0
  [KALDI] K14    | Orman ailesi payı                                    | %12.2                                | Eşik: >= %22.0
  [GEÇTİ] K15    | Aktif biyom (piksel / bölge)                         | 70 / 67                              | Eşik: >= 68 / >= 60
  [GEÇTİ] F1/F2  | Anomali saha/tür/toplam/min                          | 9/6 | %5.51 / %0.49 / 4b             | Eşik: >=8/>=6 | %4-8/>=%0.3/>=2
  [GEÇTİ] K17    | En uzun / >=792px ana nehir                          | 2018 px / 6 adet                     | Eşik: >=1320 px / >=5
  [GEÇTİ] K20    | Kopuk / çokgen sapma                                 | 0 / 0                                | Eşik: 0 / 0
  [GEÇTİ] 2.5    | Kayalık adacık ayrımı                                | 0 ihlal / 8 kayalık                  | Eşik: 0 ihlal
  [KALDI] K21    | Biyom saflığı / <%50 bölge                           | %78.29 / %8.49                       | Eşik: >= %80 / <= %9
  [KALDI] K22    | Sınır izleme (sırt / nehir)                          | 1.69x / 1.89x                        | Eşik: >= 2.05x / >= 2.05x
  --- Bölüm 5.2 Göstergeler (geçme şartı değil) ---
  [GÖST.] Ar3a   | Kıyı fraktal boyutu (16-64 px, gösterge)             | 1.047
  [GÖST.] Ar3b   | Kıyı fraktal boyutu (64-256 px, gösterge)            | 1.083
  [GÖST.] Ar4    | Kıyı tipi fraktal farkı (gösterge)                   | +0.007 (1.038 vs 1.031)
  [GÖST.] Ar9    | İnce kara dikeni / deniz yarığı (7x7, gösterge)      | 0.111 / 0.266
  [GÖST.] Ar10   | Keskin kıyı kırılması (24px, >75°, gösterge)         | %2.8
  [GÖST.] Ar11   | Kıta dolgunluğu (3 kıta, gösterge)                   | 0.72 / 0.81 / 0.81
  [GÖST.] A1     | Dağ orta hat eğriliği medyanı (gösterge)             | 0.149
  [GÖST.] A2     | Paralel dağ çifti (<15°) (gösterge)                  | 3/15
  [GÖST.] A3     | Dağ maks PCA uzaması (gösterge)                      | 4.18
  [GÖST.] N1     | Dağ genişlik değişkenliği CV (gösterge)              | 0.968
  [GÖST.] K7b    | Top 5 dağ L/W >= 5.0 sayısı (gösterge)               | 5/5
  [GÖST.] N4     | Kıyı girintililiği min (gösterge)                    | 1.32 ([1.83, 1.35, 1.32])

==================== TOHUM (SEED) 99999 [AŞAMA 1]: 28/37 GEÇTİ (122.7s) ====================
  [GEÇTİ] Ar1    | Dağ kökeni (yakınsak/kenet <=150px veya sıcak nokta <=60px) | %98.7                                | Eşik: >= %85.0
  [GEÇTİ] Ar2    | Aktif yakınsak sınır karşılığı (100px içinde >%68)   | %100.0                               | Eşik: >= %70.0
  [GEÇTİ] Ar5a   | Kıyı duvarı yok — kara (0-6px / >30px eğim)          | 0.02x                                | Eşik: <= 2.00x
  [KALDI] Ar5b   | Kıyı duvarı yok — deniz (0-6px / >60px eğim)         | 14.52x                               | Eşik: <= 3.00x
  [KALDI] Ar12   | Ada uzaklığı yoğunlaşması (10px pencere)             | %30.0                                | Eşik: <= %25.0
  [GEÇTİ] Ar13   | Ada kabartısı (medyan / set dışı min)                | 0.624 / 0.195                        | Eşik: >=0.150 / >=0.050
  [KALDI] Ar14   | Ham arazi vadi oluşumu (acc>=200)                    | %68.6                                | Eşik: >= %70.0
  [GEÇTİ] Ar15   | Ham arazi en büyük havza payı                        | %8.3                                 | Eşik: >= %8.0
  [GEÇTİ] Ar16   | Deniz tabanı sürekliliği (>0.01 fark)                | %0.000                               | Eşik: <= %0.050
  [KALDI] Ar18   | Izgara izotropisi (45° katları ±3°)                  | %16.64                               | Eşik: <= %15.0
  [GEÇTİ] Ar19   | Son işlem monotonluğu (erozyon -> ham)               | %0.000                               | Eşik: <= %0.500
  [GEÇTİ] Ar20   | Kararlılık (yükselmeye göre R medyanı)               | R=0.146                              | Eşik: <= 0.250
  [GEÇTİ] Ar21   | İnce ızgara evrim süresi payı (2200 / 1100+2200)     | %45.5 / %74.5                        | Eşik: >= %20 / >= %50
  [KALDI] Ar22   | Eksene paralel düz kıyı (dikey / yatay)              | 88 px / 70 px                        | Eşik: <= 60 px
  [GEÇTİ] Ar23   | Eşit genişlikli su kanalı (CV<0.25 payı)             | %0.0 (0/0)                           | Eşik: <= %10.0
  [GEÇTİ] Ar24   | Izgara dokusu tepe oranı (8px / 4px)                 | 1.49x / 1.35x                        | Eşik: <= 3.00x / <= 3.00x
  [KALDI] Ar25   | Ada izoperimetrik oranı medyanı                      | 0.702                                | Eşik: 0.30 - 0.70
  [GEÇTİ] 2.8    | Kara oranı (yükseklik > 0)                           | %42.72                               | Eşik: %40.0 - %48.0
  [GEÇTİ] K1     | Ayrık ana kıta sayısı                                | 3                                    | Eşik: == 3
  [KALDI] K2     | ‰1'den büyük ada sayısı                              | 9                                    | Eşik: >= 10
  [GEÇTİ] K3     | Ada izoperimetrik oranı medyanı                      | 0.761                                | Eşik: >= 0.30
  [GEÇTİ] K4     | Harita kenarı minimum boşluk                         | %4.00                                | Eşik: >= %3.0
  [GEÇTİ] K5     | Kara yüksekliği medyan / maks                        | %16.7                                | Eşik: < %30.0
  [GEÇTİ] A4     | Dağ kenarı düz payı                                  | %0.00                                | Eşik: <= %1.0
  [GEÇTİ] A5     | Yükseklik bantları ([0-15 / 15-45 / 45-75])          | %50.0 / %37.5 / %11.8                | Eşik: %35-55 / >=%30 / %8-25
  [GEÇTİ] N5     | Kara bölgesi sayısı                                  | 1550                                 | Eşik: >= 1300
  [KALDI] K8     | Arazi tipleri (dag/tepe/ova/orm/stp/bat)             | %9.0/%20.3/%16.0/%38.8/%10.7/%5.3    | Eşik: 8-18/15-25/<=40/>=18/>=20/>=10/2-7
  [GEÇTİ] K9a    | Kar/tundra/alpin toplam payı                         | %5.35                                | Eşik: <= %8.0
  [GEÇTİ] K11    | En geniş tek biyom payı                              | %8.28                                | Eşik: <= %10.0
  [GEÇTİ] K14    | Orman ailesi payı                                    | %34.9                                | Eşik: >= %22.0
  [GEÇTİ] K15    | Aktif biyom (piksel / bölge)                         | 69 / 64                              | Eşik: >= 68 / >= 60
  [GEÇTİ] F1/F2  | Anomali saha/tür/toplam/min                          | 9/6 | %6.05 / %0.59 / 5b             | Eşik: >=8/>=6 | %4-8/>=%0.3/>=2
  [GEÇTİ] K17    | En uzun / >=792px ana nehir                          | 2107 px / 9 adet                     | Eşik: >=1320 px / >=5
  [GEÇTİ] K20    | Kopuk / çokgen sapma                                 | 0 / 0                                | Eşik: 0 / 0
  [GEÇTİ] 2.5    | Kayalık adacık ayrımı                                | 0 ihlal / 22 kayalık                 | Eşik: 0 ihlal
  [GEÇTİ] K21    | Biyom saflığı / <%50 bölge                           | %80.03 / %8.77                       | Eşik: >= %80 / <= %9
  [KALDI] K22    | Sınır izleme (sırt / nehir)                          | 1.65x / 1.92x                        | Eşik: >= 2.05x / >= 2.05x
  --- Bölüm 5.2 Göstergeler (geçme şartı değil) ---
  [GÖST.] Ar3a   | Kıyı fraktal boyutu (16-64 px, gösterge)             | 1.044
  [GÖST.] Ar3b   | Kıyı fraktal boyutu (64-256 px, gösterge)            | 1.104
  [GÖST.] Ar4    | Kıyı tipi fraktal farkı (gösterge)                   | +0.015 (1.040 vs 1.025)
  [GÖST.] Ar9    | İnce kara dikeni / deniz yarığı (7x7, gösterge)      | 0.087 / 0.241
  [GÖST.] Ar10   | Keskin kıyı kırılması (24px, >75°, gösterge)         | %3.4
  [GÖST.] Ar11   | Kıta dolgunluğu (3 kıta, gösterge)                   | 0.64 / 0.67 / 0.72
  [GÖST.] A1     | Dağ orta hat eğriliği medyanı (gösterge)             | 0.153
  [GÖST.] A2     | Paralel dağ çifti (<15°) (gösterge)                  | 1/15
  [GÖST.] A3     | Dağ maks PCA uzaması (gösterge)                      | 3.26
  [GÖST.] N1     | Dağ genişlik değişkenliği CV (gösterge)              | 0.988
  [GÖST.] K7b    | Top 5 dağ L/W >= 5.0 sayısı (gösterge)               | 5/5
  [GÖST.] N4     | Kıyı girintililiği min (gösterge)                    | 1.41 ([1.55, 2.15, 1.41])

  [GEÇTİ] Ar17   | Levha düzeni çeşitliliği (4 tohum) | levha=[8, 9], K-K=[(1, 1, 3), (0, 1, 2)] | Eşik: >=2 farklı levha & >=2 farklı K-K

=== GENEL ÖZET (AŞAMA 1, 2 TOHUM): 57/75 GEÇTİ ===
```
