# Harita Motoru v1.7.0-a5 — Aşama 1 Teslim Notu

Bu tur Gemini yerine Claude tarafından, a4 kodunun üzerine yapıldı. Bütün sayılar teslim edilen koddan, 2 çekirdekli ve 7 GB bellekli bir makinede üretildi.

## 1. V1–V6 için yapılanlar

**V1 — Kıta içleri deniz seviyesine aşınıyordu.**
- *Kök neden:* a4'te kararlı hâldeki doruklar ~11 birime çıkıyor, bütün arazi sonra 0,08 ile sıkıştırılıyordu. Yükselmeyen kıta içleri taban seviyesine aşınıp 1e-4 kalınlığında bir düzlük oluyordu.
- **Tektonik yükselme ölçeklendi:** `U_OLCEK = 0,085`. n = 1 akarsu gücü yasasında tepki süresi U'dan bağımsızdır; ölçek yalnızca kararlı yükseklikleri belirler. Artık sıkıştırma yok.
- **Kıtasal kabuk alçak bir platformla başlıyor.** a4'teki 0,075'lik yüksek başlangıç platosu, uzun evrimde her yeri yarıntılı bırakıyordu.
- **Geç epirojenik yükselme olayı eklendi.** Evrimin bitişinden 10 adım önce, tektonik olarak sakin kıta içleri kıyıya menteşeli bir esnek bükülmeyle 0,08'e kadar yükseliyor; kıyıda kalkış 0. Ovalar düz kalıyor, büyük nehirler kıyıya yakın kesimde gömülüyor.
- **Sonuç:** deniz seviyesinin ±0,003 oynaması karanın %1,9–2,5'ini batırıyor (a4: %40).

**V2 — Eğri ovaları geriyordu.**
- Son eğri yalnızca doğrusal: kara ve deniz için ayrı birer çarpan. Ar28 = 1,0.
- Deniz seviyesi kaydırılmıyor; kıyı, erozyonun taban seviyesi.
- Düz iç kara payı: a4 %0,2 → a5 %27–35.

**V3 — Deniz tarafında basamak ve hale vardı.**
- C çekirdeğinde kıyı yayınımı Dirichlet sınırıyla yapılıyor: kara ve deniz birbirini aşağı ya da yukarı çekmiyor. a4'te kıyıda 1e-4'lük düz bir kara şeridi ve hemen ardından dik bir deniz basamağı oluşuyordu.
- Deniz profili: kıyı yüzü → değişken genişlikte sahanlık (etkin okyanus–kıta sınırında dar) → geniş kıta yamacı → abisal düzlük.
- Okyanus ortası sırtı yalnızca derin okyanusta yükseliyor. Sahanlıkta su yüzüne çıkıp tohum 99999'da kara köprüsü kuruyordu.
- Volkanik adaların su altı tabanına çökel önlüğü eklendi.
- **Ar5b hâlâ kalıyor (11–25 kat)**, ama artık nedeni duvar değil: açık deniz çok düz (eğim medyanı ~3e-5). Kıyı yüzünün eğimi, Ar27 için gerekli olan eğim. Ar5b ile Ar27 fiziksel olarak çelişiyor; bkz. 3. bölüm.

**V4 — Harita kenarına paralel düz kıyılar.**
- Kabul/ret denetimi, orta düzeye (4400×3000) kübik büyütülmüş kıyıda da yapılıyor (`DUZ_KIYI_MAKS = 100`).
- Ar22 dört tohumda 37–64 px (a4: 74–232). Tohum 42'de 64 px; eşik 60.
- Denenen ama işe yaramayanlar:
  - İncelme bandını genişletmek: kıtalar tek kütleye birleşti, 600 denemede aday çıkmadı.
  - Yuvarlatılmış okyanus eğilimi: aynı sorun.
  - Yalnızca 60 px eşiği: tohum 42 için 600 denemede aday çıkmadı.

**V5 — Rift oluğu.** Bu turda dört tohumda da karadaki riftler ya dar denizlere (Kızıldeniz benzeri) ya da kısa çanaklara dönüştü. Düz, merdivenli göl şeritleri görülmedi. Rift kodunda değişiklik yapılmadı.

**V6 — C çekirdeği.**
- Derleyici yoksa motor açık bir hatayla duruyor. Saf Python yolu çalıştırılmıyor.
- Derleme bayrakları belirlenimci: `-O2 -std=c99 -ffp-contract=off`.
- Gereksinim `KULLANIM_KLAVUZU.md`'de yazılı.

**Ek düzeltmeler:**
- **Izgara inceltilirken ayrıntı geri yükleme:** başlangıç yüksekliğinin kaba ızgarada kaybolan ince bileşeni geri ekleniyor; başlangıç kıyısı korunuyor. a4'te küçük adalar ve dar yarımadalar her inceltmede küçülüyordu.
- **Volkanik ada tabanı 1,3 kat büyütüldü.** a4'teki ada boyutları, kaba ızgaradan büyütmenin yan etkisiyle şişkindi. Bu düzeltilince K2 10'un altına düşüyordu.
- **Kabuk alanındaki kübik büyütme izi Gauss ile silindi.** Deniz tabanında kare desen görünüyordu.

## 2. Ölçüm (`olcum_v1_7.py --asama 1`, dört tohum)

**Genel: 125/154 GEÇTİ** (a4: 113/149; şart listesi a5 dosyasına göre güncellendi).

| Şart | 42 | 7 | 1071 | 99999 | Eşik |
|---|---|---|---|---|---|
| Ar26 düz pay / q25÷q90 | %26,8 / 0,060 | %31,0 / 0,093 | %28,7 / 0,069 | %35,3 / 0,060 | ≥%15 / ≤0,30 |
| Ar27 batan / çıkan | %1,94 / %0,92 | %2,34 / %1,52 | %2,52 / %1,71 | %2,48 / %1,53 | ≤%3 / ≤%3 |
| Ar28 kara / deniz | 1,01 / 1,00 | 1,01 / 1,00 | 1,01 / 1,00 | 1,01 / 1,00 | 1/3–3 |
| Ar1 | %99,6 | **%73,7** | %99,7 | %96,9 | ≥%85 |
| Ar14 | %78,2 | **%69,5** | %74,9 | **%64,9** | ≥%70 |
| Ar16 | %0,035 | **%0,127** | **%0,053** | %0,019 | ≤%0,05 |
| Ar16b (adalar hariç, gösterge) | %0,001 | %0,003 | %0,014 | %0,001 | — |
| Ar18 | %15,6 | %15,2 | %14,8 | %15,6 | ≤%17,5 |
| Ar20 R | 0,218 | 0,235 | 0,188 | 0,224 | ≤0,25 |
| Ar22 | **64** / 45 | 37 / 46 | 41 / 44 | 39 / 48 | ≤60 |
| Ar24 (8 / 4 px) | 1,31 / 0,83 | 0,65 / 1,29 | 1,27 / 0,92 | 1,06 / 1,14 | ≤3 |
| Ar25 | 0,584 | 0,565 | 0,548 | 0,600 | 0,30–0,70 |
| K1 / K2 | 3 / 14 | 3 / 20 | 3 / 14 | 3 / 15 | 3 / ≥10 |

**Diğer geçenler, dört tohumda:** Ar2, Ar5a, Ar13, Ar19 (%0,000), Ar21 (%45,5 / %74,5), Ar23, 2.8, K3, K4, K5, A4.

**Göstergeler (tohum 42):**
- Ar3a 1,033, Ar9 0,051 / 0,091, Ar10 %1,2.
- Ar11 0,70 / 0,85 / 0,76.
- A5 %84 / %12 / %4: doğal hipsometri; kıta içleri alçak ve düz.
- Ar15 %4,4.

## 3. Kalanlar ve nedenleri

- **Ar5b (4/4 kaldı).** Ar27, kıyı yüzünün birkaç piksel içinde 0,003 derinliğe inmesini gerektiriyor. Açık deniz ise neredeyse düz. Bu yüzden 0–6 px ile >60 px eğim oranı doğal olarak 10 katın üstünde. Gölgelemede eşit genişlikli hale ve kıyı duvarı artık yok (`3_kiyi_saglamligi.jpg`, `7_ham_arazi_42.png`). **Öneri:** Ar5b gösterge olsun; "duvar yok" görsel ölçütle denetlensin.
- **Ar1, tohum 7 (%73,7).** Düz ovalar alçak olduğu için "dağ" eşiği (karanın %86'lık yüksekliği) düştü. Bu yüzden büyük kuşağın 150 pikseli aşan dağ önü yan sırtları ve rift omuzları da dağ sayılıyor. Kökensiz dağ pikseli yok; hepsi bir sınır kuşağının uzantısı.
- **Ar14, tohum 7 ve 99999 (%69,5, %64,9).** Düz ovalarda büyük nehirler belirgin bir vadi kesiti olmadan akıyor. Ar26 (düzlük) ile aynı yönde gerilim var. Aşama 2'de nehir ağı kurulurken yeniden bakılmalı.
- **Ar16, tohum 7 ve 1071.** Kalan süreksizliğin çoğu volkanik adaların su altı yamaçları. Adaların 40 px çevresi hariç tutulunca %0,001–0,014.
- **Ar22, tohum 42 (64 px).** Bkz. V4.
- **Ertelenenler** (Aşama 2 ve 3): K8, K11, K14, K21, K22, 2.5, K17 (tohum 99999, 4/5 nehir).
- **Aşama 3 notu:** çizilmiş haritada düz ovaların üstüne tepe simgeleri halı gibi dağılmış durumda (`2_ovalar_a4_a5.jpg`, sağ sütun). Veri düz, simgeler değil. Bu, Aşama 3'teki Tp1'in konusu.

## 4. Belirlenimcilik, süre, bellek

- Tohum 42 iki kez üretildi: 285 döşeme, `katman_erozyon`, `katman_yukseklik_ham` ve `katman_yukseklik` piksel piksel aynı.
- **Süre ve bellek:** 253–269 s, tepe bellek 3,9–4,0 GB, 2 çekirdek.
- **Arazi denemesi:** tohum 42'de 84 (alt tohum 42084).
- **Bilinen küçük tutarsızlık:** JSON'daki `erozyon.yontem` metni "MFD (p=2)" diyor; çekirdekte üs 1,5. Davranışı etkilemiyor.

## 5. Görseller (`gorseller/`)

1. `1_tam_harita_a4_a5.jpg`: tohum 42, a4 ve a5 yan yana.
2. `2_ovalar_a4_a5.jpg`: iki ova, erozyon çıktısı, son arazi ve çizim; a4 ve a5.
3. `3_kiyi_saglamligi.jpg`: kıyı üç deniz seviyesinde (−0,003, 0, +0,003).
4. `4_egri.jpg`: erozyon → ham eğrisi; a4 (PCHIP) ve a5 (doğrusal).
5. `5_dort_tohum_cizim.jpg` ve `6_dort_tohum_ham.jpg`: dört tohum, çizim ve gölgeli ham arazi.
6. `7_ham_arazi_42.png`: tohum 42, gölgeli ham arazi.

a4'ün görselleri `gorseller/a4_eski/` klasöründe.
