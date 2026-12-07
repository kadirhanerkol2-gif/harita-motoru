# Harita Motoru v1.7.0-b — Kullanım Kılavuzu

## 1. Kurulum

Motor Python 3.10 veya üstüyle çalışır. İnternet erişimi ve GPU gerekmez.

```bash
pip install -r requirements.txt
```

**Sistem gereksinimi: C derleyicisi.** Peyzaj evrimi C99 ile yazılmış bir çekirdekte (`harita_motoru/_fastscape.c`) çalışır. Çekirdek ilk çalıştırmada şu komutla derlenir:

```bash
gcc -O2 -std=c99 -ffp-contract=off -shared -fPIC -lm
```

- `-ffp-contract=off` bayrağı, farklı işlemcilerde kayan nokta sonuçlarının aynı çıkması için çarpma–toplama birleştirmesini kapatır.
- **Derleyici yoksa motor açık bir hatayla durur.** Saf Python yolu aynı haritayı üretmediği için kullanılmaz (belirlenimcilik, K25).
- Derleyici kurulumu:
  - Debian/Ubuntu: `apt install gcc`
  - macOS: `xcode-select --install`

## 2. Harita ve döşeme piramidi üretimi

```bash
python3 harita_uret.py --seed 42 --output-dir cikti
```

Tohum 42 için süre yaklaşık 4–4,5 dakika, tepe bellek yaklaşık 5 GB (2 çekirdekli makinede).

## 3. Çıktılar

- **`ornek_harita_veri.json`:**
  - Bölgeler, kayalıklar, nehirler, göller, volkanlar, anomali sahaları.
  - Levhalar (`levhalar`) ve levha sınırları (`levha_sinirlari`).
  - Adalar ve kökenleri (`adalar`).
  - Erozyon kaydı (`erozyon`): adımlar, `u_maks`, `son_dt`, kararlılık, deniz seviyesi kayması.
  - Arazi denemesi sayısı (`arazi_denemesi`).
- **`piramit/z{z}/x{x}_y{y}.png`** ve **`piramit_tanim.json`:** üç düzeyli döşeme piramidi (2200×1500, 4400×3000, 8800×6000), 512×512 döşemeler.
- **Raster katmanlar** (4400×3000). 16 bit katmanlarda değer = v / 65535 × 2 − 1.

  | Katman | Biçim | İçerik |
  |---|---|---|
  | `katman_yukseklik.png` | 16 bit | Nehir yatakları oyulmuş son yükseklik |
  | `katman_yukseklik_ham.png` | 16 bit | Nehirden önceki arazi |
  | `katman_erozyon.png` | 16 bit | Peyzaj evriminin son adımı |
  | `katman_erozyon_onceki.png` | 16 bit | Sondan bir önceki adım |
  | `katman_yukselme.png` | 16 bit | Yükselme hızı U / `erozyon.u_maks` |
  | `katman_levha.png` | 8 bit | Levha numarası |
  | `katman_kiyi_tipi.png` | 8 bit | 0 yok, 1 kumsal, 2 falez, 3 kayalık, 4 fiyort, 5 bataklık, 6 haliç, 7 delta, 8 lagün |
  | `katman_nehir.png` | 8 bit | Çizilen nehir maskesi: 0 yok, >0 nehir (değer = 1 + 10 × genişlik) |
  | `katman_nem.png` | 16 bit | Nem alanı [0, 1] (değer / 65535) |
  | `katman_biyom_renk.png` | RGB | Biyom rengi |
  | `katman_bolge_kimlik.png` | RGB24 | Bölge no = (R << 16) \| (G << 8) \| B |
  | `katman_anomali.png` | 8 bit | Anomali sahası numarası |
  | `katman_baskin_malzeme.png` | 8 bit | En ağırlıklı malzeme numarası |
  | `katman_gecis.png` | 8 bit | Geçiş katsayısı |

  `katman_yukseklik_ham` ile `katman_erozyon` arasındaki ilişki yalnızca doğrusaldır: karada ve denizde ayrı birer çarpan; çarpanlar JSON'da kayıtlı.

## 4. Arazi süreç zinciri

`harita_motoru/tectonics.py`, adım adım:

1. **Kabuk alanı.** Spektral üssü β = 2,18 olan tek bir güç yasası gürültü alanı. Kıtalar, bu alanın kara oranını (%43) veren yüzdeliğin üstünde kalan kısmıdır.
   - Harita kenarında dar bir incelme bandı, kıyıyı okyanusla çevreler.
   - Kabul/ret denetimi, kıyının harita kenarına paralel düz çizgiye döndüğü adayları eler. Denetim orta düzeye büyütülmüş kıyı üzerinde yapılır; eşik `DUZ_KIYI_MAKS`.
2. **Levhalar.** Poisson diskiyle dağılmış merkezler, bükülmüş Voronoi hücreleri ve rastgele hızlar.
   - Sınır türü, göreli hızın sınıra dik bileşeninden çıkar: yakınsak, ıraksak, dönüşüm, eski kenet.
   - Levhalar kabuktan bağımsızdır.
3. **Yükselme hızı.** Sınırlardan türetilir: kıta–kıta kuşağı ve platosu, okyanus–kıta kuşağı, kenet, rift çukuru ve omuzları, volkanlar.
   - `U_OLCEK = 0,085` bütün tektonik hızları ölçekler. Akarsu gücü yasasında (n = 1) tepki süresi U'dan bağımsızdır; ölçek yalnızca kararlı hâldeki yükseklikleri belirler (doruklar ~0,9–1,0).
4. **Başlangıç yüksekliği.**
   - Kıtasal kabuk alçak bir platformdur (deniz seviyesinin hemen üstü).
   - Deniz tarafında profil sırayla: kıyı yüzü (−0,035), değişken genişlikte sahanlık (−0,07'ye kadar; etkin okyanus–kıta sınırlarında dar), kıta yamacı, abisal düzlük (yaklaşık −0,47).
   - Okyanus ortası sırtı yalnızca derin okyanusta yükselir.
   - Volkanik adalar su altında geniş bir önlükle çevrilidir.
5. **Peyzaj evrimi.** Yöntem: örtük Braun–Willett (2013) akarsu gücü, Holmgren çok yönlü akış (MFD), öncelikli taşkın ve 9 noktalı yamaç yayınımı. Üç ızgarada çalışır:

   | Izgara | Adım × dt | Pay |
   |---|---|---|
   | 550×375 | 28 × 0,115 | %25 |
   | 1100×750 | 32 × 0,115 | %29 |
   | 2200×1500 | 50 × 0,115 | %46 |

   - **Kıyıda yayınım Dirichlet sınırıyla yapılır:** kara ve deniz birbirini aşağı ya da yukarı çekmez.
   - **Izgara inceltilirken** başlangıç yüksekliğinin kaba ızgarada kaybolan ince bileşeni geri eklenir. Başlangıç kıyısı korunur.
6. **Geç epirojenik yükselme.** Evrimin bitişinden `EPI_ADIM = 10` adım önce, tektonik olarak sakin kıta içleri kıyıya menteşeli bir esnek bükülmeyle yükselir.
   - Kıyıda kalkış 0'dır; içeride `EPI_YUKSELME = 0,08` olur; menteşe uzunluğu `EPI_MENTESE = 25` sim px.
   - Etkin dağ kuşakları etkilenmez.
   - Bu olay, uzun evrimde taban seviyesine aşınmış kıta içlerini düz ovalar hâlinde deniz seviyesinin üstüne kaldırır. Büyük nehirler kıyıya yakın kesimde bu yüzeye gömülür.
7. **Son işlem.**
   - Deniz seviyesi kaydırılmaz; kıyı, erozyonun taban seviyesidir.
   - Kara ve deniz için ayrı birer doğrusal çarpan uygulanır (Ar28 = 1).

## 5. Bağımsız doğrulama

```bash
python3 scripts/olcum_v1_7.py --asama 1 --seeds 42 7 1071 99999 --output-dir cikti
```

## 6. Hidroloji (v1.7.0-b, `harita_motoru/hydrology.py`)

Nehirler 1. aşamanın arazisinden doğar. Süreç, adım adım:

1. **Buzul sirkleri.** Soğuk (sıcaklık ≤ 0,30) ve yüksek (karanın en yüksek %14'ü) dağlarda, kaynak derelerinin başına eşikli küçük çanaklar oyulur. Bunlar buzul gölü olur.
2. **Yönlendirme.** Öncelikli taşkın ve tek alıcılı akış ağacı (C çekirdeği: `hydro_route`, `hydro_order`, `hydro_accumulate`).
3. **Akış.** Her hücrenin yüzey akışı nemden ve yükseklikten gelir: `((nem − 0,15) / 0,85)² × (1 + 1,5 × yükseklik)`. Kurak bölgede akış yok denecek kadar azdır.
4. **Göller.** Doldurulan çukurlar (derinlik ≥ 0,0005, alan ≥ 20 sim px) göldür.
   - Su bütçesi açıksa göl, taşma noktasından tek bir çıkış nehriyle boşalır.
   - Giren akış buharlaşmayı karşılamıyorsa göl **tuz gölüdür**: çıkışı yoktur, yüzeyi bütçeye göre küçülür, çevresindeki kuru çanağın suyu göle akar.
5. **Kanal ağı.** Eğim–alan eşiği: `Q ≥ 250 × (S_ref / S)^1,5` (en az 3). Dik yerlerde küçük havzalar da dere başlatır. Kanal aşağı akışta kesintisizdir.
6. **Ağaç.** Her ağızdan yukarı doğru ayrıştırılır. Birleşimde, akışı en büyük dalın en az %30'u olan dallar içinde yukarı akış yolu en uzun olan ana daldır; diğerleri koldur.
7. **Geometri.**
   - Ham D8 yolu düzgünleştirilir.
   - Kaynak başında vadi tabanında olmayan kısım kırpılır: dereler vadiden iner.
   - Kol, ebeveyninin son yoluna 4 px'ten yaklaşmayan en alt noktasından Y biçimli bir eğriyle bağlanır. Ağız noktası ebeveynin orta hattının üzerindedir.
   - Aynı noktada birleşen kardeş kollarda küçüğü, büyüğüne ağzının biraz yukarısında katılır.
8. **Menderes.** Ova kesiminde (yatak eğimi < 4e-4 / px) Ferguson (1976) bozulmuş periyodik modeli kullanılır.
   - Akış yönünün vadi eksenine göre sapması, gürültüyle sürülen sönümlü bir salınıcıdır. Doğal dalga boyu `125 + 12 × genişlik` px'tir; gürültü her kıvrımı farklı yapar. Sabit bir sinüs eklenmez.
   - Genlik eğimle azalır, dik kesimde sıfırdır.
   - Nehir yalnızca kendi Voronoi hücresinde (kendisi ve kolları) ve kıyıdan/gölden uzakta göç eder; nehirler kesişmez.
   - Menderes kuşağı boyunca hafif bir taşkın düzlüğü oluşur.
9. **Ağızlar.** En büyük deniz ağızları arasında:
   - **Delta:** açık kıyı (önündeki yarım dairenin ≥ %70'i deniz), alçak kıyı ovası ve sığ su. Çökelti yelpazesi ve tepe noktasından kıyıya giden dağıtıcı kollar (`dagitici: true`).
   - **Haliç:** dik kıyı ve derin su. Ağız, denize doğru genişleyen bir huni olarak su altında kalır; nehir huninin başında biter.
10. **Yatak oyması.** Hafiftir: tekdüze azalan yatak profili, yumuşak kenarlı kesit; kıyıda oyma yoktur. Kıyı ovasında nehir boyunca doğal set vardır.
11. **Son denetim.**
    - Nehir denize ilk ulaştığı yerde biter; ağız kıyı çizgisindedir.
    - Göl ve deniz üstünde nokta kalmaz.
    - Kesişen iki nehirde küçüğü kesiştiği yerde büyüğüne katılır (yakalanma).

**Genişlik.** `0,9 × √(Q / 250)` px (orta düzey), en çok 8. 300 px'ten kısa nehirlerde en çok 3. Kaynakta en çok 1 px'ten başlar. Aşağı akışta azalmaz.

**JSON (`su.nehirler`).**
- `cizgi`: ağızdan (0) kaynağa. Dağıtıcı kollarda 0 = denizdeki ağız, son = delta tepe noktası.
- Noktasal `genislik` (orta düzey px) ve `akis`.
- `bagli_oldugu_nehir_id`, `dagitici`.
- `agiz_turu`: `deniz`, `gol`, `kol`, `delta`, `halic`, `dagitici`.
- `dokuldugu_gol`, `kaynak_gol`.

**JSON (`su.goller`).** `tuz_golu`, `buzul_golu`, `giren_nehirler`, `cikan_nehir`.

**JSON (`su.agizlar`).** Delta ve haliçlerin konumu.

**Bölgeler.** `nehir: true` ⇔ bölgede `katman_nehir.png` nehir pikseli var.

## 7. Aşama 2 ölçümü

```bash
python3 scripts/olcum_v1_7.py --asama 2 --seeds 42 7 1071 99999 --klasor cikti_{seed}
```

Teslim edilen dosyalar üzerinde çalışır (JSON, `katman_yukseklik`, `katman_yukseklik_ham`, `katman_nem`, `katman_nehir`, `katman_bolge_kimlik`). Tanımlar `scripts/olcum_asama2.py` içindedir.

Doğrulama görselleri:

```bash
python3 scripts/dogrulama_gorselleri_v1_7_b.py <v1.6 çıktısı> <v1.7-b çıktısı> gorseller
```
