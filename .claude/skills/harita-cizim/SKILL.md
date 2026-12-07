---
name: harita-cizim
description: Fantastik / el çizimi dünya haritası görselleştirme bilgisi — rölyef gölgeleme, renk kademeleri, dağ / tepe / orman simgelerinin yerleşimi, kıyı ve su işlemesi, özel bölge (anomali) gösterimi, yazı (etiket) yerleşimi, yakınlaştırma düzeylerine göre ayrıntı. Harita motorunun çizimine (harita_motoru/renderer.py), simge planına ya da harita görünüşüne dokunan HER işte, kod yazmadan önce oku. "Harita kötü görünüyor", "simgeler", "dağlar", "renkler", "yazılar", "kıyı", "orman" geçtiğinde kullan.
---

# Harita çizimi: kurallar ve teknikler

Amaç: oyunda okunaklı, el çizimi hissi veren, verinin (yükseklik, nem, biyom, nehir, bölge) doğru okunduğu harita.
Kötü haritanın neredeyse her zaman nedeni **veri değil çizimdir**: simge fazlalığı, katman sırası, renk disiplinsizliği.

## 0. Önce bak, sonra değiştir
- Her değişiklikten önce ve sonra aynı pencereyi çiz (bkz. `harita-gorsel-dongu` becerisi). Tahminle düzeltme yok.
- Bir turda **tek** görsel sorunu çöz; karşılaştırma görseliyle kullanıcıya göster.
- Görünüşü belirgin değişecekse önce 2–3 seçenekli taslak göster, kullanıcı seçsin.

## 1. Katman sırası (alttan üste)
1. Kâğıt / zemin dokusu (çok hafif; desen veriyi bastırmamalı)
2. Deniz: derinliğe göre 2–4 kademe ton (sığ açık, derin koyu); deniz dokusunun kontrastı DÜŞÜK
3. Kara zemin rengi: biyom rengi × yükseklik kademesi (hipsometrik ton, çok hafif)
4. **Rölyef gölgesi (hillshade)** — karanın "düz bej" görünmemesinin asıl çaresi
5. Orman kütleleri (doku / kenar çizgisi), bataklık, çöl kumulu gibi alan işaretleri
6. Nehirler ve göller (kollar ince → ağıza doğru kalın)
7. Kıyı çizgisi + kıyı dalga halkaları (2–3 ince, dışa doğru solan çizgi)
8. Simgeler (dağ, tepe, volkan, tek ağaçlar) — y'ye göre sıralı çizilir (arkadakiler önce)
9. Sınırlar (kesikli, ince, düşük kontrast)
10. Yazılar (en üstte; arkada hafif kâğıt rengi hale)

## 2. Rölyef gölgesi
- Yükseklikten eğim/bakı: `gx, gy = np.gradient(z * dikey_abartma)`; ışık KB (azimut 315°, yükseklik 45°).
- Tek yönlü gölge sert durur; **çok yönlü** (ör. 225°, 270°, 315°, 360° ağırlıklı ortalama) daha el çizimi.
- Gölgeyi renge **çarpma** (multiply) ile uygula, 0.25–0.45 güçte; ışık tarafını hafif açmak (screen) kabartmayı artırır.
- Düz ovalarda gölge ≈ 0 olmalı → ovalar düz ve sakin görünür. Bu yüzden ovalara simge serpmek YANLIŞ.
- Gölgeyi 1–2 px Gauss ile yumuşat; piramidin her düzeyinde aynı ışık yönü.

## 3. Renk disiplini
- En çok 8–10 ana zemin rengi; doygunluk düşük, birbirine yakın değerler (suluboya hissi).
- Biyom geçişleri yumuşak (gürültüyle bozulmuş sınır, 10–30 px karışım); keskin poligon kenarı yok.
- Özel / fantastik bölgeler (anomali) **dökülmüş boya lekesi gibi dolgu OLMAMALI**: ya ince tarama (hatch) + net
  kenar çizgisi + küçük simge kümesi, ya da zemin rengine %15–25 karışan ton. Bulanık, doygun leke = en kötü görünüm.
- Kontrast hiyerarşisi: yazı > kıyı çizgisi > nehir > dağ simgesi > orman > zemin > deniz dokusu.

## 4. Simge yerleşimi (en sık hata)
- **Simge yalnız rölyefin gerektirdiği yerde.** Tepe simgesi: yerel rölyef (ör. 15–25 px pencerede maks−min) belli bir
  eşiğin üstünde VE dağ değil. Düz ova (düşük eğim) → simge yok, yalnız zemin rengi / ince çimen dokusu.
- **Yoğunluk sınırı:** Poisson disk (Bridson) aralığı simge boyunun 0.7–1.0 katı; üst üste binme ≤ %30.
- **Dağlar sırt boyunca:** sırt hattını çıkar (yükseklik + eğrilik ya da akış birikimi düşük, yükseklik yüksek
  hücreler), simgeleri bu hat boyunca diz; boyut yüksekliğe göre (zirvede büyük, eteklerde küçük); eteklerde tepe simgesine geç.
- Simgeleri **y'ye göre sırala** (üstteki/arkadaki önce çizilir), hafif rastgele ölçek ±%15, yatay ayna, renk ±%5.
- Dağ simgesinin gölgeli yüzü rölyef gölgesiyle aynı tarafta olmalı (ışık KB → gölge GD).
- Orman: tek tek ağaç serpme yerine **kütle** — orman maskesini yumuşat, içini sık ağaç dokusu / tepeden görünen
  taç kümeleriyle doldur, kenara bir sıra belirgin ağaç koy. Seyrek ağaç yalnız orman kenarında ve savanda.
- Süs simgeleri (pembe ağaç, kaya vb.) seyrek ve anlamlı: bir bölgeye "kimlik" verecek kadar, halı gibi değil.
- Nehir, göl, kıyı ve yazı alanına simge konmaz (maske ile dışla; nehre ≥ 1 simge yarıçapı uzaklık).

## 5. Su
- Kıyı çizgisi: koyu, 1.5–2.5 px (L1), hafif titrek (el çizimi), Chaikin ile yumuşatılmış.
- Kıyı halkaları: kıyıdan 6, 14, 24 px uzaklıkta, giderek incelen ve solan çizgiler (mesafe dönüşümü ile).
- Sığ su bandı: kıyıdan uzaklığa göre açık → koyu geçiş.
- Nehirler: genişlik akışla artar, kaynakta incelir; renk denizle aynı aile ama biraz koyu; göller kıyı çizgili.

## 6. Yazılar (etiket)
- Hiyerarşi: okyanus (büyük, aralıklı, italik) > kıta / krallık > deniz / körfez > dağ sırası (sırt boyunca eğik) >
  bölge > nehir (nehir eğrisi boyunca) > şehir.
- Çarpışma önleme: aday konumlar + puanlama (öncelik, çakışma, kenar) — basit açgözlü yerleştirme yeterli.
- Font yerel dosya olmalı (ağ yok); serif / el yazısı benzeri. Yazının arkasına 2–3 px kâğıt renginde hale.
- Ad üretimi tohumdan belirlenimci (hece tabanlı); Türkçe ses düzenine uygun hece havuzu.

## 7. Yakınlaştırma düzeyleri (piramit z0/z1/z2)
- z0 (2200×1500, genel bakış): simge sayısı az, yalnız büyük sıradağlar, okyanus/kıta yazıları, ana nehirler.
- z1: tepe, orman kenarı, orta nehirler, bölge adları.
- z2: tek ağaçlar, küçük dereler, şehir adları, ince sınırlar.
- Aynı simge her düzeyde aynı dünyasal konumda olmalı (z2'de ek simgeler eklenir, var olanlar kaybolmaz/kaymaz).

## 8. Kontrol listesi (her görsel değişiklikten sonra)
- [ ] Düz ovalarda simge halısı yok
- [ ] Dağlar sırt boyunca, kesintisiz kuşak gibi okunuyor
- [ ] Kara düz bej değil; rölyef görünüyor
- [ ] Anomali bölgeleri leke gibi değil, net kenarlı
- [ ] Deniz dokusu karayla yarışmıyor
- [ ] Nehirler kıyıda bitiyor, simgelerin altında kalmıyor
- [ ] Aynı tohum aynı görseli veriyor (belirlenimcilik)
