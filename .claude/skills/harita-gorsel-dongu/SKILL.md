---
name: harita-gorsel-dongu
description: Harita motorunda görsel değişikliği hızlı ve ölçülebilir yapma döngüsü — araziyi bir kez önbelleğe al, yalnız çizimi saniyeler içinde yeniden üret, aynı pencerenin önce/sonra karşılaştırmasını kullanıcıya gönder, belirlenimciliği koru. renderer.py ya da simge/renk/yazı değişikliği yaparken, "dene", "göster", "nasıl görünüyor", "önce sonra" geçtiğinde kullan.
---

# Görsel deneme döngüsü

Tam üretim (`harita_uret.py`) ~4–5 dk ve ~5 GB bellek. Çizim denemesi için bunu her seferinde çalıştırma.

## Kurulum (oturum başına bir kez)
```bash
python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt   # yoksa
.venv/bin/python araclar/onbellek_uret.py --seed 42                      # arazi 1–5. aşama → .onbellek/tohum_42.pkl
```
Arazi kodu (tectonics / climate / hydrology / ecology / provinces) değişirse önbelleği yeniden üret.
Yalnız renderer değişiyorsa önbellek geçerli.

## Döngü
1. **Sorunlu pencereyi seç** ve sabitle (aynı pencere hep karşılaştırılır):
   - Genel bakış: `--duzey 0` (2200×1500)
   - Ayrıntı: `--duzey 1 --kirp x,y,g,y` (0–1 oran; ör. `0.40,0.15,0.25,0.25`)
2. Değişiklikten önce çiz: `.venv/bin/python araclar/hizli_cizim.py --duzey 1 --kirp ... --etiket dag_kusagi`
3. Kodu değiştir.
4. Aynı komutu tekrar çalıştır → `cikti_dene/dag_kusagi_karsilastirma.jpg` (sol önce, sağ sonra).
5. Görseli Read ile kendin incele (`harita-cizim` kontrol listesi), sonra SendUserFile ile kullanıcıya gönder.
6. Kullanıcı onaylarsa commit; onaylamazsa geri al.

## Kurallar
- Kullanıcıya gönderilen görseller deviceScaleFactor gerektirmez; doğrudan PNG/JPG. Büyük PNG yerine ≤2400 px JPG.
- Bir turda tek sorun; karşılaştırmada başka şeyin değişmediğini kontrol et.
- Rastgelelik yalnız `np.random.default_rng(tohum + sabit)` ile; `random` / saat / dict sırası kullanma.
  Aynı tohum iki kez çizildiğinde piksel piksel aynı olmalı (`np.array_equal`).
- Tam üretim ve ölçüm (`scripts/olcum_v1_7.py`) yalnız tur sonunda, birleştirmeden önce.
- Çıktı klasörleri (`cikti*/`, `.onbellek/`) git'e girmez.
