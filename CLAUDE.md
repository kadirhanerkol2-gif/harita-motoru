# Harita Motoru — geliştirici rehberi

Oyun için prosedürel fantastik dünya haritası üreteci (Python + C çekirdeği). İK aracıyla (`no1`) ilgisi YOK.
Kullanıcı Türkçe konuşur; cevaplar kısa, tek soru. Kod tanımlayıcıları karışık (İngilizce/Türkçe), yorum ve belgeler Türkçe.

## Yapı
- `harita_uret.py` — giriş: tektonik → iklim → hidroloji → ekoloji → bölgeler → çizim (`harita_motoru/renderer.py`).
- `harita_motoru/_fastscape.c` — peyzaj evrimi + akış çekirdeği (gcc ile ilk çalıştırmada derlenir).
- `harita_motoru/assets/` — doku ve simgeler (yerel, ağ yok).
- `scripts/` — ölçüm ve doğrulama görselleri. `araclar/` — hızlı geliştirme araçları (önbellek, hızlı çizim).
- Belgeler: `KULLANIM_KLAVUZU.md`, `TESLIM_NOTU_*.md`.

## Beceriler (`.claude/skills/`)
- `harita-cizim` — görünüşe dokunan her işten önce oku.
- `harita-gorsel-dongu` — önbellek + hızlı çizim + önce/sonra karşılaştırma döngüsü.

## Kurallar
- Belirlenimcilik: aynı tohum → aynı çıktı. Ağ erişimi yok, harici font/CDN yok.
- Görünüş değişikliğinde önce 2–3 seçenekli görsel taslak, kullanıcı seçer.
- Bağımlılıklar `requirements.txt` (sürümler sabit); ayrı sanal ortam `.venv`.
