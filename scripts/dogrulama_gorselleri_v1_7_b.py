"""Aşama 2 doğrulama görselleri (görev §3.3). Hepsi tohum 42; kırpımlar en yüksek düzeyden (z2) 1:1.

Kullanım: python3 scripts/dogrulama_gorselleri_v1_7_b.py <v1.6 klasörü> <v1.7-b klasörü> <çıktı klasörü>
"""
import os
import sys
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
ESKI, YENI, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
BG, FG = (30, 28, 26), (240, 220, 180)
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
except Exception:
    FONT = ImageFont.load_default()
K = 560  # z2 kırpım kenarı (px) = 280 orta düzey px


def kirp(d, z, cx, cy, w=K, h=K):
    T = 512
    x0, y0 = int(cx - w // 2), int(cy - h // 2)
    im = Image.new("RGB", (w, h), BG)
    for ty in range(max(y0 // T, 0), (y0 + h - 1) // T + 1):
        for tx in range(max(x0 // T, 0), (x0 + w - 1) // T + 1):
            f = f"{d}/piramit/z{z}/x{tx}_y{ty}.png"
            if os.path.exists(f):
                im.paste(Image.open(f).convert("RGB"), (tx * T - x0, ty * T - y0))
    return im


def pano(hucre, sutun, cw, ch, baslik):
    sat = (len(hucre) + sutun - 1) // sutun
    S = Image.new("RGB", (sutun * (cw + 10) + 10, 44 + sat * (ch + 36) + 10), BG)
    d = ImageDraw.Draw(S)
    d.text((12, 10), baslik, fill=FG, font=FONT)
    for i, (et, im) in enumerate(hucre):
        x = 10 + (i % sutun) * (cw + 10)
        y = 44 + (i // sutun) * (ch + 36)
        d.text((x, y + 6), et, fill=FG, font=FONT)
        if im.size != (cw, ch):
            im = im.resize((cw, ch), Image.LANCZOS)
        S.paste(im, (x, y + 32))
    return S


def veri(d):
    j = json.load(open(f"{d}/ornek_harita_veri.json", encoding="utf-8"))
    el = np.asarray(Image.open(f"{d}/katman_yukseklik.png"), dtype=np.float32) / 65535 * 2 - 1
    return j, el


J6, E6 = veri(ESKI)
J7, E7 = veri(YENI)
R6 = J6["su"]["nehirler"]
R7 = J7["su"]["nehirler"]
NEM = np.asarray(Image.open(f"{YENI}/katman_nem.png"), dtype=np.float32) / 65535
for r in R6 + R7:
    r["_p"] = np.asarray(r["cizgi"], float)
    r["_L"] = float(np.hypot(*np.diff(r["_p"], axis=0).T).sum()) if len(r["_p"]) > 1 else 0.0
by6 = {r["id"]: r for r in R6}
by7 = {r["id"]: r for r in R7}


def golge(el, out_w=2200):
    e = cv2.resize(el, (out_w, int(out_w * el.shape[0] / el.shape[1])), interpolation=cv2.INTER_AREA)
    gy, gx = np.gradient(ndimage.gaussian_filter(e, 1.0))
    sh = np.clip(0.62 + (gx - gy) * 20, 0, 1.35)
    v = np.where(e > 0, 0.40 + 0.60 * np.clip(e, 0, 1) ** 0.5, 0.22 + 0.30 * (e + 1))
    rgb = np.stack([v * sh, v * sh * 0.96, np.where(e > 0, v * sh * 0.86, v * sh * 1.4)], -1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8), out_w / el.shape[1]


# 1) Nehir ağı haritası
def ag(J, el, R):
    img, f = golge(el)
    img = np.ascontiguousarray(img)
    q86 = np.quantile(el[el > 0], 0.86)
    e = cv2.resize(el, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    img[(e >= q86)] = (img[(e >= q86)] * 0.75 + np.array([150, 110, 90]) * 0.25).astype(np.uint8)
    for lk in J["su"]["goller"]:
        if len(lk.get("cokgen", [])) >= 3:
            c = (np.asarray(lk["cokgen"]) * f).astype(np.int32)
            col = (235, 235, 235) if lk.get("tuz_golu") else ((120, 220, 255) if lk.get("buzul_golu") else (60, 110, 210))
            cv2.fillPoly(img, [c], col)
    for r in sorted(R, key=lambda r: r.get("maks_akis", 0)):
        p = r["_p"] * f
        if len(p) < 2:
            continue
        ana = r["bagli_oldugu_nehir_id"] is None or r["bagli_oldugu_nehir_id"] < 0
        th = 2 if ana and r["_L"] > 200 else 1
        col = (20, 50, 190) if ana else (40, 100, 230)
        cv2.polylines(img, [np.round(p * 8).astype(np.int32)], False, col, th, cv2.LINE_AA, shift=3)
    for r in R:
        p = r["_p"] * f
        if len(p) < 2:
            continue
        ana = r["bagli_oldugu_nehir_id"] is None or r["bagli_oldugu_nehir_id"] < 0
        if ana and r["_L"] > 150:
            cv2.circle(img, tuple(np.round(p[-1]).astype(int)), 2, (40, 200, 40), -1)   # kaynak
            cv2.circle(img, tuple(np.round(p[0]).astype(int)), 2, (230, 60, 40), -1)    # ağız
    return Image.fromarray(img)


pano([("v1.6", ag(J6, E6, R6)), ("v1.7-b", ag(J7, E7, R7))], 1, 2200, 1500,
     "1. Nehir ağı (gölgeli yükseklik; dağlar kahverengi; yeşil nokta kaynak, kırmızı ağız; beyaz göl = tuz gölü, açık mavi = buzul gölü)"
     ).save(f"{OUT}/1_nehir_agi.jpg", quality=86)


def z2c(p):
    return int(p[0] * 2), int(p[1] * 2)


# 2) Birleşimler: en büyük akışlı kol ağızları (v1.7-b'de biri iki büyük nehrin birleşimi)
def birlesimler(R, by, n=4):
    kol = [r for r in R if r["bagli_oldugu_nehir_id"] is not None and r["bagli_oldugu_nehir_id"] >= 0 and not r.get("dagitici")]
    kol.sort(key=lambda r: -r.get("maks_akis", 0))
    secim, out = [], []
    for r in kol:
        c = r["_p"][0]
        if all(np.hypot(*(c - s)) > 300 for s in secim):
            secim.append(c)
            out.append(c)
        if len(out) >= n:
            break
    return out


h2 = []
for c6, c7 in zip(birlesimler(R6, by6), birlesimler(R7, by7)):
    h2 += [("v1.6", kirp(ESKI, 2, *z2c(c6))), ("v1.7-b", kirp(YENI, 2, *z2c(c7)))]
pano(h2, 2, K, K, "2. Birleşimler (z2, 1:1). İlk satır: en büyük iki akışın birleşimi").save(f"{OUT}/2_birlesimler.jpg", quality=86)

# 3) Göller: giriş-çıkışlı, buzul, tuz
G7 = J7["su"]["goller"]
G6 = J6["su"]["goller"]
sec7 = []
gc = [g for g in G7 if g.get("giren_nehirler") and g.get("cikan_nehir") is not None]
if gc:
    sec7.append(("giriş ve çıkışlı göl", max(gc, key=lambda g: g["alan_px"])))
gb = [g for g in G7 if g.get("buzul_golu")]
if gb:
    sec7.append(("buzul gölü", gb[0]))
gt = [g for g in G7 if g.get("tuz_golu")]
if gt:
    sec7.append(("tuz gölü", max(gt, key=lambda g: g["alan_px"])))
G6s = sorted(G6, key=lambda g: -g["alan_px"])
h3 = []
for k, (ad, g) in enumerate(sec7):
    g6 = G6s[min(k, len(G6s) - 1)]
    h3 += [(f"v1.6 göl", kirp(ESKI, 2, int(g6["merkez"]["x"] * 2), int(g6["merkez"]["y"] * 2))),
           (f"v1.7-b {ad}", kirp(YENI, 2, int(g["merkez"]["x"] * 2), int(g["merkez"]["y"] * 2)))]
pano(h3, 2, K, K, "3. Göller (z2, 1:1)").save(f"{OUT}/3_goller.jpg", quality=86)

# 4) Ağızlar: iki delta, iki haliç, bir küçük kıyı deresi
ag7 = J7["su"].get("agizlar", [])
d7 = [m for m in ag7 if m["tur"] == "delta"][:2]
hl7 = [m for m in ag7 if m["tur"] == "halic"][:2]
kucuk = [r for r in R7 if (r["bagli_oldugu_nehir_id"] < 0) and r.get("agiz_turu") == "deniz" and 60 < r["_L"] < 200]
m6 = sorted([r for r in R6 if r["bagli_oldugu_nehir_id"] is None or r["bagli_oldugu_nehir_id"] < 0], key=lambda r: -r.get("maks_akis", 0))
h4 = []
yerler = [(f"delta", m["nokta"]) for m in d7] + [(f"haliç", m["nokta"]) for m in hl7] + ([("küçük kıyı deresi", kucuk[0]["_p"][0].tolist())] if kucuk else [])
for k, (ad, pt) in enumerate(yerler):
    r6 = m6[min(k, len(m6) - 1)] if ad != "küçük kıyı deresi" else min(m6, key=lambda r: abs(r["_L"] - 120))
    h4 += [("v1.6 ağız", kirp(ESKI, 2, *z2c(r6["_p"][0]))), (f"v1.7-b {ad}", kirp(YENI, 2, *z2c(pt)))]
pano(h4, 2, K, K, "4. Ağızlar (z2, 1:1)").save(f"{OUT}/4_agizlar.jpg", quality=86)


# 5) Dağda kaynak ve vadi: dağ pikselinde en çok nehir uzunluğu olan pencere
def dag_yeri(R, el):
    q86 = np.quantile(el[el > 0], 0.86)
    best, bc = -1, None
    pts = np.vstack([r["_p"] for r in R if len(r["_p"]) > 1])
    hz = el[np.clip(pts[:, 1].astype(int), 0, el.shape[0] - 1), np.clip(pts[:, 0].astype(int), 0, el.shape[1] - 1)] >= q86
    P = pts[hz]
    if len(P) == 0:
        return pts[0]
    from scipy.spatial import cKDTree
    t = cKDTree(P)
    cnt = np.array([len(x) for x in t.query_ball_point(P[::10], 140)])
    return P[::10][int(np.argmax(cnt))]


h5 = [("v1.6", kirp(ESKI, 2, *z2c(dag_yeri(R6, E6)), 800, 800)), ("v1.7-b", kirp(YENI, 2, *z2c(dag_yeri(R7, E7)), 800, 800))]
pano(h5, 2, 800, 800, "5. Dağ kuşağından inen dere ağı (z2, 1:1)").save(f"{OUT}/5_dag_kaynak.jpg", quality=86)


# 6) Ovadaki menderes: en büyük nehrin en düşük eğimli 300 px'lik kesimi
def ova_yeri(R, el):
    r = max([r for r in R if r["_L"] > 300], key=lambda r: r.get("maks_akis", 0) * min(r["_L"], 600))
    p = r["_p"]
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    z = el[np.clip(p[:, 1].astype(int), 0, el.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, el.shape[1] - 1)]
    best, bi = 1e9, 0
    for i in range(len(p)):
        j = np.searchsorted(s, s[i] + 300)
        if j >= len(p):
            break
        sl = abs(z[i] - z[j]) / 300
        if sl < best:
            best, bi = sl, (i + j) // 2
    return p[bi]


h6 = [("v1.6", kirp(ESKI, 2, *z2c(ova_yeri(R6, E6)), 800, 800)), ("v1.7-b", kirp(YENI, 2, *z2c(ova_yeri(R7, E7)), 800, 800))]
pano(h6, 2, 800, 800, "6. Ovadaki menderes: büyük bir nehrin en düşük eğimli kesimi (z2, 1:1)").save(f"{OUT}/6_ova_menderes.jpg", quality=86)

# 7) Yakınlık düzeyleri: aynı yer z0, z1, z2 (aynı alan; z0 ve z1 büyütülmeden)
c7 = birlesimler(R7, by7, 1)[0]
c6 = birlesimler(R6, by6, 1)[0]
h7 = []
for ad, d, c in (("v1.6", ESKI, c6), ("v1.7-b", YENI, c7)):
    for z, f in ((0, 0.5), (1, 1.0), (2, 2.0)):
        a = int(800 * f / 2)
        h7.append((f"{ad} z{z}", kirp(d, z, int(c[0] * f), int(c[1] * f), a, a)))
pano(h7, 3, 400, 400, "7. Yakınlık düzeyleri: aynı alan z0 / z1 / z2 (gösterimde aynı boya getirildi)").save(f"{OUT}/7_yakinlik.jpg", quality=86)


# 8) Kurak bölge: en kurak bölgeyi geçen en büyük nehir
def kurak_yer(R, nem):
    m1 = np.quantile(nem[nem > 0], 0.15)
    best, bp = -1, None
    for r in R:
        p = r["_p"]
        if len(p) < 20:
            continue
        v = nem[np.clip(p[:, 1].astype(int), 0, nem.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, nem.shape[1] - 1)]
        k = v < m1
        if k.sum() > 20 and r.get("maks_akis", 0) > best:
            best, bp = r.get("maks_akis", 0), p[np.where(k)[0][len(np.where(k)[0]) // 2]]
    return bp


k7 = kurak_yer(R7, NEM)
k6 = kurak_yer(R6, NEM)
h8 = []
if k6 is not None:
    h8.append(("v1.6 (aynı nem katmanına göre)", kirp(ESKI, 2, *z2c(k6), 800, 800)))
if k7 is not None:
    h8.append(("v1.7-b", kirp(YENI, 2, *z2c(k7), 800, 800)))
if h8:
    pano(h8, 2, 800, 800, "8. Kurak bölge ve onu geçen dışarıdan beslenen nehir (z2, 1:1)").save(f"{OUT}/8_kurak.jpg", quality=86)
print("tamam")
