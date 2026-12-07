"""Önbellekteki araziyle yalnız çizimi (renderer) çalıştırır; önce/sonra karşılaştırması üretir.

    .venv/bin/python araclar/hizli_cizim.py --seed 42                      # L0, 2200×1500 tam harita
    .venv/bin/python araclar/hizli_cizim.py --duzey 1 --kirp 0.40,0.15,0.25,0.25
                                                                           # L1'den bir pencere (oranlar: x,y,g,y)
Çıktı: cikti_dene/<etiket>.png. Aynı etiketle önceki çıktı varsa
cikti_dene/<etiket>_karsilastirma.jpg (solda önce, sağda sonra) yazılır.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
from PIL import Image

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)

from harita_motoru import renderer as R  # noqa: E402

DUZEYLER = {0: (2200, 1500), 1: (4400, 3000), 2: (8800, 6000)}


def ciz(veri: dict, duzey: int) -> np.ndarray:
    cfg, tect, clim, hydro, eco, provs = (veri[k] for k in ("cfg", "tect", "clim", "hydro", "eco", "provs"))
    assets = R.AssetLibrary()
    w_mat = R._compute_continuous_material_weights(cfg, tect, clim, hydro, eco)
    plan = R._compute_world_icon_plan(cfg, tect, clim, hydro, eco, provs, w_mat)
    cw, ch = DUZEYLER[duzey]
    img, _, _ = R._render_level_canvas(duzey, cw, ch, cfg, tect, hydro, eco, provs, assets, w_mat, plan,
                                       show_borders=True)
    return img


def kirp(img: np.ndarray, oran: str | None) -> np.ndarray:
    if not oran:
        return img
    x, y, g, y2 = (float(v) for v in oran.split(","))
    h, w = img.shape[:2]
    return img[int(y * h):int((y + y2) * h), int(x * w):int((x + g) * w)]


def karsilastir(once: str, sonra: str, hedef: str, en: int = 2400) -> None:
    a, b = Image.open(once).convert("RGB"), Image.open(sonra).convert("RGB")
    yuk = round(a.height * (en / 2) / a.width)
    a, b = a.resize((en // 2, yuk)), b.resize((en // 2, yuk))
    tuval = Image.new("RGB", (en + 8, yuk), (255, 255, 255))
    tuval.paste(a, (0, 0))
    tuval.paste(b, (en // 2 + 8, 0))
    tuval.save(hedef, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duzey", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--kirp", default=None, help="x,y,genişlik,yükseklik (0–1 oran)")
    ap.add_argument("--etiket", default=None)
    a = ap.parse_args()

    yol = os.path.join(KOK, ".onbellek", f"tohum_{a.seed}.pkl")
    if not os.path.exists(yol):
        sys.exit(f"Önbellek yok: önce  .venv/bin/python araclar/onbellek_uret.py --seed {a.seed}")
    with open(yol, "rb") as f:
        veri = pickle.load(f)

    t0 = time.time()
    img = kirp(ciz(veri, a.duzey), a.kirp)
    etiket = a.etiket or f"t{a.seed}_L{a.duzey}" + ("_kirp" if a.kirp else "")
    klasor = os.path.join(KOK, "cikti_dene")
    os.makedirs(klasor, exist_ok=True)
    hedef = os.path.join(klasor, f"{etiket}.png")
    onceki = os.path.join(klasor, f"{etiket}_onceki.png")
    if os.path.exists(hedef):
        os.replace(hedef, onceki)
    Image.fromarray(img).save(hedef, compress_level=3)
    print(f"Çizim: {hedef} ({time.time() - t0:.1f} s)")
    if os.path.exists(onceki):
        k = os.path.join(klasor, f"{etiket}_karsilastirma.jpg")
        karsilastir(onceki, hedef, k)
        print(f"Karşılaştırma: {k}")


if __name__ == "__main__":
    main()
