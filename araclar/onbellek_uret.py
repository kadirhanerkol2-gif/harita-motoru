"""Arazi zincirini (1–5. aşama) bir kez çalıştırıp sonucu önbelleğe yazar.

Çizim (renderer) üzerinde çalışırken her denemede 4 dakikalık araziyi yeniden
üretmemek için: önce bu betik, sonra `araclar/hizli_cizim.py`.

    .venv/bin/python araclar/onbellek_uret.py --seed 42
"""
import argparse
import os
import pickle
import sys
import time

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)

from harita_motoru.config import MapConfig  # noqa: E402
from harita_motoru.tectonics import generate_tectonics  # noqa: E402
from harita_motoru.climate import generate_climate  # noqa: E402
from harita_motoru.hydrology import generate_hydrology  # noqa: E402
from harita_motoru.ecology import generate_geology_and_biomes  # noqa: E402
from harita_motoru.provinces import generate_provinces  # noqa: E402
from harita_uret import set_province_river_flags  # noqa: E402


def onbellek_yolu(seed: int) -> str:
    return os.path.join(KOK, ".onbellek", f"tohum_{seed}.pkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = MapConfig(seed=a.seed, width=4400, height=3000, target_land_ratio=0.43,
                    num_continents=3, target_provinces=2140, num_rivers=95, volcano_count=10)
    t0 = time.time()
    tect = generate_tectonics(cfg)
    clim = generate_climate(cfg, tect)
    hydro = generate_hydrology(cfg, tect, clim)
    eco = generate_geology_and_biomes(cfg, tect, clim, hydro)
    provs = generate_provinces(cfg, tect, clim, hydro, eco)
    set_province_river_flags(cfg, hydro, provs)

    yol = onbellek_yolu(a.seed)
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    with open(yol, "wb") as f:
        pickle.dump({"cfg": cfg, "tect": tect, "clim": clim, "hydro": hydro, "eco": eco, "provs": provs}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Önbellek yazıldı: {yol} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
