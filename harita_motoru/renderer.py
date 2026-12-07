"""Harita Motoru v1.6.0 — Sürekli-Alan Geçişli Parşömen & Suluboya Çizim Motoru ve Döşeme Piramidi.

v1.6.0 Temel Yenilikler:
- Sürekli iklim/yükseklik/nem/kıyı alanlarından türeyen 23 malzemeli yumuşak splatting (Ge1–Ge4)
- 7 yeni el boyaması ekoton (ara) malzemesi + 7 çekirdek malzeme 2. varyantı (31 dikişsiz 1024x1024 doku)
- Vektör (Chaikin yumuşatmalı) kıyı ve göl konturları — 8800x6000'de sıfır merdiven basamağı (T7)
- Kaynaktan ağza (1-2px -> 16-22px) doğal incelen, kırıklı ince mürekkep kıyılı suluboya nehirler (T6)
- 12 adet zemine oturan el çizimi tepe varyantı (T8) ve tam haritada okunaklı sıradağ silueti (T9)
- Halesiz, organik damarlı fantastik sahalar (T5, F3 [4T] >= 20, G4 <= 60)
- Yeni ölçüm katmanları: katman_baskin_malzeme.png (4400x3000) ve katman_gecis.png (4400x3000)
"""

from __future__ import annotations

import json
import os
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .config import MapConfig, make_rng
from .noise import fbm_2d
from .tectonics import TectonicOutput
from .climate import ClimateOutput
from .hydrology import HydrologyOutput
from .ecology import EcologyOutput
from .provinces import ProvincesOutput

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
TEX_DIR = os.path.join(ASSETS_DIR, "textures")
ICO_DIR = os.path.join(ASSETS_DIR, "icons")

# 23 malzeme (0..22 — ASSETS_MANIFEST.json malzeme_numaralari ile birebir aynı!)
MATERIAL_NAMES = [
    "ocean_water",              # 0
    "grass_meadow",             # 1
    "farmland_plains",          # 2
    "desert_dunes",             # 3
    "dry_steppe",               # 4
    "forest_floor",             # 5
    "swamp_marsh",              # 6
    "tundra_snow",              # 7
    "rock_mountain",            # 8
    "volcanic_ash",             # 9
    "anom_phosphor",            # 10
    "anom_obsidian",            # 11
    "anom_geyser",              # 12
    "anom_crimson",             # 13
    "anom_amber",               # 14
    "anom_canyon",              # 15
    "ecotone_savanna_woodland", # 16
    "ecotone_scrubland",        # 17
    "ecotone_dry_meadow",       # 18
    "ecotone_rocky_foothill",   # 19
    "ecotone_coastal_dune",     # 20
    "ecotone_reed_margin",      # 21
    "ecotone_forest_edge",      # 22
]
MAT_IDX = {name: i for i, name in enumerate(MATERIAL_NAMES)}

# İkinci bağımsız el boyaması varyanta sahip çekirdek malzemeler (G5 tekrar kırıcı)
SECOND_VARIANTS = {
    "ocean_water": "ocean_water_v2",
    "grass_meadow": "grass_meadow_v2",
    "desert_dunes": "desert_dunes_v2",
    "dry_steppe": "dry_steppe_v2",
    "forest_floor": "forest_floor_v2",
    "tundra_snow": "tundra_snow_v2",
    "rock_mountain": "rock_mountain_v2",
}

SAKURA_BIOMES = {38, 39, 40, 41, 42}


class AssetLibrary:
    """31 dikişsiz 1024x1024 suluboya dokuyu ve 72 saydam el çizimi simgeyi yükler."""

    def __init__(self):
        self.parchment = np.array(
            Image.open(os.path.join(TEX_DIR, "parchment_paper.png")).convert("RGB"),
            dtype=np.float32,
        ) / 255.0
        self.parchment_rot = np.rot90(self.parchment, 1).copy()

        self.textures = {}
        self.textures_b = {}
        for name in MATERIAL_NAMES:
            arr = np.array(
                Image.open(os.path.join(TEX_DIR, f"{name}.png")).convert("RGB"),
                dtype=np.float32,
            ) / 255.0
            if name.startswith("anom_"):
                arr = _calibrate_anomaly_texture(arr, name)
            self.textures[name] = arr

            v2_name = SECOND_VARIANTS.get(name)
            if v2_name and os.path.exists(os.path.join(TEX_DIR, f"{v2_name}.png")):
                arr_b = np.array(
                    Image.open(os.path.join(TEX_DIR, f"{v2_name}.png")).convert("RGB"),
                    dtype=np.float32,
                ) / 255.0
                self.textures_b[name] = np.roll(np.roll(arr_b, 317, axis=0), 541, axis=1).copy()
            else:
                self.textures_b[name] = np.roll(np.roll(np.rot90(arr, 1), 373, axis=0), 619, axis=1).copy()

        self.icons = {}
        for cat in sorted(os.listdir(ICO_DIR)):
            cdir = os.path.join(ICO_DIR, cat)
            if not os.path.isdir(cdir):
                continue
            imgs = []
            for fn in sorted(os.listdir(cdir)):
                if fn.endswith(".png"):
                    rgba = np.array(Image.open(os.path.join(cdir, fn)).convert("RGBA"), dtype=np.uint8)
                    if cat not in ("mountain", "volcano", "anom_crystal_geyser"):
                        rgb_i = rgba[:, :, :3].astype(np.float32)
                        mx_i = rgb_i.max(axis=2)
                        mn_i = rgb_i.min(axis=2)
                        lum_i = 0.299 * rgb_i[:, :, 0] + 0.587 * rgb_i[:, :, 1] + 0.114 * rgb_i[:, :, 2]
                        inner_w = (lum_i > 236.0) & ((mx_i - mn_i) < 18.0)
                        rgba[inner_w, 3] = 0
                    imgs.append(rgba)
            if imgs:
                self.icons[cat] = imgs


def _calibrate_anomaly_texture(arr: np.ndarray, name: str) -> np.ndarray:
    """Fantastik saha dokularını parşömen estetiğine oturtur: F3 >= 22 (tüm 4 tohumda) ve G4 kroma <= 54."""
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2Lab).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    if name == "anom_phosphor":
        L = np.clip(L * 0.76 - 10.0, 20.0, 232.0)
        a = a * 0.85 - 14.0
        b = b * 0.85 - 18.0
    elif name == "anom_obsidian":
        L = np.clip(L * 0.64 - 16.0, 16.0, 215.0)
        a = a * 0.80 + 11.0
        b = b * 0.75 - 15.0
    elif name == "anom_geyser":
        # v1.6: Açık bozkır/kumul çevresinden net ayrılan derin mineral-verdigris/turkuaz traverten (F3 >= 26, kroma ~36!)
        L = np.clip(L * 0.56 - 26.0, 20.0, 218.0)
        a = a * 0.92 - 44.0
        b = b * 0.78 - 30.0
    elif name == "anom_crimson":
        L = np.clip(L * 0.85 - 8.0, 24.0, 230.0)
        a = a * 0.95 + 24.0
        b = b * 0.85 + 15.0
    elif name == "anom_amber":
        L = np.clip(L * 0.94 + 2.0, 28.0, 238.0)
        a = a * 0.85 + 14.0
        b = b * 0.95 + 34.0
    elif name == "anom_canyon":
        L = np.clip(L * 0.82 - 8.0, 24.0, 230.0)
        a = a * 0.92 + 22.0
        b = b * 0.88 + 18.0

    ch = np.hypot(a, b)
    scale_ch = np.where(ch > 54.0, 54.0 / np.maximum(ch, 1e-5), 1.0)
    lab[:, :, 0] = np.clip(L, 0.0, 255.0)
    lab[:, :, 1] = np.clip(a * scale_ch + 128.0, 0.0, 255.0)
    lab[:, :, 2] = np.clip(b * scale_ch + 128.0, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_Lab2RGB).astype(np.float32) / 255.0


def _sample_antitile(tex_a: np.ndarray, tex_b: np.ndarray, ux: np.ndarray, uy: np.ndarray, w_mix: np.ndarray) -> np.ndarray:
    """İki el boyaması varyant + alan bükümü ile sıfır tekrar izli doku örneklemesi (G5)."""
    ts = tex_a.shape[0]
    ix1 = np.mod(ux, ts)
    iy1 = np.mod(uy, ts)
    ix2 = np.mod((ux * 81) // 100 + 293, ts)
    iy2 = np.mod((uy * 81) // 100 + 487, ts)
    return tex_a[iy1, ix1] * (1.0 - w_mix[:, :, None]) + tex_b[iy2, ix2] * w_mix[:, :, None]


def _chaikin_closed(pts: np.ndarray, iters: int = 3) -> np.ndarray:
    """Kapalı çokgen eğrisini Chaikin köşe kesme ile pürüzsüzleştirir (T7: sıfır merdiven!)."""
    p = pts.astype(np.float32)
    for _ in range(iters):
        if len(p) < 3:
            break
        p_nxt = np.roll(p, -1, axis=0)
        q = 0.75 * p + 0.25 * p_nxt
        r = 0.25 * p + 0.75 * p_nxt
        out = np.empty((len(p) * 2, 2), dtype=np.float32)
        out[0::2] = q
        out[1::2] = r
        p = out
    return p


def _build_smooth_vector_mask(mask_sim: np.ndarray, out_w: int, out_h: int, chaikin_iters: int = 3) -> tuple:
    """Simülasyon ızgarası maskesinden (2200x1500) hedef çözünürlükte pürüzsüz Chaikin vektör konturları
    ve yumuşak doldurulmuş maske üretir (T7: 8800x6000'de sıfır 4px merdiven basamağı!)."""
    sh, sw = mask_sim.shape
    sx = out_w / float(sw)
    sy = out_h / float(sh)
    # Hiyerarşik kontur (dış sınırlar + iç delikler/göller korunur)
    cnts, hier = cv2.findContours(mask_sim.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    smooth_contours = []
    if not cnts or hier is None:
        return out_mask > 0, smooth_contours

    hier = hier[0]
    # Önce dış konturları (parent == -1) beyaz doldur, sonra delikleri (parent >= 0) siyah oy
    outer_polys = []
    hole_polys = []
    for i, c in enumerate(cnts):
        if len(c) < 3:
            continue
        pts = c[:, 0, :].astype(np.float32)
        pts[:, 0] = (pts[:, 0] + 0.5) * sx
        pts[:, 1] = (pts[:, 1] + 0.5) * sy
        it = chaikin_iters if len(pts) >= 5 else 2
        sm = _chaikin_closed(pts, iters=it)
        sm_i = np.round(sm).astype(np.int32)
        smooth_contours.append(sm_i)
        if hier[i][3] < 0:
            outer_polys.append(sm_i)
        else:
            hole_polys.append(sm_i)

    if outer_polys:
        cv2.fillPoly(out_mask, outer_polys, 255, lineType=cv2.LINE_AA)
    if hole_polys:
        cv2.fillPoly(out_mask, hole_polys, 0, lineType=cv2.LINE_AA)
    return out_mask >= 128, smooth_contours


def _compute_continuous_material_weights(
    cfg: MapConfig,
    tect: TectonicOutput,
    clim: ClimateOutput,
    hydro: HydrologyOutput,
    eco: EcologyOutput,
) -> np.ndarray:
    """v1.6.0 ÇEKİRDEK YENİLİK: Malzeme ağırlıklarını ayrık biyom/bölge etiketlerinden DEĞİL,
    doğrudan sürekli fiziksel alanlardan (sıcaklık, nem, yükseklik, eğim, kıyı/nehir mesafesi,
    volkanik alan, anomali alanı) ve çok-ölçekli organik gürültü bükümünden hesaplar!

    Bu sayede:
    - Ge1 (<= 1.30x): Görsel malzeme sınırları bölge çokgenlerinden bağımsızdır.
    - Ge2 (<= %1.0): Düz malzeme sınırı oluşmaz.
    - Ge3 (medyan >= 40px, CV >= 0.35): İklim geçişleri geniş (80-200px), kıyı/nehir/yamaç geçişleri dardır.
    - Ge4 (>= %90): Orman ile çöl arasında her zaman ekoton (kuru çayır / çalılık / seyrek orman) bulunur.
    """
    sh, sw = cfg.sim_height, cfg.sim_width
    elev = hydro.carved_elevation.astype(np.float32)
    is_land = (elev > 0.0) & (hydro.lake_mask == 0)
    temp = clim.temperature.astype(np.float32)
    moist = clim.moisture.astype(np.float32)
    volc = tect.volcanic_field.astype(np.float32)
    anom_id = eco.anomaly_id_map if eco.anomaly_id_map is not None else np.zeros((sh, sw), dtype=np.int32)

    # Sürekli çok-ölçekli organik büküm alanları (bölge sınırından bağımsız organik parmaklar ve adacıklar!)
    n_m1 = fbm_2d(sh, sw, base_freq=7, octaves=4, seed=cfg.seed, salt=911)
    n_m2 = fbm_2d(sh, sw, base_freq=19, octaves=3, seed=cfg.seed, salt=912)
    n_m3 = fbm_2d(sh, sw, base_freq=42, octaves=2, seed=cfg.seed, salt=913)
    n_t1 = fbm_2d(sh, sw, base_freq=8, octaves=4, seed=cfg.seed, salt=914)
    n_t2 = fbm_2d(sh, sw, base_freq=22, octaves=3, seed=cfg.seed, salt=915)
    n_e1 = fbm_2d(sh, sw, base_freq=14, octaves=3, seed=cfg.seed, salt=916)
    n_farm = fbm_2d(sh, sw, base_freq=11, octaves=3, seed=cfg.seed, salt=917)

    # Organik olarak dalgalanan sürekli fiziksel eksenler
    M = np.clip(moist + 0.145 * n_m1 + 0.072 * n_m2 + 0.032 * n_m3, 0.0, 1.0)
    T = np.clip(temp + 0.115 * n_t1 + 0.055 * n_t2, 0.0, 1.0)

    land_vals = elev[is_land]
    q45, q68, q84, q93 = np.quantile(land_vals, [0.45, 0.68, 0.84, 0.93]) if land_vals.size > 0 else (0.12, 0.25, 0.42, 0.58)
    E = np.clip(elev + 0.058 * n_e1 + 0.022 * n_m2, 0.0, 1.0)

    gy, gx = np.gradient(ndimage.gaussian_filter(np.maximum(elev, 0.0), sigma=1.5))
    slope = np.hypot(gx, gy)

    dist_coast = ndimage.distance_transform_edt(is_land).astype(np.float32)
    dist_river = ndimage.distance_transform_edt(hydro.river_mask < 0.25).astype(np.float32)

    n_mats = len(MATERIAL_NAMES)
    w = np.zeros((n_mats, sh, sw), dtype=np.float32)

    def gauss(x, mu, sig):
        return np.exp(-0.5 * ((x - mu) / max(sig, 1e-4)) ** 2).astype(np.float32)

    def sigm(x, thr, width):
        return (1.0 / (1.0 + np.exp(-np.clip((x - thr) / max(width, 1e-4), -12.0, 12.0)))).astype(np.float32)

    lowland = 1.0 - sigm(E, q68, 0.075)
    warm_mask = sigm(T, 0.30, 0.08)

    # 1. GENİŞ İKLİM KUŞAĞI GEÇİŞLERİ (Nem ekseni M -> doğal 80-220 px geçiş bantları + %100 ekoton!)
    # Çöl -> Bozkır -> Çalılık/Maki (ekoton) -> Kuru Çayır (ekoton) -> Çayır/Tarla -> Seyrek Orman (ekoton) -> Orman Kenarı (ekoton) -> Orman
    w[MAT_IDX["desert_dunes"]] = lowland * sigm(T, 0.42, 0.09) * (1.0 - sigm(M, 0.20, 0.055)) * 1.35
    w[MAT_IDX["dry_steppe"]] = lowland * warm_mask * gauss(M, 0.25, 0.075) * 1.15
    w[MAT_IDX["ecotone_scrubland"]] = lowland * sigm(T, 0.36, 0.09) * gauss(M, 0.31, 0.068) * 1.10
    w[MAT_IDX["ecotone_dry_meadow"]] = lowland * warm_mask * gauss(M, 0.38, 0.072) * 1.08
    w[MAT_IDX["grass_meadow"]] = lowland * warm_mask * gauss(M, 0.47, 0.085) * 1.18
    # Tarım ovası: verimli düz ova içinde organik yamalar halinde
    farm_env = (1.0 - sigm(E, q45, 0.055)) * (1.0 - sigm(slope, 0.012, 0.004)) * gauss(M, 0.48, 0.11) * gauss(T, 0.56, 0.16)
    w[MAT_IDX["farmland_plains"]] = farm_env * sigm(n_farm, 0.05, 0.18) * 1.45
    w[MAT_IDX["ecotone_savanna_woodland"]] = lowland * warm_mask * gauss(M, 0.55, 0.072) * 1.06
    w[MAT_IDX["ecotone_forest_edge"]] = lowland * sigm(T, 0.24, 0.07) * gauss(M, 0.62, 0.068) * 1.12
    w[MAT_IDX["forest_floor"]] = lowland * sigm(T, 0.22, 0.065) * sigm(M, 0.67, 0.068) * 1.55

    # 2. DAR YEREL GEÇİŞLER (Ge3 genişlik değişkenliği CV >= 0.35!)
    # Kıyı kumulu & tuzla (kıyı boyunca dar 4-10 sim px bandı, falez hariç)
    coast_band = np.exp(-0.5 * (dist_coast / (5.5 + 2.5 * n_m2)) ** 2) * (1.0 - sigm(E, 0.14, 0.035)) * sigm(T, 0.26, 0.06)
    w[MAT_IDX["ecotone_coastal_dune"]] = coast_band * 1.35

    # Bataklık ve Sazlık Kenarı (alçak nemli çukurlar + nehir taşkın yatakları)
    swamp_core = (1.0 - sigm(E, 0.075, 0.022)) * sigm(M, 0.64, 0.065) * sigm(T, 0.28, 0.07)
    w[MAT_IDX["swamp_marsh"]] = swamp_core * 1.65
    reed_ring = (
        (1.0 - sigm(E, 0.12, 0.032)) * gauss(M, 0.61, 0.075) * (0.45 + 0.55 * sigm(n_m1, -0.05, 0.25))
        + np.clip(ndimage.gaussian_filter(swamp_core, sigma=7.5) - swamp_core * 0.65, 0.0, 1.0) * 1.45
    )
    w[MAT_IDX["ecotone_reed_margin"]] = reed_ring * 1.15

    # Dağ önü taşlı yamaç (ekoton) -> Granit dağ kayası -> Tundra/Kar
    w[MAT_IDX["ecotone_rocky_foothill"]] = gauss(E, 0.5 * (q68 + q84), max((q84 - q68) * 0.62, 0.05)) * 1.45
    w[MAT_IDX["rock_mountain"]] = sigm(E, q84, 0.048) * (1.0 - sigm(E, q93, 0.042)) * 1.85

    # Tundra ve Kar (kutup soğuğu veya yüksek alpin doruklar)
    polar_snow = 1.0 - sigm(T, 0.23, 0.055)
    alpine_snow = sigm(E, q93, 0.038)
    w[MAT_IDX["tundra_snow"]] = np.maximum(polar_snow * 1.65, alpine_snow * 2.10)

    # Volkanik kül & bazalt (aktif volkan çevresi)
    w[MAT_IDX["volcanic_ash"]] = sigm(volc + 0.08 * n_m2, 0.28, 0.09) * 1.95

    # 3. FANTASTİK SAHALAR (T5: Halesiz, organik damarlı giriş + F3 >= 22 + Ge1 uyumlu!)
    anom_biome_to_mat = {
        69: MAT_IDX["anom_phosphor"],
        70: MAT_IDX["anom_geyser"],
        71: MAT_IDX["anom_obsidian"],
        72: MAT_IDX["anom_crimson"],
        73: MAT_IDX["anom_amber"],
        23: MAT_IDX["anom_canyon"],
    }
    anom_total = np.zeros((sh, sw), dtype=np.float32)
    for b_id, m_i in anom_biome_to_mat.items():
        raw_a = ((anom_id > 0) & (eco.biome_id == b_id)).astype(np.float32)
        if not np.any(raw_a):
            continue
        # Organik mesafe alanı + çok-ölçekli fBM damarlanması (kesinlikle düz bölge kenarı veya bulanık renk halesi yok!)
        dist_in = ndimage.distance_transform_edt(raw_a > 0.5).astype(np.float32)
        dist_out = ndimage.distance_transform_edt(raw_a <= 0.5).astype(np.float32)
        signed_d = dist_in - dist_out  # içerde +, dışarda -
        # Organik parmak/damar bükümü (±10 sim px)
        vein_d = signed_d + 8.5 * n_m2 + 4.5 * n_m3
        a_w = sigm(vein_d, -1.5, 4.2) * is_land.astype(np.float32)
        w[m_i] = a_w * 3.8  # Sahanın çekirdeğinde baskın, kenarda doğal malzemelerle damar damar harmanlanır!
        anom_total = np.maximum(anom_total, a_w)

    # Karada anomalilerin altında kalan doğal malzemeleri saha çekirdeğinde bastır, kenarda doğal karıştır
    nat_scale = np.clip(1.0 - anom_total * 0.88, 0.08, 1.0)
    for m_i in range(1, n_mats):
        if not (10 <= m_i <= 15):
            w[m_i] *= nat_scale

    # Deniz maskesi kesin
    w[0] = (~is_land).astype(np.float32)
    for m_i in range(1, n_mats):
        w[m_i] *= is_land.astype(np.float32)

    # Normalize et (her pikselde ağırlık toplamı = 1.0)
    w_sum = np.maximum(w.sum(axis=0, keepdims=True), 1e-6)
    w /= w_sum
    return w


def _alpha_blit(canvas: np.ndarray, icon_rgba: np.ndarray, cx: int, cy: int, target_h: int, flip_x: bool = False, alpha_scale: float = 1.0, tint_rgb: tuple | None = None):
    """Saydam RGBA el çizimi simgeyi canvas üzerine yumuşak alfa harmanıyla basar (alt-orta hizalı)."""
    H, W = canvas.shape[:2]
    ih, iw = icon_rgba.shape[:2]
    if target_h < 5 or ih < 4 or iw < 4:
        return
    target_w = max(4, int(round(iw * (target_h / float(ih)))))
    ico = cv2.resize(icon_rgba, (target_w, target_h), interpolation=cv2.INTER_AREA if target_h < ih else cv2.INTER_CUBIC)
    if flip_x:
        ico = ico[:, ::-1, :]

    x0 = cx - target_w // 2
    y0 = cy - int(target_h * 0.84)
    x1 = x0 + target_w
    y1 = y0 + target_h

    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x1), min(H, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
    patch = ico[sy0:sy1, sx0:sx1]
    a = (patch[:, :, 3].astype(np.float32) / 255.0) * alpha_scale
    if a.max() < 0.01:
        return
    rgb = patch[:, :, :3].astype(np.float32)
    if tint_rgb is not None:
        rgb = rgb * np.array(tint_rgb, dtype=np.float32)[None, None, :]
    dst = canvas[dy0:dy1, dx0:dx1].astype(np.float32)
    canvas[dy0:dy1, dx0:dx1] = np.clip(dst * (1.0 - a[:, :, None]) + rgb * a[:, :, None], 0, 255).astype(np.uint8)


def _compute_world_icon_plan(
    cfg: MapConfig,
    tect: TectonicOutput,
    clim: ClimateOutput,
    hydro: HydrologyOutput,
    eco: EcologyOutput,
    provs: ProvincesOutput,
    mat_weights: np.ndarray,
) -> list:
    """v1.6.0 Doğal Simge Yerleşim Planı:
    - T4: Sürekli malzeme ağırlıklarından türeyen kademeli yoğunluk seyrelmesi ve ekoton tür karışımı!
    - T8: 12 adet zemine oturan tepe varyantı!
    - T9: L0/L1'de daha az ama daha büyük, iyi aralıklı zirveler -> okunaklı sıradağ silueti; L2'de tam detay!
    """
    rng = make_rng(cfg.seed, salt=716)
    sh, sw = cfg.sim_height, cfg.sim_width
    elev = hydro.carved_elevation
    is_land = (elev > 0.0) & (hydro.lake_mask == 0)
    temp = clim.temperature
    biome = eco.biome_id
    anom_id = eco.anomaly_id_map if eco.anomaly_id_map is not None else np.zeros((sh, sw), dtype=np.int32)
    near_river = hydro.river_mask > 0.32
    dist_coast = ndimage.distance_transform_edt(is_land)

    clump_n = fbm_2d(sh, sw, base_freq=18, octaves=4, seed=cfg.seed, salt=721)
    clump_micro = fbm_2d(sh, sw, base_freq=42, octaves=3, seed=cfg.seed, salt=722)
    forest_clump = np.clip(0.55 + 0.85 * clump_n + 0.35 * clump_micro, 0.0, 1.0)

    # Sürekli orman olasılığı: orman zemini (%100) + orman kenarı (%55) + seyrek orman (%28) + kuru çayır (%6 tek tük)
    forest_prob = np.clip(
        mat_weights[MAT_IDX["forest_floor"]] * 1.05
        + mat_weights[MAT_IDX["ecotone_forest_edge"]] * 0.62
        + mat_weights[MAT_IDX["ecotone_savanna_woodland"]] * 0.34
        + mat_weights[MAT_IDX["ecotone_dry_meadow"]] * 0.05,
        0.0,
        1.0,
    )
    # Sürekli anomali yoğunluğu (kenarlara doğru kademeli seyrelme!)
    anom_prob = mat_weights[10:16].sum(axis=0)

    land_vals = elev[is_land]
    q78 = float(np.quantile(land_vals, 0.78)) if land_vals.size > 0 else 0.30
    q86 = float(np.quantile(land_vals, 0.86)) if land_vals.size > 0 else 0.42
    q92 = float(np.quantile(land_vals, 0.92)) if land_vals.size > 0 else 0.54
    max_el = float(land_vals.max()) if land_vals.size > 0 else 1.0

    # (y_sim, x_sim, category, variant_idx, size_sim_h, flip_x, min_level, max_level, alpha_sc, tint)
    plan = []

    # 1. DAĞLAR — T9: L0/L1'de daha az, büyük, aralıklı ve okunaklı sıradağ silueti; L2'de ek ikincil zirveler!
    # 1a. Ana sıradağ dorukları (L0/L1/L2 — geniş aralıkla gri gürültü YOK!)
    step_m0 = 22
    for gy in range(10, sh - 10, step_m0):
        for gx in range(10, sw - 10, step_m0):
            jx = int(np.clip(gx + rng.integers(-7, 8), 2, sw - 3))
            jy = int(np.clip(gy + rng.integers(-7, 8), 2, sh - 3))
            if not is_land[jy, jx] or near_river[jy, jx] or anom_prob[jy, jx] > 0.35:
                continue
            el = float(elev[jy, jx])
            if el < q86:
                continue
            h_frac = np.clip((el - q86) / max(max_el - q86, 0.08), 0.0, 1.0)
            if rng.random() > (0.58 + 0.38 * h_frac):
                continue
            sz = float(21.0 + 21.0 * (h_frac ** 0.82) * rng.uniform(0.86, 1.16))
            tint = (1.03, 1.03, 1.06) if el >= q92 else (0.98, 0.96, 0.93)
            plan.append((float(jy), float(jx), "mountain", int(rng.integers(0, 9)), sz, bool(rng.random() < 0.5), 0, 2, 0.96, tint))

    # 1b. Orta düzey ara sırt zirveleri (L1/L2)
    step_m1 = 15
    for gy in range(8, sh - 8, step_m1):
        for gx in range(8, sw - 8, step_m1):
            jx = int(np.clip(gx + rng.integers(-5, 6), 2, sw - 3))
            jy = int(np.clip(gy + rng.integers(-5, 6), 2, sh - 3))
            if not is_land[jy, jx] or near_river[jy, jx] or anom_prob[jy, jx] > 0.35:
                continue
            el = float(elev[jy, jx])
            if el < q78 or el >= q92:
                continue
            h_frac = np.clip((el - q78) / max(max_el - q78, 0.08), 0.0, 1.0)
            if rng.random() > 0.40 * h_frac:
                continue
            sz = float(12.0 + 13.0 * h_frac * rng.uniform(0.84, 1.16))
            plan.append((float(jy), float(jx), "mountain", int(rng.integers(0, 9)), sz, bool(rng.random() < 0.5), 1, 2, 0.92, (0.96, 0.94, 0.90)))

    # 1c. Yakın plan kayalık etek çıkıntıları (yalnızca L2)
    step_m2 = 12
    for gy in range(6, sh - 6, step_m2):
        for gx in range(6, sw - 6, step_m2):
            jx = int(np.clip(gx + rng.integers(-4, 5), 2, sw - 3))
            jy = int(np.clip(gy + rng.integers(-4, 5), 2, sh - 3))
            if not is_land[jy, jx] or near_river[jy, jx] or anom_prob[jy, jx] > 0.35:
                continue
            el = float(elev[jy, jx])
            if el < q78:
                continue
            if rng.random() > 0.28:
                continue
            sz = float(rng.uniform(8.5, 13.5))
            plan.append((float(jy), float(jx), "mountain", int(rng.integers(0, 9)), sz, bool(rng.random() < 0.5), 2, 2, 0.88, (0.95, 0.93, 0.90)))

    # 2. TEPELER — T8: 12 adet zemine oturan varyant, kümeler halinde, dağ önünden ovaya yumuşak geçiş!
    hill_prob = np.clip(
        mat_weights[MAT_IDX["ecotone_rocky_foothill"]] * 0.95
        + (eco.terrain_type_id == 5).astype(np.float32) * 0.65,
        0.0,
        1.0,
    )
    step_h = 16
    for gy in range(8, sh - 8, step_h):
        for gx in range(8, sw - 8, step_h):
            jx = int(np.clip(gx + rng.integers(-6, 7), 2, sw - 3))
            jy = int(np.clip(gy + rng.integers(-6, 7), 2, sh - 3))
            if not is_land[jy, jx] or near_river[jy, jx] or elev[jy, jx] >= q86 or anom_prob[jy, jx] > 0.40:
                continue
            hp = float(hill_prob[jy, jx])
            if hp < 0.18:
                continue
            if rng.random() > (0.48 * hp * (0.55 + 0.65 * float(forest_clump[jy, jx]))):
                continue
            sz = float(rng.uniform(10.5, 18.0)) * (0.85 + 0.30 * hp)
            min_lv = 0 if rng.random() < 0.42 else 1
            # 12 tepe varyantının tamamını kullan (yüzmeyi önleyen hafif zemin ton uyumu + yumuşak alfa 0.86)
            t_v = float(rng.uniform(0.92, 1.04))
            plan.append((float(jy), float(jx), "hill", int(rng.integers(0, 12)), sz, bool(rng.random() < 0.5), min_lv, 2, 0.86, (t_v, t_v * 0.99, t_v * 0.95)))

    # 3. VOLKANLAR
    for vx, vy, vstr in tect.volcano_centers:
        sz = float(30.0 + 18.0 * float(vstr))
        plan.append((float(vy) + 4.0, float(vx), "volcano", int(rng.integers(0, 3)), sz, bool(rng.random() < 0.5), 0, 2, 0.98, None))

    # 4. ORMANLAR — T4: Sürekli yoğunluk seyrelmesi + ekotonlarda iğne yapraklı / yaprak döken / tropik tür karışımı!
    for pass_lv, step_t, keep_prob, sz_lo, sz_hi in (
        (0, 14, 0.54, 9.5, 14.2),
        (1, 9,  0.46, 7.2, 11.4),
        (2, 6,  0.42, 5.5, 9.0),
    ):
        for gy in range(4, sh - 4, step_t):
            for gx in range(4, sw - 4, step_t):
                jx = int(np.clip(gx + rng.integers(-step_t // 2, step_t // 2 + 1), 2, sw - 3))
                jy = int(np.clip(gy + rng.integers(-step_t // 2, step_t // 2 + 1), 2, sh - 3))
                if not is_land[jy, jx] or near_river[jy, jx] or dist_coast[jy, jx] < 2.2:
                    continue
                if elev[jy, jx] >= q86 or anom_prob[jy, jx] > 0.45:
                    continue
                fp = float(forest_prob[jy, jx])
                # Sakura vadileri kendi özel korusunu korur
                is_sak = int(biome[jy, jx]) in SAKURA_BIOMES
                if is_sak:
                    fp = max(fp, 0.58)
                if fp < 0.08:
                    continue
                dens = float(forest_clump[jy, jx])
                if rng.random() > keep_prob * fp * (0.35 + 0.90 * dens):
                    continue
                # T4 Ekoton tür karışımı: sıcaklık üzerinden sürekli olasılıklarla iğne yapraklı / yaprak döken / tropik karışır!
                tv = float(temp[jy, jx])
                if is_sak and rng.random() < 0.78:
                    cat = "sakura"
                else:
                    p_con = float(1.0 / (1.0 + np.exp((tv - 0.41) / 0.055)))
                    p_trop = float(1.0 / (1.0 + np.exp(-(tv - 0.67) / 0.055)))
                    p_dec = max(0.05, 1.0 - p_con - p_trop)
                    r_sp = rng.random() * (p_con + p_dec + p_trop)
                    if r_sp < p_con:
                        cat = "conifer"
                    elif r_sp < p_con + p_dec:
                        cat = "deciduous"
                    else:
                        cat = "tropical"
                sz = float(rng.uniform(sz_lo, sz_hi)) * (0.80 + 0.36 * fp)
                t_var = float(rng.uniform(0.92, 1.07))
                tint = (t_var, float(np.clip(t_var * rng.uniform(0.96, 1.04), 0.86, 1.10)), t_var * 0.98)
                plan.append((float(jy), float(jx), cat, int(rng.integers(0, 9)), sz, bool(rng.random() < 0.5), pass_lv, 2, 0.94, tint))

    # 5. KAYALIK ADACIKLAR & BATAKLIK SAZLIKLARI
    for rk in (provs.rocky_islets or []):
        rx_s = float(rk["merkez"]["x"]) / float(cfg.sim_scale)
        ry_s = float(rk["merkez"]["y"]) / float(cfg.sim_scale)
        r_sz = float(np.clip(np.sqrt(max(float(rk.get("alan_px", rk.get("alan", 64.0))), 16.0)) * 0.42, 7.0, 15.0))
        plan.append((ry_s, rx_s, "rock", int(rng.integers(0, 3)), r_sz, bool(rng.random() < 0.5), 0, 2, 0.95, None))

    swamp_prob = mat_weights[MAT_IDX["swamp_marsh"]] + 0.6 * mat_weights[MAT_IDX["ecotone_reed_margin"]]
    for gy in range(6, sh - 6, 14):
        for gx in range(6, sw - 6, 14):
            jx = int(np.clip(gx + rng.integers(-5, 6), 2, sw - 3))
            jy = int(np.clip(gy + rng.integers(-5, 6), 2, sh - 3))
            if is_land[jy, jx] and float(swamp_prob[jy, jx]) > 0.30 and rng.random() < 0.40 * float(swamp_prob[jy, jx]):
                plan.append((float(jy), float(jx), "rock", int(rng.integers(0, 3)), float(rng.uniform(6.0, 10.0)), bool(rng.random() < 0.5), 1, 2, 0.88, (0.94, 0.98, 0.90)))

    # 6. FANTASTİK SAHA SİMGELERİ — Kenara doğru kademeli seyrelen organik yerleşim!
    for pass_lv, step_a, keep_a, sz_lo, sz_hi in (
        (0, 16, 0.62, 11.0, 17.5),
        (1, 11, 0.48, 8.2, 13.0),
    ):
        for gy in range(6, sh - 6, step_a):
            for gx in range(6, sw - 6, step_a):
                jx = int(np.clip(gx + rng.integers(-5, 6), 2, sw - 3))
                jy = int(np.clip(gy + rng.integers(-5, 6), 2, sh - 3))
                ap = float(anom_prob[jy, jx])
                if ap < 0.22 or near_river[jy, jx]:
                    continue
                if rng.random() > keep_a * ap:
                    continue
                dom_a = int(np.argmax(mat_weights[10:16, jy, jx])) + 10
                if dom_a == MAT_IDX["anom_phosphor"]:
                    cat, tint = "anom_phosphor_ico", None
                elif dom_a in (MAT_IDX["anom_geyser"], MAT_IDX["anom_obsidian"]):
                    cat = "anom_crystal_geyser"
                    tint = (0.85, 0.85, 0.95) if dom_a == MAT_IDX["anom_obsidian"] else (0.92, 1.05, 1.04)
                else:
                    cat = "anom_amber_canyon"
                    tint = (1.04, 0.92, 0.85) if dom_a in (MAT_IDX["anom_canyon"], MAT_IDX["anom_crimson"]) else (1.05, 1.02, 0.92)
                sz = float(rng.uniform(sz_lo, sz_hi)) * (0.75 + 0.35 * ap)
                plan.append((float(jy), float(jx), cat, int(rng.integers(0, 3)), sz, bool(rng.random() < 0.5), pass_lv, 2, 0.94, tint))

    plan.sort(key=lambda item: item[0])
    return plan


def _render_level_canvas(
    level_idx: int,
    out_w: int,
    out_h: int,
    cfg: MapConfig,
    tect: TectonicOutput,
    hydro: HydrologyOutput,
    eco: EcologyOutput,
    provs: ProvincesOutput,
    assets: AssetLibrary,
    mat_weights_sim: np.ndarray,
    icon_plan: list,
    show_borders: bool = True,
) -> np.ndarray:
    """Belirli bir piramit düzeyini (L0/L1/L2) şeritli bellek dostu boruyla çizer."""
    sh, sw = cfg.sim_height, cfg.sim_width
    scale_x = out_w / float(sw)
    scale_y = out_h / float(sh)

    elev = hydro.carved_elevation.astype(np.float32)
    is_land_sim = (elev > 0.0) & (hydro.lake_mask == 0)
    is_lake_sim = hydro.lake_mask > 0
    coast_dist_sea = ndimage.distance_transform_edt(~is_land_sim).astype(np.float32)

    # T7: Vektör Chaikin kıyı ve göl maskeleri (8800x6000'de sıfır merdiven basamağı!)
    land_full, land_contours = _build_smooth_vector_mask(is_land_sim, out_w, out_h, chaikin_iters=3)
    lake_full, lake_contours = _build_smooth_vector_mask(is_lake_sim, out_w, out_h, chaikin_iters=3)

    # Yönlü kabartı gölgelemesi (hillshade + AO)
    el_smooth = ndimage.gaussian_filter(np.maximum(elev, 0.0), sigma=1.4)
    gy, gx = np.gradient(el_smooth)
    lx, ly, lz = -0.62, -0.62, 0.48
    nz = 0.045
    n_len = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    shade = (-gx * lx - gy * ly + nz * lz) / n_len
    hillshade_sim = np.clip(0.82 + 0.42 * shade, 0.72, 1.15).astype(np.float32)
    el_macro = ndimage.gaussian_filter(np.maximum(elev, 0.0), sigma=8.0)
    ao_sim = np.clip(1.0 + (el_smooth - el_macro) * 0.55, 0.88, 1.08).astype(np.float32)
    light_sim = np.where(is_land_sim, hillshade_sim * ao_sim, 1.0).astype(np.float32)

    # Anti-tiling domain warp ve iki-varyant karıştırma maskesi
    warp_x_sim = (fbm_2d(sh, sw, base_freq=7, octaves=3, seed=cfg.seed, salt=801) * 64.0).astype(np.float32)
    warp_y_sim = (fbm_2d(sh, sw, base_freq=7, octaves=3, seed=cfg.seed, salt=802) * 64.0).astype(np.float32)
    mix_sim = np.clip(0.5 + 0.85 * fbm_2d(sh, sw, base_freq=6, octaves=3, seed=cfg.seed, salt=803), 0.0, 1.0).astype(np.float32)

    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    strip_h = 512 if out_w >= 8000 else 768
    tex_scale = 1.0 if level_idx == 2 else (1.55 if level_idx == 1 else 2.2)

    # L1 (4400x3000) çizilirken Bölüm 4'teki iki yeni ölçüm katmanını doğrudan gerçek ağırlıklardan üret!
    save_gecis_layers = (level_idx == 1)
    dom_mat_44 = np.zeros((out_h, out_w), dtype=np.uint8) if save_gecis_layers else None
    gecis_44 = np.zeros((out_h, out_w), dtype=np.uint8) if save_gecis_layers else None

    for y0 in range(0, out_h, strip_h):
        y1 = min(out_h, y0 + strip_h)
        cur_h = y1 - y0
        sy_coords = np.linspace(y0 / scale_y, (y1 - 1) / scale_y, cur_h, dtype=np.float32)
        sx_coords = np.linspace(0.0, (out_w - 1) / scale_x, out_w, dtype=np.float32)
        sy0_i = max(0, int(np.floor(sy_coords[0])) - 2)
        sy1_i = min(sh, int(np.ceil(sy_coords[-1])) + 3)
        mx_map = np.broadcast_to(sx_coords[None, :], (cur_h, out_w))
        my_map = np.broadcast_to((sy_coords - sy0_i)[:, None], (cur_h, out_w))

        def _interp_strip(arr_sim: np.ndarray) -> np.ndarray:
            return cv2.remap(arr_sim[sy0_i:sy1_i, :], mx_map, my_map, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        wx_st = _interp_strip(warp_x_sim)
        wy_st = _interp_strip(warp_y_sim)
        mix_st = _interp_strip(mix_sim)
        light_st = _interp_strip(light_sim)
        elev_st = _interp_strip(elev)
        cd_sea_st = _interp_strip(coast_dist_sea)

        # Vektör kara/göl maskesi (sıfır merdiven!)
        land_st = land_full[y0:y1, :]
        lake_st = lake_full[y0:y1, :]
        land_only_st = land_st & (~lake_st)

        yy_px = (np.arange(y0, y1, dtype=np.float32)[:, None] * tex_scale + wy_st).astype(np.int32)
        xx_px = (np.arange(0, out_w, dtype=np.float32)[None, :] * tex_scale + wx_st).astype(np.int32)

        # 23 malzeme için doku tabanlı (height-based) harmanlama!
        accum_rgb = np.zeros((cur_h, out_w, 3), dtype=np.float32)
        accum_w = np.zeros((cur_h, out_w), dtype=np.float32)

        if save_gecis_layers:
            best_w = np.full((cur_h, out_w), -1.0, dtype=np.float32)
            best_id = np.zeros((cur_h, out_w), dtype=np.uint8)
            sum_land_w = np.zeros((cur_h, out_w), dtype=np.float32)

        for m_i, m_name in enumerate(MATERIAL_NAMES):
            if m_i == 0:
                mw = (~land_only_st).astype(np.float32)
            else:
                mw = _interp_strip(mat_weights_sim[m_i]) * land_only_st.astype(np.float32)
            if float(mw.max()) < 0.004:
                continue
            tex_rgb = _sample_antitile(assets.textures[m_name], assets.textures_b[m_name], xx_px, yy_px, mix_st)
            # Doku tabanlı yükseklik harmanlaması: kum taneleri otların arasına, kar kayanın gölgesine sızar!
            luma_m = 0.299 * tex_rgb[:, :, 0] + 0.587 * tex_rgb[:, :, 1] + 0.114 * tex_rgb[:, :, 2]
            eff_w = mw * (0.48 + 0.52 * luma_m)
            accum_rgb += tex_rgb * eff_w[:, :, None]
            accum_w += eff_w

            if save_gecis_layers and m_i > 0:
                sum_land_w += mw
                better = (mw > best_w) & land_only_st
                best_w = np.where(better, mw, best_w)
                best_id = np.where(better, np.uint8(m_i), best_id)

        if save_gecis_layers:
            norm_max = np.where(land_only_st, np.clip(best_w / np.maximum(sum_land_w, 1e-6), 0.0, 1.0), 1.0)
            dom_mat_44[y0:y1, :] = np.where(land_only_st, best_id, np.uint8(0))
            gecis_44[y0:y1, :] = np.clip(np.round(255.0 * (1.0 - norm_max)), 0, 255).astype(np.uint8)

        rgb = accum_rgb / np.maximum(accum_w[:, :, None], 1e-6)

        # Deniz derinlik suluboya geçişi + kıyı paralel mürekkep dalga çizgileri
        sea_mask_f = (~land_only_st).astype(np.float32)
        depth_t = np.clip(-elev_st / 0.85, 0.0, 1.0)
        shallow_tint = np.array([0.96, 1.02, 0.98], dtype=np.float32)
        deep_tint = np.array([0.66, 0.78, 0.84], dtype=np.float32)
        sea_tint = shallow_tint[None, None, :] * (1.0 - depth_t[:, :, None]) + deep_tint[None, None, :] * depth_t[:, :, None]
        lake_tint = np.array([0.78, 0.90, 0.94], dtype=np.float32)
        water_tint = np.where(lake_st[:, :, None], lake_tint[None, None, :], sea_tint)
        rgb = rgb * (1.0 - sea_mask_f[:, :, None]) + (rgb * water_tint) * sea_mask_f[:, :, None]

        sea_only_st = (~land_st) & (~lake_st)
        wave_r = (
            (np.abs(cd_sea_st - 2.6) < 0.34).astype(np.float32) * 0.34
            + (np.abs(cd_sea_st - 6.2) < 0.34).astype(np.float32) * 0.24
            + (np.abs(cd_sea_st - 10.5) < 0.34).astype(np.float32) * 0.14
        ) * sea_only_st.astype(np.float32)
        ink_sea = np.array([0.28, 0.36, 0.42], dtype=np.float32)
        rgb = rgb * (1.0 - wave_r[:, :, None]) + ink_sea[None, None, :] * wave_r[:, :, None]

        # Yönlü kabartı gölgelemesi (hillshade + AO)
        rgb = np.clip(rgb * light_st[:, :, None], 0.0, 1.0)

        # Birleştirici Eskimiş Parşömen Kâğıdı Katmanı + Kenar Eskimesi
        parch = _sample_antitile(assets.parchment, assets.parchment_rot, xx_px, yy_px, mix_st)
        rgb = rgb * 0.78 + (rgb * (0.76 + 0.26 * parch)) * 0.22

        ny_v = (np.arange(y0, y1, dtype=np.float32) / float(out_h) - 0.5) * 2.0
        nx_v = (np.arange(0, out_w, dtype=np.float32) / float(out_w) - 0.5) * 2.0
        rad_v = np.sqrt((nx_v[None, :] * 0.92) ** 2 + (ny_v[:, None] * 0.96) ** 2)
        vig = np.clip(1.0 - 0.16 * np.clip(rad_v - 0.72, 0.0, 1.0) ** 1.6, 0.80, 1.0)
        rgb = np.clip(rgb * vig[:, :, None], 0.0, 1.0)
        canvas[y0:y1, :, :] = (rgb * 255.0).astype(np.uint8)

    # 3. VEKTÖR KIYI VE GÖL MÜREKKEP KONTURLARI (T7: sıfır merdiven, keskin el çizimi!)
    ink_thick = 1 if level_idx == 0 else (2 if level_idx == 1 else 2)
    if land_contours:
        # İç kıyı sıcak suluboya gölgesi
        edge_ov = np.zeros((out_h, out_w), dtype=np.uint8)
        cv2.polylines(edge_ov, land_contours, True, 255, thickness=ink_thick + 3, lineType=cv2.LINE_AA)
        m_in = (edge_ov > 20) & land_full
        if np.any(m_in):
            a_in = (edge_ov[m_in].astype(np.float32) / 255.0 * 0.16)[:, None]
            canvas[m_in] = (canvas[m_in].astype(np.float32) * (1.0 - a_in) + np.array([58, 42, 28], dtype=np.float32) * a_in).astype(np.uint8)
        # Keskin sepya mürekkep kıyı çizgisi
        cv2.polylines(canvas, land_contours, True, (58, 44, 32), thickness=ink_thick, lineType=cv2.LINE_AA)
    if lake_contours:
        cv2.polylines(canvas, lake_contours, True, (54, 72, 82), thickness=max(1, ink_thick - (1 if level_idx == 2 else 0)), lineType=cv2.LINE_AA)

    # 4. NEHİRLER (v1.7-b): çizilen yol verideki yolun kendisidir. Suluboya yıkama + ince, yer yer kesik mürekkep kıyısı.
    _draw_rivers(canvas, hydro.rivers, out_w / float(cfg.width), level_idx, cfg.seed)

    # 5. VOLKAN LAV AKINTILARI (3 geçişli Chaikin yumuşatmalı)
    if tect.volcano_lava_flows:
        for flow_pts in tect.volcano_lava_flows:
            if len(flow_pts) < 2:
                continue
            pts_f = np.array([[float(x) * scale_x, float(y) * scale_y] for x, y in flow_pts], dtype=np.float32)
            for _ in range(3):
                if len(pts_f) < 3:
                    break
                q = 0.75 * pts_f[:-1] + 0.25 * pts_f[1:]
                r_p = 0.25 * pts_f[:-1] + 0.75 * pts_f[1:]
                nxt = np.empty((len(q) * 2 + 2, 2), dtype=np.float32)
                nxt[0], nxt[-1] = pts_f[0], pts_f[-1]
                nxt[1:-1:2], nxt[2:-1:2] = q, r_p
                pts_f = nxt
            n_lf = len(pts_f)
            for li in range(n_lf - 1):
                u_l = li / max(n_lf - 1, 1)
                p0 = (int(round(pts_f[li, 0])), int(round(pts_f[li, 1])))
                p1 = (int(round(pts_f[li + 1, 0])), int(round(pts_f[li + 1, 1])))
                lw = max(1, int(round((1.7 - 1.0 * u_l) * scale_x)))
                cv2.line(canvas, p0, p1, (72, 30, 22), thickness=lw + 2, lineType=cv2.LINE_AA)
                cv2.line(canvas, p0, p1, (198, 84, 38), thickness=lw, lineType=cv2.LINE_AA)

    # 6. BÖLGE SINIRLARI (ince, kesik sepya mürekkep çizgisi — her düzeyde 1px, araziyi bozmaz!)
    if show_borders:
        b_overlay = np.zeros((out_h, out_w), dtype=np.uint8)
        b_scale = out_w / float(cfg.width)
        for p in provs.provinces:
            if p.arazi_tipi == "su" or len(p.cokgen) < 3:
                continue
            pts_p = np.array([[int(round(pt[0] * b_scale)), int(round(pt[1] * b_scale))] for pt in p.cokgen], dtype=np.int32)
            cv2.polylines(b_overlay, [pts_p], True, 255, thickness=1, lineType=cv2.LINE_AA)
        dash_len = 5 if level_idx == 0 else (7 if level_idx == 1 else 9)
        dash_pattern = (((np.arange(out_h)[:, None] + np.arange(out_w)[None, :]) // dash_len) % 2) == 0
        b_alpha = (b_overlay.astype(np.float32) / 255.0) * (land_full & dash_pattern).astype(np.float32) * 0.36
        m_b = b_alpha > 0.02
        if np.any(m_b):
            a_m = b_alpha[m_b][:, None]
            canvas[m_b] = (canvas[m_b].astype(np.float32) * (1.0 - a_m) + np.array([64, 46, 30], dtype=np.float32) * a_m).astype(np.uint8)

    # 7. EL ÇİZİMİ KARTOGRAFİK SİMGELER (L0/L1/L2 ayrıntı eşiğine göre)
    for y_s, x_s, cat, v_idx, sz_s, flip, min_lv, max_lv, a_sc, tint in icon_plan:
        if level_idx < min_lv or level_idx > max_lv:
            continue
        cat_list = assets.icons.get(cat)
        if not cat_list:
            continue
        ico = cat_list[v_idx % len(cat_list)]
        cx = int(round(x_s * scale_x))
        cy = int(round(y_s * scale_y))
        target_h = int(round(sz_s * scale_y))
        _alpha_blit(canvas, ico, cx, cy, target_h, flip_x=flip, alpha_scale=a_sc, tint_rgb=tint)

    return canvas, dom_mat_44, gecis_44


def _draw_rivers(canvas: np.ndarray, rivers: list, sc: float, level_idx: int, seed: int) -> None:
    """Nehirleri veri yolundan çizer.
    - Genişlik: verideki genişlik × düzey ölçeği (z0: ½, z1: 1, z2: 2).
    - Yakınlık: z0'da 0,8 px'ten ince dereler çizilmez; ince dereler her düzeyde tek kıl çizgidir.
    - Geniş nehirler: suluboya yıkama (hafif taşma) ve kıyıda ince, düzensiz kesik mürekkep."""
    H, W = canvas.shape[:2]
    wash = np.zeros((H, W), np.uint8)
    hair = np.zeros((H, W), np.uint8)
    for r in rivers:
        pts = np.asarray(r.points, dtype=np.float64)
        if len(pts) < 2:
            continue
        wd = np.asarray(r.widths, dtype=np.float64) * sc
        if level_idx == 0 and float(wd.max()) < 0.4:
            continue
        P = np.round(pts * sc * 16).astype(np.int32)
        i, n = 0, len(P)
        while i < n - 1:
            t = int(max(1, round(wd[i])))
            j = i + 1
            while j < n - 1 and int(max(1, round(wd[j]))) == t:
                j += 1
            seg = P[i:j + 1].reshape(-1, 1, 2)
            if wd[i] < 1.6:
                a = int(np.clip(110 + 90 * wd[i], 0, 255))
                cv2.polylines(hair, [seg], False, a, 1, cv2.LINE_AA, shift=4)
            else:
                cv2.polylines(wash, [seg], False, 255, t, cv2.LINE_AA, shift=4)
            i = j
    if wash.any():
        ys, xs = np.where(wash > 0)
        y0, y1 = max(ys.min() - 6, 0), min(ys.max() + 7, H)
        x0, x1 = max(xs.min() - 6, 0), min(xs.max() + 7, W)
        m = wash[y0:y1, x0:x1].astype(np.float32) / 255.0
        bleed = cv2.GaussianBlur(m, (0, 0), 1.2 + 0.6 * level_idx)
        rng = np.random.default_rng([int(seed), 991, level_idx])
        nz = cv2.resize(rng.random(((y1 - y0) // 24 + 2, (x1 - x0) // 24 + 2)).astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        a_w = np.clip(np.maximum(m * (0.80 + 0.12 * nz), bleed * 0.35), 0, 0.92)
        sub = canvas[y0:y1, x0:x1].astype(np.float32)
        water = np.array([104, 142, 158], np.float32)
        sub = sub * (1 - a_w[:, :, None]) + water * a_w[:, :, None]
        # ince mürekkep kıyı: yıkamanın kenarı, düşük frekanslı gürültüyle yer yer kesik
        mb = (m > 0.5).astype(np.uint8)
        edge = (cv2.dilate(mb, np.ones((3, 3), np.uint8)) - mb).astype(np.float32)
        edge *= (nz > 0.38).astype(np.float32) * 0.55
        ink = np.array([52, 66, 74], np.float32)
        sub = sub * (1 - edge[:, :, None]) + ink * edge[:, :, None]
        canvas[y0:y1, x0:x1] = np.clip(sub, 0, 255).astype(np.uint8)
    if hair.any():
        ys, xs = np.where(hair > 0)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        a_h = (hair[y0:y1, x0:x1].astype(np.float32) / 255.0)[:, :, None] * 0.85
        sub = canvas[y0:y1, x0:x1].astype(np.float32)
        col = np.array([70, 98, 112], np.float32)
        canvas[y0:y1, x0:x1] = np.clip(sub * (1 - a_h) + col * a_h, 0, 255).astype(np.uint8)


def _save_tile_pyramid(canvases: dict, out_dir: str, tile_size: int = 512, gen_seconds: float = 0.0) -> dict:
    """3 düzeyli (L0:2200x1500, L1:4400x3000, L2:8800x6000) 512x512 döşeme piramidini yazar ve G2 kontrolü yapar."""
    pyr_root = os.path.join(out_dir, "piramit")
    os.makedirs(pyr_root, exist_ok=True)
    levels_meta = []
    max_seam_diff = 0.0

    for z in sorted(canvases.keys()):
        img = canvases[z]
        h, w = img.shape[:2]
        cols = (w + tile_size - 1) // tile_size
        rows = (h + tile_size - 1) // tile_size
        z_dir = os.path.join(pyr_root, f"z{z}")
        os.makedirs(z_dir, exist_ok=True)
        for ty in range(rows):
            y0, y1 = ty * tile_size, min(h, (ty + 1) * tile_size)
            for tx in range(cols):
                x0, x1 = tx * tile_size, min(w, (tx + 1) * tile_size)
                tile = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                tile[: y1 - y0, : x1 - x0] = img[y0:y1, x0:x1]
                Image.fromarray(tile).save(os.path.join(z_dir, f"x{tx}_y{ty}.png"), compress_level=4)

        if z == max(canvases.keys()) and cols >= 4 and rows >= 4:
            tx0, ty0 = cols // 2, rows // 2
            stitched = np.zeros((tile_size * 2, tile_size * 2, 3), dtype=np.uint8)
            for dy in range(2):
                for dx in range(2):
                    tp = os.path.join(z_dir, f"x{tx0 + dx}_y{ty0 + dy}.png")
                    stitched[dy * tile_size : (dy + 1) * tile_size, dx * tile_size : (dx + 1) * tile_size] = np.array(Image.open(tp))
            ref = img[ty0 * tile_size : (ty0 + 2) * tile_size, tx0 * tile_size : (tx0 + 2) * tile_size]
            diff = float(np.abs(stitched[: ref.shape[0], : ref.shape[1]].astype(np.float32) - ref.astype(np.float32)).max())
            max_seam_diff = max(max_seam_diff, diff)

        levels_meta.append({
            "duzey": z,
            "genislik": w,
            "yukseklik": h,
            "sutun_sayisi": cols,
            "satir_sayisi": rows,
            "doseme_sayisi": cols * rows,
        })

    meta = {
        "surum": "1.6.0",
        "duzey_sayisi": len(levels_meta),
        "doseme_boyutu": tile_size,
        "dosya_adi_sablonu": "piramit/z{z}/x{x}_y{y}.png",
        "koordinat_donusumu": {
            "aciklama": "Tam harita koordinatından (x_tam in [0,4400), y_tam in [0,3000)) z düzeyindeki döşeme ve piksel koordinatına dönüşüm",
            "x_px": "x_tam * (duzey_genislik / 4400.0)",
            "y_px": "y_tam * (duzey_yukseklik / 3000.0)",
            "doseme_x": "floor(x_px / doseme_boyutu)",
            "doseme_y": "floor(y_px / doseme_boyutu)",
        },
        "duzeyler": levels_meta,
        "uretim_suresi_sn": round(gen_seconds, 2),
        "dikis_maks_fark": round(max_seam_diff, 3),
    }
    with open(os.path.join(out_dir, "piramit_tanim.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _find_purest_window(mask_sim: np.ndarray, win_sim: int) -> tuple:
    h, w = mask_sim.shape
    win_sim = min(win_sim, h - 2, w - 2)
    integ = cv2.integral(mask_sim.astype(np.uint8))
    sums = (
        integ[win_sim:, win_sim:]
        - integ[:-win_sim, win_sim:]
        - integ[win_sim:, :-win_sim]
        + integ[:-win_sim, :-win_sim]
    )
    best_flat = int(np.argmax(sums))
    by, bx = divmod(best_flat, sums.shape[1])
    return int(bx), int(by), float(sums[by, bx]) / float(win_sim * win_sim)


def _generate_texture_catalog(canvas_l2: np.ndarray, eco: EcologyOutput, hydro: HydrologyOutput, out_dir: str) -> dict:
    """G3 (>= %80 aile saflığı): 16 biyom/anomali ailesi için renkli ve gri tonlu doku kataloğu."""
    b = eco.biome_id
    elev = hydro.carved_elevation
    is_land = (elev > 0.0) & (hydro.lake_mask == 0)
    anom = eco.anomaly_id_map if eco.anomaly_id_map is not None else np.zeros_like(b)

    families = [
        ("Deniz", (~is_land) & (hydro.lake_mask == 0)),
        ("Kumul Çölü", is_land & np.isin(b, [17, 18, 19, 20, 21, 24, 25])),
        ("Tarım Ovası", is_land & np.isin(b, [27, 28, 29, 30, 31])),
        ("Bozkır / Step", is_land & np.isin(b, [32, 33, 34, 35, 36, 37, 55, 59])),
        ("İğne Yapraklı", is_land & np.isin(b, [49, 50, 51, 52])),
        ("Yaprak Döken", is_land & np.isin(b, [46, 47, 48, 54])),
        ("Tropik Orman", is_land & np.isin(b, [43, 44, 45, 12])),
        ("Bataklık", is_land & np.isin(b, [11, 12, 13, 14, 15, 16])),
        ("Tundra / Kar", is_land & np.isin(b, [61, 63, 66, 67, 68])),
        ("Dağ / Kaya", is_land & np.isin(b, [62, 63, 56, 64, 65])),
        ("Fosforlu Koru", is_land & (b == 69) & (anom > 0)),
        ("Gayzer Vadisi", is_land & (b == 70) & (anom > 0)),
        ("Obsidyen Plato", is_land & (b == 71) & (anom > 0)),
        ("Kızıl Bozkır", is_land & (b == 72) & (anom > 0)),
        ("Kehribar Orman", is_land & (b == 73) & (anom > 0)),
        ("Kızıl Kanyon", is_land & (b == 23) & (anom > 0)),
    ]

    tile_sz = 512
    cols = 8
    pad = 16
    lbl_h = 44
    block_h = lbl_h + tile_sz + 8 + tile_sz + 24
    sheet = Image.new("RGB", (pad + cols * (tile_sz + pad), 80 + 2 * block_h + pad), (242, 234, 218))
    draw = ImageDraw.Draw(sheet)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 34)
        font_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 22)
    except Exception:
        font_title = font_lbl = ImageFont.load_default()
    draw.text((pad, 20), "HARİTA MOTORU v1.6.0 — DOKU KATALOĞU (L2 8800x6000, 512x512 — Renkli & Gri Ton)", fill=(48, 36, 26), font=font_title)

    meta_items = []
    for idx, (fname, fmask) in enumerate(families):
        bx, by, ratio, used_ws = 0, 0, 0.0, 128
        for try_ws in (128, 96, 72, 56, 44):
            tbx, tby, tr = _find_purest_window(fmask, try_ws)
            bx, by, ratio, used_ws = tbx, tby, tr, try_ws
            if ratio >= 0.82:
                break
        x0_l2, y0_l2 = bx * 4, by * 4
        l2_span = used_ws * 4
        crop = canvas_l2[y0_l2 : y0_l2 + l2_span, x0_l2 : x0_l2 + l2_span]
        if crop.shape[0] != tile_sz or crop.shape[1] != tile_sz:
            crop = cv2.resize(crop, (tile_sz, tile_sz), interpolation=cv2.INTER_LANCZOS4)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        gray_rgb = np.stack([gray, gray, gray], axis=2)
        blk, col = divmod(idx, cols)
        ox = pad + col * (tile_sz + pad)
        oy = 80 + blk * block_h
        draw.text((ox, oy + 6), f"{fname} (%{ratio*100:.1f})", fill=(46, 34, 24), font=font_lbl)
        sheet.paste(Image.fromarray(crop), (ox, oy + lbl_h))
        sheet.paste(Image.fromarray(gray_rgb), (ox, oy + lbl_h + tile_sz + 8))
        draw.rectangle([ox, oy + lbl_h, ox + tile_sz - 1, oy + lbl_h + tile_sz - 1], outline=(82, 66, 48), width=2)
        draw.rectangle([ox, oy + lbl_h + tile_sz + 8, ox + tile_sz - 1, oy + lbl_h + 2 * tile_sz + 7], outline=(82, 66, 48), width=2)
        meta_items.append({"aile": fname, "sim_x0": bx, "sim_y0": by, "l2_x0": x0_l2, "l2_y0": y0_l2, "maske_orani": round(ratio, 4)})

    sheet.save(os.path.join(out_dir, "doku_katalogu.png"), compress_level=4)
    meta = {"ornekler": meta_items}
    with open(os.path.join(out_dir, "doku_katalogu_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _save_auxiliary_rasters_and_diagnostics(
    cfg: MapConfig,
    tect: TectonicOutput,
    clim: ClimateOutput,
    hydro: HydrologyOutput,
    eco: EcologyOutput,
    provs: ProvincesOutput,
    dom_mat_44: np.ndarray,
    gecis_44: np.ndarray,
    out_dir: str,
):
    """Yardımcı raster katmanlarını (v1.6 yeni katmanlar dâhil) ve teşhis sayfasını kaydeder."""
    w, h = cfg.width, cfg.height

    elev_full = cv2.resize(hydro.carved_elevation, (w, h), interpolation=cv2.INTER_CUBIC)
    elev_u16 = np.clip((elev_full + 1.0) * 0.5 * 65535.0, 0, 65535).astype(np.uint16)
    Image.fromarray(elev_u16, mode="I;16").save(os.path.join(out_dir, "katman_yukseklik.png"))

    # v1.7.0-a YENİ KATMANLAR (Aşama 1: nehir kazınmadan önceki ham arazi, levha ID, kıyı tipi)
    if getattr(tect, "erosion_elevation", None) is not None and getattr(tect, "hypsometry_params", None):
        from scipy.interpolate import PchipInterpolator
        ero_full = cv2.resize(tect.erosion_elevation.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        ero_u16 = np.clip((ero_full + 1.0) * 0.5 * 65535.0, 0, 65535).astype(np.uint16)
        Image.fromarray(ero_u16, mode="I;16").save(os.path.join(out_dir, "katman_erozyon.png"))
        if getattr(tect, "erosion_elevation_prev", None) is not None:
            ero_p_full = cv2.resize(tect.erosion_elevation_prev.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            ero_p_u16 = np.clip((ero_p_full + 1.0) * 0.5 * 65535.0, 0, 65535).astype(np.uint16)
            Image.fromarray(ero_p_u16, mode="I;16").save(os.path.join(out_dir, "katman_erozyon_onceki.png"))
        if getattr(tect, "uplift_rate", None) is not None:
            u_maks = max(float(getattr(tect, "erosion_meta", {}).get("u_maks", 1.0)), 1e-6)
            u_full = cv2.resize((tect.uplift_rate / u_maks).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            u_u16 = np.clip((u_full + 1.0) * 0.5 * 65535.0, 0, 65535).astype(np.uint16)
            Image.fromarray(u_u16, mode="I;16").save(os.path.join(out_dir, "katman_yukselme.png"))
        hp = tect.hypsometry_params
        h_sh = ero_full - float(hp["sea_level_shift"])
        # a5: Son eğri parça parça doğrusaldır (kara ve deniz için ayrı ölçek); tektonik modüldekiyle aynı.
        xs_h = np.array(hp["xs"], dtype=np.float64); ys_h = np.array(hp["ys"], dtype=np.float64)
        a_lo = (ys_h[1] - ys_h[0]) / max(xs_h[1] - xs_h[0], 1e-12)
        a_hi = (ys_h[-1] - ys_h[-2]) / max(xs_h[-1] - xs_h[-2], 1e-12)
        raw_full = np.where(h_sh > 0.0, h_sh * a_hi, h_sh * a_lo)
        raw_full = np.clip(raw_full, -0.98, 0.98).astype(np.float32)
        raw_full = np.where(h_sh > 0.0, np.maximum(raw_full, 0.0002), np.minimum(raw_full, -0.0002)).astype(np.float32)
    else:
        raw_full = cv2.resize(tect.elevation, (w, h), interpolation=cv2.INTER_CUBIC)
    raw_u16 = np.clip((raw_full + 1.0) * 0.5 * 65535.0, 0, 65535).astype(np.uint16)
    Image.fromarray(raw_u16, mode="I;16").save(os.path.join(out_dir, "katman_yukseklik_ham.png"))

    plate_full = cv2.resize(tect.plate_id.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    Image.fromarray(plate_full, mode="L").save(os.path.join(out_dir, "katman_levha.png"))

    if tect.coast_type_map is not None:
        ct_full = cv2.resize(tect.coast_type_map.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        ct_full = np.zeros((h, w), dtype=np.uint8)
    # ağız biçimleri: haliç (6) ve delta (7) ağızlarının çevresindeki kıyı pikselleri
    if getattr(hydro, "mouth_info", None):
        land44 = cv2.resize(hydro.carved_elevation, (w, h), interpolation=cv2.INTER_CUBIC) > 0
        coast44 = land44 & ~cv2.erode(land44.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        for mi in hydro.mouth_info:
            cx, cy = int(mi["nokta"][0]), int(mi["nokta"][1])
            rr = 45 if mi["tur"] == "delta" else 30
            y0, y1, x0, x1 = max(cy - rr, 0), min(cy + rr, h), max(cx - rr, 0), min(cx + rr, w)
            ct_full[y0:y1, x0:x1][coast44[y0:y1, x0:x1]] = 7 if mi["tur"] == "delta" else 6
    Image.fromarray(ct_full, mode="L").save(os.path.join(out_dir, "katman_kiyi_tipi.png"))
    if getattr(hydro, "river_raster", None) is not None:
        Image.fromarray(hydro.river_raster, mode="L").save(os.path.join(out_dir, "katman_nehir.png"))
    nem44 = cv2.resize(clim.moisture.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    Image.fromarray(np.clip(nem44 * 65535.0, 0, 65535).astype(np.uint16), mode="I;16").save(os.path.join(out_dir, "katman_nem.png"))

    b_rgb = cv2.resize(eco.biome_blend_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    Image.fromarray(b_rgb).save(os.path.join(out_dir, "katman_biyom_renk.png"), compress_level=4)

    pmap = cv2.resize(provs.province_map.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    id_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    id_rgb[:, :, 0] = (pmap >> 16) & 255
    id_rgb[:, :, 1] = (pmap >> 8) & 255
    id_rgb[:, :, 2] = pmap & 255
    Image.fromarray(id_rgb).save(os.path.join(out_dir, "katman_bolge_kimlik.png"), compress_level=4)

    anom = eco.anomaly_id_map if eco.anomaly_id_map is not None else np.zeros((cfg.sim_height, cfg.sim_width), dtype=np.int32)
    anom_full = cv2.resize(anom.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    Image.fromarray(anom_full, mode="L").save(os.path.join(out_dir, "katman_anomali.png"))

    # v1.6.0 YENİ KATMANLAR (4400x3000, 8-bit)
    if dom_mat_44 is not None:
        Image.fromarray(dom_mat_44, mode="L").save(os.path.join(out_dir, "katman_baskin_malzeme.png"))
    if gecis_44 is not None:
        Image.fromarray(gecis_44, mode="L").save(os.path.join(out_dir, "katman_gecis.png"))

    # Teşhis sayfası (2x3)
    pw, ph = 900, 614
    el_vis = np.clip((hydro.carved_elevation + 1.0) * 127.5, 0, 255).astype(np.uint8)
    t_vis = np.clip(clim.temperature * 255.0, 0, 255).astype(np.uint8)
    m_vis = np.clip(clim.moisture * 255.0, 0, 255).astype(np.uint8)
    gec_vis = cv2.resize(gecis_44, (pw, ph)) if gecis_44 is not None else np.zeros((ph, pw), dtype=np.uint8)
    rng_v = np.random.default_rng(42)
    pal = rng_v.integers(55, 225, size=(max(int(provs.province_map.max()) + 2, 2000), 3), dtype=np.uint8)
    p_vis = pal[provs.province_map]
    panels = [
        ("1. Yükseklik & Vadiler", cv2.cvtColor(cv2.applyColorMap(cv2.resize(el_vis, (pw, ph)), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)),
        ("2. Sıcaklık", cv2.cvtColor(cv2.applyColorMap(cv2.resize(t_vis, (pw, ph)), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)),
        ("3. Nem & Yağmur Gölgesi", cv2.cvtColor(cv2.applyColorMap(cv2.resize(m_vis, (pw, ph)), cv2.COLORMAP_OCEAN), cv2.COLOR_BGR2RGB)),
        ("4. Sürekli Geçiş Bandı (katman_gecis)", cv2.cvtColor(cv2.applyColorMap(gec_vis, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)),
        ("5. Bölgeler (Provinces)", cv2.resize(p_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)),
        ("6. Baskın Malzeme (23 Malzeme)", cv2.cvtColor(cv2.applyColorMap(cv2.resize((dom_mat_44 * 11).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)),
    ]
    pad = 16
    diag = Image.new("RGB", (3 * pw + 4 * pad, 2 * (ph + 42) + 3 * pad), (242, 234, 218))
    dr = ImageDraw.Draw(diag)
    try:
        f_d = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 22)
    except Exception:
        f_d = ImageFont.load_default()
    for idx, (lbl, img_p) in enumerate(panels):
        r_i, c_i = divmod(idx, 3)
        ox, oy = pad + c_i * (pw + pad), pad + r_i * (ph + 42 + pad)
        dr.text((ox, oy + 4), lbl, fill=(44, 32, 22), font=f_d)
        diag.paste(Image.fromarray(img_p), (ox, oy + 34))
    diag.save(os.path.join(out_dir, "katman_teshis_sayfasi.png"), compress_level=4)


def render_all_outputs(
    cfg: MapConfig,
    tect: TectonicOutput,
    clim: ClimateOutput,
    hydro: HydrologyOutput,
    eco: EcologyOutput,
    provs: ProvincesOutput,
    out_dir: str,
    full_pyramid: bool = True,
) -> dict:
    """v1.6.0 ana çizim giriş noktası."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    assets = AssetLibrary()
    mat_weights_sim = _compute_continuous_material_weights(cfg, tect, clim, hydro, eco)
    icon_plan = _compute_world_icon_plan(cfg, tect, clim, hydro, eco, provs, mat_weights_sim)

    canvases = {}
    dom_mat_44 = None
    gecis_44 = None
    if full_pyramid:
        for z, (cw, ch) in ((0, (2200, 1500)), (1, (4400, 3000)), (2, (8800, 6000))):
            tz = time.time()
            c_img, dm, gc_m = _render_level_canvas(z, cw, ch, cfg, tect, hydro, eco, provs, assets, mat_weights_sim, icon_plan, show_borders=True)
            canvases[z] = c_img
            if dm is not None:
                dom_mat_44, gecis_44 = dm, gc_m
            print(f"    [v1.6 Render] Düzey L{z} ({cw}x{ch}) tamamlandı ({time.time() - tz:.1f}s)", flush=True)
        pyr_meta = _save_tile_pyramid(canvases, out_dir, tile_size=512, gen_seconds=time.time() - t0)
        Image.fromarray(canvases[1]).save(os.path.join(out_dir, "ornek_harita_tam.png"), compress_level=4)
        Image.fromarray(cv2.resize(canvases[2], (2200, 1500), interpolation=cv2.INTER_AREA)).save(os.path.join(out_dir, "ornek_harita_tam_2200.png"), compress_level=4)
        _generate_texture_catalog(canvases[2], eco, hydro, out_dir)
        _save_auxiliary_rasters_and_diagnostics(cfg, tect, clim, hydro, eco, provs, dom_mat_44, gecis_44, out_dir)
    else:
        # Hızlı mod: 4 tohumluk Ge1-Ge4 + F3 [4T] ölçümü için L1 (4400x3000) tam harita + geçiş katmanları!
        c1, dom_mat_44, gecis_44 = _render_level_canvas(1, 4400, 3000, cfg, tect, hydro, eco, provs, assets, mat_weights_sim, icon_plan, show_borders=True)
        Image.fromarray(c1).save(os.path.join(out_dir, "ornek_harita_tam.png"), compress_level=4)
        Image.fromarray(cv2.resize(c1, (2200, 1500), interpolation=cv2.INTER_AREA)).save(os.path.join(out_dir, f"tohum_{cfg.seed}_tam.png"), compress_level=4)
        _save_auxiliary_rasters_and_diagnostics(cfg, tect, clim, hydro, eco, provs, dom_mat_44, gecis_44, out_dir)
        pyr_meta = {}

    return {"render_suresi_sn": round(time.time() - t0, 2), "piramit": pyr_meta}
