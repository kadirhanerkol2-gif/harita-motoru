"""
Harita Motoru v1.7.0-a4 — Bölüm 5 Zorunlu 10 Doğrulama Görseli Üreticisi (gorseller/)
"""
import os
import shutil
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from harita_motoru.config import MapConfig
from harita_motoru.tectonics import generate_tectonics
from harita_motoru.climate import generate_climate
from harita_motoru.hydrology import generate_hydrology
from harita_motoru.ecology import generate_geology_and_biomes
from harita_motoru.provinces import generate_provinces
from harita_motoru.renderer import render_all_outputs


OUT_DIR = "artifacts/file_generation/ttl=63d/output"
GORSEL_DIR = "gorseller"
os.makedirs(GORSEL_DIR, exist_ok=True)


def _shade_terrain(z: np.ndarray, vert_exag: float = 16.0) -> np.ndarray:
    """Ham yükseklik alanını yüksek kontrastlı fiziki rölyef gölgelemesine (RGB uint8) dönüştürür."""
    gy, gx = np.gradient(z.astype(np.float32))
    nx = -gx * vert_exag
    ny = -gy * vert_exag
    nz = np.ones_like(z, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    lx, ly, lz = -0.58, -0.58, 0.57
    hs = np.clip((nx * lx + ny * ly + nz * lz) / norm, 0.18, 1.0)
    rgb = np.zeros((*z.shape, 3), dtype=np.float32)
    sea = z <= 0.0
    land = ~sea
    # Deniz
    sd = np.clip(-z / (float(np.percentile(-z[sea], 95)) + 1e-4) if np.any(sea) else 0.0, 0.0, 1.0)
    rgb[sea, 0] = (0.28 - 0.14 * sd[sea]) * (0.65 + 0.35 * hs[sea])
    rgb[sea, 1] = (0.37 - 0.16 * sd[sea]) * (0.65 + 0.35 * hs[sea])
    rgb[sea, 2] = (0.48 - 0.15 * sd[sea]) * (0.65 + 0.35 * hs[sea])
    # Kara
    lh = np.clip(z / (float(np.percentile(z[land], 99)) + 1e-4) if np.any(land) else 0.0, 0.0, 1.0)
    r_l = np.interp(lh, [0.0, 0.25, 0.55, 0.80, 1.0], [0.44, 0.62, 0.68, 0.72, 0.94])
    g_l = np.interp(lh, [0.0, 0.25, 0.55, 0.80, 1.0], [0.53, 0.58, 0.55, 0.64, 0.94])
    b_l = np.interp(lh, [0.0, 0.25, 0.55, 0.80, 1.0], [0.36, 0.42, 0.43, 0.58, 0.95])
    rgb[land, 0] = r_l[land] * (0.38 + 0.78 * hs[land])
    rgb[land, 1] = g_l[land] * (0.38 + 0.78 * hs[land])
    rgb[land, 2] = b_l[land] * (0.38 + 0.78 * hs[land])
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _shade_gray(z: np.ndarray, vert_exag: float = 28.0) -> np.ndarray:
    """Saf gri-mor ham arazi gölgelemesi (v1.7a3-sorunlar.jpg ile birebir aynı stil)."""
    gy, gx = np.gradient(z.astype(np.float32))
    nx, ny, nz = -gx * vert_exag, -gy * vert_exag, np.ones_like(z, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    hs = np.clip((nx * (-0.58) + ny * (-0.58) + nz * 0.57) / norm, 0.08, 1.0)
    rgb = np.zeros((*z.shape, 3), dtype=np.float32)
    sea = z <= 0.0
    land = ~sea
    rgb[sea, 0] = 0.40 * hs[sea]
    rgb[sea, 1] = 0.40 * hs[sea]
    rgb[sea, 2] = 0.56 * hs[sea]
    val = np.clip(0.25 + 0.75 * hs[land], 0.0, 1.0)
    rgb[land, 0] = val
    rgb[land, 1] = val * 0.98
    rgb[land, 2] = val * 0.92
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _load_u16_height(path: str) -> np.ndarray:
    return (np.array(Image.open(path), dtype=np.float32) / 65535.0) * 2.0 - 1.0


def _plate_overlay_img(tect) -> np.ndarray:
    pid = tect.plate_id
    elev = tect.elevation
    h, w = pid.shape
    cmap = plt.get_cmap("Pastel1")
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(int(pid.max()) + 1):
        c = np.array(cmap(i % 9)[:3]) * 255.0
        m = pid == i
        if not tect.plate_is_land[i]:
            c = c * 0.45 + np.array([20, 55, 95]) * 0.55
        rgb[m] = c.astype(np.uint8)
    rgb[elev <= 0.0] = (rgb[elev <= 0.0].astype(np.float32) * 0.78).astype(np.uint8)
    # Sınırlar
    b = (pid[:, :-1] != pid[:, 1:])
    rgb[:, :-1][b] = [190, 40, 40]
    bv = (pid[:-1, :] != pid[1:, :])
    rgb[:-1, :][bv] = [190, 40, 40]
    return rgb


def _save_both(fig, name: str, dpi: int = 150):
    p1 = os.path.join(GORSEL_DIR, name)
    p2 = os.path.join(OUT_DIR, name)
    fig.savefig(p1, dpi=dpi, bbox_inches="tight", facecolor="#1a1d24")
    plt.close(fig)
    shutil.copy2(p1, p2)
    print(f"  [OK] {name}")


def main():
    print("Tohum 42 tektonik ve katmanlar yükleniyor...")
    cfg42 = MapConfig(seed=42)
    tect42 = generate_tectonics(cfg42)
    ham44_a4 = _load_u16_height(os.path.join(OUT_DIR, "katman_yukseklik_ham.png"))
    ham44_a3 = _load_u16_height("artifacts/v1_7_a3_backup/katman_yukseklik_ham.png")
    map44_a4 = np.array(Image.open(os.path.join(OUT_DIR, "ornek_harita_tam.png")).convert("RGB"))
    map44_a3 = np.array(Image.open("artifacts/v1_7_a3_backup/ornek_harita_tam.png").convert("RGB"))
    map_a2 = np.array(Image.open("artifacts/v1_7_a2_backup/ornek_harita_tam.png").convert("RGB"))
    map_v16 = np.array(Image.open("artifacts/v1_6_backup/ornek_harita_tam.png").convert("RGB"))

    # --- 1. surec_dizisi_v1_7_a4.png ---
    sn = tect42.process_snapshots
    fig, axs = plt.subplots(2, 4, figsize=(20, 8.2), facecolor="#1a1d24")
    fig.suptitle(f"Harita Motoru v1.7.0-a4 — Bölüm 2.1–2.7 Fiziksel Peyzaj Evrimi Süreç Dizisi (Tohum 42, Deneme={tect42.attempt_index})", color="#9be7c4", fontsize=14, fontweight="bold")
    panels = [
        ("1. Spektral Kabuk Alanı (beta=2.18)", sn["crust"], "ocean"),
        (f"2. Bağımsız Levhalar ({len(tect42.plates_meta)} Levha)", _plate_overlay_img(tect42), None),
        ("3. Yükselme Hızı Alanı U(x,y)", sn["uplift"], "inferno"),
        ("4. Başlangıç İzostatik Yükseklik h0", _shade_terrain(sn["snap_start"]), None),
        ("5. FastScape Orta Izgara (1100x750)", _shade_terrain(cv2.resize(sn["grid_mid"], (550, 375), interpolation=cv2.INTER_AREA)), None),
        ("6. Evrim Sonu (2200x1500, katman_erozyon)", _shade_terrain(sn["snap_end"]), None),
        ("7. Monoton Son İşlem (katman_yukseklik_ham)", _shade_terrain(sn["final_elev"]), None),
        ("8. Tam Havza Akış Birikimi (log A)", sn["final_acc"], "magma"),
    ]
    for ax, (title, img, cm) in zip(axs.ravel(), panels):
        ax.imshow(img, cmap=cm) if cm else ax.imshow(img)
        ax.set_title(title, color="white", fontsize=10, loc="left")
        ax.axis("off")
    plt.tight_layout()
    _save_both(fig, "surec_dizisi_v1_7_a4.png")

    # --- 2. golgeli_ham_arazi_v1_7_a4.png (Tam harita + 4 orta düzey 1:1 kırpım) ---
    sh44 = _shade_terrain(ham44_a4, vert_exag=20.0)
    sh_ov = cv2.resize(sh44, (1760, 1200), interpolation=cv2.INTER_AREA)
    # 4 bölge seç: dağ kuşağı, kıyı, rift, volkanik ada
    mtn_y, mtn_x = np.unravel_index(np.argmax(ham44_a4), ham44_a4.shape)
    isl_m = tect42.islands_meta[0] if tect42.islands_meta else {"merkez": [2200, 1500]}
    ix44, iy44 = int(isl_m["merkez"][0]), int(isl_m["merkez"][1])
    volc = tect42.volcano_centers[0] if tect42.volcano_centers else (1100, 750, 0.8)
    vx44, vy44 = int(volc[0] * 2), int(volc[1] * 2)
    def _crop(img, cx, cy, half=260):
        H, W = img.shape[:2]
        x0 = max(0, min(W - 2 * half, cx - half))
        y0 = max(0, min(H - 2 * half, cy - half))
        return img[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    fig = plt.figure(figsize=(16, 14.5), facecolor="#1a1d24")
    gs = fig.add_gridspec(2, 4, height_ratios=[2.3, 1.0])
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.imshow(sh_ov)
    ax_top.set_title("Harita Motoru v1.7.0-a4 — Gölgeli Ham Arazi (katman_yukseklik_ham.png) ve 4 Orta Düzey 1:1 Kırpım (Tohum 42)", color="#9be7c4", fontsize=13, fontweight="bold")
    ax_top.axis("off")
    crops = [
        ("1. Orojenez Dağ Kuşağı & Vadi Ağı (1:1)", _crop(sh44, int(mtn_x), int(mtn_y))),
        ("2. Volkanik Konide Radyal Vadiler (1:1)", _crop(sh44, vx44, vy44)),
        ("3. Kuzey Kıyı & Fiyort Ayrıntısı (1:1)", _crop(sh44, 1450, 520)),
        ("4. Organik Volkanik Ada & Deniz Tabanı (1:1)", _crop(sh44, ix44, iy44)),
    ]
    for i, (t, im) in enumerate(crops):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(im)
        ax.set_title(t, color="white", fontsize=9.5, loc="left")
        ax.axis("off")
    plt.tight_layout()
    _save_both(fig, "golgeli_ham_arazi_v1_7_a4.png")

    # --- 3. akis_haritasi_v1_7_a4.png ---
    fig, ax = plt.subplots(figsize=(14, 9.5), facecolor="#1a1d24")
    ax.imshow(sn["final_acc"], cmap="inferno")
    ax.set_title("Harita Motoru v1.7.0-a4 — Tam Havza Akış Birikimi (2200x1500 MFD FastScape, log A, Tohum 42)", color="#9be7c4", fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    _save_both(fig, "akis_haritasi_v1_7_a4.png")

    # --- 4. karsilastirma_a3_vs_a4.png ---
    fig, axs = plt.subplots(2, 2, figsize=(16, 11), facecolor="#1a1d24")
    fig.suptitle("Harita Motoru Karşılaştırma: v1.7.0-a3 vs v1.7.0-a4 (Tohum 42)", color="#9be7c4", fontsize=14, fontweight="bold")
    axs[0, 0].imshow(cv2.resize(_shade_gray(ham44_a3), (1100, 750), interpolation=cv2.INTER_AREA))
    axs[0, 0].set_title("v1.7.0-a3 — Ham Arazi (550x375 baskın, ızgara izi 13x/52x)", color="#f4a261", fontsize=10, loc="left")
    axs[0, 1].imshow(cv2.resize(_shade_gray(ham44_a4), (1100, 750), interpolation=cv2.INTER_AREA))
    axs[0, 1].set_title("v1.7.0-a4 — Ham Arazi (2200x1500 %45.5, ızgara izi 1.2x/1.6x)", color="#9be7c4", fontsize=10, loc="left")
    axs[1, 0].imshow(cv2.resize(map44_a3, (1100, 750), interpolation=cv2.INTER_AREA))
    axs[1, 0].set_title("v1.7.0-a3 — Çizilmiş Harita", color="#f4a261", fontsize=10, loc="left")
    axs[1, 1].imshow(cv2.resize(map44_a4, (1100, 750), interpolation=cv2.INTER_AREA))
    axs[1, 1].set_title("v1.7.0-a4 — Çizilmiş Harita", color="#9be7c4", fontsize=10, loc="left")
    for ax in axs.ravel():
        ax.axis("off")
    plt.tight_layout()
    _save_both(fig, "karsilastirma_a3_vs_a4.png")

    # --- 5. karsilastirma_v1_6_vs_a2_vs_a3_vs_a4.png ---
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.5), facecolor="#1a1d24")
    for ax, (t, im) in zip(axs, [
        ("v1.6.0 (Şablonlu)", map_v16),
        ("v1.7.0-a2 (Lob + Büküm)", map_a2),
        ("v1.7.0-a3 (Kaba FastScape)", cv2.resize(map44_a3, (1100, 750), interpolation=cv2.INTER_AREA)),
        ("v1.7.0-a4 (İnce 2200x1500 MFD)", cv2.resize(map44_a4, (1100, 750), interpolation=cv2.INTER_AREA)),
    ]):
        ax.imshow(im)
        ax.set_title(t, color="#9be7c4" if "a4" in t else "#e9c46a", fontsize=11, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    _save_both(fig, "karsilastirma_v1_6_vs_a2_vs_a3_vs_a4.png")

    # --- 7 (a4 Bölüm 5 #1). izgara_gelisimi_v1_7_a4.png ---
    gc = sn["grid_coarse"]
    gm = sn["grid_mid"]
    gf = sn["grid_fine"]
    # Aynı dağ kuşağı bölgesinden 1:1 kırpım (2200x1500 koordinatlarında)
    cy_s, cx_s = int(mtn_y // 2), int(mtn_x // 2)
    fig, axs = plt.subplots(2, 3, figsize=(18, 11.5), facecolor="#1a1d24")
    fig.suptitle("v1.7.0-a4 Bölüm 5.1 — Evrimin Izgara Izgara Gelişimi: Kaba (550) -> Orta (1100) -> İnce (2200) + Aynı Bölge 1:1 Kırpım", color="#9be7c4", fontsize=13, fontweight="bold")
    for j, (lbl, arr) in enumerate([
        ("1. Kaba Izgara (550x375, 28 adım)", gc),
        ("2. Orta Izgara (1100x750, +32 adım)", gm),
        ("3. İnce Izgara (2200x1500, +50 adım)", gf),
    ]):
        sh_g = _shade_gray(arr, vert_exag=24.0)
        axs[0, j].imshow(cv2.resize(sh_g, (733, 500), interpolation=cv2.INTER_AREA))
        axs[0, j].set_title(lbl, color="white", fontsize=10.5, loc="left")
        axs[0, j].axis("off")
        axs[1, j].imshow(_crop(sh_g, cx_s, cy_s, half=200))
        axs[1, j].set_title(f"{lbl} — 1:1 Kırpım", color="#9be7c4", fontsize=10, loc="left")
        axs[1, j].axis("off")
    plt.tight_layout()
    _save_both(fig, "izgara_gelisimi_v1_7_a4.png")

    # --- 8 (a4 Bölüm 5 #2). kirpim_a3_vs_a4.png (5 yer türünde a3 vs a4 yan yana) ---
    shg_a3 = _shade_gray(ham44_a3, vert_exag=28.0)
    shg_a4 = _shade_gray(ham44_a4, vert_exag=28.0)
    # Rift bölgesini bul
    ry, rx = np.unravel_index(np.argmax(tect42.rift_field), tect42.rift_field.shape)
    rx44, ry44 = int(rx * 2), int(ry * 2)
    # Kenara yakın kıyı (üst/sağ kenar yakınında kara)
    top_y, top_x = 360, 3600
    rows_5 = [
        ("1. Kenara Yakın Kıyı", (top_x, top_y), (top_x, top_y)),
        ("2. Kıtasal Rift Havzası", (2750, 780), (rx44, ry44)),
        ("3. İç Arazi & Vadi Ağı", (int(mtn_x), int(mtn_y)), (int(mtn_x), int(mtn_y))),
        ("4. Volkanik Adalar & Volkan", (2650, 1450), (ix44, iy44)),
        ("5. 1:1 Kıyı & Izgara Dokusu", (1650, 2100), (1650, 2100)),
    ]
    fig, axs = plt.subplots(5, 2, figsize=(12, 24), facecolor="#1a1d24")
    fig.suptitle("v1.7.0-a4 Bölüm 5.2 — 5 Yer Türünde a3 vs a4 Yan Yana (1:1 Ham Arazi Gölgelemesi)", color="#9be7c4", fontsize=13, fontweight="bold")
    for r, (title, (ax3, ay3), (ax4, ay4)) in enumerate(rows_5):
        axs[r, 0].imshow(_crop(shg_a3, ax3, ay3, half=260))
        axs[r, 0].set_title(f"{title} — v1.7.0-a3", color="#f4a261", fontsize=10, loc="left")
        axs[r, 1].imshow(_crop(shg_a4, ax4, ay4, half=260))
        axs[r, 1].set_title(f"{title} — v1.7.0-a4", color="#9be7c4", fontsize=10, loc="left")
        axs[r, 0].axis("off"); axs[r, 1].axis("off")
    plt.tight_layout()
    _save_both(fig, "kirpim_a3_vs_a4.png")

    # --- 9 (a4 Bölüm 5 #3). volkan_ve_ada_1_1_v1_7_a4.png ---
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5), facecolor="#1a1d24")
    fig.suptitle("v1.7.0-a4 Bölüm 5.3 — Bir Volkanın (Radyal Vadiler) ve Bir Adanın 1:1 Gölgelemesi (Tohum 42)", color="#9be7c4", fontsize=13, fontweight="bold")
    axs[0].imshow(_crop(shg_a4, vx44, vy44, half=240))
    axs[0].set_title(f"Volkan Konisi 1:1 ({vx44}, {vy44})", color="white", fontsize=11, loc="left")
    axs[1].imshow(_crop(shg_a4, ix44, iy44, half=240))
    axs[1].set_title(f"Volkanik Ada 1:1 ({ix44}, {iy44})", color="white", fontsize=11, loc="left")
    axs[0].axis("off"); axs[1].axis("off")
    plt.tight_layout()
    _save_both(fig, "volkan_ve_ada_1_1_v1_7_a4.png")

    # --- 6 & 10. dort_tohum_v1_7_a4.png + dort_tohum_tam_harita_v1_7_a4.png ---
    print("4 tohum (42, 7, 1071, 99999) tektonik ve çizilmiş tam harita görselleri üretiliyor...")
    fig_raw, axs_raw = plt.subplots(4, 2, figsize=(14, 19), facecolor="#1a1d24")
    fig_map, axs_map = plt.subplots(2, 2, figsize=(18, 12.5), facecolor="#1a1d24")
    fig_map.suptitle("v1.7.0-a4 Bölüm 5.4 — Dört Tohumun Çizilmiş Tam Haritası (Çerçeve Kenar Boşluğu Doğrulaması)", color="#9be7c4", fontsize=14, fontweight="bold")
    seeds = [42, 7, 1071, 99999]
    for idx_s, sd in enumerate(seeds):
        if sd == 42:
            tc = tect42
            map_im = cv2.resize(map44_a4, (1100, 750), interpolation=cv2.INTER_AREA)
        else:
            c_sd = MapConfig(seed=sd)
            tc = generate_tectonics(c_sd)
            cl = generate_climate(c_sd, tc)
            hy = generate_hydrology(c_sd, tc, cl)
            ec = generate_geology_and_biomes(c_sd, tc, cl, hy)
            pr = generate_provinces(c_sd, tc, cl, hy, ec)
            tmp_d = f"/tmp/render_sd_{sd}"
            os.makedirs(tmp_d, exist_ok=True)
            # Hızlı 2200x1500 çizim (L0)
            render_all_outputs(c_sd, tc, cl, hy, ec, pr, tmp_d, full_pyramid=False)
            im_tmp = np.array(Image.open(os.path.join(tmp_d, "ornek_harita_tam.png")).convert("RGB"))
            map_im = cv2.resize(im_tmp, (1100, 750), interpolation=cv2.INTER_AREA)
        sh_sd = _shade_terrain(cv2.resize(tc.elevation, (733, 500), interpolation=cv2.INTER_AREA), vert_exag=18.0)
        axs_raw[idx_s, 0].imshow(sh_sd)
        axs_raw[idx_s, 0].set_title(f"Tohum {sd} (Deneme={tc.attempt_index}) — Ham Gölgeli Arazi (K1={tc.measured_major_continents}, K2={tc.measured_islands_over_1permil})", color="white", fontsize=10, loc="left")
        axs_raw[idx_s, 1].imshow(cv2.resize(_plate_overlay_img(tc), (733, 500), interpolation=cv2.INTER_NEAREST))
        axs_raw[idx_s, 1].set_title(f"Tohum {sd} — Levha Düzeni ({len(tc.plates_meta)} Levha)", color="white", fontsize=10, loc="left")
        axs_raw[idx_s, 0].axis("off"); axs_raw[idx_s, 1].axis("off")

        axm = axs_map[idx_s // 2, idx_s % 2]
        axm.imshow(map_im)
        axm.set_title(f"Tohum {sd} (Deneme={tc.attempt_index}, K1={tc.measured_major_continents}, K2={tc.measured_islands_over_1permil})", color="white", fontsize=11, loc="left")
        axm.axis("off")
    plt.figure(fig_raw.number); plt.tight_layout()
    _save_both(fig_raw, "dort_tohum_v1_7_a4.png")
    plt.figure(fig_map.number); plt.tight_layout()
    _save_both(fig_map, "dort_tohum_tam_harita_v1_7_a4.png")
    print("ALL 10 SECTION 5 VERIFICATION VISUALS GENERATED!")


if __name__ == "__main__":
    main()
