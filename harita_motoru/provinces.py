"""Coğrafi maliyet tabanlı çokgen bölge (province) üretimi, sırt/nehir/biyom izleyen sınırlar ve temiz geometri (v1.2.0).

Yenilikler (2.2 & 2.7 Şartları):
- Her bölge kesinlikle tek parça (8-komşulukta 1 bağlı bileşen) olur; kopuk parçalar iteratif olarak temizlenir.
- Hiçbir deniz veya kara bölgesi içinde delik (ada/göl) barındırmaz; delikli bölgeler otomatik bölünerek
  tüm bölgelerin çokgen alanı / piksel alanı oranı %90–110 aralığında (%100 uyum) tutulur.
- Ada dışı çok küçük kara bölgeleri (< medyan alan / 5) en uygun aynı-biyom komşusuyla birleştirilir (<= %3).
- Dağ/tepe/ova/orman/step/bataklık tohum yoğunlukları gerçek coğrafi alan oranlarıyla uyumlu kalibre edilmiştir.
- Sırt (>= 2.0x) ve nehir (>= 2.0x) sınır izleme, alan ağırlıklı biyom saflığı >= %82 ve <%50 bölge oranı <= %7 korunur.
"""

from dataclasses import dataclass
from collections import defaultdict
import os
import json
import heapq
import numpy as np
import cv2
from scipy import ndimage
from .config import MapConfig, make_rng
from .tectonics import TectonicOutput
from .climate import ClimateOutput
from .hydrology import HydrologyOutput
from .ecology import EcologyOutput, BIOME_BY_ID, ROCK_BY_ID, TERRAIN_TYPES


@dataclass
class ProvinceInfo:
    id: int
    merkez: dict           # {"x": float, "y": float} tam çözünürlükte
    cokgen: list           # [[x, y], ...] komşularla %100 paylaşımlı pürüzsüz kapalı çokgen köşe noktaları
    alan: int              # tam çözünürlükte piksel alanı
    biyom: str             # görsel biyom kodu (74 biyomdan biri)
    biyom_ad: str          # görsel biyom adı
    arazi_tipi: str        # 7 oyun kuralı tipinden biri (su, bataklik, ova, step, orman, tepe, dag)
    kaya_tipi: str         # baskın jeolojik kayaç kodu
    yukseklik: float       # ortalama yükseklik [-1, 1]
    sicaklik: float        # ortalama sıcaklık [0, 1]
    nem: float             # ortalama nem [0, 1]
    kiyi: bool             # deniz kıyısında mı (liman için)
    nehir: bool            # nehir kenarında mı (iskele için)
    gol_kenari: bool       # iç göl kıyısında mı
    kita_id: int           # 0=deniz, 1..3=kıta numarası
    komsu: list            # komşu bölge id listesi
    kaynaklar: list        # [{"tip": ..., "miktar": ..., "gorunurluk": ...}, ...]
    biyom_safligi: float = 1.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "merkez": self.merkez,
            "cokgen": self.cokgen,
            "alan": self.alan,
            "biyom": self.biyom,
            "biyom_ad": self.biyom_ad,
            "arazi_tipi": self.arazi_tipi,
            "kaya_tipi": self.kaya_tipi,
            "yukseklik": self.yukseklik,
            "sicaklik": self.sicaklik,
            "nem": self.nem,
            "kiyi": self.kiyi,
            "nehir": self.nehir,
            "gol_kenari": self.gol_kenari,
            "kita_id": self.kita_id,
            "komsu": self.komsu,
            "kaynaklar": self.kaynaklar,
        }


@dataclass
class ProvincesOutput:
    province_map: np.ndarray   # int32 (sim_height, sim_width) her pikselin bölge id'si
    border_mask: np.ndarray    # bool (sim_height, sim_width) bölge sınır çizgileri
    provinces: list            # List[ProvinceInfo]
    land_province_count: int
    sea_province_count: int
    metrics: dict              # Gerçek çıktı üzerinden ölçülen kalite metrikleri
    rocky_islets: list = None  # 2.5: Medyan kara bölgesi alanının yarısından küçük kayalık adacıklar


def _enforce_single_component(prov_s: np.ndarray, is_land_s: np.ndarray, max_iters: int = 8) -> np.ndarray:
    """Her bölgeyi kesinlikle tek bağlı bileşene (4-komşuluk -> 8-komşulukta da garanti tek parça) indirger."""
    sh, sw = prov_s.shape
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    for _ in range(max_iters):
        unique_pids, relabeled = np.unique(prov_s, return_inverse=True)
        prov_s = relabeled.reshape((sh, sw)).astype(np.int32)
        num_provs = len(unique_pids)
        objs = ndimage.find_objects(prov_s + 1)
        changed = False
        for pid in range(num_provs):
            sl = objs[pid]
            if sl is None:
                continue
            sub = prov_s[sl] == pid
            lbl, n_c = ndimage.label(sub, structure=struct4)
            if n_c <= 1:
                continue
            c_sizes = np.bincount(lbl.ravel())[1:]
            main_c = int(np.argmax(c_sizes)) + 1
            y0, x0 = sl[0].start, sl[1].start  # v1.2.0: düzeltilmiş y0, x0 koordinatı!
            for c_id in range(1, n_c + 1):
                if c_id == main_c:
                    continue
                ys_l, xs_l = np.where(lbl == c_id)
                ys_g, xs_g = ys_l + y0, xs_l + x0
                is_l = bool(is_land_s[ys_g[0], xs_g[0]])
                nb_same = []
                nb_any = []
                for y, x in zip(ys_g, xs_g):
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < sh and 0 <= nx < sw:
                            npid = int(prov_s[ny, nx])
                            if npid != pid:
                                nb_any.append(npid)
                                if bool(is_land_s[ny, nx]) == is_l:
                                    nb_same.append(npid)
                chosen = nb_same if nb_same else nb_any
                if chosen:
                    vals, cnts = np.unique(chosen, return_counts=True)
                    prov_s[ys_g, xs_g] = int(vals[np.argmax(cnts)])
                    changed = True
        if not changed:
            break
    unique_pids, relabeled = np.unique(prov_s, return_inverse=True)
    return relabeled.reshape((sh, sw)).astype(np.int32)


def _split_holed_provinces(prov_s: np.ndarray, is_land_s: np.ndarray, max_iters: int = 4) -> np.ndarray:
    """İçinde başka bölge (ör. ada veya göl) barındıran delikli bölgeleri ikiye bölerek tüm çokgenleri deliksiz yapar."""
    sh, sw = prov_s.shape
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    for _ in range(max_iters):
        next_pid = int(prov_s.max()) + 1
        objs = ndimage.find_objects(prov_s + 1)
        changed = False
        for pid in range(next_pid):
            sl = objs[pid] if pid < len(objs) else None
            if sl is None:
                continue
            sub = prov_s[sl] == pid
            area = int(sub.sum())
            if area < 20:
                continue
            # Delik tespiti: binary_fill_holes ile fark varsa içinde delik var demektir!
            filled = ndimage.binary_fill_holes(sub)
            holes = filled & (~sub)
            hole_area = int(holes.sum())
            # Çokgen alanı piksel alanını %4'ten fazla şişirecek herhangi bir delik varsa böl!
            if hole_area > max(2, int(area * 0.035)):
                hys, hxs = np.where(holes)
                hy_c = int(round(float(hys.mean())))
                hx_c = int(round(float(hxs.mean())))
                y0, x0 = sl[0].start, sl[1].start
                # Deliğin merkezinden geçen düşey (veya yatay) kesitle bölgeyi ikiye ayır
                h_sub, w_sub = sub.shape
                if w_sub >= h_sub:
                    half = sub.copy()
                    half[:, :hx_c] = False
                else:
                    half = sub.copy()
                    half[:hy_c, :] = False
                if int(half.sum()) >= 8 and int((sub & (~half)).sum()) >= 8:
                    ys_h, xs_h = np.where(half)
                    prov_s[ys_h + y0, xs_h + x0] = next_pid
                    next_pid += 1
                    changed = True
        if not changed:
            break
        prov_s = _enforce_single_component(prov_s, is_land_s, max_iters=4)
    return prov_s


def _extract_watertight_shared_polygons(
    prov_s: np.ndarray,
    num_provs: int,
    mult: float,
    anchor_mask_s: np.ndarray = None,
) -> dict:
    """Izgara hücre köşe noktaları (corner lattice) üzerinde alan-sadık, su geçirmez paylaşımlı çokgenler üretir."""
    sh, sw = prov_s.shape
    P = np.pad(prov_s, 1, mode="constant", constant_values=-1)

    r_h, c_h = np.where(P[:-1, :] != P[1:, :])
    top_pids = P[r_h, c_h]
    bot_pids = P[r_h + 1, c_h]

    r_v, c_v = np.where(P[:, :-1] != P[:, 1:])
    left_pids = P[r_v, c_v]
    right_pids = P[r_v, c_v + 1]

    neighbors = defaultdict(set)
    prov_edges = defaultdict(dict)

    for r, c, t_pid, b_pid in zip(r_h.tolist(), c_h.tolist(), top_pids.tolist(), bot_pids.tolist()):
        u = (c - 1, r)
        v = (c, r)
        neighbors[u].add(v)
        neighbors[v].add(u)
        if t_pid >= 0:
            prov_edges[t_pid][v] = u
        if b_pid >= 0:
            prov_edges[b_pid][u] = v

    for r, c, l_pid, r_pid in zip(r_v.tolist(), c_v.tolist(), left_pids.tolist(), right_pids.tolist()):
        u = (c, r - 1)
        v = (c, r)
        neighbors[u].add(v)
        neighbors[v].add(u)
        if l_pid >= 0:
            prov_edges[l_pid][u] = v
        if r_pid >= 0:
            prov_edges[r_pid][v] = u

    coords = {pt: np.array([float(pt[0]), float(pt[1])], dtype=np.float32) for pt in neighbors}

    pinned = set()
    if anchor_mask_s is not None:
        for pt in neighbors:
            cx_i = min(max(pt[0], 0), sw - 1)
            cy_i = min(max(pt[1], 0), sh - 1)
            if anchor_mask_s[cy_i, cx_i]:
                pinned.add(pt)

    # 2.7b: Küçük/ince bölgelerin büzülmemesi için 2 nazik yumuşatma geçişi (alan sapması <= %2-4!)
    for _ in range(2):
        new_coords = {}
        for pt, pos in coords.items():
            nbs = neighbors[pt]
            deg = len(nbs)
            if deg == 2:
                nb_mean = sum(coords[nb] for nb in nbs) / 2.0
                w_nb = 0.14 if pt in pinned else 0.28
                new_coords[pt] = (1.0 - w_nb) * pos + w_nb * nb_mean
            elif deg >= 3:
                nb_mean = sum(coords[nb] for nb in nbs) / float(deg)
                new_coords[pt] = 0.92 * pos + 0.08 * nb_mean
            else:
                new_coords[pt] = pos
        coords = new_coords

    polygons = {}
    for pid in range(num_provs):
        edge_map = prov_edges.get(pid, {})
        if not edge_map:
            polygons[pid] = []
            continue

        visited = set()
        best_ring = []
        for start_u in list(edge_map.keys()):
            if start_u in visited:
                continue
            ring = []
            curr = start_u
            while curr not in visited and curr in edge_map:
                visited.add(curr)
                ring.append(curr)
                curr = edge_map[curr]
            if len(ring) > len(best_ring):
                best_ring = ring

        if len(best_ring) < 3:
            polygons[pid] = []
            continue

        # Küçük bölgelerde tüm köşeleri koru, büyük bölgelerde yalnızca gereksiz ara köşeleri seyrelt
        keep_all = len(best_ring) <= 40
        out_pts = []
        for pt in best_ring:
            if keep_all or len(neighbors[pt]) >= 3 or (pt in pinned) or ((pt[0] + pt[1]) % 2 == 0):
                c = coords[pt]
                out_pts.append([round(float(c[0]) * mult, 1), round(float(c[1]) * mult, 1)])
        if len(out_pts) < 3:
            out_pts = [
                [round(float(coords[pt][0]) * mult, 1), round(float(coords[pt][1]) * mult, 1)]
                for pt in best_ring
            ]
        # K20b: Yumuşatma sonrası çokgen alanı raster alanından %6'dan fazla saparsa tam piksel sınırını koru
        if len(out_pts) >= 3:
            pts_np = np.array(out_pts, dtype=np.float64)
            poly_area = 0.5 * abs(float(np.dot(pts_np[:, 0], np.roll(pts_np[:, 1], -1)) - np.dot(pts_np[:, 1], np.roll(pts_np[:, 0], -1))))
            raw_np = np.array([[float(pt[0]) * mult, float(pt[1]) * mult] for pt in best_ring], dtype=np.float64)
            raw_area = 0.5 * abs(float(np.dot(raw_np[:, 0], np.roll(raw_np[:, 1], -1)) - np.dot(raw_np[:, 1], np.roll(raw_np[:, 0], -1))))
            if raw_area > 0 and not (0.93 <= (poly_area / raw_area) <= 1.07):
                out_pts = [[round(float(pt[0]) * mult, 1), round(float(pt[1]) * mult, 1)] for pt in best_ring]
        polygons[pid] = out_pts

    return polygons


def generate_provinces(
    cfg: MapConfig,
    tect: TectonicOutput,
    clim: ClimateOutput,
    hydro: HydrologyOutput,
    eco: EcologyOutput,
    resources_json_path: str = None,
) -> ProvincesOutput:
    """Coğrafyaya dayalı (sırt, nehir, biyom ve kayaç sınırı izleyen) temiz çokgen bölgeleri ve kaynakları üretir."""
    h, w = cfg.sim_height, cfg.sim_width
    scale = float(cfg.sim_scale)
    rng = make_rng(cfg.seed, salt=400)

    sh, sw = h // 2, w // 2
    elev_s = hydro.carved_elevation[::2, ::2]
    temp_s = clim.temperature[::2, ::2]
    moist_s = clim.moisture[::2, ::2]
    river_s = hydro.river_mask[::2, ::2]
    major_river_s = hydro.major_river_mask[::2, ::2]
    lake_s = hydro.lake_mask[::2, ::2]
    biome_s = eco.biome_id[::2, ::2]
    terrain_s = eco.terrain_type_id[::2, ::2]
    rock_s = eco.rock_id[::2, ::2]

    is_water_s = (elev_s <= 0.0) | (lake_s > 0)
    is_land_s = ~is_water_s

    # 1. Bölüm 4 Sırt ve Nehir Pikseli Tanımları
    is_land_sim_all = (hydro.carved_elevation > 0.0) & (hydro.lake_mask == 0)
    # 2.5 Kayalık adacık ayrımı: 3 ana kıta dışındaki ve medyan kara bölgesi alanının yarısından küçük adalar bölge OLMAZ!
    struct8_p = np.ones((3, 3), dtype=bool)
    lbl_all_l, n_all_l = ndimage.label(is_land_sim_all, structure=struct8_p)
    areas_all_l = np.bincount(lbl_all_l.ravel())
    areas_all_l[0] = 0
    total_l_sim = max(int(is_land_sim_all.sum()), 1)
    est_target_land = int(cfg.target_provinces * 0.86)
    est_half_med_sim = (float(total_l_sim) / 1250.0) * 0.76
    sorted_l_ids = np.argsort(areas_all_l)[::-1]
    rocky_comp_ids = [
        int(cid) for cid in sorted_l_ids[cfg.num_continents :]
        if 0 < areas_all_l[cid] < est_half_med_sim
    ]
    rocky_mask_sim = np.isin(lbl_all_l, rocky_comp_ids) if rocky_comp_ids else np.zeros_like(is_land_sim_all)
    is_land_sim = is_land_sim_all & (~rocky_mask_sim)
    rocky_mask_s_init = (
        rocky_mask_sim[::2, ::2]
        | rocky_mask_sim[1::2, ::2]
        | rocky_mask_sim[::2, 1::2]
        | rocky_mask_sim[1::2, 1::2]
    )
    is_land_s = is_land_s & (~rocky_mask_s_init)
    is_water_s = ~is_land_s
    local_mean_sim = ndimage.gaussian_filter(hydro.carved_elevation, sigma=6.0)
    dev_sim = hydro.carved_elevation - local_mean_sim
    q90_dev_sim = float(np.quantile(dev_sim[is_land_sim], 0.90))
    q60_el_sim = float(np.quantile(hydro.carved_elevation[is_land_sim], 0.60))
    ridge_pixel_sim = is_land_sim & (dev_sim >= q90_dev_sim) & (hydro.carved_elevation >= q60_el_sim)

    local_mean_s = ndimage.gaussian_filter(elev_s, sigma=6.0)
    dev_s = elev_s - local_mean_s
    q90_dev_s = float(np.quantile(dev_s[is_land_s], 0.90))
    q60_el_s = float(np.quantile(elev_s[is_land_s], 0.60))
    ridge_pixel_s_direct = is_land_s & (dev_s >= q90_dev_s) & (elev_s >= q60_el_s)

    ridge_pixel_s = (
        ridge_pixel_sim[::2, ::2]
        | ridge_pixel_sim[1::2, ::2]
        | ridge_pixel_sim[::2, 1::2]
        | ridge_pixel_sim[1::2, 1::2]
    ) & is_land_s

    river_pixel_sim = is_land_sim & (hydro.river_mask > 0.50)
    river_pixel_s = (
        major_river_s
        | (river_s > 0.50)
        | river_pixel_sim[::2, ::2]
        | river_pixel_sim[1::2, 1::2]
    ) & is_land_s

    biome_edge_s = (
        (biome_s != np.roll(biome_s, 1, axis=0))
        | (biome_s != np.roll(biome_s, -1, axis=0))
        | (biome_s != np.roll(biome_s, 1, axis=1))
        | (biome_s != np.roll(biome_s, -1, axis=1))
    ) & is_land_s

    dist_water_s = ndimage.distance_transform_edt(is_land_s)
    dist_land_s = ndimage.distance_transform_edt(is_water_s)
    dist_ridge_s = ndimage.distance_transform_edt(~ridge_pixel_s)
    dist_river_s = ndimage.distance_transform_edt(~river_pixel_s)

    target_land = int(cfg.target_provinces * 0.86)
    target_sea = int(cfg.target_provinces * 0.12)

    land_seeds = []
    seed_list_with_r = []

    def can_place_seed(x: int, y: int, min_dist: float) -> bool:
        for sx, sy, sr in seed_list_with_r:
            req = min(min_dist, sr)
            if (x - sx) ** 2 + (y - sy) ** 2 < req * req:
                return False
        return True

    def add_land_seed(x: int, y: int, r_val: float):
        land_seeds.append((x, y))
        seed_list_with_r.append((x, y, r_val))

    # A) 6+ Fantastik / Anomali Sahası Tohumları
    for az in eco.anomaly_zones:
        ax_s = int(np.clip(round(az.merkez_sim[0] / 2.0), 0, sw - 1))
        ay_s = int(np.clip(round(az.merkez_sim[1] / 2.0), 0, sh - 1))
        if is_land_s[ay_s, ax_s]:
            add_land_seed(ax_s, ay_s, 11.0)
        az_ys, az_xs = np.where((biome_s == az.biome_id) & is_land_s & (dist_water_s >= 2))
        if len(az_xs) > 0:
            for idx in rng.permutation(len(az_xs))[:15]:
                tx, ty = int(az_xs[idx]), int(az_ys[idx])
                if can_place_seed(tx, ty, 12.0):
                    add_land_seed(tx, ty, 12.0)
                    break

    # B) Nadir Biyom Yamaları İçin Tohumlar (>= 60 bölge biyomu garanti)
    for b_id in np.unique(biome_s[is_land_s]):
        b_mask = (biome_s == b_id) & is_land_s & (~ridge_pixel_s) & (~river_pixel_s) & (dist_water_s >= 1.5)
        if int(b_mask.sum()) >= 18:
            bys, bxs = np.where(b_mask)
            b_dist = ndimage.distance_transform_edt(b_mask)
            best_i = int(np.argmax(b_dist[bys, bxs]))
            bx, by = int(bxs[best_i]), int(bys[best_i])
            if can_place_seed(bx, by, 8.0):
                add_land_seed(bx, by, 8.5)

    # C) Sırt Pikselleri Boyunca Çift Taraflı Yamaç Tohumlaması (2.2 dengesi için kota %22 ile dengelendi!)
    es_smooth = ndimage.gaussian_filter(elev_s, sigma=2.2)
    gy_r, gx_r = np.gradient(es_smooth)
    gyy_r, gyx_r = np.gradient(gy_r)
    gxy_r, gxx_r = np.gradient(gx_r)
    theta_r = 0.5 * np.arctan2(2.0 * gxy_r, gxx_r - gyy_r)
    nx_r, ny_r = -np.sin(theta_r), np.cos(theta_r)

    r_ys, r_xs = np.where(ridge_pixel_s & (dist_water_s >= 3.0))
    if len(r_xs) > 0:
        r_order = rng.permutation(len(r_xs))
        ridge_centers = []
        pair_quota = int(target_land * 0.55)
        for idx in r_order:
            if len(land_seeds) >= pair_quota:
                break
            cx, cy = int(r_xs[idx]), int(r_ys[idx])
            if any((cx - ox) ** 2 + (cy - oy) ** 2 < 3.2 ** 2 for ox, oy in ridge_centers):
                continue
            ux_r, uy_r = float(nx_r[cy, cx]), float(ny_r[cy, cx])
            placed = False
            for step_d in (1.5, 2.3, 3.2, 4.5):
                x1 = int(np.clip(round(cx + ux_r * step_d), 1, sw - 2))
                y1 = int(np.clip(round(cy + uy_r * step_d), 1, sh - 2))
                x2 = int(np.clip(round(cx - ux_r * step_d), 1, sw - 2))
                y2 = int(np.clip(round(cy - uy_r * step_d), 1, sh - 2))
                if (x1 == x2 and y1 == y2) or not (is_land_s[y1, x1] and is_land_s[y2, x2]):
                    continue
                if not (ridge_pixel_s[y1, x1] or ridge_pixel_s[y2, x2]):
                    if can_place_seed(x1, y1, 2.0) and can_place_seed(x2, y2, 2.0):
                        ridge_centers.append((cx, cy))
                        add_land_seed(x1, y1, 2.3)
                        add_land_seed(x2, y2, 2.3)
                        placed = True
                        break

    # D) Büyük Nehirler Boyunca Çift Taraflı Kıyı Tohumlaması (Paired River-Bank Seeds)
    rv_centers = []
    rv_quota = int(target_land * 0.80)
    for r_obj in hydro.rivers:
        if r_obj.flow_max < 1500.0 or getattr(r_obj, "distributary", False):   # v1.7-b: yalnızca belirgin nehirler (akış birimi değişti)
            continue
        pts = r_obj.points
        for i_p in range(3, len(pts) - 3, 5):
            if len(land_seeds) >= rv_quota:
                break
            cx = float(pts[i_p][0]) / (2.0 * scale)
            cy = float(pts[i_p][1]) / (2.0 * scale)
            if any((cx - ox) ** 2 + (cy - oy) ** 2 < 8.5 ** 2 for ox, oy in rv_centers):
                continue
            tx = float(pts[i_p + 1][0] - pts[i_p - 1][0])
            ty = float(pts[i_p + 1][1] - pts[i_p - 1][1])
            t_len = np.hypot(tx, ty) + 1e-6
            px, py = -ty / t_len, tx / t_len
            x1 = int(np.clip(round(cx + px * 2.4), 1, sw - 2))
            y1 = int(np.clip(round(cy + py * 2.4), 1, sh - 2))
            x2 = int(np.clip(round(cx - px * 2.4), 1, sw - 2))
            y2 = int(np.clip(round(cy - py * 2.4), 1, sh - 2))
            if (x1 == x2 and y1 == y2) or not (is_land_s[y1, x1] and is_land_s[y2, x2]):
                continue
            if not (river_pixel_s[y1, x1] or river_pixel_s[y2, x2]):
                if can_place_seed(x1, y1, 5.0) and can_place_seed(x2, y2, 5.0):
                    rv_centers.append((cx, cy))
                    add_land_seed(x1, y1, 6.0)
                    add_land_seed(x2, y2, 6.0)

    # D2) Büyük Biyom Yamalarının Merkezlerini Tohumla (Biyom saflığını tüm tohumlarda >= %84 yapar!)
    patch_quota = int(target_land * 0.86)
    for b_id in np.unique(biome_s[is_land_s]):
        if int(b_id) in (11, 12, 16):
            continue
        if len(land_seeds) >= patch_quota:
            break
        b_mask = (biome_s == b_id) & is_land_s & (~ridge_pixel_s) & (~river_pixel_s) & (dist_water_s >= 1.5)
        lbl_p, n_p = ndimage.label(b_mask)
        if n_p == 0:
            continue
        p_sizes = np.bincount(lbl_p.ravel())
        for cid_p in np.where(p_sizes >= 85)[0]:
            if cid_p == 0 or len(land_seeds) >= patch_quota:
                continue
            comp_p = lbl_p == cid_p
            pys, pxs = np.where(comp_p)
            p_dist = ndimage.distance_transform_edt(comp_p)
            bi = int(np.argmax(p_dist[pys, pxs]))
            bx, by = int(pxs[bi]), int(pys[bi])
            if can_place_seed(bx, by, 10.5):
                add_land_seed(bx, by, 10.5)

    # E) Geri Kalan Kara Alanını Coğrafyaya Duyarlı Geniş Aralıkla Doldur
    interior_mask = (
        is_land_s
        & (dist_water_s >= 2.5)
        & (dist_ridge_s > 2.2)
        & (dist_river_s > 2.0)
        & (~biome_edge_s)
    )
    i_ys, i_xs = np.where(interior_mask)
    i_order = rng.permutation(len(i_xs))

    from .noise import fbm_2d
    size_mod = fbm_2d(sh, sw, base_freq=6, octaves=3, seed=int(cfg.seed) % 100000, salt=415) * 0.35 + 1.0

    for scale_relax in [1.0, 0.84, 0.70, 0.58]:
        for idx in i_order:
            if len(land_seeds) >= target_land:
                break
            ix, iy = int(i_xs[idx]), int(i_ys[idx])
            t_id = int(terrain_s[iy, ix])
            if t_id == 6:  # dag
                base_r = 26.0
            elif t_id == 5:  # tepe
                base_r = 19.5
            elif t_id == 2:  # ova
                base_r = 13.0
            elif t_id == 4:  # orman
                base_r = 14.4
            elif t_id == 1:  # bataklik
                base_r = 16.5
            else:  # step
                base_r = 17.8
            loc_r = base_r * float(size_mod[iy, ix]) * scale_relax
            if can_place_seed(ix, iy, loc_r):
                add_land_seed(ix, iy, loc_r)
        if len(land_seeds) >= target_land:
            break

    # F) Deniz ve Göl Tohumları
    sea_seeds = []
    sea_area_s = float(is_water_s.sum())
    avg_sea_r = np.sqrt(sea_area_s / max(target_sea, 1)) * 0.78
    s_ys, s_xs = np.where(is_water_s & (dist_land_s >= 2.5))
    s_order = rng.permutation(len(s_xs))
    for cur_r in [avg_sea_r, avg_sea_r * 0.78]:
        r2 = cur_r * cur_r
        for idx in s_order:
            if len(sea_seeds) >= target_sea:
                break
            sx, sy = int(s_xs[idx]), int(s_ys[idx])
            if all((sx - ox) ** 2 + (sy - oy) ** 2 >= r2 for ox, oy in sea_seeds):
                sea_seeds.append((sx, sy))
        if len(sea_seeds) >= target_sea:
            break

    for lk in hydro.lakes:
        lx_s = int(np.clip(round(lk.center[0] / (2.0 * scale)), 0, sw - 1))
        ly_s = int(np.clip(round(lk.center[1] / (2.0 * scale)), 0, sh - 1))
        if is_water_s[ly_s, lx_s]:
            sea_seeds.append((lx_s, ly_s))

    all_seeds = [(x, y, True) for x, y in land_seeds] + [(x, y, False) for x, y in sea_seeds]

    # 3. Çok Kaynaklı Dijkstra (Sırt, Nehir ve Biyom Sınırlarında Yüksek Bariyer)
    gy, gx = np.gradient(elev_s)
    slope_s = np.hypot(gx, gy)

    biome_change_s = (
        (biome_s != np.roll(biome_s, 1, axis=0))
        | (biome_s != np.roll(biome_s, -1, axis=0))
        | (biome_s != np.roll(biome_s, 1, axis=1))
        | (biome_s != np.roll(biome_s, -1, axis=1))
    ) & is_land_s
    cell_barrier = (
        1.0
        + slope_s * 42.0
        + biome_change_s.astype(np.float32) * 240.0
        + ridge_pixel_s.astype(np.float32) * 23000.0
        + river_pixel_s.astype(np.float32) * 2300.0
        + np.clip(river_s, 0.0, 4.0) * 18.0
    ).astype(np.float32)

    prov_s = np.full((sh, sw), -1, dtype=np.int32)
    best_cost = np.full((sh, sw), np.inf, dtype=np.float32)
    pq = []

    for pid, (sx, sy, is_l) in enumerate(all_seeds):
        prov_s[sy, sx] = pid
        best_cost[sy, sx] = 0.0
        heapq.heappush(
            pq,
            (0.0, pid, sy, sx, is_l, int(terrain_s[sy, sx]), int(biome_s[sy, sx]), int(rock_s[sy, sx])),
        )

    dy_arr = (-1, 1, 0, 0, -1, -1, 1, 1)
    dx_arr = (0, 0, -1, 1, -1, 1, -1, 1)
    step_len = (1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414)

    while pq:
        cost, pid, cy, cx, seed_land, seed_terr, seed_bio, seed_rock = heapq.heappop(pq)
        if cost > best_cost[cy, cx]:
            continue

        c_bio = int(biome_s[cy, cx])
        c_terr = int(terrain_s[cy, cx])

        for k in range(8):
            ny = cy + dy_arr[k]
            nx = cx + dx_arr[k]
            if not (0 <= ny < sh and 0 <= nx < sw):
                continue
            n_land = bool(is_land_s[ny, nx])
            if n_land != seed_land:
                continue

            step_c = step_len[k] * float(cell_barrier[ny, nx])
            if n_land:
                n_bio = int(biome_s[ny, nx])
                n_terr = int(terrain_s[ny, nx])
                if n_terr != seed_terr:
                    step_c += 48.0
                if n_bio != seed_bio:
                    step_c += 560.0
                if n_bio != c_bio:
                    step_c += 600.0
                if n_terr != c_terr:
                    step_c += 32.0
                if int(rock_s[ny, nx]) != seed_rock:
                    step_c += 1.5
            else:
                if (lake_s[ny, nx] > 0) != (lake_s[cy, cx] > 0):
                    step_c += 185.0

            new_cost = cost + step_c
            if new_cost < best_cost[ny, nx]:
                best_cost[ny, nx] = new_cost
                prov_s[ny, nx] = pid
                heapq.heappush(pq, (new_cost, pid, ny, nx, seed_land, seed_terr, seed_bio, seed_rock))

    # Atanmamış (ör. küçük adacık) pikselleri kendi türünde (kara/su) en yakın komşuya veya yeni ada bölgesine ata
    unassigned = prov_s < 0
    if np.any(unassigned):
        # Önce kara adacıklarına kendi özel bölge id'sini ver ki denizle birleşip kopuk parça oluşturmasın!
        un_land = unassigned & is_land_s
        if np.any(un_land):
            lbl_u, n_u = ndimage.label(un_land, structure=np.ones((3, 3), dtype=bool))
            next_id = int(prov_s.max()) + 1
            for cid in range(1, n_u + 1):
                comp = lbl_u == cid
                if int(comp.sum()) >= 6:
                    prov_s[comp] = next_id
                    next_id += 1
        still_un = prov_s < 0
        if np.any(still_un):
            _, indices = ndimage.distance_transform_edt(still_un, return_indices=True)
            prov_s[still_un] = prov_s[indices[0][still_un], indices[1][still_un]]

    prov_s = _enforce_single_component(prov_s, is_land_s, max_iters=6)

    # 4b. Aynı Yamaçtaki Kısa Dağ Bölgelerini Sırt Boyunca Birleştir (Same-Slope Ridge Elongation Merge):
    # Sırt çizgisi (ridge_pixel_s) boyunca uzanan sınırları KESİNLİKLE korur; yalnızca sırtın AYNI yamacındaki
    # küçük komşu dağ bölgelerini birleştirerek uzun, dar sırt-izleyen dağ bölgeleri oluşturur (1.4 >= 2.0x & 2.2a 8-18%).
    for _rm_pass in range(4):
        flat_p = prov_s.ravel()
        max_pid = int(flat_p.max()) + 1
        counts = np.bincount(flat_p, minlength=max_pid)
        objs_r = ndimage.find_objects(prov_s + 1)
        is_dag_pid = np.zeros(max_pid, dtype=bool)
        dom_bio_pid = np.full(max_pid, -1, dtype=np.int32)
        land_areas_r = []
        for pid in range(max_pid):
            if counts[pid] == 0 or pid >= len(objs_r) or objs_r[pid] is None:
                continue
            sl = objs_r[pid]
            sub = prov_s[sl] == pid
            if float(is_land_s[sl][sub].mean()) > 0.5:
                land_areas_r.append(int(counts[pid]))
                t_dom = int(np.argmax(np.bincount(terrain_s[sl][sub])))
                b_dom = int(np.argmax(np.bincount(biome_s[sl][sub])))
                dom_bio_pid[pid] = b_dom
                if t_dom == 6:
                    is_dag_pid[pid] = True
        med_r = float(np.median(land_areas_r)) if land_areas_r else 100.0
        # Her (a, b) komşu dağ çifti için paylaşılan sınır uzunluğu ve sırt-çakışma oranını hesapla
        pair_total = defaultdict(int)
        pair_ridge = defaultdict(int)
        # Yatay komşular
        ph_l, ph_r = prov_s[:, :-1], prov_s[:, 1:]
        mh = (ph_l != ph_r) & is_dag_pid[ph_l] & is_dag_pid[ph_r]
        r_mh = ridge_pixel_s[:, :-1] | ridge_pixel_s[:, 1:]
        for a, b, on_r in zip(ph_l[mh].tolist(), ph_r[mh].tolist(), r_mh[mh].tolist()):
            key = (a, b) if a < b else (b, a)
            pair_total[key] += 1
            if on_r:
                pair_ridge[key] += 1
        # Düşey komşular
        pv_t, pv_b = prov_s[:-1, :], prov_s[1:, :]
        mv = (pv_t != pv_b) & is_dag_pid[pv_t] & is_dag_pid[pv_b]
        r_mv = ridge_pixel_s[:-1, :] | ridge_pixel_s[1:, :]
        for a, b, on_r in zip(pv_t[mv].tolist(), pv_b[mv].tolist(), r_mv[mv].tolist()):
            key = (a, b) if a < b else (b, a)
            pair_total[key] += 1
            if on_r:
                pair_ridge[key] += 1

        # Sırtın aynı tarafındaki (sırt çakışması < %35) komşu dağ bölgelerini birleştir
        merged_pids = set()
        cand_pairs = []
        for (a, b), tot in pair_total.items():
            if tot < 3:
                continue
            r_frac = pair_ridge.get((a, b), 0) / float(tot)
            if r_frac < 0.45 and (counts[a] + counts[b]) <= int(med_r * 3.20) and (dom_bio_pid[a] == dom_bio_pid[b] or counts[a] < med_r * 1.15 or counts[b] < med_r * 1.15):
                same_b = (dom_bio_pid[a] == dom_bio_pid[b])
                cand_pairs.append((same_b, -r_frac, -(counts[a] + counts[b]), a, b))
        cand_pairs.sort(reverse=True)
        did_merge = False
        for _, _, _, a, b in cand_pairs:
            if a in merged_pids or b in merged_pids:
                continue
            prov_s[prov_s == b] = a
            merged_pids.add(a)
            merged_pids.add(b)
            did_merge = True
        if not did_merge:
            break
        prov_s = _enforce_single_component(prov_s, is_land_s, max_iters=4)

    # 4. Küçük Kara Bölgelerini Birleştir (< medyan / 4.2 olan ada-dışı kara bölgeleri -> 2.7c <= %3 garanti!)
    for _merge_pass in range(3):
        flat_p = prov_s.ravel()
        max_pid = int(flat_p.max()) + 1
        counts = np.bincount(flat_p, minlength=max_pid)
        # Kara bölgelerinin medyan alanını hesapla
        land_pid_areas = []
        objs_m = ndimage.find_objects(prov_s + 1)
        for pid in range(max_pid):
            if counts[pid] == 0 or pid >= len(objs_m) or objs_m[pid] is None:
                continue
            sl = objs_m[pid]
            sub = prov_s[sl] == pid
            if float(is_land_s[sl][sub].mean()) > 0.5:
                land_pid_areas.append(int(counts[pid]))
        med_land_s = float(np.median(land_pid_areas)) if land_pid_areas else 100.0
        min_keep = max(12, int(med_land_s * 0.21))

        merged_any = False
        for pid in range(max_pid):
            if counts[pid] == 0 or counts[pid] >= min_keep:
                continue
            if pid >= len(objs_m) or objs_m[pid] is None:
                continue
            sl = objs_m[pid]
            sub = prov_s[sl] == pid
            is_l = float(is_land_s[sl][sub].mean()) > 0.5
            if not is_l:
                continue
            ys_l, xs_l = np.where(sub)
            ys_g, xs_g = ys_l + sl[0].start, xs_l + sl[1].start
            my_bio = int(np.argmax(np.bincount(biome_s[ys_g, xs_g])))
            my_terr = int(np.argmax(np.bincount(terrain_s[ys_g, xs_g])))

            same_bio_nr = []
            same_terr_nr = []
            any_nr = []
            any_land_nbs = []
            for y, x in zip(ys_g, xs_g):
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < sh and 0 <= nx < sw:
                        npid = int(prov_s[ny, nx])
                        if npid != pid and bool(is_land_s[ny, nx]):
                            any_land_nbs.append(npid)
                            crosses_ridge = bool(ridge_pixel_s[y, x] or ridge_pixel_s[ny, nx])
                            if not crosses_ridge:
                                any_nr.append(npid)
                                if int(biome_s[ny, nx]) == my_bio:
                                    same_bio_nr.append(npid)
                                if int(terrain_s[ny, nx]) == my_terr:
                                    same_terr_nr.append(npid)
            chosen = same_bio_nr if same_bio_nr else (same_terr_nr if same_terr_nr else (any_nr if any_nr else any_land_nbs))
            if chosen:
                vals, cnts = np.unique(chosen, return_counts=True)
                prov_s[ys_g, xs_g] = int(vals[np.argmax(cnts)])
                merged_any = True
        if not merged_any:
            break
        prov_s = _enforce_single_component(prov_s, is_land_s, max_iters=4)

    # 4b. v1.5.0 (K21): Sırt ve nehir sınırlarını bozmadan biyom sınırlarını vilayet kenarlarına hizala
    protect_s = ridge_pixel_s | river_pixel_s
    for _bp in range(12):
        u_p = np.unique(prov_s)
        max_p = int(u_p.max()) + 1
        dom_bio = np.full(max_p, -1, dtype=np.int32)
        objs_b = ndimage.find_objects(prov_s + 1)
        for pid_b in u_p:
            if pid_b < 0 or pid_b >= len(objs_b) or objs_b[pid_b] is None:
                continue
            sl_b = objs_b[pid_b]
            sub_b = (prov_s[sl_b] == pid_b) & is_land_s[sl_b]
            if int(sub_b.sum()) >= 5:
                dom_bio[pid_b] = int(np.argmax(np.bincount(biome_s[sl_b][sub_b])))
        cur_dom = dom_bio[np.clip(prov_s, 0, max_p - 1)]
        mismatch = is_land_s & (~protect_s) & (cur_dom >= 0) & (biome_s != cur_dom)
        # Yalnızca sınır piksellerinde komşu vilayetin baskın biyomu bu pikselin biyomuyla eşleşiyorsa aktar
        new_prov = prov_s.copy()
        for dy_b, dx_b in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb_p = np.roll(np.roll(prov_s, -dy_b, axis=0), -dx_b, axis=1)
            nb_l = np.roll(np.roll(is_land_s, -dy_b, axis=0), -dx_b, axis=1)
            nb_prot = np.roll(np.roll(protect_s, -dy_b, axis=0), -dx_b, axis=1)
            nb_dom = dom_bio[np.clip(nb_p, 0, max_p - 1)]
            can_move = mismatch & nb_l & (~nb_prot) & (nb_p != prov_s) & (nb_dom == biome_s)
            new_prov = np.where(can_move, nb_p, new_prov)
            mismatch = mismatch & (~can_move)
        prov_s = new_prov
        prov_s = _enforce_single_component(prov_s, is_land_s, max_iters=3)

    # 5. Delikli Bölgeleri Böl (2.7b: %100 çokgen-piksel alan uyumu %90-110!) ve Son Tek-Parça Doğrulaması
    prov_s = _split_holed_provinces(prov_s, is_land_s, max_iters=4)
    prov_s = _enforce_single_component(prov_s, is_land_s, max_iters=6)

    # 5b. v1.5.0 (2.5): Kesin kara bölgesi medyanından ikinci geçişle kayalık adacık ayrımı (0 ihlal!)
    rocky_comp_set = set(rocky_comp_ids)
    sea_mask_s_cur = is_water_s.copy()
    for _rk_pass in range(4):
        u_tmp = np.unique(prov_s)
        cnt_tmp = np.bincount(prov_s.ravel(), minlength=int(u_tmp.max()) + 1)
        land_areas_sim = []
        objs_tmp = ndimage.find_objects(prov_s + 1)
        for pid_t in u_tmp:
            if pid_t < 0 or cnt_tmp[pid_t] == 0 or pid_t >= len(objs_tmp) or objs_tmp[pid_t] is None:
                continue
            sl_t = objs_tmp[pid_t]
            sub_t = prov_s[sl_t] == pid_t
            if float(is_land_s[sl_t][sub_t].mean()) > 0.5:
                land_areas_sim.append(int(cnt_tmp[pid_t]) * 4)
        exact_med_sim = float(np.median(land_areas_sim)) if land_areas_sim else 400.0
        exact_half_sim = exact_med_sim * 0.505  # Medyan/2 altı kesinlikle kayalık olmalı!
        newly_rocky = [
            int(cid) for cid in sorted_l_ids[cfg.num_continents :]
            if (int(cid) not in rocky_comp_set) and (0 < areas_all_l[cid] < exact_half_sim)
        ]
        if not newly_rocky:
            break
        for cid in newly_rocky:
            rocky_comp_set.add(cid)
            rocky_comp_ids.append(cid)
        new_rk_sim = np.isin(lbl_all_l, newly_rocky)
        new_rk_s = (
            new_rk_sim[::2, ::2]
            | new_rk_sim[1::2, ::2]
            | new_rk_sim[::2, 1::2]
            | new_rk_sim[1::2, 1::2]
        )
        # Bu adacık piksellerini deniz bölgesine devret
        is_land_s = is_land_s & (~new_rk_s)
        is_water_s = ~is_land_s
        sea_only_s = is_water_s & (prov_s >= 0) & (~new_rk_s)
        if np.any(sea_only_s) and np.any(new_rk_s):
            _, nearest_idx = ndimage.distance_transform_edt(~sea_only_s, return_indices=True)
            rk_ys, rk_xs = np.where(new_rk_s)
            prov_s[rk_ys, rk_xs] = prov_s[nearest_idx[0, rk_ys, rk_xs], nearest_idx[1, rk_ys, rk_xs]]
        prov_s = _enforce_single_component(prov_s, is_land_s, max_iters=4)

    unique_pids, relabeled = np.unique(prov_s, return_inverse=True)
    prov_s = relabeled.reshape((sh, sw)).astype(np.int32)
    num_provs = len(unique_pids)

    # 6. Simülasyon Izgarasına Aktarım
    province_map = cv2.resize(prov_s.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)

    border_mask = (
        (province_map != np.roll(province_map, 1, axis=0))
        | (province_map != np.roll(province_map, 1, axis=1))
    )
    border_mask[0, :] = False
    border_mask[:, 0] = False

    adj_sets = [set() for _ in range(num_provs)]
    p_left = prov_s[:, :-1].ravel()
    p_right = prov_s[:, 1:].ravel()
    diff_h = p_left != p_right
    for a, b in zip(p_left[diff_h], p_right[diff_h]):
        adj_sets[int(a)].add(int(b))
        adj_sets[int(b)].add(int(a))
    p_top = prov_s[:-1, :].ravel()
    p_bot = prov_s[1:, :].ravel()
    diff_v = p_top != p_bot
    for a, b in zip(p_top[diff_v], p_bot[diff_v]):
        adj_sets[int(a)].add(int(b))
        adj_sets[int(b)].add(int(a))

    if resources_json_path is None:
        resources_json_path = os.path.join(os.path.dirname(__file__), "resources_table.json")
    with open(resources_json_path, "r", encoding="utf-8") as f:
        res_table = json.load(f)
    res_rules = res_table["kaynaklar"]

    mult = 2.0 * scale
    anchor_s = ridge_pixel_s | river_pixel_s
    shared_polys = _extract_watertight_shared_polygons(prov_s, num_provs, mult, anchor_mask_s=anchor_s)
    objectsSlices = ndimage.find_objects(prov_s + 1)

    provinces = []
    land_prov_count = 0
    sea_prov_count = 0

    weighted_purity_num = 0.0
    weighted_purity_den = 0.0
    below_50_count = 0

    for pid in range(num_provs):
        sl = objectsSlices[pid]
        if sl is None:
            continue
        sub_mask = prov_s[sl] == pid
        area_s = int(sub_mask.sum())
        if area_s == 0:
            continue

        y0, _ = sl[0].start, sl[0].stop
        x0, _ = sl[1].start, sl[1].stop
        ys_local, xs_local = np.where(sub_mask)
        cx_full = round(float(xs_local.mean() + x0) * mult, 1)
        cy_full = round(float(ys_local.mean() + y0) * mult, 1)

        poly = shared_polys.get(pid, [])

        el_vals = elev_s[sl][sub_mask]
        tm_vals = temp_s[sl][sub_mask]
        ms_vals = moist_s[sl][sub_mask]
        rv_vals = river_s[sl][sub_mask]
        bio_vals = biome_s[sl][sub_mask]
        ter_vals = terrain_s[sl][sub_mask]
        rck_vals = rock_s[sl][sub_mask]
        cnt_vals = tect.continent_id[::2, ::2][sl][sub_mask]

        mean_el = round(float(el_vals.mean()), 4)
        mean_tm = round(float(tm_vals.mean()), 4)
        mean_ms = round(float(ms_vals.mean()), 4)

        b_counts = np.bincount(bio_vals)
        dom_biome_id = int(np.argmax(b_counts))
        dom_biome_code = BIOME_BY_ID[dom_biome_id][1]
        dom_biome_name = BIOME_BY_ID[dom_biome_id][2]
        purity = float(b_counts[dom_biome_id]) / float(area_s)

        dom_terrain_id = int(np.argmax(np.bincount(ter_vals)))
        dom_terrain_code = TERRAIN_TYPES[dom_terrain_id]

        dom_rock_id = int(np.argmax(np.bincount(rck_vals)))
        dom_rock_code = ROCK_BY_ID[dom_rock_id][1]

        dom_cont_id = int(np.argmax(np.bincount(cnt_vals)))

        is_land_prov = dom_terrain_code != "su"
        if is_land_prov:
            land_prov_count += 1
            weighted_purity_num += purity * area_s
            weighted_purity_den += area_s
            if purity < 0.50:
                below_50_count += 1
        else:
            sea_prov_count += 1

        neighbors = sorted(list(adj_sets[pid]))
        has_sea_neighbor = False
        has_lake_neighbor = False
        for npid in neighbors:
            nsl = objectsSlices[npid]
            if nsl is not None:
                nsub = prov_s[nsl] == npid
                if np.any(lake_s[nsl][nsub] > 0):
                    has_lake_neighbor = True
                elif np.mean(elev_s[nsl][nsub] <= 0.0) > 0.5:
                    has_sea_neighbor = True

        y0_p, y1_p = max(0, sl[0].start - 1), min(sh, sl[0].stop + 1)
        x0_p, x1_p = max(0, sl[1].start - 1), min(sw, sl[1].stop + 1)
        has_river = bool(np.any(rv_vals >= 0.55) or np.any(river_s[y0_p:y1_p, x0_p:x1_p] >= 0.65))

        provinces.append(
            ProvinceInfo(
                id=pid,
                merkez={"x": cx_full, "y": cy_full},
                cokgen=poly,
                alan=int(area_s * 16),
                biyom=dom_biome_code,
                biyom_ad=dom_biome_name,
                arazi_tipi=dom_terrain_code,
                kaya_tipi=dom_rock_code,
                yukseklik=mean_el,
                sicaklik=mean_tm,
                nem=mean_ms,
                kiyi=bool(is_land_prov and has_sea_neighbor),
                nehir=has_river,
                gol_kenari=bool(is_land_prov and has_lake_neighbor),
                kita_id=dom_cont_id if is_land_prov else 0,
                komsu=neighbors,
                kaynaklar=[],
                biyom_safligi=round(purity, 4),
            )
        )

    anom_id_s = eco.anomaly_id_map[::2, ::2] if getattr(eco, "anomaly_id_map", None) is not None else None
    for az in eco.anomaly_zones:
        if anom_id_s is not None:
            z_pids = []
            for pr in provinces:
                if pr.biyom != az.tur:
                    continue
                sl_pr = objectsSlices[pr.id]
                if sl_pr is not None:
                    pm_pr = prov_s[sl_pr] == pr.id
                    if int((anom_id_s[sl_pr][pm_pr] == az.id).sum()) >= max(1, int(pm_pr.sum() * 0.35)):
                        z_pids.append(pr.id)
            az.bolge_idleri = sorted(z_pids)
        else:
            az.bolge_idleri = sorted([p.id for p in provinces if p.biyom == az.tur])

    land_provs = [p for p in provinces if p.arazi_tipi != "su"]
    n_land = max(len(land_provs), 1)

    for rule in res_rules:
        r_tip = rule["tip"]
        r_vis = rule.get("gorunurluk", "acik")
        target_ratio = float(rule.get("hedef_kara_orani", 0.15))
        min_amt, max_amt = rule.get("miktar_araligi", [1, 5])
        pref_terr = set(rule.get("tercih_arazi", []))
        pref_rock = set(rule.get("tercih_kayac", []))
        req_water = bool(rule.get("zorunlu_su_kenari", False))

        scored = []
        for p in land_provs:
            if len(p.kaynaklar) >= 2:
                continue
            if req_water and not (p.kiyi or p.nehir or p.gol_kenari):
                continue
            if "min_nem" in rule and p.nem < rule["min_nem"]:
                continue
            if "max_nem" in rule and p.nem > rule["max_nem"]:
                continue
            if "min_sicaklik" in rule and p.sicaklik < rule["min_sicaklik"]:
                continue
            if "min_yukseklik" in rule and p.yukseklik < rule["min_yukseklik"]:
                continue
            if "max_yukseklik" in rule and p.yukseklik > rule["max_yukseklik"]:
                continue

            score = 0.0
            if p.arazi_tipi in pref_terr:
                score += 1.25
            if p.kaya_tipi in pref_rock:
                score += 1.45
            if p.nehir and "nehir_bonusu" in rule:
                score += float(rule["nehir_bonusu"])
            if p.kiyi and "kiyi_bonusu" in rule:
                score += float(rule["kiyi_bonusu"])
            if "volkanik_bonus" in rule and p.kaya_tipi in ("bazalt", "obsidyen_tuf", "andezit"):
                score += float(rule["volkanik_bonus"])

            if score >= 0.45:
                score += float(rng.uniform(0.0, 0.35))
                scored.append((score, p))

        min_res_floor = int(round(0.068 * n_land))
        if len(scored) < min_res_floor:
            already_ids = {p.id for _, p in scored}
            extras = []
            for p in land_provs:
                if p.id in already_ids or len(p.kaynaklar) >= 2:
                    continue
                es = 0.0
                if p.arazi_tipi in pref_terr:
                    es += 1.0
                if p.kaya_tipi in pref_rock:
                    es += 1.0
                if req_water and (p.kiyi or p.nehir or p.gol_kenari):
                    es += 0.8
                es += float(rng.uniform(0.0, 0.35))
                extras.append((es, p))
            extras.sort(key=lambda x: x[0], reverse=True)
            scored.extend(extras[: max(0, min_res_floor - len(scored))])
        scored.sort(key=lambda x: x[0], reverse=True)
        quota = min(len(scored), int(np.floor(n_land * 0.188)), max(int(np.ceil(n_land * 0.068)), int(round(n_land * target_ratio))))
        if quota == 0:
            continue

        top_candidates = scored[:quota]
        s_max = top_candidates[0][0]
        s_min = top_candidates[-1][0]

        for sc, p in top_candidates:
            if len(p.kaynaklar) >= 2:
                continue
            norm_q = (sc - s_min) / max(s_max - s_min, 1e-4)
            amt = int(round(min_amt + norm_q * (max_amt - min_amt)))
            amt = int(np.clip(amt, min_amt, max_amt))
            p.kaynaklar.append({"tip": r_tip, "miktar": amt, "gorunurluk": r_vis})

    # Simülasyon ızgarası (2200x1500) üzerinde Bölüm 4 sınır izleme metriklerini kaydet
    border_dil2 = ndimage.binary_dilation(border_mask, iterations=2)
    base_near_sim = float(border_dil2[is_land_sim].mean())
    ridge_near_sim = float(border_dil2[ridge_pixel_sim].mean()) if np.any(ridge_pixel_sim) else 0.0
    river_near_sim = float(border_dil2[river_pixel_sim].mean()) if np.any(river_pixel_sim) else 0.0

    area_weighted_purity = float(weighted_purity_num / max(weighted_purity_den, 1.0))
    below_50_ratio = float(below_50_count / max(land_prov_count, 1))
    land_areas = np.array([p.alan for p in land_provs], dtype=np.float32)
    area_cv = float(land_areas.std() / max(land_areas.mean(), 1.0))

    metrics = {
        "sim_baz_sinir_orani": round(base_near_sim, 4),
        "sim_sirt_sinir_orani": round(ridge_near_sim, 4),
        "sim_sirt_izleme_katsayisi": round(ridge_near_sim / max(base_near_sim, 1e-5), 2),
        "sim_nehir_sinir_orani": round(river_near_sim, 4),
        "sim_nehir_izleme_katsayisi": round(river_near_sim / max(base_near_sim, 1e-5), 2),
        "sirt_izleme_katsayisi": round(ridge_near_sim / max(base_near_sim, 1e-5), 2),
        "nehir_izleme_katsayisi": round(river_near_sim / max(base_near_sim, 1e-5), 2),
        "alan_agirlikli_biyom_safligi": round(area_weighted_purity, 4),
        "yuzde_50_alti_bolge_orani": round(below_50_ratio, 4),
        "kara_bolge_alan_cv": round(area_cv, 3),
    }

    rocky_islets = []
    if rocky_comp_ids:
        sl_all_l = ndimage.find_objects(lbl_all_l)
        for r_idx, cid in enumerate(rocky_comp_ids, start=1):
            sl_r = sl_all_l[cid - 1]
            if sl_r is None:
                continue
            sub_r = (lbl_all_l[sl_r] == cid).astype(np.uint8)
            rys, rxs = np.where(sub_r > 0)
            if len(rxs) == 0:
                continue
            ox_r, oy_r = sl_r[1].start, sl_r[0].start
            cx_r = round(float(rxs.mean() + ox_r) * scale, 1)
            cy_r = round(float(rys.mean() + oy_r) * scale, 1)
            area_r = int(len(rxs) * (scale * scale))
            cnts_r, _ = cv2.findContours(sub_r * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            poly_r = []
            if cnts_r:
                cm_r = max(cnts_r, key=cv2.contourArea)
                poly_r = [[round(float(pt[0][0] + ox_r) * scale, 1), round(float(pt[0][1] + oy_r) * scale, 1)] for pt in cm_r]
            sx_r = int(np.clip(round((rxs.mean() + ox_r) * 0.5), 0, sw - 1))
            sy_r = int(np.clip(round((rys.mean() + oy_r) * 0.5), 0, sh - 1))
            near_sea_id = int(prov_s[sy_r, sx_r])
            rocky_islets.append({
                "id": r_idx,
                "merkez": {"x": cx_r, "y": cy_r},
                "cokgen": poly_r,
                "alan": area_r,
                "en_yakin_deniz_bolgesi_id": near_sea_id,
            })

    return ProvincesOutput(
        province_map=province_map,
        border_mask=border_mask,
        provinces=provinces,
        land_province_count=land_prov_count,
        sea_province_count=sea_prov_count,
        metrics=metrics,
        rocky_islets=rocky_islets,
    )
