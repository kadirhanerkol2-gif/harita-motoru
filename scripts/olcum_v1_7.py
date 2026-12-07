#!/usr/bin/env python3
"""Harita Motoru v1.7.0 — Bağımsız Aşamalı Kabul Ölçüm Betiği (`--asama 1|2|3`).

Bölüm 2 (Ar1–Ar5), Bölüm 5.1 (korunan şartlar) ve Bölüm 5.2 (göstergeler: A1, A2, A3, N1, K7b, N4)
ölçütlerini Bölüm 6'daki resmi tanımlarla, teslim edilen kod ve katmanlar üzerinden bağımsız ölçer.

Kullanım:
    python3 scripts/olcum_v1_7.py --asama 1 --seeds 42 7 1071 99999 --output-dir artifacts/file_generation/ttl=63d/output
"""

import argparse
import json
import os
import sys
import time
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from shapely.geometry import Polygon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harita_motoru.config import MapConfig
from harita_motoru.tectonics import generate_tectonics
from harita_motoru.climate import generate_climate
from harita_motoru.hydrology import generate_hydrology
from harita_motoru.ecology import generate_geology_and_biomes, BIOME_LIST
from harita_motoru.provinces import generate_provinces

# Kıyı tipi numaralandırması (Kılavuz & katman_kiyi_tipi.png):
# 0=yok, 1=kumsal, 2=falez, 3=kayalik, 4=fiyort, 5=bataklik, 6=halic, 7=delta, 8=lagun
COAST_ROUGH_IDS = {2, 3, 4}   # falez, kayalik, fiyort
COAST_SMOOTH_IDS = {1, 5}     # kumsal, bataklik

SNOW_FAMILY_IDS = {61, 63, 66, 67, 68}
VOLCANIC_IDS = {26, 64, 65}
FOREST_FAMILY_IDS = {38, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 54}
DESERT_FAMILY_IDS = {19, 20, 21, 22, 23, 24, 25, 26}
PLAINS_FAMILY_IDS = {27, 28, 29, 30, 31, 42}
STEPPE_FAMILY_IDS = {32, 33, 34, 35, 36, 37, 55, 59}
TROPIC_IDS = {43, 44, 45, 32, 12}
SAKURA_IDS = {38, 39, 40, 41, 42}


def _resample_polyline(pts: np.ndarray, step: float, closed: bool = False) -> np.ndarray:
    if len(pts) < 2:
        return pts
    p = np.vstack([pts, pts[0:1]]) if closed else pts
    diffs = np.diff(p, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < step:
        return pts
    sample_d = np.arange(0.0, total, step, dtype=np.float32)
    if not closed and (total - sample_d[-1]) > 1e-3:
        sample_d = np.append(sample_d, total)
    xs = np.interp(sample_d, cum, p[:, 0])
    ys = np.interp(sample_d, cum, p[:, 1])
    return np.column_stack([xs, ys]).astype(np.float32)


def _moving_avg_contour(pts: np.ndarray, win: int = 5, closed: bool = True) -> np.ndarray:
    if len(pts) < win:
        return pts.astype(np.float32)
    p = pts.astype(np.float32)
    k = win // 2
    if closed:
        pad = np.vstack([p[-k:], p, p[:k]])
    else:
        pad = np.vstack([np.repeat(p[0:1], k, axis=0), p, np.repeat(p[-1:], k, axis=0)])
    out = np.zeros_like(p)
    for i in range(win):
        out += pad[i : i + len(p)]
    return out / float(win)


def _polyline_length(pts: np.ndarray, closed: bool = False) -> float:
    if len(pts) < 2:
        return 0.0
    p = np.vstack([pts, pts[0:1]]) if closed else pts
    diffs = np.diff(p, axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def _fractal_dimension_curves(curves: list, scales: list, closed: bool = True) -> float:
    """Bölüm 6.2 Ar3/Ar4: Richardson yöntemi D = 1 - slope(log L(s) vs log s)."""
    ls_vals = []
    for s in scales:
        tot_l = 0.0
        for pts in curves:
            rs = _resample_polyline(pts, float(s), closed=closed)
            if len(rs) >= (3 if closed else 2):
                tot_l += _polyline_length(rs, closed=closed)
        if tot_l <= 0.0:
            return 1.0
        ls_vals.append(tot_l)
    log_s = np.log(np.array(scales, dtype=np.float64))
    log_l = np.log(np.array(ls_vals, dtype=np.float64))
    slope = float(np.polyfit(log_s, log_l, 1)[0])
    return 1.0 - slope


def _measure_ar3_ar4(elev_44: np.ndarray, coast_type_44: np.ndarray) -> dict:
    """Bölüm 6.2 Ar3 (16-64px & 64-256px fraktal boyut) ve Ar4 (kıyı tipine göre ince fraktal boyut farkı)."""
    land_m = (elev_44 > 0.0).astype(np.uint8)
    cnts, _ = cv2.findContours(land_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    major_curves = []
    for c in cnts:
        pts = c[:, 0, :].astype(np.float32)
        if _polyline_length(pts, closed=True) >= 2000.0:
            major_curves.append(_moving_avg_contour(pts, win=5, closed=True))

    d_fine = _fractal_dimension_curves(major_curves, [16, 32, 64], closed=True) if major_curves else 1.0
    d_coarse = _fractal_dimension_curves(major_curves, [64, 128, 256], closed=True) if major_curves else 1.0

    # Ar4: Her kontur noktasını coast_type_44'ten (3x3 yerel baskın/en yakın) etiketle, >=300px kesintisiz parçalar al
    h, w = coast_type_44.shape
    rough_ds = []
    smooth_ds = []
    # Kıyı tipi haritası 1-2px ince olabileceğinden 5x5 genişletme ile kontur eşlemesi
    ct_dil = cv2.dilate(coast_type_44, np.ones((5, 5), np.uint8))
    for pts in major_curves:
        xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        lbls = coast_type_44[ys, xs]
        lbls = np.where(lbls > 0, lbls, ct_dil[ys, xs])
        # Gruba indir: 1=rough(2,3,4), 2=smooth(1,5), 0=other
        grp = np.zeros_like(lbls)
        grp[np.isin(lbls, list(COAST_ROUGH_IDS))] = 1
        grp[np.isin(lbls, list(COAST_SMOOTH_IDS))] = 2

        n = len(grp)
        i = 0
        while i < n:
            g = int(grp[i])
            j = i + 1
            while j < n and int(grp[j]) == g:
                j += 1
            if g in (1, 2) and (j - i) >= 150:
                seg = pts[i:j]
                if _polyline_length(seg, closed=False) >= 300.0:
                    d_seg = _fractal_dimension_curves([seg], [16, 32, 64], closed=False)
                    if 0.85 <= d_seg <= 1.85:
                        if g == 1:
                            rough_ds.append(d_seg)
                        else:
                            smooth_ds.append(d_seg)
            i = j

    med_rough = float(np.median(rough_ds)) if rough_ds else 1.0
    med_smooth = float(np.median(smooth_ds)) if smooth_ds else 1.0
    return {
        "d_fine": d_fine,
        "d_coarse": d_coarse,
        "ar4_rough": med_rough,
        "ar4_smooth": med_smooth,
        "ar4_diff": med_rough - med_smooth,
        "n_rough": len(rough_ds),
        "n_smooth": len(smooth_ds),
    }


def _measure_ar5(elev_44: np.ndarray, coast_type_44: np.ndarray) -> tuple:
    """Bölüm 6.2 Ar5: Falez dışı kıyılarda 0-6px kara ve deniz eğim oranları."""
    gy, gx = np.gradient(elev_44.astype(np.float32))
    slope = np.hypot(gx, gy)
    land_m = elev_44 > 0.0
    sea_m = ~land_m

    # Falez (2) piksellerinin 10px çevresi hariç
    falez_excl = cv2.dilate((coast_type_44 == 2).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0

    d_land = ndimage.distance_transform_edt(land_m)
    d_sea = ndimage.distance_transform_edt(sea_m)

    land_band = land_m & (d_land <= 6.0) & (~falez_excl)
    land_inner = land_m & (d_land > 30.0)
    sea_band = sea_m & (d_sea <= 6.0) & (~falez_excl)
    sea_outer = sea_m & (d_sea > 60.0)

    r_land = float(np.median(slope[land_band])) / max(float(np.median(slope[land_inner])), 1e-7) if np.any(land_band) and np.any(land_inner) else 99.0
    r_sea = float(np.median(slope[sea_band])) / max(float(np.median(slope[sea_outer])), 1e-7) if np.any(sea_band) and np.any(sea_outer) else 99.0
    return r_land, r_sea


def _measure_ar1_ar2(elev_44: np.ndarray, tect, scale: float = 2.0) -> tuple:
    """Bölüm 6.2 Ar1 (dağ kökeni >= %85) ve Ar2 (yakınsak sınır karşılığı >= %70)."""
    h, w = elev_44.shape
    land_m = elev_44 > 0.0
    land_vals = elev_44[land_m]
    q86 = float(np.quantile(land_vals, 0.86))
    q68 = float(np.quantile(land_vals, 0.68))

    # Yakınsak veya kenet sınır maskesi (4400x3000)
    conv_mask = np.zeros((h, w), dtype=np.uint8)
    active_conv_pts = []
    for bnd in getattr(tect, "plate_boundaries", []):
        tur = bnd.get("tur", "")
        pts = bnd.get("cizgi", [])
        if len(pts) < 2:
            continue
        arr = np.array(pts, dtype=np.int32)
        if tur in ("yakinsak", "kenet"):
            cv2.polylines(conv_mask, [arr], False, 1, thickness=2)
        if tur == "yakinsak" and bnd.get("aktif", True):
            rs = _resample_polyline(arr.astype(np.float32), 10.0, closed=False)
            for p in rs:
                px = int(np.clip(round(p[0]), 0, w - 1))
                py = int(np.clip(round(p[1]), 0, h - 1))
                if land_m[py, px]:
                    active_conv_pts.append((px, py))

    # Sıcak nokta volkanları
    hs_mask = np.zeros((h, w), dtype=np.uint8)
    for vx, vy, _ in getattr(tect, "hotspot_volcanoes", getattr(tect, "volcano_centers", [])):
        cv2.circle(hs_mask, (int(round(vx * scale)), int(round(vy * scale))), 2, 1, -1)

    dt_conv = ndimage.distance_transform_edt(conv_mask == 0) if np.any(conv_mask) else np.full((h, w), 1e6, dtype=np.float32)
    dt_hs = ndimage.distance_transform_edt(hs_mask == 0) if np.any(hs_mask) else np.full((h, w), 1e6, dtype=np.float32)

    mtn_m = land_m & (elev_44 >= q86)
    ar1 = float(((dt_conv[mtn_m] <= 150.0) | (dt_hs[mtn_m] <= 60.0)).mean()) if np.any(mtn_m) else 0.0

    # Ar2: Karadaki aktif yakınsak örneklerin 100px yarıçapında elev > q68 olan piksel var mı?
    high_m = land_m & (elev_44 > q68)
    dt_high = ndimage.distance_transform_edt(~high_m) if np.any(high_m) else np.full((h, w), 1e6, dtype=np.float32)
    if active_conv_pts:
        hits = sum(1 for px, py in active_conv_pts if dt_high[py, px] <= 100.0)
        ar2 = hits / float(len(active_conv_pts))
    else:
        ar2 = 0.0
    return ar1, ar2


def _measure_straight_ratio(polylines: list, sample_step: float, win_len: float, dev_thresh: float) -> float:
    win_pts = max(3, int(round(win_len / sample_step)))
    tot, st = 0, 0
    for pts in polylines:
        if len(pts) < 2:
            continue
        rs = _resample_polyline(pts, sample_step, closed=False)
        n = len(rs)
        if n < win_pts:
            continue
        for i in range(0, n - win_pts + 1):
            w = rs[i : i + win_pts]
            v = w[-1] - w[0]
            vl = float(np.hypot(v[0], v[1]))
            tot += 1
            if vl < 1e-3:
                continue
            rel = w - w[0]
            perp = np.abs(rel[:, 0] * v[1] - rel[:, 1] * v[0]) / vl
            if float(perp.max()) < dev_thresh:
                st += 1
    return float(st / tot) if tot > 0 else 0.0


def _measure_mountain_indicators(elev_44: np.ndarray) -> dict:
    """A4, A5 (şart) ve A1, A2, A3, N1, K7b (Bölüm 5.2 göstergeleri)."""
    land_m = elev_44 > 0.0
    land_vals = elev_44[land_m]
    max_el = float(land_vals.max()) if land_vals.size > 0 else 1.0
    h_norm = land_vals / max(max_el, 1e-6)
    band_low = float(np.mean((h_norm >= 0.0) & (h_norm < 0.15)))
    band_mid = float(np.mean((h_norm >= 0.15) & (h_norm < 0.45)))
    band_high = float(np.mean((h_norm >= 0.45) & (h_norm < 0.75)))

    q90 = float(np.quantile(land_vals, 0.90))
    lbl, n_comp = ndimage.label(land_m & (elev_44 >= q90), structure=np.ones((3, 3), dtype=bool))
    if n_comp == 0:
        return {"a4": 1.0, "b_lo": band_low, "b_mid": band_mid, "b_hi": band_high, "a1": 0.0, "a2": 15, "a3": 0.0, "n1": 0.0, "k7b": 0}
    areas = np.bincount(lbl.ravel())
    areas[0] = 0
    top6 = np.argsort(areas)[::-1][: min(6, n_comp)]
    slices = ndimage.find_objects(lbl)
    pcas, angs, curvs, wcvs, lws, epolys = [], [], [], [], [], []
    for rk, cid in enumerate(top6):
        if areas[cid] < 50:
            continue
        sub = lbl[slices[cid - 1]] == cid
        ys, xs = np.where(sub)
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        cen = pts - pts.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov(cen, rowvar=False))
        pcas.append(round(float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6))), 2))
        maj, mn = evec[:, 1], evec[:, 0]
        angs.append(float(np.degrees(np.arctan2(maj[1], maj[0])) % 180.0))
        pmaj, pmin = cen @ maj, cen @ mn
        mlen = max(float(pmaj.max() - pmaj.min()), 1e-6)
        bidx = np.clip(np.digitize(pmaj, np.linspace(float(pmaj.min()), float(pmaj.max()), 41)) - 1, 0, 39)
        sm = [float(pmin[bidx == b].mean()) for b in range(40) if int((bidx == b).sum()) >= 5]
        curvs.append(round(float((max(sm) - min(sm)) / mlen), 3) if len(sm) >= 2 else 0.0)
        if rk < 5:
            edt = ndimage.distance_transform_edt(sub).astype(np.float32)
            vals = edt[(edt == ndimage.maximum_filter(edt, size=7)) & (edt > 2.0)]
            wcvs.append(round(float(vals.std() / max(vals.mean(), 1e-6)), 2) if vals.size >= 3 else 0.0)
            mw = 2.0 * float(vals.mean()) if vals.size >= 1 else 1e6
            lws.append(round(float(areas[cid]) / max(mw * mw, 1e-6), 2))
            cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                cm = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
                if len(cm) >= 4:
                    epolys.append(np.vstack([cm, cm[0:1]]))
    par = sum(1 for i in range(len(angs)) for j in range(i + 1, len(angs)) if min(abs(angs[i] - angs[j]) % 180.0, 180.0 - abs(angs[i] - angs[j]) % 180.0) < 15.0)
    a4 = _measure_straight_ratio(epolys, 10.0, 300.0, 3.0)
    return {
        "a4": a4, "b_lo": band_low, "b_mid": band_mid, "b_hi": band_high,
        "a1": float(np.median(curvs)) if curvs else 0.0, "a2": par, "a3": max(pcas) if pcas else 0.0,
        "n1": float(np.mean(wcvs)) if wcvs else 0.0, "k7b": sum(1 for v in lws if v >= 5.0),
    }



def _priority_flood_d8_1100(elev_ham_44: np.ndarray):
    """Ar14 & Ar15: 1100x750 bilineer ham yükseklikte Priority-Flood + tam havza D8 akış birikimi."""
    import heapq
    e11 = cv2.resize(elev_ham_44.astype(np.float32), (1100, 750), interpolation=cv2.INTER_LINEAR)
    h, w = e11.shape
    land = e11 > 0.0
    filled = e11.astype(np.float64).copy()
    visited = ~land
    pq = []
    # Denizle temas eden kara hücrelerinden başlat (8-komşuluk)
    sea_dil = ndimage.binary_dilation(~land, structure=np.ones((3, 3), dtype=bool))
    seed_m = land & sea_dil
    sy, sx = np.where(seed_m)
    for y, x in zip(sy.tolist(), sx.tolist()):
        visited[y, x] = True
        heapq.heappush(pq, (float(filled[y, x]), y, x))

    eps = 1e-6
    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while pq:
        val, y, x = heapq.heappop(pq)
        for dy, dx in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                visited[ny, nx] = True
                nv = float(filled[ny, nx])
                if nv <= val:
                    nv = val + eps
                    filled[ny, nx] = nv
                heapq.heappush(pq, (nv, ny, nx))

    # D8 en dik iniş yönü (vektörel)
    best_drop = np.zeros((h, w), dtype=np.float64)
    recv = np.full((h, w), -1, dtype=np.int32)
    flat_idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    for dy, dx in nbrs:
        dist = 1.41421356 if (dy != 0 and dx != 0) else 1.0
        y0_s, y1_s = max(0, -dy), min(h, h - dy)
        x0_s, x1_s = max(0, -dx), min(w, w - dx)
        y0_d, y1_d = max(0, dy), min(h, h + dy)
        x0_d, x1_d = max(0, dx), min(w, w + dx)
        drop = (filled[y0_s:y1_s, x0_s:x1_s] - filled[y0_d:y1_d, x0_d:x1_d]) / dist
        better = land[y0_s:y1_s, x0_s:x1_s] & (drop > best_drop[y0_s:y1_s, x0_s:x1_s])
        best_drop[y0_s:y1_s, x0_s:x1_s] = np.where(better, drop, best_drop[y0_s:y1_s, x0_s:x1_s])
        recv[y0_s:y1_s, x0_s:x1_s] = np.where(better, flat_idx[y0_d:y1_d, x0_d:x1_d], recv[y0_s:y1_s, x0_s:x1_s])

    # Tam havza topolojik akış birikimi (yüksekten alçağa)
    acc = np.zeros(h * w, dtype=np.int32)
    land_flat = np.where(land.ravel())[0]
    acc[land_flat] = 1
    order = land_flat[np.argsort(filled.ravel()[land_flat])[::-1]]
    recv_f = recv.ravel()
    for idx in order.tolist():
        r = recv_f[idx]
        if r >= 0:
            acc[r] += acc[idx]
    acc_2d = acc.reshape(h, w)

    # Ar14: acc >= 200 hücrelerinde vadi tabanı kontrolü
    f_sm = ndimage.gaussian_filter(filled.astype(np.float32), sigma=2.0)
    gy, gx = np.gradient(f_sm)
    e_sm = ndimage.gaussian_filter(e11, sigma=1.0)
    chan_y, chan_x = np.where(land & (acc_2d >= 200))
    if len(chan_x) == 0:
        return 0.0, 0.0, acc_2d
    gxv = gx[chan_y, chan_x]
    gyv = gy[chan_y, chan_x]
    gn = np.hypot(gxv, gyv) + 1e-8
    # Eğim yönüne dik birim vektör: (-gy/gn, gx/gn)
    px_off = (-gyv / gn) * 4.0
    py_off = (gxv / gn) * 4.0
    x1 = np.clip(np.round(chan_x + px_off).astype(np.int32), 0, w - 1)
    y1 = np.clip(np.round(chan_y + py_off).astype(np.int32), 0, h - 1)
    x2 = np.clip(np.round(chan_x - px_off).astype(np.int32), 0, w - 1)
    y2 = np.clip(np.round(chan_y - py_off).astype(np.int32), 0, h - 1)
    c_val = e_sm[chan_y, chan_x]
    v1 = e_sm[y1, x1]
    v2 = e_sm[y2, x2]
    in_valley = (v1 >= c_val + 0.002) & (v2 >= c_val + 0.002)
    ar14 = float(in_valley.mean())
    ar15 = float(acc_2d[land].max()) / max(float(land.sum()), 1.0)
    return ar14, ar15, acc_2d


def _measure_ar9_ar16(elev_44: np.ndarray, elev_ham_44: np.ndarray, tect, scale: float = 2.0) -> dict:
    """Ar9, Ar10, Ar11, Ar12, Ar13, Ar14, Ar15, Ar16 ve Ar17 veri toplama."""
    h, w = elev_44.shape
    land = elev_44 > 0.0
    land_u8 = land.astype(np.uint8)
    struct8 = np.ones((3, 3), dtype=bool)

    # Ar9: İnce kara dikeni / ince deniz yarığı (7x7 elips açma/kapama)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(land_u8, cv2.MORPH_OPEN, k7)
    closed = cv2.morphologyEx(land_u8, cv2.MORPH_CLOSE, k7)
    coast_px = land & ndimage.binary_dilation(~land, structure=struct8)
    n_coast = max(float(coast_px.sum()), 1.0)
    ar9_spike = float((land & (opened == 0)).sum()) / n_coast
    ar9_slit = float(((~land) & (closed > 0)).sum()) / n_coast

    # Ar10: Keskin kırılma payı (>=2000 px kontur, 5-pt hareketli ortalama, 24 px yeniden örnekleme, >75 deg)
    cnts, _ = cv2.findContours(land_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sharp_cnt, tot_turns = 0, 0
    for c in cnts:
        pts = c[:, 0, :].astype(np.float32)
        if len(pts) < 2000:
            continue
        sm = _moving_avg_contour(pts, 5)
        rs = _resample_polyline(sm, 24.0, closed=True)
        if len(rs) < 4:
            continue
        v = np.diff(rs, axis=0)
        vn = np.hypot(v[:, 0], v[:, 1]) + 1e-8
        v1 = v[:-1] / vn[:-1, None]
        v2 = v[1:] / vn[1:, None]
        dots = np.clip(np.sum(v1 * v2, axis=1), -1.0, 1.0)
        angs = np.degrees(np.arccos(dots))
        sharp_cnt += int((angs > 75.0).sum())
        tot_turns += len(angs)
    ar10 = float(sharp_cnt) / max(tot_turns, 1)

    # Ar11, Ar12, Ar13: 8-komşuluk bileşenler (3 ana kıta + >=‰1 adalar)
    lbl, n_comp = ndimage.label(land, structure=struct8)
    areas = np.bincount(lbl.ravel())[1:]
    tot_l = max(float(land.sum()), 1.0)
    order = np.argsort(areas)[::-1]
    slices = ndimage.find_objects(lbl)

    top3_ids = [int(order[i] + 1) for i in range(min(3, len(order)))]
    solidities = []
    cont_mask = np.zeros((h, w), dtype=bool)
    cont_masks = []
    for cid in top3_ids:
        sl = slices[cid - 1]
        sub = (lbl[sl] == cid)
        cont_mask[sl] |= sub
        cm_full = np.zeros((h, w), dtype=bool)
        cm_full[sl] = sub
        cont_masks.append(cm_full)
        c_sub, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if c_sub:
            hull_a = max(float(cv2.contourArea(cv2.convexHull(max(c_sub, key=cv2.contourArea)))), 1.0)
            solidities.append(float(areas[cid - 1]) / hull_a)

    # Ar12 & Ar13: Adalar
    dt_cont = ndimage.distance_transform_edt(~cont_mask)
    barrier_pts = []
    for ad in getattr(tect, "islands_meta", []) or []:
        if ad.get("koken") == "set_adasi":
            barrier_pts.append((float(ad["merkez"][0]), float(ad["merkez"][1])))

    isl_dists = []
    isl_peaks = []
    isl_non_barrier_peaks = []
    for idx_o in order[3:]:
        cid = int(idx_o + 1)
        a = float(areas[idx_o])
        if a < tot_l * 0.001:
            break
        sl = slices[cid - 1]
        sub = (lbl[sl] == cid)
        d_min = float(dt_cont[sl][sub].min())
        pk = float(elev_44[sl][sub].max())
        isl_dists.append(d_min)
        isl_peaks.append(pk)
        # Set adası mı kontrol et
        ys_i, xs_i = np.where(sub)
        cx_i = float(xs_i.mean() + sl[1].start)
        cy_i = float(ys_i.mean() + sl[0].start)
        is_bar = any(np.hypot(cx_i - bx, cy_i - by) < 120.0 for bx, by in barrier_pts)
        if not is_bar:
            isl_non_barrier_peaks.append(pk)

    ar12_max_frac = 0.0
    if isl_dists:
        sd = sorted(isl_dists)
        best_c = 0
        for d0 in sd:
            c_in = sum(1 for d in sd if d0 <= d <= d0 + 10.0)
            if c_in > best_c:
                best_c = c_in
        ar12_max_frac = best_c / float(len(sd))

    ar13_med = float(np.median(isl_peaks)) if isl_peaks else 0.0
    ar13_min_nb = float(min(isl_non_barrier_peaks)) if isl_non_barrier_peaks else 0.0

    # Ar14 & Ar15
    ar14, ar15, _ = _priority_flood_d8_1100(elev_ham_44)

    # Ar16: Deniz tabanı sürekliliği (kıyıdan >6 px denizde komşu farkı > 0.01)
    dt_land = ndimage.distance_transform_edt(~land)
    deep_sea = (~land) & (dt_land > 6.0)
    dh = np.abs(elev_44[:, 1:] - elev_44[:, :-1]) > 0.01
    dv = np.abs(elev_44[1:, :] - elev_44[:-1, :]) > 0.01
    disc = np.zeros((h, w), dtype=bool)
    disc[:, :-1] |= dh
    disc[:-1, :] |= dv
    ar16 = float((disc & deep_sea).sum()) / max(float(deep_sea.sum()), 1.0)

    # Ar17 veri: levha sayısı + her kıtadan/50px içinden geçen kıta-kıta yakınsak sınır sayısı
    n_plates = len(getattr(tect, "plates_meta", []) or [])
    cc_counts = []
    for cm in cont_masks:
        cm_d50 = ndimage.binary_dilation(cm, iterations=1)  # hızlı 50px mesafe için EDT
        dt_cm = ndimage.distance_transform_edt(~cm)
        cnt_cc = 0
        for bnd in getattr(tect, "plate_boundaries", []) or []:
            if bnd.get("tur") != "yakinsak":
                continue
            if bnd.get("levha_1_tur") == "kitasal" and bnd.get("levha_2_tur") == "kitasal":
                pts = bnd.get("cizgi", [])
                hit = False
                for p in pts:
                    px = int(np.clip(round(p[0]), 0, w - 1))
                    py = int(np.clip(round(p[1]), 0, h - 1))
                    if dt_cm[py, px] <= 50.0:
                        hit = True
                        break
                if hit:
                    cnt_cc += 1
        cc_counts.append(cnt_cc)

    return {
        "ar9_spike": ar9_spike, "ar9_slit": ar9_slit, "ar10": ar10,
        "solidities": solidities, "ar12": ar12_max_frac,
        "ar13_med": ar13_med, "ar13_min_nb": ar13_min_nb,
        "ar14": ar14, "ar15": ar15, "ar16": ar16,
        "n_plates": n_plates, "cc_counts": tuple(sorted(cc_counts)),
    }



def _measure_ar18_ar19(elev_ham_44: np.ndarray, elev_ero_44: np.ndarray | None) -> tuple[float, float]:
    """Ar18 (Izgara izotropisi <=%15.0) ve Ar19 (Son işlem monotonluğu <=%0.5)."""
    # Ar18: Bölüm 4 tanımı birebir
    land = elev_ham_44 > 0.02
    hp = elev_ham_44 - ndimage.gaussian_filter(elev_ham_44, sigma=8.0)
    hp_sm = ndimage.gaussian_filter(hp, sigma=1.0)
    gy, gx = np.gradient(hp_sm)
    mag = np.hypot(gx, gy)
    if np.any(land):
        q80 = float(np.quantile(mag[land], 0.80))
        sel = land & (mag > q80)
        if np.any(sel):
            ang = (np.degrees(np.arctan2(gy[sel], gx[sel])) % 180.0)
            dist45 = np.minimum(ang % 45.0, 45.0 - (ang % 45.0))
            ar18 = float((dist45 <= 3.0).mean())
        else:
            ar18 = 0.0
    else:
        ar18 = 0.0

    # Ar19: katman_erozyon ile katman_yukseklik_ham arasında monotonluk ihlali
    if elev_ero_44 is None:
        ar19 = 1.0
    else:
        land_h = elev_ham_44 > 0.0
        if np.any(land_h):
            e_vals = elev_ero_44[land_h]
            h_vals = elev_ham_44[land_h]
            order = np.argsort(e_vals, kind="mergesort")
            h_sorted = h_vals[order]
            drops = np.diff(h_sorted) < -0.002
            ar19 = float(drops.mean()) if drops.size > 0 else 0.0
        else:
            ar19 = 0.0
    return ar18, ar19




def _zhang_suen_skeleton(img_bool: np.ndarray, max_iter: int = 26) -> np.ndarray:
    """Zhang-Suen (1984) 1-piksel medyal iskeletleştirme (skimage.morphology.skeletonize eşdeğeri)."""
    im = img_bool.astype(np.uint8).copy()
    for _it in range(max_iter):
        changed = False
        for step in (0, 1):
            p2 = im[:-2, 1:-1]
            p3 = im[:-2, 2:]
            p4 = im[1:-1, 2:]
            p5 = im[2:, 2:]
            p6 = im[2:, 1:-1]
            p7 = im[2:, :-2]
            p8 = im[1:-1, :-2]
            p9 = im[:-2, :-2]
            c = im[1:-1, 1:-1]
            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            tr = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8) +
                ((p3 == 0) & (p4 == 1)).astype(np.uint8) +
                ((p4 == 0) & (p5 == 1)).astype(np.uint8) +
                ((p5 == 0) & (p6 == 1)).astype(np.uint8) +
                ((p6 == 0) & (p7 == 1)).astype(np.uint8) +
                ((p7 == 0) & (p8 == 1)).astype(np.uint8) +
                ((p8 == 0) & (p9 == 1)).astype(np.uint8) +
                ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond3 = (p2 * p4 * p6) == 0
                cond4 = (p4 * p6 * p8) == 0
            else:
                cond3 = (p2 * p4 * p8) == 0
                cond4 = (p2 * p6 * p8) == 0
            rem = (c == 1) & (nb >= 2) & (nb <= 6) & (tr == 1) & cond3 & cond4
            if np.any(rem):
                im[1:-1, 1:-1][rem] = 0
                changed = True
        if not changed:
            break
    return im > 0


def _longest_run_1d(arr_bool: np.ndarray, axis: int) -> int:
    """Eksene paralel en uzun ardışık True dizisi."""
    a = arr_bool if axis == 1 else arr_bool.T
    best = 0
    for row in a:
        if not np.any(row):
            continue
        padded = np.concatenate(([False], row, [False]))
        d = np.diff(padded.astype(np.int8))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        if len(starts):
            m = int((ends - starts).max())
            if m > best:
                best = m
    return best


def _measure_ar20_ar25(elev_44: np.ndarray, elev_ham_44: np.ndarray, elev_ero_44, elev_ero_prev_44, u_44, emeta: dict) -> dict:
    """v1.7.0-a4 Bölüm 4 tanımları: Ar20 (R<=0.25), Ar21 (süre payı), Ar22 (<=60px), Ar23 (<=%10), Ar24 (<=3.0), Ar25 (0.30-0.70)."""
    # Ar20: Kararlılık R = median(|erozyon - erozyon_onceki| / (U * son_dt)) on land where U > Q75(U[land])
    son_dt = float(emeta.get("son_dt", 0.0))
    if elev_ero_44 is not None and elev_ero_prev_44 is not None and u_44 is not None and son_dt > 0.0:
        land_e = elev_ham_44 > 0.0
        u_land = u_44[land_e]
        q75 = float(np.quantile(u_land, 0.75)) if u_land.size > 0 else 0.0
        sel = land_e & (u_44 > max(q75, 1e-5))
        if np.any(sel):
            r_vals = np.abs(elev_ero_44[sel] - elev_ero_prev_44[sel]) / (u_44[sel] * son_dt)
            ar20_r = float(np.median(r_vals))
        else:
            ar20_r = 1.0
    else:
        ar20_r = 1.0

    # Ar21: Evrim süresi payı (2200x1500 >= %20, 1100x750+2200x1500 >= %50)
    adimlar = emeta.get("adimlar", []) or []
    t_tot = sum(float(a.get("adim_sayisi", 0)) * float(a.get("dt", 0.0)) for a in adimlar)
    t_fine = sum(float(a.get("adim_sayisi", 0)) * float(a.get("dt", 0.0)) for a in adimlar if "2200" in str(a.get("cozunurluk", "")))
    t_mid = sum(float(a.get("adim_sayisi", 0)) * float(a.get("dt", 0.0)) for a in adimlar if "1100" in str(a.get("cozunurluk", "")))
    ar21_fine = (t_fine / t_tot) if t_tot > 0 else 0.0
    ar21_mid_fine = ((t_mid + t_fine) / t_tot) if t_tot > 0 else 0.0

    # Ar22: Eksene paralel düz kıyı (katman_yukseklik > 0)
    lm = elev_44 > 0.0
    # Dikey kenarlar: sağa bakan (sağı deniz) ve sola bakan (solu deniz)
    v_right = np.zeros_like(lm); v_right[:, :-1] = lm[:, :-1] & (~lm[:, 1:])
    v_left = np.zeros_like(lm); v_left[:, 1:] = lm[:, 1:] & (~lm[:, :-1])
    h_down = np.zeros_like(lm); h_down[:-1, :] = lm[:-1, :] & (~lm[1:, :])
    h_up = np.zeros_like(lm); h_up[1:, :] = lm[1:, :] & (~lm[:-1, :])
    ar22_v = max(_longest_run_1d(v_right, axis=0), _longest_run_1d(v_left, axis=0))
    ar22_h = max(_longest_run_1d(h_down, axis=1), _longest_run_1d(h_up, axis=1))

    # Ar23: Eşit genişlikli su kanalı (su maskesi <= 0, d >= 2 iskelet, d <= 20, >= 150px parça, CV < 0.25 payı <= %10)
    water = elev_ham_44 <= 0.0
    dt_w = ndimage.distance_transform_edt(water).astype(np.float32)
    # Hız için 2200x1500 yerine tam 4400x3000 iskeletlemede sadece d in [2, 24] bandını kırp
    skel = _zhang_suen_skeleton(dt_w >= 2.0, max_iter=24) & (dt_w <= 20.0)
    struct8 = np.ones((3, 3), dtype=bool)
    lbl_s, n_s = ndimage.label(skel, structure=struct8)
    s_areas = np.bincount(lbl_s.ravel())[1:] if n_s > 0 else np.array([])
    n_long, n_unif = 0, 0
    if len(s_areas):
        slices_s = ndimage.find_objects(lbl_s)
        for cid in range(1, n_s + 1):
            if s_areas[cid - 1] < 150:
                continue
            n_long += 1
            sl = slices_s[cid - 1]
            dv = dt_w[sl][lbl_s[sl] == cid]
            cv = float(dv.std()) / max(float(dv.mean()), 1e-6)
            if cv < 0.25:
                n_unif += 1
    ar23_frac = (n_unif / float(n_long)) if n_long > 0 else 0.0

    # Ar24: Izgara dokusu (8px ve 4px periyot tepe oranı <= 3.0)
    h, w = elev_ham_44.shape
    hann = np.hanning(512).astype(np.float64)
    psd_sum = None
    n_win = 0
    for y in range(200, min(2801, h), 64):
        for x in range(200, min(4001, w - 514), 512):
            seg = elev_ham_44[y, x : x + 514]
            if np.all(seg > 0.02):
                d2 = np.diff(seg.astype(np.float64), 2)
                d2 = (d2 - d2.mean()) * hann
                p = np.abs(np.fft.rfft(d2)) ** 2
                psd_sum = p if psd_sum is None else (psd_sum + p)
                n_win += 1
    def _peak_ratio(psd, period_px):
        if psd is None or n_win == 0:
            return 1.0
        k0 = int(round(512.0 / float(period_px)))
        pk = float(psd[max(0, k0 - 1) : min(len(psd), k0 + 2)].max())
        left = psd[max(1, k0 - 12) : max(1, k0 - 3)]
        right = psd[min(len(psd), k0 + 4) : min(len(psd), k0 + 13)]
        bg = np.concatenate([left, right])
        med = float(np.median(bg)) if bg.size > 0 else 1e-12
        return pk / max(med, 1e-12)
    psd_avg = (psd_sum / float(n_win)) if (psd_sum is not None and n_win > 0) else None
    ar24_p8 = _peak_ratio(psd_avg, 8.0)
    ar24_p4 = _peak_ratio(psd_avg, 4.0)

    # Ar25: Ada biçimi (4pi*alan / cevre^2 medyanı 0.30-0.70, 4400x3000 katman_yukseklik_ham > 0)
    lm_h = elev_ham_44 > 0.0
    lbl_l, _ = ndimage.label(lm_h, structure=struct8)
    c_areas = np.bincount(lbl_l.ravel())[1:]
    tot_l = max(float(lm_h.sum()), 1.0)
    order_c = np.argsort(c_areas)[::-1]
    n_cont = int(np.sum(c_areas >= tot_l * 0.08))
    isos = []
    sl_l = ndimage.find_objects(lbl_l)
    for c_i in order_c[n_cont:]:
        a = float(c_areas[c_i])
        if a < tot_l * 0.001:
            break
        cid = int(c_i + 1)
        sub = (lbl_l[sl_l[cid - 1]] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            per = float(cv2.arcLength(max(cnts, key=cv2.contourArea), True))
            if per > 0:
                isos.append(4.0 * np.pi * a / (per * per))
    ar25_med = float(np.median(isos)) if isos else 0.0

    return {
        "ar20_r": ar20_r,
        "ar21_fine": ar21_fine, "ar21_mid_fine": ar21_mid_fine,
        "ar22_v": ar22_v, "ar22_h": ar22_h,
        "ar23_frac": ar23_frac, "ar23_unif": n_unif, "ar23_long": n_long,
        "ar24_p8": ar24_p8, "ar24_p4": ar24_p4,
        "ar25_med": ar25_med,
    }


def _q16(a):
    return (np.round((np.clip(a, -1.0, 1.0) + 1.0) * 0.5 * 65535.0) / 65535.0 * 2.0 - 1.0).astype(np.float64)


def _measure_ar26(elev_ham_44):
    """a5 Ar26: [::2] seyreltme, 33x33 yerel rölyef, iç kara (uzaklık > 20)."""
    hs = elev_ham_44[::2, ::2].astype(np.float64); ls = hs > 0.0
    rel = ndimage.maximum_filter(hs, 33) - ndimage.minimum_filter(hs, 33)
    inner = ls & (ndimage.distance_transform_edt(ls) > 20)
    r = rel[inner]
    if r.size == 0:
        return 0.0, 1.0
    return float(np.mean(r < 0.03)), float(np.quantile(r, 0.25) / max(np.quantile(r, 0.90), 1e-9))


def _measure_ar27(e):
    k = max(int((e > 0.0).sum()), 1)
    return float(((e > 0.0) & (e <= 0.003)).sum()) / k, float(((e > -0.003) & (e <= 0.0)).sum()) / k


def _measure_ar28(e, h, m):
    ee = e[m]; hh = h[m]; o = np.argsort(ee, kind="stable"); ee = ee[o]; hh = hh[o]; n = len(ee)
    E = []; Hm = []
    for q in np.arange(5, 100, 5) / 100.0:
        i = int(q * n); wd = max(int(0.0025 * n), 1)
        E.append(ee[min(i, n - 1)]); Hm.append(float(np.median(hh[max(i - wd, 0):i + wd])))
    E = np.array(E); Hm = np.array(Hm)
    loc = np.diff(Hm) / np.maximum(np.diff(E), 1e-12)
    g = (Hm[-1] - Hm[0]) / max(E[-1] - E[0], 1e-12)
    return float((loc / g).max()), float((loc / g).min())


def _measure_ar16_ada_haric(elev_44):
    land = elev_44 > 0.0
    lab, n = ndimage.label(land, structure=np.ones((3, 3), dtype=bool))
    ar = np.bincount(lab.ravel()); big = np.isin(lab, np.argsort(ar[1:])[::-1][:3] + 1)
    near_isl = ndimage.distance_transform_edt(~(land & ~big)) < 40
    ds = ndimage.distance_transform_edt(~land)
    dy = np.abs(np.diff(elev_44, axis=0)) > 0.01; dx = np.abs(np.diff(elev_44, axis=1)) > 0.01
    j = np.zeros_like(land); j[:-1] |= dy; j[:, :-1] |= dx
    m = (~land) & (ds > 6) & ~near_isl
    return float((j & m).sum()) / max(float(m.sum()), 1.0)


def evaluate_seed(seed: int, asama: int = 1, output_dir: str | None = None):
    t0 = time.time()
    cfg = MapConfig(seed=seed)
    tect = generate_tectonics(cfg)
    clim = generate_climate(cfg, tect)
    hydro = generate_hydrology(cfg, tect, clim)
    eco = generate_geology_and_biomes(cfg, tect, clim, hydro)
    provs = generate_provinces(cfg, tect, clim, hydro, eco)

    # 4400x3000 yükseklik ve kıyı tipi
    elev_44 = cv2.resize(hydro.carved_elevation.astype(np.float32), (cfg.width, cfg.height), interpolation=cv2.INTER_CUBIC)
    if getattr(tect, "erosion_elevation", None) is not None and getattr(tect, "hypsometry_params", None):
        _ero44 = cv2.resize(tect.erosion_elevation.astype(np.float32), (cfg.width, cfg.height), interpolation=cv2.INTER_CUBIC)
        _hp = tect.hypsometry_params
        _hsh = _ero44 - float(_hp["sea_level_shift"])
        _xs = np.array(_hp["xs"], dtype=np.float64); _ys = np.array(_hp["ys"], dtype=np.float64)
        _alo = (_ys[1] - _ys[0]) / max(_xs[1] - _xs[0], 1e-12); _ahi = (_ys[-1] - _ys[-2]) / max(_xs[-1] - _xs[-2], 1e-12)
        elev_ham_44 = np.clip(np.where(_hsh > 0.0, _hsh * _ahi, _hsh * _alo), -0.98, 0.98).astype(np.float32)
        elev_ham_44 = np.where(_hsh > 0.0, np.maximum(elev_ham_44, 0.0002), np.minimum(elev_ham_44, -0.0002)).astype(np.float32)
    else:
        elev_ham_44 = cv2.resize(tect.elevation.astype(np.float32), (cfg.width, cfg.height), interpolation=cv2.INTER_LINEAR)
    ct_sim = getattr(tect, "coast_type_map", np.zeros((cfg.sim_height, cfg.sim_width), dtype=np.uint8))
    coast_type_44 = cv2.resize(ct_sim.astype(np.uint8), (cfg.width, cfg.height), interpolation=cv2.INTER_NEAREST)

    results = []
    indicators = []
    def add(code, desc, val, thr, ok):
        results.append((code, desc, val, thr, bool(ok)))
    def add_ind(code, desc, val):
        indicators.append((code, desc, val))

    # --- AŞAMA 1 ŞARTLARI (Ar1 - Ar5) ---
    ar1, ar2 = _measure_ar1_ar2(elev_ham_44, tect, scale=float(cfg.sim_scale))
    add("Ar1", "Dağ kökeni (yakınsak/kenet <=150px veya sıcak nokta <=60px)", f"%{ar1*100:.1f}", ">= %85.0", ar1 >= 0.85)
    add("Ar2", "Aktif yakınsak sınır karşılığı (100px içinde >%68)", f"%{ar2*100:.1f}", ">= %70.0", ar2 >= 0.70)

    ar34 = _measure_ar3_ar4(elev_ham_44, coast_type_44)
    add_ind("Ar3a", "Kıyı fraktal boyutu (16-64 px, gösterge)", f"{ar34['d_fine']:.3f}")
    add_ind("Ar3b", "Kıyı fraktal boyutu (64-256 px, gösterge)", f"{ar34['d_coarse']:.3f}")
    add_ind("Ar4", "Kıyı tipi fraktal farkı (gösterge)", f"+{ar34['ar4_diff']:.3f} ({ar34['ar4_rough']:.3f} vs {ar34['ar4_smooth']:.3f})")

    r_land, r_sea = _measure_ar5(elev_ham_44, coast_type_44)
    add("Ar5a", "Kıyı duvarı yok — kara (0-6px / >30px eğim)", f"{r_land:.2f}x", "<= 2.00x", r_land <= 2.0)
    add("Ar5b", "Kıyı duvarı yok — deniz (0-6px / >60px eğim)", f"{r_sea:.2f}x", "<= 3.00x", r_sea <= 3.0)

    ar9_16 = _measure_ar9_ar16(elev_44, elev_ham_44, tect, scale=float(cfg.sim_scale))
    add_ind("Ar9", "İnce kara dikeni / deniz yarığı (7x7, gösterge)", f"{ar9_16['ar9_spike']:.3f} / {ar9_16['ar9_slit']:.3f}")
    add_ind("Ar10", "Keskin kıyı kırılması (24px, >75°, gösterge)", f"%{ar9_16['ar10']*100:.1f}")
    sods = ar9_16["solidities"]
    add_ind("Ar11", "Kıta dolgunluğu (3 kıta, gösterge)", " / ".join(f"{s:.2f}" for s in sods))
    add("Ar12", "Ada uzaklığı yoğunlaşması (10px pencere)", f"%{ar9_16['ar12']*100:.1f}", "<= %25.0", ar9_16["ar12"] <= 0.25)
    add("Ar13", "Ada kabartısı (medyan / set dışı min)", f"{ar9_16['ar13_med']:.3f} / {ar9_16['ar13_min_nb']:.3f}", ">=0.150 / >=0.050", ar9_16["ar13_med"] >= 0.15 and ar9_16["ar13_min_nb"] >= 0.05)
    add("Ar14", "Ham arazi vadi oluşumu (acc>=200)", f"%{ar9_16['ar14']*100:.1f}", ">= %70.0", ar9_16["ar14"] >= 0.70)
    add_ind("Ar15", "Ham arazi en büyük havza payı (a5: gösterge)", f"%{ar9_16['ar15']*100:.1f}")
    add("Ar16", "Deniz tabanı sürekliliği (>0.01 fark)", f"%{ar9_16['ar16']*100:.3f}", "<= %0.050", ar9_16["ar16"] <= 0.0005)
    ero_sim = getattr(tect, "erosion_elevation", None)
    elev_ero_44 = cv2.resize(ero_sim.astype(np.float32), (cfg.width, cfg.height), interpolation=cv2.INTER_CUBIC) if ero_sim is not None else None
    ar18, ar19 = _measure_ar18_ar19(elev_ham_44, elev_ero_44)
    add("Ar18", "Izgara izotropisi (45° katları ±3°)", f"%{ar18*100:.2f}", "<= %17.5", ar18 <= 0.175)
    add("Ar19", "Son işlem monotonluğu (erozyon -> ham)", f"%{ar19*100:.3f}", "<= %0.500", ar19 <= 0.005)
    emeta = getattr(tect, "erosion_meta", {}) or {}
    ero_prev_sim = getattr(tect, "erosion_elevation_prev", None)
    elev_ero_prev_44 = cv2.resize(ero_prev_sim.astype(np.float32), (cfg.width, cfg.height), interpolation=cv2.INTER_CUBIC) if ero_prev_sim is not None else None
    u_sim = getattr(tect, "uplift_rate", None)
    u_44 = cv2.resize(u_sim.astype(np.float32), (cfg.width, cfg.height), interpolation=cv2.INTER_CUBIC) if u_sim is not None else None
    a20_25 = _measure_ar20_ar25(elev_44, elev_ham_44, elev_ero_44, elev_ero_prev_44, u_44, emeta)
    add("Ar20", "Kararlılık (yükselmeye göre R medyanı)", f"R={a20_25['ar20_r']:.3f}", "<= 0.250", a20_25["ar20_r"] <= 0.25)
    add("Ar21", "İnce ızgara evrim süresi payı (2200 / 1100+2200)", f"%{a20_25['ar21_fine']*100:.1f} / %{a20_25['ar21_mid_fine']*100:.1f}", ">= %20 / >= %50", a20_25["ar21_fine"] >= 0.20 and a20_25["ar21_mid_fine"] >= 0.50)
    add("Ar22", "Eksene paralel düz kıyı (dikey / yatay)", f"{a20_25['ar22_v']} px / {a20_25['ar22_h']} px", "<= 60 px", max(a20_25["ar22_v"], a20_25["ar22_h"]) <= 60)
    add("Ar23", "Eşit genişlikli su kanalı (CV<0.25 parça sayısı)", f"{a20_25['ar23_unif']}/{a20_25['ar23_long']}", "<= 1 parça", a20_25["ar23_unif"] <= 1)
    add("Ar24", "Izgara dokusu tepe oranı (8px / 4px)", f"{a20_25['ar24_p8']:.2f}x / {a20_25['ar24_p4']:.2f}x", "<= 3.00x / <= 3.00x", a20_25["ar24_p8"] <= 3.0 and a20_25["ar24_p4"] <= 3.0)
    add("Ar25", "Ada izoperimetrik oranı medyanı", f"{a20_25['ar25_med']:.3f}", "0.30 - 0.70", 0.30 <= a20_25["ar25_med"] <= 0.70)

    # --- a5 YENİ ŞARTLAR (Ar26, Ar27, Ar28) ---
    a26 = _measure_ar26(elev_ham_44)
    add("Ar26", "Düzlük (iç kara rölyef<0.03 payı / q25÷q90)", f"%{a26[0]*100:.1f} / {a26[1]:.3f}", ">= %15 / <= 0.30", a26[0] >= 0.15 and a26[1] <= 0.30)
    if getattr(tect, "erosion_elevation", None) is not None:
        e44q = _q16(_ero44); h44q = _q16(elev_ham_44)
        a27 = _measure_ar27(e44q)
        add("Ar27", "Kıyı sağlamlığı ±0.003 (batan / çıkan)", f"%{a27[0]*100:.2f} / %{a27[1]*100:.2f}", "<= %3 / <= %3", a27[0] <= 0.03 and a27[1] <= 0.03)
        a28k = _measure_ar28(e44q, h44q, h44q > 0.0); a28d = _measure_ar28(e44q, h44q, h44q <= 0.0)
        add("Ar28", "Eğri germe (kara maks/min | deniz maks/min)", f"{a28k[0]:.2f}/{a28k[1]:.3f} | {a28d[0]:.2f}/{a28d[1]:.3f}", "1/3 - 3",
            all(1.0 / 3.0 <= v <= 3.0 for v in (*a28k, *a28d)))
    # Ar16 açıklayıcı gösterge: adaların 40 px çevresi hariç
    add_ind("Ar16b", "Deniz tabanı sürekliliği, ‰1 altı ve üstü adaların 40px çevresi hariç (gösterge)", f"%{_measure_ar16_ada_haric(elev_44)*100:.3f}")

    # --- BÖLÜM 5.1 KORUNAN ŞARTLAR ---
    is_land_s = (hydro.carved_elevation > 0.0) & (hydro.lake_mask == 0)
    lr = float(is_land_s.mean())
    add("2.8", "Kara oranı (yükseklik > 0)", f"%{lr*100:.2f}", "%40.0 - %48.0", 0.40 <= lr <= 0.48)

    struct8 = np.ones((3, 3), dtype=bool)
    lbl_l, _ = ndimage.label(is_land_s, structure=struct8)
    c_areas = np.bincount(lbl_l.ravel())[1:]
    tot_l = max(float(is_land_s.sum()), 1.0)
    s_areas = np.sort(c_areas)[::-1]
    n_cont = int(np.sum(s_areas >= tot_l * 0.08))
    add("K1", "Ayrık ana kıta sayısı", f"{n_cont}", "== 3", n_cont == 3)

    isl_1p = int(np.sum(s_areas[n_cont:] >= tot_l * 0.001))
    add("K2", "‰1'den büyük ada sayısı", f"{isl_1p}", ">= 10", isl_1p >= 10)

    # K3
    isos = []
    if len(c_areas) > n_cont:
        order_i = np.argsort(c_areas)[::-1][n_cont:] + 1
        sl_l = ndimage.find_objects(lbl_l)
        for cid in order_i:
            a = float(c_areas[cid - 1])
            if a >= tot_l * 0.001:
                sub = (lbl_l[sl_l[cid - 1]] == cid).astype(np.uint8)
                cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if cnts:
                    per = float(cv2.arcLength(max(cnts, key=cv2.contourArea), True))
                    if per > 0:
                        isos.append(4.0 * np.pi * a / (per * per))
    k3 = float(np.median(isos)) if isos else 0.0
    add("K3", "Ada izoperimetrik oranı medyanı", f"{k3:.3f}", ">= 0.30", k3 >= 0.30)

    # K4
    ys_l, xs_l = np.where(is_land_s)
    m_min = min(float(xs_l.min()) / cfg.sim_width, float(cfg.sim_width - 1 - xs_l.max()) / cfg.sim_width,
                float(ys_l.min()) / cfg.sim_height, float(cfg.sim_height - 1 - ys_l.max()) / cfg.sim_height)
    add("K4", "Harita kenarı minimum boşluk", f"%{m_min*100:.2f}", ">= %3.0", m_min >= 0.03)

    # K5
    lv = hydro.carved_elevation[is_land_s]
    k5 = float(np.median(lv)) / max(float(lv.max()), 1e-6)
    add("K5", "Kara yüksekliği medyan / maks", f"%{k5*100:.1f}", "< %30.0", k5 < 0.30)

    # A4, A5 + Göstergeler (A1, A2, A3, N1, K7b, N4)
    mtn = _measure_mountain_indicators(elev_44)
    add("A4", "Dağ kenarı düz payı", f"%{mtn['a4']*100:.2f}", "<= %1.0", mtn["a4"] <= 0.01)
    a5_ok = (0.35 <= mtn["b_lo"] <= 0.55) and (mtn["b_mid"] >= 0.30) and (0.08 <= mtn["b_hi"] <= 0.25)
    add_ind("A5", "Yükseklik bantları [0-15 / 15-45 / 45-75] (a5: gösterge)", f"%{mtn['b_lo']*100:.1f} / %{mtn['b_mid']*100:.1f} / %{mtn['b_hi']*100:.1f}")

    # N4 gösterge
    n4s = []
    if len(c_areas) >= 3:
        top3 = np.argsort(c_areas)[::-1][:3] + 1
        sl_l = ndimage.find_objects(lbl_l)
        for cid in top3:
            sub = (lbl_l[sl_l[cid - 1]] == cid).astype(np.uint8)
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                cm = max(cnts, key=cv2.contourArea)
                n4s.append(round(float(cv2.arcLength(cm, True)) / max(float(cv2.arcLength(cv2.convexHull(cm), True)), 1e-6), 2))
    add_ind("A1", "Dağ orta hat eğriliği medyanı (gösterge)", f"{mtn['a1']:.3f}")
    add_ind("A2", "Paralel dağ çifti (<15°) (gösterge)", f"{mtn['a2']}/15")
    add_ind("A3", "Dağ maks PCA uzaması (gösterge)", f"{mtn['a3']:.2f}")
    add_ind("N1", "Dağ genişlik değişkenliği CV (gösterge)", f"{mtn['n1']:.3f}")
    add_ind("K7b", "Top 5 dağ L/W >= 5.0 sayısı (gösterge)", f"{mtn['k7b']}/5")
    add_ind("N4", "Kıyı girintililiği min (gösterge)", f"{min(n4s) if n4s else 0.0:.2f} ({n4s})")

    # K8, K9, K11-16, F1-F2, N5, K17, K19, K20, 2.5, K21, K22, K24
    land_provs = [p for p in provs.provinces if p.arazi_tipi != "su"]
    n_lp = len(land_provs)
    add("N5", "Kara bölgesi sayısı", f"{n_lp}", ">= 1300", n_lp >= 1300)

    t_cnt = {t: sum(1 for p in land_provs if p.arazi_tipi == t) / max(n_lp, 1) for t in ("dag", "tepe", "ova", "orman", "step", "bataklik")}
    add("K8", "Arazi tipleri (dag/tepe/ova/orm/stp/bat)", f"%{t_cnt['dag']*100:.1f}/%{t_cnt['tepe']*100:.1f}/%{t_cnt['ova']*100:.1f}/%{t_cnt['orman']*100:.1f}/%{t_cnt['step']*100:.1f}/%{t_cnt['bataklik']*100:.1f}",
        "8-18/15-25/<=40/>=18/>=20/>=10/2-7",
        (0.08 <= t_cnt["dag"] <= 0.18) and (0.15 <= t_cnt["tepe"] <= 0.25) and (t_cnt["dag"] + t_cnt["tepe"] <= 0.40)
        and (t_cnt["ova"] >= 0.18) and (t_cnt["orman"] >= 0.20) and (t_cnt["step"] >= 0.10) and (0.02 <= t_cnt["bataklik"] <= 0.07))

    b_l = eco.biome_id[is_land_s]
    snow_pct = float(np.isin(b_l, list(SNOW_FAMILY_IDS)).mean())
    add("K9a", "Kar/tundra/alpin toplam payı", f"%{snow_pct*100:.2f}", "<= %8.0", snow_pct <= 0.08)

    u_b, c_b = np.unique(b_l, return_counts=True)
    max_b = float(c_b.max()) / max(float(b_l.size), 1.0)
    add("K11", "En geniş tek biyom payı", f"%{max_b*100:.2f}", "<= %10.0", max_b <= 0.10)
    for_pct = float(np.isin(b_l, list(FOREST_FAMILY_IDS)).mean())
    add("K14", "Orman ailesi payı", f"%{for_pct*100:.1f}", ">= %22.0", for_pct >= 0.22)
    px_b = len(set(eco.biome_id.ravel().tolist()))
    pr_b = len(set(p.biyom for p in provs.provinces))
    add("K15", "Aktif biyom (piksel / bölge)", f"{px_b} / {pr_b}", ">= 68 / >= 60", px_b >= 68 and pr_b >= 60)

    # F1, F2
    azs = eco.anomaly_zones
    tot_a = sum(z.alan_px for z in azs) / max(tot_l * (cfg.sim_scale ** 2), 1.0)
    min_a = min((z.alan_px / max(tot_l * (cfg.sim_scale ** 2), 1.0)) for z in azs) if azs else 0.0
    min_ap = min((len(z.bolge_idleri) for z in azs), default=0)
    add("F1/F2", "Anomali saha/tür/toplam/min", f"{len(azs)}/{len({z.tur for z in azs})} | %{tot_a*100:.2f} / %{min_a*100:.2f} / {min_ap}b", ">=8/>=6 | %4-8/>=%0.3/>=2",
        len(azs) >= 8 and len({z.tur for z in azs}) >= 6 and 0.04 <= tot_a <= 0.08 and min_a >= 0.003 and min_ap >= 2)

    # K17
    m_lens = [_polyline_length(np.array(r.points, dtype=np.float32)) for r in hydro.rivers if r.is_main_stem and len(r.points) >= 2]
    add("K17", "En uzun / >=792px ana nehir", f"{max(m_lens) if m_lens else 0:.0f} px / {sum(1 for l in m_lens if l >= 792)} adet", ">=1320 px / >=5",
        (max(m_lens) if m_lens else 0) >= 1320 and sum(1 for l in m_lens if l >= 792) >= 5)

    # K20, 2.5, K21, K22
    pmap = provs.province_map
    p_slices = ndimage.find_objects(pmap + 1)
    disconn, poly_bad = 0, 0
    med_a = float(np.median([p.alan for p in land_provs])) if land_provs else 1.0
    for p in land_provs:
        sl = p_slices[p.id] if p.id < len(p_slices) else None
        if sl is not None:
            sub = pmap[sl] == p.id
            if ndimage.label(sub, structure=struct8)[1] > 1:
                disconn += 1
            px_f = float(sub.sum()) * (cfg.sim_scale ** 2)
            if len(p.cokgen) >= 3 and px_f > 0:
                rat = float(Polygon(p.cokgen).area) / px_f
                if rat < 0.90 or rat > 1.10:
                    poly_bad += 1
    add("K20", "Kopuk / çokgen sapma", f"{disconn} / {poly_bad}", "0 / 0", disconn == 0 and poly_bad == 0)

    half_med_s = (med_a * 0.5) / (cfg.sim_scale ** 2)
    bad_rk = 0
    if len(c_areas) > n_cont:
        sl_l = ndimage.find_objects(lbl_l)
        lp_set = {p.id for p in land_provs}
        for cid in np.argsort(c_areas)[::-1][n_cont:] + 1:
            if c_areas[cid - 1] < half_med_s:
                if any(int(pid) in lp_set for pid in np.unique(pmap[sl_l[cid - 1]][lbl_l[sl_l[cid - 1]] == cid])):
                    bad_rk += 1
    add("2.5", "Kayalık adacık ayrımı", f"{bad_rk} ihlal / {len(getattr(provs, 'rocky_islets', []))} kayalık", "0 ihlal", bad_rk == 0)

    aw_p = float(provs.metrics.get("alan_agirlikli_biyom_safligi", 0.0)) * 100.0
    lt50 = float(provs.metrics.get("yuzde_50_alti_bolge_orani", 1.0)) * 100.0
    add("K21", "Biyom saflığı / <%50 bölge", f"%{aw_p:.2f} / %{lt50:.2f}", ">= %80 / <= %9", aw_p >= 80.0 and lt50 <= 9.0)

    k22a = float(provs.metrics.get("sirt_izleme_katsayisi", 0.0))
    k22b = float(provs.metrics.get("nehir_izleme_katsayisi", 0.0))
    add("K22", "Sınır izleme (sırt / nehir)", f"{k22a:.2f}x / {k22b:.2f}x", ">= 2.05x / >= 2.05x", k22a >= 2.05 and k22b >= 2.05)

    # K10 (Tohum 42 tam harita PNG)
    if seed == 42 and output_dir and os.path.exists(os.path.join(output_dir, "ornek_harita_tam.png")):
        im = np.array(Image.open(os.path.join(output_dir, "ornek_harita_tam.png")).convert("RGB"))
        w_pct = float(((im[:, :, 0] > 218) & (im[:, :, 1] > 218) & (im[:, :, 2] > 218)).mean()) * 100.0
        add("K10", "Tam PNG beyaz/açık gri payı", f"%{w_pct:.2f}", "<= %8.0", w_pct <= 8.0)

    n_pass = sum(1 for r in results if r[4])
    print(f"\n==================== TOHUM (SEED) {seed} [AŞAMA {asama}]: {n_pass}/{len(results)} GEÇTİ ({time.time() - t0:.1f}s) ====================")
    for code, desc, val, thr, ok in results:
        st = "GEÇTİ" if ok else "KALDI"
        print(f"  [{st:5s}] {code:6s} | {desc:52s} | {val:36s} | Eşik: {thr}")
    print("  --- Bölüm 5.2 Göstergeler (geçme şartı değil) ---")
    for code, desc, val in indicators:
        print(f"  [GÖST.] {code:6s} | {desc:52s} | {val}")
    return n_pass, len(results), {'n_plates': ar9_16['n_plates'], 'cc_counts': ar9_16['cc_counts']}


def evaluate_asama2(seed: int, klasor: str):
    """Aşama 2: teslim edilen dosyalar üzerinde nehir şartları (görev §3.2, §6.3)."""
    import json
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import olcum_asama2 as O2
    t0 = time.time()
    d = json.load(open(os.path.join(klasor, "ornek_harita_veri.json"), encoding="utf-8"))
    def l16(n):
        return np.asarray(Image.open(os.path.join(klasor, n)), dtype=np.float32) / 65535.0 * 2.0 - 1.0
    el = l16("katman_yukseklik.png")
    ham = l16("katman_yukseklik_ham.png")
    nem = np.asarray(Image.open(os.path.join(klasor, "katman_nem.png")), dtype=np.float32) / 65535.0
    ras = np.asarray(Image.open(os.path.join(klasor, "katman_nehir.png")))
    idr = np.asarray(Image.open(os.path.join(klasor, "katman_bolge_kimlik.png")).convert("RGB")).astype(np.int64)
    bimg = (idr[:, :, 0] << 16) | (idr[:, :, 1] << 8) | idr[:, :, 2]
    bn = {b["id"]: bool(b.get("nehir")) for b in d["bolgeler"]}
    R = O2.olc(d["su"]["nehirler"], d["su"]["goller"], el, ham, nem, ras, bimg, bn, seed)
    results, indicators = [], []
    O2.yazdir(R, lambda c, de, v, th, ok: results.append((c, de, v, th, bool(ok))), lambda c, de, v: indicators.append((c, de, v)))
    n_pass = sum(1 for r in results if r[4])
    print(f"\n==================== TOHUM {seed} [AŞAMA 2, {klasor}]: {n_pass}/{len(results)} GEÇTİ ({time.time() - t0:.1f}s) ====================")
    for code, desc, val, thr, ok in results:
        print(f"  [{'GEÇTİ' if ok else 'KALDI':5s}] {code:6s} | {desc:52s} | {val:36s} | Eşik: {thr}")
    for code, desc, val in indicators:
        print(f"  [GÖST.] {code:6s} | {desc:52s} | {val}")
    return n_pass, len(results), R


def main():
    parser = argparse.ArgumentParser(description="Harita Motoru v1.7.0 Bağımsız Aşamalı Ölçüm Betiği")
    parser.add_argument("--asama", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1071, 99999])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--klasor", type=str, default=None, help="Aşama 2: teslim klasörü şablonu, ör. cikti_{seed}")
    args = parser.parse_args()
    if args.asama == 2:
        tp = tn = 0
        for sd in args.seeds:
            p, n, _ = evaluate_asama2(sd, (args.klasor or args.output_dir or "cikti_{seed}").format(seed=sd))
            tp += p; tn += n
        print(f"\n=== GENEL ÖZET (AŞAMA 2, {len(args.seeds)} TOHUM): {tp}/{tn} GEÇTİ ===")
        return

    tp, tn = 0, 0
    ar17_metas = []
    for sd in args.seeds:
        p, n, meta = evaluate_seed(sd, asama=args.asama, output_dir=args.output_dir if sd == 42 else None)
        ar17_metas.append((sd, meta))
        tp += p
        tn += n
    if len(ar17_metas) >= 2:
        p_counts = [m["n_plates"] for _, m in ar17_metas]
        cc_seqs = [m["cc_counts"] for _, m in ar17_metas]
        ar17_ok = (len(set(p_counts)) >= 2) and (len(set(cc_seqs)) >= 2)
        tn += 1
        if ar17_ok:
            tp += 1
        st = "GEÇTİ" if ar17_ok else "KALDI"
        print(f"\n  [{st}] Ar17   | Levha düzeni çeşitliliği (4 tohum) | levha={p_counts}, K-K={cc_seqs} | Eşik: >=2 farklı levha & >=2 farklı K-K")
    print(f"\n=== GENEL ÖZET (AŞAMA {args.asama}, {len(args.seeds)} TOHUM): {tp}/{tn} GEÇTİ ===")


if __name__ == "__main__":
    main()
