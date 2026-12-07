"""Aşama 2 (nehirler) ölçümleri — görev dosyası §3.2 ve §6.3 tanımlarıyla.

Teslim edilen dosyalar üzerinde çalışır: ornek_harita_veri.json, katman_yukseklik.png, katman_yukseklik_ham.png,
katman_nem.png, katman_nehir.png, katman_bolge_kimlik.png. `olc(...)` aynı ölçümleri bellekteki dizilerle de yapar.
"""
import numpy as np
import cv2
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree
from shapely.prepared import prep


def _rs(p, step):
    p = np.asarray(p, float)
    if len(p) < 2:
        return p, np.zeros(len(p))
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < 1e-9:
        return p[:1], np.zeros(1)
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]), t


def _length(p):
    p = np.asarray(p, float)
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def _sample(img, p):
    H, W = img.shape
    x = np.clip(np.round(p[:, 0]).astype(int), 0, W - 1)
    y = np.clip(np.round(p[:, 1]).astype(int), 0, H - 1)
    return img[y, x]


def _kesit(zs, pts, coastd):
    """Kesit testi: (yamaç, sırt, sayılan) bayrak dizileri."""
    if len(pts) < 3:
        return np.zeros(0, bool), np.zeros(0, bool), np.zeros(0, bool)
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1])[:, None], 1e-9)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    zc = ndimage.map_coordinates(zs, [pts[:, 1], pts[:, 0]], order=1, mode="nearest")
    pl = pts + 16 * nrm
    pr = pts - 16 * nrm
    zl = ndimage.map_coordinates(zs, [pl[:, 1], pl[:, 0]], order=1, mode="nearest")
    zr = ndimage.map_coordinates(zs, [pr[:, 1], pr[:, 0]], order=1, mode="nearest")
    lo_l = zl < zc - 0.004
    lo_r = zr < zc - 0.004
    ok = _sample(coastd, pts) > 20
    return ((lo_l ^ lo_r) & ok), ((lo_l & lo_r) & ok), ok


def olc(rivers, lakes, elev, ham, nem, raster, bolge_img=None, bolge_nehir=None, tohum=None):
    """rivers: JSON nehir sözlükleri (cizgi, genislik, akis, bagli_oldugu_nehir_id, dagitici, agiz_turu, ...)."""
    R = {}
    H, W = elev.shape
    land = elev > 0
    coastd = ndimage.distance_transform_edt(land).astype(np.float32)
    zs_f = ndimage.gaussian_filter(elev, 4)
    zs_h = ndimage.gaussian_filter(ham, 4)
    byid = {r["id"]: r for r in rivers}
    P = {r["id"]: np.asarray(r["cizgi"], float) for r in rivers}
    dag = {r["id"]: bool(r.get("dagitici", False)) for r in rivers}

    # N-T1
    d_t1 = []
    for r in rivers:
        pid = r["bagli_oldugu_nehir_id"]
        if pid is None or pid < 0 or dag[r["id"]] or len(P[r["id"]]) < 2:
            continue
        ls = LineString(P[pid])
        d_t1.append(ls.distance(Point(P[r["id"]][0])))
    R["N-T1"] = (max(d_t1) if d_t1 else 0.0, len(d_t1))

    # N-T2
    geoms = [LineString(P[r["id"]]) if len(P[r["id"]]) > 1 else Point(P[r["id"]][0]) for r in rivers]
    ids = [r["id"] for r in rivers]
    tree = STRtree(geoms)
    pairs = tree.query(geoms, predicate="dwithin", distance=1.0)
    ihlal = 0
    ornek = []
    for a, b in zip(*pairs):
        if a >= b:
            continue
        ra, rb = rivers[a], rivers[b]
        pa, pb = ra["bagli_oldugu_nehir_id"], rb["bagli_oldugu_nehir_id"]
        kardes_dag = dag[ids[a]] and dag[ids[b]] and pa == pb
        if pa == ids[b] or pb == ids[a] or kardes_dag:
            # kol–ana nehir çifti; aynı deltanın dağıtıcı kolları da tepe noktasında birleşir
            child, par = (a, b) if (pa == ids[b] or kardes_dag) else (b, a)
            ln = geoms[child].intersection(geoms[par].buffer(1.0)).length
            if ln > 8.0:
                ihlal += 1
                ornek.append((ids[child], ids[par], round(ln, 1)))
        else:
            # aynı ebeveynin kardeşleri aynı noktada birleşebilir: ağız noktaları dışında 1 px yakınlık ihlaldir
            ihlal += 1
            ornek.append((ids[a], ids[b], "yakin"))
    R["N-T2"] = (ihlal, ornek[:6])

    # N-T3
    d_t3 = []
    for r in rivers:
        if r["bagli_oldugu_nehir_id"] >= 0 or r.get("agiz_turu") == "gol" or len(P[r["id"]]) < 1:
            continue
        x, y = P[r["id"]][0]
        d_t3.append(float(coastd[int(np.clip(round(y), 0, H - 1)), int(np.clip(round(x), 0, W - 1))]))
    R["N-T3"] = (max(d_t3) if d_t3 else 0.0, float(np.median(d_t3)) if d_t3 else 0.0, len(d_t3))

    # N-T4
    polys = [(lk, Polygon(lk["cokgen"])) for lk in lakes if len(lk.get("cokgen", [])) >= 3]
    ptree = STRtree([pg for _, pg in polys]) if polys else None
    inside = 0.0
    if ptree is not None:
        for r in rivers:
            p, _ = _rs(P[r["id"]], 2.0)
            if len(p) == 0:
                continue
            pts = [Point(x, y) for x, y in p]
            hit = ptree.query(pts, predicate="within")
            inside += 2.0 * len(set(hit[0].tolist()))
    cik_hata = sum(1 for lk in lakes if lk.get("cikan_nehir") is not None and isinstance(lk.get("cikan_nehir"), list) and len(lk["cikan_nehir"]) > 1)
    cikissiz_tuzsuz = sum(1 for lk in lakes if (lk.get("cikan_nehir") in (None, -1, [])) and not lk.get("tuz_golu", False))
    R["N-T4"] = (inside, cik_hata, cikissiz_tuzsuz, len(lakes), sum(1 for lk in lakes if lk.get("tuz_golu")))

    # N-T5
    sea_len = 0.0
    for r in rivers:
        p, t = _rs(P[r["id"]], 2.0)
        if len(p) == 0:
            continue
        v = _sample(elev, p) <= 0
        if r.get("agiz_turu") in ("delta", "halic") or dag[r["id"]]:
            v &= t > 6.0
        sea_len += 2.0 * v.sum()
    R["N-T5"] = sea_len

    # R1, N-H1, N-H2
    up10 = up03 = 0
    yam = sirt = say = 0
    vadi = say_h = 0
    for r in rivers:
        p, _ = _rs(P[r["id"]], 4.0)
        if len(p) < 2:
            continue
        el = _sample(elev, p)
        cm = np.maximum.accumulate(el)
        mu = float((cm - el).max())
        up10 += mu > 0.10
        up03 += mu > 0.03
        y1, s1, ok1 = _kesit(zs_f, p, coastd)
        yam += y1.sum(); sirt += s1.sum(); say += ok1.sum()
        y2, s2, ok2 = _kesit(zs_h, p, coastd)
        vadi += (ok2 & ~y2 & ~s2).sum(); say_h += ok2.sum()
    R["R1"] = (up10, up03)
    R["N-H1"] = (yam / max(say, 1), int(sirt))
    R["N-H2"] = vadi / max(say_h, 1)

    # N-H3
    lvals = elev[land]
    q60, q86 = np.quantile(lvals, 0.60), np.quantile(lvals, 0.86)
    lk_union = None
    if polys:
        from shapely.ops import unary_union
        lk_union = prep(unary_union([pg.buffer(3.0) for _, pg in polys]))
    ok3 = n3 = 0
    for r in rivers:
        if r["bagli_oldugu_nehir_id"] >= 0 or dag[r["id"]]:
            continue
        L = _length(P[r["id"]])
        if L < 600:
            continue
        n3 += 1
        sx, sy = P[r["id"]][-1]
        hi = _sample(elev, np.array([[sx, sy]]))[0] > q60
        inl = lk_union is not None and lk_union.contains(Point(sx, sy))
        ok3 += hi or inl
    R["N-H3"] = (ok3 / max(n3, 1), ok3, n3)

    # N-H4, N-H5 (1 px rasterleştirme)
    r1 = np.zeros((H, W), np.uint8)
    for r in rivers:
        p = P[r["id"]]
        if len(p) > 1:
            cv2.polylines(r1, [np.round(p * 16).astype(np.int32).reshape(-1, 1, 2)], False, 1, 1, cv2.LINE_8, shift=4)
    rv = (r1 > 0) & land
    R["N-H4"] = float((rv & (elev >= q86)).sum()) / max(float(rv.sum()), 1.0)
    m1, m2 = np.quantile(nem[land], [1 / 3, 2 / 3])
    hum = land & (nem >= m2)
    ar = land & (nem < m1)
    dh = rv[hum].mean()
    da = rv[ar].mean()
    R["N-H5"] = (dh / max(da, 1e-12), dh, da)

    # N-H6
    par = tot = 0
    for r in rivers:
        p, t = _rs(P[r["id"]], 4.0)
        if len(p) == 0:
            continue
        keep = t > 60.0
        if not keep.any():
            continue
        cd = _sample(coastd, p[keep])
        par += (cd < 14).sum(); tot += keep.sum()
    R["N-H6"] = par / max(tot, 1)

    # Ri1, Ri2, N2, N3, K17
    snap = segs = sharp = turns = 0
    for r in rivers:
        p, _ = _rs(P[r["id"]], 12.0)
        if len(p) < 3:
            continue
        v = np.diff(p, axis=0)
        ln = np.hypot(v[:, 0], v[:, 1])
        v = v[ln > 1e-3]
        if len(v) < 2:
            continue
        a = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180
        dmin = np.min([np.minimum(np.abs(a - g), 180 - np.abs(a - g)) for g in (0, 45, 90, 135, 180)], axis=0)
        snap += (dmin < 3).sum(); segs += len(a)
        c = (v[:-1] * v[1:]).sum(1) / np.maximum(np.hypot(*v[:-1].T) * np.hypot(*v[1:].T), 1e-9)
        sharp += (np.degrees(np.arccos(np.clip(c, -1, 1))) >= 35).sum(); turns += len(c)
    R["Ri1"] = snap / max(segs, 1)
    R["Ri2"] = sharp / max(turns, 1)
    st = tw = 0
    wp = 25
    for r in rivers:
        p, _ = _rs(P[r["id"]], 10.0)
        n = len(p)
        for i in range(0, n - wp + 1):
            wv = p[i:i + wp]
            v = wv[-1] - wv[0]
            vl = np.hypot(*v)
            tw += 1
            if vl < 1e-3:
                continue
            rel = wv - wv[0]
            if (np.abs(rel[:, 0] * v[1] - rel[:, 1] * v[0]) / vl).max() < 3.0:
                st += 1
    R["N2"] = st / max(tw, 1)
    sins, mains = [], []
    for r in rivers:
        if r["bagli_oldugu_nehir_id"] >= 0 or dag[r["id"]]:
            continue
        L = _length(P[r["id"]])
        mains.append(L)
        if L > 400:
            ch = np.hypot(*(P[r["id"]][-1] - P[r["id"]][0]))
            if ch > 1:
                sins.append(L / ch)
    R["N3"] = float(np.median(sins)) if sins else 0.0
    R["K17"] = (max(mains) if mains else 0.0, sum(1 for L in mains if L >= 792))

    # N-G1
    gy, gx = np.gradient(ndimage.gaussian_filter(elev, 3))
    slope = np.hypot(gx, gy)
    win = []
    for r in rivers:
        p, t = _rs(P[r["id"]], 2.0)
        if len(p) < 101:
            continue
        sl = _sample(slope, p)
        for i0 in range(0, len(p) - 100, 50):
            a, b = p[i0], p[i0 + 100]
            ch = np.hypot(*(b - a))
            win.append((200.0 / max(ch, 1e-6), float(np.median(sl[i0:i0 + 101]))))
    if len(win) >= 9:
        wa = np.array(win)
        o = np.argsort(wa[:, 1])
        k = len(o) // 3
        lo = float(np.median(wa[o[:k], 0]))
        hi = float(np.median(wa[o[-k:], 0]))
        R["N-G1"] = (lo, hi, lo - hi, len(win))
    else:
        R["N-G1"] = (0.0, 0.0, 0.0, len(win))

    # N-G3
    ok_a = n_a = 0
    for r in rivers:
        pid = r["bagli_oldugu_nehir_id"]
        if pid < 0 or dag[r["id"]]:
            continue
        p = P[r["id"]]
        L = _length(p)
        if L < 31:
            continue
        rs, t = _rs(p, 1.0)
        a = rs[30] if len(rs) > 30 else rs[-1]
        dv = rs[0] - a
        pp = P[pid]
        i = int(np.argmin(np.hypot(*(pp - rs[0]).T)))
        dm = pp[max(i - 3, 0)] - pp[min(i + 3, len(pp) - 1)]
        c = np.dot(dv, dm) / max(np.hypot(*dv) * np.hypot(*dm), 1e-9)
        n_a += 1
        ok_a += np.degrees(np.arccos(np.clip(c, -1, 1))) <= 100
    R["N-G3"] = (ok_a / max(n_a, 1), n_a)

    # N-W1, N-W2
    ws, qs = [], []
    dec = 0
    wmax = 0.0
    kisa_max = 0.0
    kaynak_max = 0.0
    for r in rivers:
        wd = np.asarray(r["genislik"], float)
        q = np.asarray(r.get("akis", []), float)
        if len(q) == len(wd):
            ws.append(wd); qs.append(q)
        dec += int((wd[:-1] < wd[1:] - 0.05).sum())
        wmax = max(wmax, wd.max())
        if _length(P[r["id"]]) < 300:
            kisa_max = max(kisa_max, wd.max())
        if not r.get("kaynak_gol") and not dag[r["id"]]:
            kaynak_max = max(kaynak_max, wd[-1])
    rho = spearmanr(np.concatenate(ws), np.concatenate(qs)).correlation if ws else 0.0
    R["N-W1"] = (float(rho), dec)
    R["N-W2"] = (wmax, kisa_max, kaynak_max)
    R["N-W3"] = (sum(1 for r in rivers if r.get("agiz_turu") == "delta"), sum(1 for r in rivers if r.get("agiz_turu") == "halic"),
                 sum(1 for r in rivers if dag[r["id"]]))

    # N-V1
    if raster is not None:
        rv_m = raster > 0
        dtr = ndimage.distance_transform_edt(~rv_m)
        worst1 = 0.0
        allp, allw = [], []
        for r in rivers:
            p, _ = _rs(P[r["id"]], 1.0)
            if len(p) == 0:
                continue
            worst1 = max(worst1, float(ndimage.map_coordinates(dtr, [p[:, 1], p[:, 0]], order=0).max()))
            wd = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(r["genislik"])), r["genislik"])
            allp.append(p); allw.append(wd)
        AP = np.vstack(allp); AW = np.concatenate(allw)
        ys, xs = np.where(rv_m)
        dd, ii = cKDTree(AP).query(np.column_stack([xs, ys]), k=8)
        bad = (~(dd <= AW[ii] / 2 + 1.0 + 0.5).any(axis=1)).sum()
        R["N-V1"] = (worst1, int(bad), int(len(xs)))
    # N-V3
    if bolge_img is not None and bolge_nehir is not None and raster is not None:
        ids_r = set(np.unique(bolge_img[raster > 0]).tolist())
        ids_j = set(k for k, v in bolge_nehir.items() if v)
        R["N-V3"] = (len(ids_r ^ ids_j), len(ids_r), len(ids_j))
    return R


def yazdir(R, ekle, ekle_g):
    t1 = R["N-T1"]; ekle("N-T1", "Kol ağzı ↔ ana nehir orta hattı (en büyük)", f"{t1[0]:.3f} px ({t1[1]} kol)", "<= 0,5 px", t1[0] <= 0.5)
    ekle("N-T2", "Kesişen / üst üste binen nehir çifti", f"{R['N-T2'][0]} {R['N-T2'][1][:3] if R['N-T2'][0] else ''}", "0", R["N-T2"][0] == 0)
    t3 = R["N-T3"]; ekle("N-T3", "Ana gövde ağzı ↔ kıyı (en büyük / medyan)", f"{t3[0]:.2f} / {t3[1]:.2f} px ({t3[2]})", "<= 1 px", t3[0] <= 1.0)
    t4 = R["N-T4"]; ekle("N-T4", "Göl içi nehir / >1 çıkış / çıkışsız-tuzsuz", f"{t4[0]:.0f} px / {t4[1]} / {t4[2]} ({t4[3]} göl, {t4[4]} tuz)", "0 / 0 / 0", t4[0] == 0 and t4[1] == 0 and t4[2] == 0)
    ekle("N-T5", "Deniz üstü nehir uzunluğu", f"{R['N-T5']:.0f} px", "0", R["N-T5"] == 0)
    r1 = R["R1"]; ekle("R1", "Yokuş çıkan nehir (>0,10 / >0,03)", f"{r1[0]} / {r1[1]}", "0 / <= 3", r1[0] == 0 and r1[1] <= 3)
    h1 = R["N-H1"]; ekle("N-H1", "Yamaç boyunca akış / sırt", f"%{h1[0]*100:.2f} / {h1[1]}", "<= %5 / 0", h1[0] <= 0.05 and h1[1] == 0)
    ekle("N-H2", "Vadi önceliği (ham arazide vadi tabanı)", f"%{R['N-H2']*100:.1f}", ">= %80", R["N-H2"] >= 0.80)
    h3 = R["N-H3"]; ekle("N-H3", "Uzun ana gövde kaynağı yüksekte/gölde", f"%{h3[0]*100:.0f} ({h3[1]}/{h3[2]})", ">= %70", h3[0] >= 0.70)
    ekle("N-H4", "Dağ drenajı payı", f"%{R['N-H4']*100:.1f}", ">= %10", R["N-H4"] >= 0.10)
    h5 = R["N-H5"]; ekle("N-H5", "Nemli ÷ kurak nehir yoğunluğu", f"{h5[0]:.2f}", ">= 2,0", h5[0] >= 2.0)
    ekle("N-H6", "Kıyıya paralel akış", f"%{R['N-H6']*100:.2f}", "<= %1,5", R["N-H6"] <= 0.015)
    ekle("Ri1", "Izgara yönüne yapışma (12 px)", f"%{R['Ri1']*100:.1f}", "<= %18", R["Ri1"] <= 0.18)
    ekle("Ri2", ">=35° ani dönüş (12 px)", f"%{R['Ri2']*100:.2f}", "<= %5", R["Ri2"] <= 0.05)
    ekle("N2", "Nehir düz payı", f"%{R['N2']*100:.2f}", "<= %0,5", R["N2"] <= 0.005)
    ekle("N3", "Ana nehir (>400 px) kıvrım medyanı", f"{R['N3']:.3f}", ">= 1,25", R["N3"] >= 1.25)
    g1 = R["N-G1"]; ekle("N-G1", "Kıvrım: düşük eğim / yüksek eğim / fark", f"{g1[0]:.3f} / {g1[1]:.3f} / {g1[2]:+.3f}", ">= 1,25 / — / >= 0,10", g1[0] >= 1.25 and g1[2] >= 0.10)
    g3 = R["N-G3"]; ekle("N-G3", "Birleşme açısı <=100°", f"%{g3[0]*100:.1f} ({g3[1]} kol)", ">= %95", g3[0] >= 0.95)
    w1 = R["N-W1"]; ekle("N-W1", "Genişlik–akış Spearman / aşağı akışta daralma", f"{w1[0]:.3f} / {w1[1]}", ">= 0,95 / 0", w1[0] >= 0.95 and w1[1] == 0)
    w2 = R["N-W2"]; ekle("N-W2", "En geniş / kısa nehir en geniş / kaynak", f"{w2[0]:.2f} / {w2[1]:.2f} / {w2[2]:.2f} px", "<= 8 / <= 3 / <= 1", w2[0] <= 8 and w2[1] <= 3 and w2[2] <= 1)
    k = R["K17"]; ekle("K17", "En uzun / >=792 px ana nehir", f"{k[0]:.0f} px / {k[1]}", ">= 1320 / >= 5", k[0] >= 1320 and k[1] >= 5)
    w3 = R["N-W3"]; ekle_g("N-W3", "Delta / haliç / dağıtıcı kol", f"{w3[0]} / {w3[1]} / {w3[2]}")
    if "N-V1" in R:
        v1 = R["N-V1"]; ekle("N-V1", "Çizim = veri (nokta→piksel en büyük / sapan piksel)", f"{v1[0]:.2f} px / {v1[1]} / {v1[2]}", "<= 1 px / 0", v1[0] <= 1.0 and v1[1] == 0)
    if "N-V3" in R:
        v3 = R["N-V3"]; ekle("N-V3", "Bölge nehir bayrağı = katman_nehir (fark)", f"{v3[0]} ({v3[1]} / {v3[2]})", "0", v3[0] == 0)
