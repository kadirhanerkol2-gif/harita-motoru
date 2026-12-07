"""Hidroloji v1.7.0-b: nehirler araziden doğar.

Süreç zinciri (hepsi sim ızgarasında, 2200×1500; geometri orta düzey koordinatında, 4400×3000):
  1. Buzul aşındırması: soğuk ve yüksek dağlarda, kaynak derelerinin başında küçük sirk çanakları.
  2. Öncelikli taşkın + tek alıcılı akış ağacı (C çekirdeği, `hydro_route`). Doldurulan çukurlar göl adayıdır.
  3. Akış: yağış (nem) ve orografik artışla ağırlıklı birikim (`hydro_accumulate`).
  4. Göller: yeterince derin ve geniş çukurlar. Su bütçesi (giren akış ↔ buharlaşma) açıksa göl taşma noktasından
     tek çıkışla boşalır; kapalıysa tuz gölüdür, çıkışı yoktur ve yüzeyi bütçeye göre küçülür.
  5. Kanal ağı: eğim–alan eşiği (A·S^θ). Dikte küçük havzalar da dere başlatır; kurak bölgede akış az olduğundan ağ seyrek.
  6. Ağaç ayrıştırma: her ağızdan yukarı, birleşimde en büyük akışlı dal ana gövde; diğerleri kol.
  7. Geometri: D8 yolu düzgünleştirilir; ova kesimlerinde menderes göçü (Howard–Knutson eğrilik modeli) çalışır.
     Dalga boyu nehrin akışıyla ölçeklenir; sabit dalga boylu bir desen eklenmez.
     Her nehir yalnızca kendi Voronoi hücresinde ve kendi taşkın düzlüğünde göç eder; nehirler kesişmez.
  8. Kollar, ana nehrin son yoluna tam olarak (izdüşüm noktasına) bağlanır.
  9. Ağızlar: büyük nehirlerde koşula göre delta (dağıtıcı kollar, çökelti yelpazesi) ya da haliç (boğulmuş vadi).
 10. Hafif yatak oyması: tekdüze azalan yatak profili, yumuşak kenarlı kesit.
"""

from dataclasses import dataclass, field
import ctypes
import numpy as np
import cv2
from scipy import ndimage
from scipy.spatial import cKDTree
from .config import MapConfig, make_rng
from .tectonics import TectonicOutput, _get_fastscape_lib
from .climate import ClimateOutput


# ---------------------------------------------------------------- parametreler
AKIS_NEM0 = 0.15        # bu nemin altında yüzey akışı yok
AKIS_US = 2.0           # akış = ((nem - AKIS_NEM0) / (1 - AKIS_NEM0)) ^ AKIS_US
AKIS_OROG = 1.5         # yüksekliğe bağlı orografik artış (doruklarda 1 + AKIS_OROG kat)
KANAL_Q = 250.0         # düz arazide kanal başlatan akış
KANAL_EGIM_US = 1.5     # eğim–alan eşiği üssü: Q_eşik = KANAL_Q · (S_ref / S)^θ  (S > S_ref ise)
KANAL_Q_MIN = 3.0       # en dik yerde bile en az bu kadar akış
KOL_MIN_HUCRE = 5       # bundan kısa kollar atılır (sim hücresi)
GOL_DERIN = 5e-4        # göl sayılması için en büyük çukur derinliği
GOL_ALAN = 20           # göl sayılması için en küçük alan (sim px)
BUHAR = 0.55            # birim göl yüzeyinin buharlaştırdığı akış: BUHAR · (0,3 + sıcaklık) · (1,15 − nem)
TUZ_MIN_ALAN = 8
SIRK_SICAKLIK = 0.30    # buzul aşındırması bu sıcaklığın altında
SIRK_ARALIK = 70        # sirkler arası en az uzaklık (sim px)
SIRK_MAKS = 10
GENISLIK_MAKS = 8.0     # orta düzey px
GENISLIK_KAYNAK = 0.9
GENISLIK_KISA = 3.0     # 300 px'ten kısa nehirlerin tavanı
MENDERES_ADIM = 260     # göç adımı sayısı
MENDERES_ACI = 1.25     # ova kesiminde yön sapmasının tipik genliği (rad)
MENDERES_EGIM = 4e-4    # bu yatak eğiminin (orta düzey px başına) üstünde göç yok
MENDERES_TASKIN = 0.0035# taşkın düzlüğü: kanal yüksekliğinin en çok bu kadar üstü
DELTA_ESIK = 0.50       # en büyük akışın bu payını aşan ağızlar delta/haliç adayıdır


@dataclass
class RiverSegment:
    id: int
    points: list          # [[x_full, y_full], ...] ağızdan (0) kaynağa (-1) sıralı
    widths: list          # her noktada toplam genişlik (orta düzey px)
    elevations: list      # her noktada oyulmuş yatak yüksekliği
    is_main_stem: bool    # denize ya da göle dökülen gövde
    parent_id: int        # bağlandığı nehir (-1: denize ya da göle dökülür)
    flow_max: float
    flows: list = field(default_factory=list)   # her noktada akış
    distributary: bool = False                  # delta dağıtıcı kolu
    mouth_type: str = ""                        # "deniz", "gol", "kol", "delta", "halic", "dagitici"
    lake_in: int = 0                            # döküldüğü göl
    lake_out: int = 0                           # çıktığı göl (kaynak göl)
    belt: list = field(default_factory=list)    # taşkın düzlüğü yarı genişliği (orta düzey px), menderesli kesimde > 0


@dataclass
class LakeInfo:
    id: int
    center: tuple
    area_px: int
    is_glacial: bool
    elevation: float
    polygon: list
    is_salt: bool = False
    inflow_rivers: list = field(default_factory=list)
    outflow_river: int = -1


@dataclass
class HydrologyOutput:
    carved_elevation: np.ndarray  # float32, sim ızgarası
    river_mask: np.ndarray        # float32, sim ızgarasında nehir genişliği (orta düzey px)
    major_river_mask: np.ndarray  # bool, sim ızgarası
    lake_mask: np.ndarray         # int32 (0 = yok, >0 göl numarası)
    glacial_lake_mask: np.ndarray # bool
    flow_acc: np.ndarray          # float32 akış birikimi
    coastal_type: np.ndarray      # int32 (0 yok, 1 falez, 2 kumsal, 3 koy/haliç)
    rivers: list
    lakes: list
    river_raster: np.ndarray = None   # uint8, orta düzey (4400×3000): katman_nehir.png
    mouth_info: list = field(default_factory=list)


# ---------------------------------------------------------------- C çekirdeği
def _P(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def _route(z):
    lib = _get_fastscape_lib()
    if lib is None:
        raise RuntimeError("C çekirdeği (_fastscape.c) derlenemedi; gcc gerekli (KULLANIM_KLAVUZU.md).")
    h, w = z.shape
    z = np.ascontiguousarray(z, np.float32)
    filled = np.zeros_like(z)
    recv = np.full(z.size, -1, np.int32)
    order = np.zeros(z.size, np.int32)
    n = np.zeros(1, np.int32)
    rc = lib.hydro_route(h, w, _P(z, ctypes.c_float), _P(filled, ctypes.c_float), _P(recv, ctypes.c_int32),
                         _P(order, ctypes.c_int32), _P(n, ctypes.c_int32))
    if rc != 0:
        raise RuntimeError("hydro_route başarısız")
    return filled, recv, order[: int(n[0])].copy()


def _accumulate(order, recv, weight, sink=None):
    lib = _get_fastscape_lib()
    acc = np.ascontiguousarray(weight.ravel(), np.float32).copy()
    sink = np.zeros(acc.size, np.uint8) if sink is None else np.ascontiguousarray(sink.ravel(), np.uint8)
    lib.hydro_accumulate(len(order), _P(order, ctypes.c_int32), _P(recv, ctypes.c_int32), _P(sink, ctypes.c_uint8), _P(acc, ctypes.c_float))
    return acc


# ---------------------------------------------------------------- 1. buzul sirkleri
def _glacial_cirques(z, land, temp, runoff, q86, rng):
    """Soğuk dağlarda kaynak derelerinin başına küçük, eşikli (riegel) buzul çanakları oyar."""
    h, w = z.shape
    filled, recv, order = _route(z)
    acc = _accumulate(order, recv, runoff).reshape(h, w)
    gy, gx = np.gradient(ndimage.gaussian_filter(z, 1.5))
    slope = np.hypot(gx, gy)
    cand = land & (temp <= SIRK_SICAKLIK) & (z >= q86) & (acc >= 4.0) & (acc <= 40.0) & (slope > 0.004)
    ys, xs = np.where(cand)
    if len(ys) == 0:
        return z, []
    pri = rng.random(len(ys)) + 0.5 * (1.0 - temp[ys, xs] / SIRK_SICAKLIK)
    ordr = np.argsort(-pri)
    chosen = []
    for k in ordr:
        y, x = int(ys[k]), int(xs[k])
        if all((y - cy) ** 2 + (x - cx) ** 2 >= SIRK_ARALIK ** 2 for cy, cx in chosen):
            chosen.append((y, x))
            if len(chosen) >= SIRK_MAKS:
                break
    z2 = z.copy()
    sites = []
    for (y, x) in chosen:
        r = int(recv[y * w + x])
        if r < 0:
            continue
        dy, dx = r // w - y, r % w - x
        nrm = np.hypot(dx, dy)
        ux, uy = dx / nrm, dy / nrm                      # akış yönü
        a = 3.2 + 1.6 * rng.random()                      # uzun eksen (akış yönünde)
        b = a * (0.65 + 0.2 * rng.random())
        cx, cy = x + 0.6 * a * ux, y + 0.6 * a * uy       # çanak merkezi kaynağın biraz aşağısında
        lx, ly = cx + a * ux, cy + a * uy                 # eşik (dudak) noktası
        z_lip = float(ndimage.map_coordinates(z, [[ly], [lx]], order=1)[0])
        d = 0.0035 + 0.003 * rng.random()
        R = int(np.ceil(a + 3))
        y0, y1, x0, x1 = max(int(cy) - R, 0), min(int(cy) + R + 1, h), max(int(cx) - R, 0), min(int(cx) + R + 1, w)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        px, py = xx - cx, yy - cy
        u = (px * ux + py * uy) / a
        v = (-px * uy + py * ux) / b
        rho = np.sqrt(u * u + v * v)
        bowl = z_lip - d * np.clip(1.0 - rho ** 2, 0.0, 1.0)
        # çanak dışına yumuşak geçiş: 1 < rho < 1.6 arasında başlangıç yüzeyine karışır
        t = np.clip((rho - 1.0) / 0.6, 0.0, 1.0)
        t = t * t * (3 - 2 * t)
        sub = z2[y0:y1, x0:x1]
        target = np.where(rho <= 1.0, bowl, (1 - t) * np.minimum(sub, z_lip) + t * sub)
        z2[y0:y1, x0:x1] = np.where(land[y0:y1, x0:x1], np.minimum(sub, target), sub)
        sites.append((cy, cx))
    return z2, sites


# ---------------------------------------------------------------- 4. göller
def _find_lakes(z, filled, recv, order, land, temp, moist, runoff, cirque_sites):
    h, w = z.shape
    dep = np.where(land, filled - z, 0.0)
    lab, n = ndimage.label(dep > 1e-5, structure=np.ones((3, 3), bool))
    if n == 0:
        return np.zeros((h, w), np.int32), [], np.zeros(h * w, np.uint8)
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(dep), lab, idx)
    maxd = ndimage.maximum(dep, lab, idx)
    keep = (maxd >= GOL_DERIN) & (area >= GOL_ALAN)
    # sirk çanakları küçük de olsa göldür
    for (cy, cx) in cirque_sites:
        l = lab[int(round(cy)), int(round(cx))]
        if l > 0 and maxd[l - 1] >= 1e-3:
            keep[l - 1] = True
    lake = np.zeros((h, w), np.int32)
    lakes = []
    acc0 = _accumulate(order, recv, runoff).reshape(h, w)
    sink = np.zeros(h * w, np.uint8)
    lid = 0
    slices = ndimage.find_objects(lab)
    for k in np.where(keep)[0]:
        sl = slices[k]
        m = lab[sl] == k + 1
        # su bütçesi: göle giren akış = gölden çıkan hücrelerin en büyük birikimi
        ys, xs = np.where(m)
        gy, gx = ys + sl[0].start, xs + sl[1].start
        cells = gy * w + gx
        r = recv[cells]
        inlake = np.zeros(len(cells), bool)
        valid = r >= 0
        inlake[valid] = lab.ravel()[r[valid]] == k + 1
        out_c = cells[valid & ~inlake]
        q_in = float(acc0.ravel()[out_c].max()) if len(out_c) else float(acc0.ravel()[cells].max())
        t_m = float(temp[gy, gx].mean())
        m_m = float(moist[gy, gx].mean())
        e_rate = BUHAR * (0.3 + t_m) * max(1.15 - m_m, 0.05)
        is_glacial = any(abs(cy - gy.mean()) < 8 and abs(cx - gx.mean()) < 8 for cy, cx in cirque_sites)
        salt = (q_in < e_rate * len(cells)) and not is_glacial
        if salt:
            # kapalı havza: yüzey, buharlaşma girdiyi dengeleyene kadar küçülür (çanağın en derin kısmı)
            zc = z[gy, gx]
            srt = np.argsort(zc)
            n_keep = int(np.clip(q_in / max(e_rate, 1e-6), TUZ_MIN_ALAN, len(cells)))
            sel = srt[:n_keep]
            # çanağın tabanından bağlı kalan bölüm
            tmp = np.zeros(m.shape, bool)
            tmp[ys[sel], xs[sel]] = True
            l2, n2 = ndimage.label(tmp, structure=np.ones((3, 3), bool))
            if n2 > 1:
                big = np.argmax(np.bincount(l2.ravel())[1:]) + 1
                tmp = l2 == big
            lid += 1
            lake[sl][tmp] = lid
            sink[cells] = 1                     # bütün çanak kapalıdır: su dışarı aktarılmaz
        else:
            lid += 1
            mm = m
            # dallı (taşkın vadisi gibi kollara yayılmış) sığ çanak: çıkış eşiği zamanla aşınır, göl çanağın derin
            # çekirdeğine çekilir; kollar kuru vadi olarak kalır
            per = float(cv2.arcLength(max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea), True))
            iso = 4 * np.pi * float(m.sum()) / max(per * per, 1e-6)
            if iso < 0.15 and m.sum() > 200:
                dsub = np.where(m, dep[sl], 0.0)
                for frac in (0.45, 0.6, 0.75):
                    core = dsub >= frac * float(dsub.max())
                    l2, n2 = ndimage.label(core, structure=np.ones((3, 3), bool))
                    if n2 == 0:
                        continue
                    core = l2 == (np.argmax(np.bincount(l2.ravel())[1:]) + 1)
                    pc = float(cv2.arcLength(max(cv2.findContours(core.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea), True))
                    mm = core
                    if 4 * np.pi * float(core.sum()) / max(pc * pc, 1e-6) >= 0.25:
                        break
            lake[sl][mm] = lid
        lakes.append(dict(id=lid, salt=bool(salt), glacial=bool(is_glacial), q_in=q_in, level=float(filled[gy, gx].max())))
    return lake, lakes, sink


# ---------------------------------------------------------------- 6. ağaç ayrıştırma
def _extract_network(recv, acc, chan, lake_flat, land_flat, h, w, up_len):
    """Kanal hücrelerini ağızdan kaynağa nehir parçalarına ayırır."""
    N = h * w
    node = chan | (lake_flat > 0)
    src = np.where(node & (recv >= 0))[0]
    tgt = recv[src]
    srt = np.argsort(tgt, kind="stable")
    src, tgt = src[srt], tgt[srt]
    starts = np.searchsorted(tgt, np.arange(N + 1))

    def donors(c):
        return src[starts[c]: starts[c + 1]]

    outlets = []
    ch_idx = np.where(chan)[0]
    r = recv[ch_idx]
    sea_out = ch_idx[(r >= 0) & ~land_flat[np.maximum(r, 0)]]
    for c in sea_out:
        outlets.append((int(c), "deniz", 0))
    lk_out = ch_idx[(r >= 0) & (lake_flat[np.maximum(r, 0)] > 0)]
    for c in lk_out:
        outlets.append((int(c), "gol", int(lake_flat[recv[c]])))
    outlets.sort(key=lambda o: -float(acc[o[0]]))

    segs = []
    stack = [(o[0], -1, o[1], o[2], -1) for o in outlets[::-1]]
    while stack:
        start, parent, kind, lake_in, junction = stack.pop()
        path = [junction, start] if junction >= 0 else [start]
        cur = start
        src_lake = 0
        sid = len(segs)
        side = []
        while True:
            ds = donors(cur)
            if len(ds) == 0:
                break
            am = int(np.argmax(acc[ds]))
            if lake_flat[ds[am]] > 0:
                main = ds[am]
            else:
                # ana dal: yeterince büyük (en büyük akışın >= %30'u) dallar içinde yukarı akış yolu en uzun olan
                cand = ds[(acc[ds] >= 0.30 * acc[ds[am]]) & chan[ds]]
                main = cand[np.argmax(up_len[cand])] if len(cand) else ds[am]
            for d in ds:
                if d != main and chan[d]:
                    side.append((int(d), sid, "kol", 0, cur))
            if lake_flat[main] > 0:
                src_lake = int(lake_flat[main])
                break
            path.append(int(main))
            cur = int(main)
        segs.append(dict(cells=np.array(path, np.int64), parent=parent, kind=kind, lake_in=lake_in, lake_out=src_lake))
        stack.extend(side[::-1])
    # kısa kolları (ve onlara bağlananları) at
    children = [[] for _ in segs]
    for i, s in enumerate(segs):
        if s["parent"] >= 0:
            children[s["parent"]].append(i)
    drop = np.zeros(len(segs), bool)
    for i, s in enumerate(segs):
        if s["parent"] >= 0 and s["lake_out"] == 0 and len(s["cells"]) - 1 < KOL_MIN_HUCRE:
            st = [i]
            while st:
                j = st.pop()
                drop[j] = True
                st.extend(children[j])
    for i, s in enumerate(segs):
        if s["parent"] < 0 and s["lake_out"] == 0 and len(s["cells"]) < KOL_MIN_HUCRE:
            st = [i]
            while st:
                j = st.pop()
                drop[j] = True
                st.extend(children[j])
    remap = -np.ones(len(segs), np.int64)
    out = []
    for i, s in enumerate(segs):
        if not drop[i]:
            remap[i] = len(out)
            out.append(s)
    for s in out:
        if s["parent"] >= 0:
            s["parent"] = int(remap[s["parent"]])
    return out


def _topo_order(recv, active):
    lib = _get_fastscape_lib()
    N = recv.size
    order = np.zeros(N, np.int32)
    n = np.zeros(1, np.int32)
    act = np.ascontiguousarray(active.ravel(), np.uint8)
    rc = lib.hydro_order(N, _P(np.ascontiguousarray(recv, np.int32), ctypes.c_int32), _P(act, ctypes.c_uint8), _P(order, ctypes.c_int32), _P(n, ctypes.c_int32))
    if rc != 0:
        raise RuntimeError(f"hydro_order: akış ağacında döngü ({rc})")
    return order[: int(n[0])].copy()


def _reroute_closed_basins(z, recv, land, lake, basin_cells_list, h, w):
    """Tuz gölü havzalarında akışı taşma noktası yerine göle (çanağın tabanına) yönlendirir."""
    dy8 = np.array([-1, 1, 0, 0, -1, -1, 1, 1])
    dx8 = np.array([0, 0, -1, 1, -1, 1, -1, 1])
    dd8 = np.array([1, 1, 1, 1, 1.4142, 1.4142, 1.4142, 1.4142])
    for cells, lid in basin_cells_list:
        ys, xs = cells // w, cells % w
        y0, y1, x0, x1 = ys.min() - 1, ys.max() + 2, xs.min() - 1, xs.max() + 2
        y0, x0 = max(y0, 0), max(x0, 0)
        y1, x1 = min(y1, h), min(x1, w)
        inb = np.zeros((y1 - y0, x1 - x0), bool)
        inb[ys - y0, xs - x0] = True
        lk = lake[y0:y1, x0:x1] == lid
        # çanak içinde göle jeodezik uzaklık (yedek yön)
        dist = np.full(inb.shape, np.inf)
        frontier = list(zip(*np.where(lk)))
        for (a, b) in frontier:
            dist[a, b] = 0.0
        import heapq
        hp = [(0.0, a, b) for (a, b) in frontier]
        heapq.heapify(hp)
        while hp:
            d0, a, b = heapq.heappop(hp)
            if d0 > dist[a, b]:
                continue
            for k in range(8):
                na, nb = a + dy8[k], b + dx8[k]
                if 0 <= na < inb.shape[0] and 0 <= nb < inb.shape[1] and inb[na, nb]:
                    nd = d0 + dd8[k]
                    if nd < dist[na, nb]:
                        dist[na, nb] = nd
                        heapq.heappush(hp, (nd, na, nb))
        zz = z[y0:y1, x0:x1]
        for a, b in zip(ys - y0, xs - x0):
            if lk[a, b]:
                continue
            best, bk = None, -1
            # önce gerçek yüzeyde iniş (göle daha yakın olanlarla sınırlı), yoksa jeodezik
            for k in range(8):
                na, nb = a + dy8[k], b + dx8[k]
                if 0 <= na < inb.shape[0] and 0 <= nb < inb.shape[1] and inb[na, nb] and dist[na, nb] < dist[a, b]:
                    s = (zz[a, b] - zz[na, nb]) / dd8[k] + 1e-4 * (dist[a, b] - dist[na, nb]) / dd8[k]
                    if best is None or s > best:
                        best, bk = s, k
            if bk >= 0:
                recv[(a + y0) * w + (b + x0)] = (a + y0 + dy8[bk]) * w + (b + x0 + dx8[bk])
        # göl hücreleri: kapalı, dışarı akmaz
        la, lb = np.where(lk)
        recv[(la + y0) * w + (lb + x0)] = -1
    return recv


# ---------------------------------------------------------------- 7. geometri yardımcıları
def _cum_len(p):
    d = np.hypot(*np.diff(p, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)])


def _resample(p, step, extra=None):
    """Çoklu çizgiyi yay uzunluğuyla eşit aralıklı yeniden örnekler; extra sütunları doğrusal taşır."""
    s = _cum_len(p)
    L = s[-1]
    if L < 1e-6:
        return p.copy(), (extra.copy() if extra is not None else None)
    n = max(int(np.ceil(L / step)), 1)
    t = np.linspace(0.0, L, n + 1)
    q = np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
    e = None
    if extra is not None:
        e = np.column_stack([np.interp(t, s, extra[:, k]) for k in range(extra.shape[1])])
    return q, e


def _smooth_path(p, sigma, fix_head=True, fix_tail=True):
    if len(p) < 5 or sigma <= 0:
        return p.copy()
    g = np.column_stack([ndimage.gaussian_filter1d(p[:, k], sigma, mode="nearest") for k in range(2)])
    n = len(p)
    ramp = np.ones(n)
    k = max(int(round(2 * sigma)), 1)
    r = np.clip(np.arange(n) / k, 0, 1)
    if fix_head:
        ramp = np.minimum(ramp, r)
    if fix_tail:
        ramp = np.minimum(ramp, r[::-1])
    return p + (g - p) * ramp[:, None]


def _valley_bad(zs44, p, coastd44, off=16.0, tol=0.004):
    """Kaynak başının vadi tabanında olup olmadığı: normal boyunca ±off px iki yandan biri ya da ikisi
    merkezden tol kadar alçaksa nokta yamaçta/sırttadır (kıyıya 20 px'ten yakın noktalar geçerli sayılır)."""
    if len(p) < 3:
        return np.zeros(len(p), bool)
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1])[:, None], 1e-9)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    zc = ndimage.map_coordinates(zs44, [p[:, 1], p[:, 0]], order=1, mode="nearest")
    pl = p + off * nrm
    pr = p - off * nrm
    zl = ndimage.map_coordinates(zs44, [pl[:, 1], pl[:, 0]], order=1, mode="nearest")
    zr = ndimage.map_coordinates(zs44, [pr[:, 1], pr[:, 0]], order=1, mode="nearest")
    cd = ndimage.map_coordinates(coastd44, [p[:, 1], p[:, 0]], order=0, mode="nearest")
    return ((zl < zc - tol) | (zr < zc - tol)) & (cd > 20)


def _trim_sea_mouth(g, z44):
    """Ağız tarafında denize değen kısmı keser: nehir kıyıya ilk ulaştığı yerde denize dökülür."""
    p = g["p"]
    if len(p) < 4:
        return
    H, W = z44.shape
    d1, _ = _resample(p, 0.5)
    sea = z44[np.clip(np.round(d1[:, 1]).astype(int), 0, H - 1), np.clip(np.round(d1[:, 0]).astype(int), 0, W - 1)] <= 0
    sea[0] = False
    if not sea.any():
        return
    s1 = _cum_len(d1)
    s_last = s1[np.where(sea)[0].max()]
    sp = _cum_len(p)
    if s_last > 0.6 * sp[-1]:
        return
    k = int(np.searchsorted(sp, s_last + 1.0))
    k = min(k, len(p) - 3)
    for key in ("p", "q", "t"):
        g[key] = g[key][k:]
    # yeni ağız: kıyıya doğru yürüyerek son kara noktası
    q0 = g["p"][0].copy()
    dv = g["p"][0] - g["p"][1]
    dv /= max(np.hypot(*dv), 1e-9)
    for _ in range(40):
        nq = q0 + 0.25 * dv
        if z44[int(np.clip(round(nq[1]), 0, H - 1)), int(np.clip(round(nq[0]), 0, W - 1))] <= 0:
            break
        q0 = nq
    if np.hypot(*(q0 - g["p"][0])) > 0.2:
        g["p"] = np.vstack([q0, g["p"]])
        g["q"] = np.concatenate([[g["q"][0]], g["q"]])
        g["t"] = np.concatenate([[g["t"][0]], g["t"]])


def _nearest_on_polyline(P, q):
    """q noktasının P çoklu çizgisi üzerindeki en yakın noktası ve yay konumu."""
    a = P[:-1]
    b = P[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    t = np.clip(((q - a) * ab).sum(1) / L2, 0, 1)
    c = a + ab * t[:, None]
    d = np.hypot(*(c - q).T)
    i = int(np.argmin(d))
    s = _cum_len(P)
    return c[i], float(d[i]), s[i] + t[i] * np.sqrt(L2[i])


def _meander(p, tpar, q, fam, wq, zs44, near_lab, margin, floodp, seed=0, avoid=None):
    """Ova kesiminde menderes: Ferguson (1976) "bozulmuş periyodik" modeli.
    Akış yönünün vadi eksenine göre sapması φ(s), beyaz gürültüyle sürülen sönümlü ikinci derece bir sistemdir
    (φ'' + 2ζκφ' + κ²φ = gürültü). Dalga boyu sabit değildir: doğal dalga boyu nehrin genişliğiyle büyür,
    gürültü her kıvrımı farklı uzunlukta ve genlikte yapar. Genlik yatak eğimiyle azalır, dik kesimde sıfırdır.
    Yol yalnızca kendi taşkın düzlüğünde ve kendi Voronoi hücresinde kalır. p: kaynaktan ağıza."""
    from scipy.signal import lfilter
    H, W = near_lab.shape
    p = np.asarray(p, float)
    tpar = np.asarray(tpar, float)
    p1, ex = _resample(p, 1.0, tpar[:, None])
    t1 = ex[:, 0]
    n = len(p1)
    if n < 120:
        return p, tpar, np.zeros(len(p))
    # yatak eğimi → göç katsayısı
    zz = np.minimum.accumulate(ndimage.map_coordinates(zs44, [p1[:, 1], p1[:, 0]], order=1, mode="nearest"))
    half = 30
    ia = np.clip(np.arange(n) - half, 0, n - 1)
    ib = np.clip(np.arange(n) + half, 0, n - 1)
    slope = (zz[ia] - zz[ib]) / np.maximum(ib - ia, 1)
    kfac = ndimage.gaussian_filter1d(np.clip(1.0 - slope / MENDERES_EGIM, 0.0, 1.0) ** 2, 25, mode="nearest")
    u = np.arange(n, dtype=float)
    taper = np.clip(u / 50.0, 0, 1) * np.clip((n - 1 - u) / 50.0, 0, 1)
    kfac = kfac * taper
    if kfac.max() < 0.1:
        return p, tpar, np.zeros(len(p))
    # vadi ekseni: ova kesiminde yol düzgünleştirilir, dik kesimde aynen kalır
    lam = 125.0 + 12.0 * wq
    sm = np.column_stack([ndimage.gaussian_filter1d(p1[:, j], lam / 6.0, mode="nearest") for j in range(2)])
    axis = p1 + (sm - p1) * kfac[:, None]
    T = np.gradient(axis, axis=0)
    T /= np.maximum(np.hypot(T[:, 0], T[:, 1])[:, None], 1e-9)
    Nn = np.column_stack([-T[:, 1], T[:, 0]])
    # sürülen sönümlü salınıcı (birim örnek = 1 px)
    rng = np.random.default_rng([int(seed), 7001, int(fam[0])])
    om = 2 * np.pi / lam
    zeta = 0.22
    r = np.exp(-zeta * om)
    m = 4 * n
    noise = rng.normal(0, 1, m + int(3 * lam))
    phi = lfilter([1.0], [1.0, -2 * r * np.cos(om), r * r], noise)[int(3 * lam):]
    phi = ndimage.gaussian_filter1d(phi, lam / 10.0, mode="nearest")   # kıvrım yarıçapı sınırlı (ani dönüş yok)
    rms = np.sqrt(ndimage.gaussian_filter1d(phi ** 2, lam, mode="nearest"))
    phi = phi / np.maximum(rms, 1e-9) * (MENDERES_ACI / np.sqrt(2.0))
    amp = np.ones(n)

    def build(amp):
        # eksen koordinatlarında yürüyüş: du/ds = cos ψ, dd/ds = sin ψ, ψ = φ·A − d/Lβ
        Lb = lam / 3.0
        uu, dd = 0.0, 0.0
        U, D = [0.0], [0.0]
        k = 0
        while uu < n - 1 and k < m - 1:
            a_ = float(np.interp(uu, u, kfac * amp))
            psi = phi[k] * a_ - dd / Lb * min(a_ * 4.0, 1.0)
            psi = float(np.clip(psi, -1.35, 1.35))
            uu += np.cos(psi)
            dd += np.sin(psi)
            bmax = 0.35 * lam * max(a_, 0.0) + 1e-6
            dd = float(np.clip(dd, -bmax, bmax))
            if a_ < 1e-3:
                dd *= 0.9
            U.append(min(uu, n - 1))
            D.append(dd)
            k += 1
        U = np.array(U)
        D = np.array(D)
        D -= D[-1] * np.clip((U - (n - 1 - 50)) / 50.0, 0, 1)      # ağızda eksene tam dön
        ax = np.column_stack([np.interp(U, u, axis[:, 0]), np.interp(U, u, axis[:, 1])])
        nn = np.column_stack([np.interp(U, u, Nn[:, 0]), np.interp(U, u, Nn[:, 1])])
        return ax + D[:, None] * nn, U

    rid = int(fam[0])
    offs = [(3, 0), (-3, 0), (0, 3), (0, -3), (2, 2), (-2, 2), (2, -2), (-2, -2)]

    def allowed(pp):
        x = np.clip(np.round(pp[:, 0]).astype(int), 0, W - 1)
        y = np.clip(np.round(pp[:, 1]).astype(int), 0, H - 1)
        ok = np.isin(near_lab[y, x], fam) & floodp[y, x]
        for dx, dy in offs:   # 3 px çevresi de kendi ailesinin (kendisi + kolları) hücresinde
            ok &= np.isin(near_lab[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)], fam)
        if avoid is not None:
            ok &= avoid.query(pp)[0] > 4.0
        return ok

    for _ in range(6):
        path, U = build(amp)
        bad = ~allowed(path)
        bad[:3] = bad[-3:] = False
        if not bad.any():
            break
        hit = np.zeros(n)
        hit[np.clip(np.round(U[bad]).astype(int), 0, n - 1)] = 1.0
        hit = ndimage.gaussian_filter1d(hit, lam / 4.0) > 1e-3
        amp = np.where(hit, amp * 0.55, amp)
    path, U = build(amp)
    bad = ~allowed(path)
    bad[:3] = bad[-3:] = False
    if bad.mean() > 0.0:
        # kalan ihlaller: eksen (yatak) yoluna dön
        ax_pts = np.column_stack([np.interp(U, u, p1[:, 0]), np.interp(U, u, p1[:, 1])])
        wb = ndimage.gaussian_filter1d(bad.astype(float), 6.0)
        wb = np.clip(wb * 3.0, 0, 1)
        wb[bad] = 1.0
        path = path * (1 - wb[:, None]) + ax_pts * wb[:, None]
    path[0], path[-1] = p1[0], p1[-1]
    tt = np.interp(U, u, t1)
    belt = 0.28 * lam * np.interp(U, u, kfac * amp)       # taşkın düzlüğü yarı genişliği (menderes kuşağı)
    out, ex = _resample(path, 2.0, np.column_stack([tt, belt]))
    return out, ex[:, 0], ex[:, 1]


def _width_of(q, s_src=None):
    """Genişlik akışın artan fonksiyonu (w ∝ Q^0,5), orta düzey px. Kaynakta (s_src: kaynaktan uzaklık) en çok 1 px'ten başlar."""
    wd = np.minimum(GENISLIK_KAYNAK * np.sqrt(np.maximum(q, 0.0) / KANAL_Q), GENISLIK_MAKS)
    if s_src is not None:
        wd = np.minimum(wd, 1.0 + s_src / 30.0)
    return wd


def _coast_point(z44, a, b):
    """a (kara) → b (deniz) doğrusunda orta düzey kıyı geçişinin karadaki son noktası."""
    n = 24
    t = np.linspace(0.0, 1.0, n + 1)
    xs = a[0] + (b[0] - a[0]) * t
    ys = a[1] + (b[1] - a[1]) * t
    H, W = z44.shape
    v = z44[np.clip(np.round(ys).astype(int), 0, H - 1), np.clip(np.round(xs).astype(int), 0, W - 1)]
    k = 0
    while k + 1 <= n and v[k + 1] > 0.0:
        k += 1
    return np.array([xs[k], ys[k]])


# ---------------------------------------------------------------- ana işlev
def generate_hydrology(cfg: MapConfig, tect: TectonicOutput, clim: ClimateOutput) -> HydrologyOutput:
    h, w = cfg.sim_height, cfg.sim_width
    H, W = cfg.height, cfg.width
    sc = float(cfg.sim_scale)
    rng = make_rng(cfg.seed, salt=200)
    z0 = tect.elevation.astype(np.float32)
    land = z0 > 0.0
    temp = clim.temperature.astype(np.float32)
    moist = clim.moisture.astype(np.float32)
    zl = z0[land]
    zmax = float(zl.max())
    q86 = float(np.quantile(zl, 0.86))

    # 3. akış ağırlığı (yüzey akışı): nem ve orografik artış
    runoff = (np.clip((moist - AKIS_NEM0) / (1.0 - AKIS_NEM0), 0.0, 1.0) ** AKIS_US) * (1.0 + AKIS_OROG * np.clip(z0 / zmax, 0.0, 1.0))
    runoff = (runoff * land).astype(np.float32)

    # 1. buzul sirkleri
    z, cirques = _glacial_cirques(z0, land, temp, runoff, q86, rng)

    # 2. yönlendirme
    filled, recv, order = _route(z)

    # 4. göller
    lake, lake_meta, sink = _find_lakes(z, filled, recv, order, land, temp, moist, runoff, cirques)
    closed = []
    for lm in lake_meta:
        if lm["salt"]:
            ys, xs = np.where(lake == lm["id"])
            # kapalı havza: göl id'sini taşıyan çukur bileşeni (tuz gölünün çevresindeki kuru çanak)
            dep = np.where(land, filled - z, 0.0) > 1e-5
            lab, _ = ndimage.label(dep, structure=np.ones((3, 3), bool))
            l0 = lab[ys[0], xs[0]]
            cells = np.where((lab == l0).ravel())[0]
            closed.append((cells, lm["id"]))
    if closed:
        recv = _reroute_closed_basins(z, recv, land, lake, closed, h, w)
        order = _topo_order(recv, np.ones(h * w, np.uint8))
    acc = _accumulate(order, recv, runoff, sink=np.zeros(h * w, np.uint8))
    lake_flat = lake.ravel()
    land_flat = land.ravel()

    # 5. kanal ağı (eğim–alan eşiği)
    gy, gx = np.gradient(ndimage.gaussian_filter(z, 2.0))
    slope = np.hypot(gx, gy)
    s_ref = float(np.median(slope[land]))
    q_thr = np.maximum(KANAL_Q * np.minimum(1.0, (s_ref / np.maximum(slope, 1e-9)) ** KANAL_EGIM_US), KANAL_Q_MIN).ravel()
    seed_ch = land_flat & (lake_flat == 0) & (acc >= q_thr)
    # kanal aşağı akışta kesintisizdir
    reach = _accumulate(order, recv, seed_ch.astype(np.float32)) > 0
    # taşan her gölün çıkış hücresi kanaldır (göl tek çıkışla boşalır)
    for lm in lake_meta:
        if lm["salt"]:
            continue
        cells = np.where(lake_flat == lm["id"])[0]
        r = recv[cells]
        ext = r[(r >= 0)]
        ext = ext[(lake_flat[ext] != lm["id"])]
        if len(ext):
            e = ext[np.argmax(acc[ext])]
            if land_flat[e] and lake_flat[e] == 0:
                seed_ch[e] = True
    reach = _accumulate(order, recv, seed_ch.astype(np.float32)) > 0
    chan = reach & land_flat & (lake_flat == 0)
    # yukarı akış yolu uzunluğu (kanal içinde)
    up_len = np.zeros(h * w, np.float32)
    oc = order[chan[order]][::-1]
    rc = recv[oc]
    stp = np.where((np.abs(oc - rc) == 1) | (np.abs(oc - rc) == w), 1.0, 1.41421356).astype(np.float32)
    for c, r, d in zip(oc.tolist(), rc.tolist(), stp.tolist()):
        if r >= 0 and chan[r]:
            v = up_len[c] + d
            if v > up_len[r]:
                up_len[r] = v

    # 6. ağaç
    segs = _extract_network(recv, acc, chan, lake_flat, land_flat, h, w, up_len)

    # 7–8. geometri (ebeveyn önce)
    z44 = cv2.resize(z, (W, H), interpolation=cv2.INTER_CUBIC)
    cy_of = lambda c: (c // w) * sc + 0.5 * (sc - 1)
    cx_of = lambda c: (c % w) * sc + 0.5 * (sc - 1)
    geo = []
    for i, sg in enumerate(segs):
        cells = sg["cells"]
        p = np.column_stack([cx_of(cells), cy_of(cells)]).astype(np.float64)
        q = acc[cells].astype(np.float64)
        if sg["parent"] >= 0 and len(q) > 1:
            q[0] = q[1]
        if sg["kind"] == "deniz":
            c0 = int(cells[0])
            rr = int(recv[c0])
            sea_p = np.array([cx_of(rr), cy_of(rr)], float)
            cp = _coast_point(z44, p[0], sea_p)
            p = np.vstack([cp, p])
            q = np.concatenate([[q[0]], q])
        elif sg["kind"] == "gol":
            c0 = int(cells[0])
            rr = int(recv[c0])
            lk_p = np.array([cx_of(rr), cy_of(rr)], float)
            p = np.vstack([p[0] + 0.45 * (lk_p - p[0]), p])
            q = np.concatenate([[q[0]], q])
        tpar = np.arange(len(p), dtype=float)[:, None]
        ps = _smooth_path(p, 2.2, fix_head=True, fix_tail=True)
        pr, ex = _resample(ps, 2.0, np.column_stack([tpar, q]))
        geo.append(dict(p=pr, q=np.maximum.accumulate(ex[:, 1][::-1])[::-1], t=ex[:, 0], off=len(p) - len(cells)))
    # kolların ebeveyn üzerindeki birleşim konumu (ham yol parametresi)
    t_junc = np.full(len(segs), -1.0)
    for i, sg in enumerate(segs):
        if sg["parent"] >= 0:
            pc = segs[sg["parent"]]["cells"]
            k = np.where(pc == sg["cells"][0])[0]
            if len(k):
                tj = float(k[0] + geo[sg["parent"]]["off"])
                t_junc[sg["parent"]] = max(t_junc[sg["parent"]], tj)
    # kaynak başı vadide başlar: başta vadi tabanında olmayan kısım kırpılır (en üst birleşimin yukarısında)
    zs44 = ndimage.gaussian_filter(z44, 4.0)
    coastd44 = ndimage.distance_transform_edt(z44 > 0).astype(np.float32)
    drop = np.zeros(len(segs), bool)
    for i, sg in enumerate(segs):
        g = geo[i]
        if sg["lake_out"]:
            continue
        bad = _valley_bad(zs44, g["p"], coastd44)
        good = ~bad
        n = len(good)
        lo = int(np.searchsorted(g["t"], t_junc[i])) if t_junc[i] >= 0 else 1
        e = n - 1
        while e >= max(lo, 2) and not (good[e] and good[e - 1] and good[e - 2]):
            e -= 1
        if e < max(lo, 2):
            if t_junc[i] < 0 and sg["parent"] >= 0:
                drop[i] = True
            continue
        g["p"], g["q"], g["t"] = g["p"][: e + 1], g["q"][: e + 1], g["t"][: e + 1]

    # menderes göçü için kısıt katmanları: her nehrin Voronoi hücresi, hücre sınırına uzaklık, taşkın düzlüğü
    lab44 = np.zeros((H, W), np.int32)
    for i, g in enumerate(geo):
        if drop[i] or len(g["p"]) < 2:
            continue
        cv2.polylines(lab44, [np.round(g["p"] * 16).astype(np.int32).reshape(-1, 1, 2)], False, i + 1, 1, cv2.LINE_8, shift=4)
    _, ind = ndimage.distance_transform_edt(lab44 == 0, return_indices=True)
    near_lab = lab44[ind[0], ind[1]]
    zch = z44[ind[0], ind[1]]
    del ind
    bnd = np.zeros((H, W), bool)
    bnd[:, 1:] |= near_lab[:, 1:] != near_lab[:, :-1]
    bnd[1:, :] |= near_lab[1:, :] != near_lab[:-1, :]
    margin = ndimage.distance_transform_edt(~bnd).astype(np.float32)
    del bnd
    lake44 = cv2.resize((lake > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    lakefar = ndimage.distance_transform_edt(~lake44) > 5.0 if lake44.any() else np.ones((H, W), bool)
    floodp = (coastd44 >= 8.0) & lakefar     # menderes kıyıdan ve gölden uzak kalır; taşkın düzlüğünü nehir kendisi kurar
    del zch, lakefar

    # ebeveyn önce: kolu ebeveynin son yoluna bağla, sonra göç ettir (uçlar sabit)
    children = [[] for _ in segs]
    for i, sg in enumerate(segs):
        if sg["parent"] >= 0 and not drop[i]:
            children[sg["parent"]].append(i)

    def _attach(T, P):
        """Kolun ebeveyne 4 px'ten yaklaşmayan en alt noktası ve oradan ebeveyne Y bağlantısı."""
        d, _ = cKDTree(P).query(T)
        nf = np.where(d <= 4.0)[0]
        k = int(nf.max()) + 1 if len(nf) else 0
        k = min(k, len(T) - 3)
        M, _, sM = _nearest_on_polyline(P, T[k])
        return k, M, sM

    def _connector(M, T, k, P, sM):
        sP = _cum_len(P)
        j = int(np.clip(np.searchsorted(sP, sM), 1, len(P) - 1))
        up = P[min(j + 2, len(P) - 1)] - P[max(j - 2, 0)]
        up /= max(np.hypot(*up), 1e-9)
        A = T[k]
        L = float(np.hypot(*(A - M)))
        if L < 1.0:
            return np.vstack([M, T[k:]])
        v = (A - M) / L
        t0 = v + 0.7 * up
        t0 /= max(np.hypot(*t0), 1e-9)
        t1 = T[min(k + 3, len(T) - 1)] - T[k]
        t1 /= max(np.hypot(*t1), 1e-9)
        nseg = max(int(L / 2.0), 2)
        u = np.linspace(0, 1, nseg + 1)[:, None]
        h00 = 2 * u ** 3 - 3 * u ** 2 + 1
        h10 = u ** 3 - 2 * u ** 2 + u
        h01 = -2 * u ** 3 + 3 * u ** 2
        h11 = u ** 3 - u ** 2
        C = h00 * M + h10 * (t0 * L) + h01 * A + h11 * (t1 * L)
        return np.vstack([C[:-1], T[k:]])

    used = [[] for _ in segs]
    for i, sg in enumerate(segs):
        if drop[i]:
            continue
        avoid = None
        if sg["parent"] >= 0:
            if drop[sg["parent"]]:
                drop[i] = True
                continue
            par = sg["parent"]
            T = geo[i]["p"]
            if len(T) < 4:
                drop[i] = True
                continue
            P = geo[par]["p"]
            k, M, sM = _attach(T, P)
            clash = [(u_, j_) for (u_, j_) in used[par] if abs(u_ - sM) < 6.0]
            if clash:
                # aynı noktada birleşen kardeş: küçük kol, büyük kardeşine ağzının biraz yukarısında katılır
                par = clash[0][1]
                sg["parent"] = par
                P = geo[par]["p"]
                k, M, sM = _attach(T, P)
                sP = _cum_len(P)
                if sM < 8.0 and sP[-1] > 16.0:
                    sM = 8.0
                    M = np.array([np.interp(sM, sP, P[:, 0]), np.interp(sM, sP, P[:, 1])])
            used[par].append((sM, i))
            T2 = _connector(M, T, k, P, sM)
            nc = len(T2) - (len(T) - k)
            qv = np.concatenate([np.full(nc, geo[i]["q"][k]), geo[i]["q"][k:]])
            tv = np.concatenate([np.full(nc, geo[i]["t"][k]), geo[i]["t"][k:]])
            T2, ex = _resample(T2, 2.0, np.column_stack([qv, tv]))
            T2[0] = M
            geo[i]["p"], geo[i]["q"], geo[i]["t"] = T2, np.maximum.accumulate(ex[:, 0][::-1])[::-1], np.maximum.accumulate(ex[:, 1])
            avoid = cKDTree(_resample(P, 1.0)[0])
        g = geo[i]
        if sg["kind"] == "deniz":
            _trim_sea_mouth(g, z44)
        L = float(_cum_len(g["p"])[-1])
        if L >= 120.0:
            wq = float(_width_of(np.array([g["q"].max()]))[0])
            fam = np.array([i + 1] + [c + 1 for c in children[i]], np.int32)
            pm, tm, belt = _meander(g["p"][::-1], g["t"][::-1], g["q"][::-1], fam, wq, zs44, near_lab, margin, floodp, cfg.seed, avoid)
            # akış, yeni yolda ham yol parametresinden okunur (tekdüze)
            tnew = np.maximum.accumulate(tm[::-1])
            qq = np.interp(tnew, g["t"], g["q"])
            g["p"], g["t"], g["q"] = pm[::-1], tnew, np.maximum.accumulate(qq[::-1])[::-1]
            g["belt"] = belt[::-1]

    # genişlik ve kayıt (düşen parçalar atılır, numaralar yeniden verilir)
    keep_ids = [i for i in range(len(segs)) if not drop[i]]
    remap = {old_i: new_i for new_i, old_i in enumerate(keep_ids)}
    rivers = []
    for i in keep_ids:
        sg = segs[i]
        g = geo[i]
        L = float(_cum_len(g["p"])[-1])
        sl_ = _cum_len(g["p"])
        wd = _width_of(g["q"], (sl_[-1] - sl_) if not sg["lake_out"] else None)
        if L < 300.0:
            wd = np.minimum(wd, GENISLIK_KISA)
        rivers.append(RiverSegment(id=remap[i], points=g["p"], widths=wd, elevations=None, is_main_stem=sg["parent"] < 0,
                                   parent_id=int(remap[sg["parent"]]) if sg["parent"] >= 0 else -1, flow_max=float(g["q"].max()), flows=g["q"],
                                   mouth_type=sg["kind"], lake_in=int(sg["lake_in"]), lake_out=int(sg["lake_out"]),
                                   belt=g.get("belt", np.zeros(len(g["p"])))))
    del lab44, near_lab, margin, floodp, zs44, coastd44, lake44     # bellek: orta düzey ara katmanlar
    z, land, mouth_info = _mouth_forms(rivers, z, land, z44, lake, rng, sc)
    del z44
    return _finish(cfg, tect, z, land, lake, lake_meta, cirques, acc, rivers, h, w, H, W, sc, mouth_info)


def _relink(rivers):
    """Kollar ebeveynin son yoluna yeniden bağlanır (ağız kesimi, taşıma ya da yakalanma sonrası)."""
    byid = {r.id: r for r in rivers}
    for r in rivers:
        if r.parent_id < 0 or r.distributary:
            continue
        P = np.asarray(byid[r.parent_id].points, float)
        p = np.asarray(r.points, float)
        M, dM, _ = _nearest_on_polyline(P, p[0])
        if dM <= 0.05:
            continue
        if dM <= 20.0:
            sh = M - p[0]
            sl2 = _cum_len(p)
            wgt = np.clip(1.0 - sl2 / max(min(30.0, 0.4 * sl2[-1]), 1e-6), 0, 1) ** 2
            p = p + sh[None, :] * wgt[:, None]
            p[0] = M
            r.points = p
        else:
            r.parent_id = -1
            r.is_main_stem = True
            r.mouth_type = "deniz"



def _mouth_forms(rivers, z, land, z44, lake, rng, sc):
    """Büyük nehirlerin ağzı: alçak kıyı ovası ve sığ sahanlıkta delta (çökelti yelpazesi + dağıtıcı kollar),
    dik kıyı ve derin suda haliç (boğulmuş vadi, denize doğru genişleyen ağız)."""
    h, w = z.shape
    H, W = z44.shape
    off = 0.5 * (sc - 1)
    mains = [r for r in rivers if r.mouth_type == "deniz" and len(r.points) > 40]
    if not mains:
        return z, land, []
    qmax = max(float(np.max(r.flows)) for r in mains)
    cand = sorted([r for r in mains if float(np.max(r.flows)) >= DELTA_ESIK * qmax * 0.2], key=lambda r: -float(np.max(r.flows)))[:14]
    child_s = {}
    for r in rivers:
        if r.parent_id >= 0:
            child_s.setdefault(r.parent_id, []).append(np.asarray(r.points[0], float))
    scored = []
    for r in cand:
        p = np.asarray(r.points, float)
        sl = _cum_len(p)
        k60 = int(np.searchsorted(sl, 60.0))
        z_up = float(ndimage.map_coordinates(z44, [[p[min(k60, len(p) - 1), 1]], [p[min(k60, len(p) - 1), 0]]], order=1)[0])
        dv = p[0] - p[min(4, len(p) - 1)]
        dv /= max(np.hypot(*dv), 1e-9)
        sea_pt = p[0] + 30.0 * dv
        z_sea = float(ndimage.map_coordinates(z44, [[sea_pt[1]], [sea_pt[0]]], order=1)[0])
        # ilk kol birleşimi (ağızdan uzaklık)
        sj = min([_nearest_on_polyline(p, c)[2] for c in child_s.get(r.id, [])] + [sl[-1]])
        score = z_up / 0.03 - z_sea / 0.06          # yüksek: dik kıyı ve derin su → haliç; düşük → delta
        scored.append((score, r, dv, sj, z_sea))
    scored.sort(key=lambda t: t[0])
    n_each = max(2, len(scored) // 3)

    def acik(r, dv):
        # ağzın önündeki yarım dairede (35 px) denizin payı: delta yalnızca açık kıyıda oluşur
        p0 = np.asarray(r.points[0], float)
        aa = np.linspace(-1.2, 1.2, 13)
        ba = np.arctan2(dv[1], dv[0])
        pts = [p0 + rr * np.array([np.cos(ba + a), np.sin(ba + a)]) for a in aa for rr in (15.0, 25.0, 35.0)]
        pts = np.array(pts)
        v = ndimage.map_coordinates(z44, [pts[:, 1], pts[:, 0]], order=1)
        return float((v <= 0).mean())
    deltas = [t for t in scored if t[4] > -0.08 and acik(t[1], t[2]) >= 0.7][:n_each]
    used_ids = {t[1].id for t in deltas}
    halics = [t for t in scored[::-1] if t[1].id not in used_ids][:n_each]
    info = []
    z = z.copy()
    new_rivers = []
    next_id = max(r.id for r in rivers) + 1
    for score, r, dv, sj, z_sea in halics:
        p = np.asarray(r.points, float)
        sl = _cum_len(p)
        Le = float(min(30.0 + 6.0 * float(np.max(r.widths)), 0.8 * sj, 0.4 * sl[-1]))
        if Le < 16:
            continue
        k = int(np.searchsorted(sl, Le))
        wmouth = float(r.widths[0])
        # huni: yarı genişlik ağızda 2,5w+6 px, başta w/2; derinlik denize doğru artar (sim ızgarasında)
        for j in range(k + 1):
            f = max(1.0 - sl[j] / Le, 0.0)
            hw = (0.5 * wmouth + (2.5 * wmouth + 6.0) * f ** 1.6) / sc
            cx, cy = (p[j, 0] - off) / sc, (p[j, 1] - off) / sc
            R_ = int(np.ceil(hw + 2))
            y0, y1, x0, x1 = max(int(cy) - R_, 0), min(int(cy) + R_ + 2, h), max(int(cx) - R_, 0), min(int(cx) + R_ + 2, w)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            dd = np.hypot(xx - cx, yy - cy)
            m = (dd <= hw) & (lake[y0:y1, x0:x1] == 0)
            depth = -0.004 - 0.02 * f
            z[y0:y1, x0:x1] = np.where(m, np.minimum(z[y0:y1, x0:x1], depth), z[y0:y1, x0:x1])
        r.mouth_type = "halic"
        info.append(dict(tur="halic", nehir=r.id, nokta=[round(float(p[0, 0]), 1), round(float(p[0, 1]), 1)]))
    for score, r, dv, sj, z_sea in deltas:
        p = np.asarray(r.points, float)
        sl = _cum_len(p)
        La = float(min(24.0 + 3.0 * float(np.max(r.widths)), 0.8 * sj, 0.4 * sl[-1]))
        if La < 14:
            continue
        ka = int(np.searchsorted(sl, La))
        apex = p[ka]
        Rl = 18.0 + 4.0 * float(np.max(r.widths))          # yelpaze yarıçapı (orta düzey px), kıyının ötesine
        base_ang = np.arctan2(dv[1], dv[0])
        # yelpaze: ağız çevresinde sığ denizde loblu yeni kara
        cx, cy = (p[0, 0] - off) / sc, (p[0, 1] - off) / sc
        Rs = Rl / sc
        R_ = int(np.ceil(Rs + 3))
        y0, y1, x0, x1 = max(int(cy) - R_, 0), min(int(cy) + R_ + 2, h), max(int(cx) - R_, 0), min(int(cx) + R_ + 2, w)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
        ang = np.arctan2(yy - cy, xx - cx) - base_ang
        ang = (ang + np.pi) % (2 * np.pi) - np.pi
        lobe = Rs * (0.75 + 0.25 * np.cos(3.0 * ang + rng.uniform(0, 6.28))) * np.clip(np.cos(ang * 0.8), 0, 1)
        dd = np.hypot(xx - cx, yy - cy)
        fan = (dd <= lobe) & (z[y0:y1, x0:x1] > -0.08)
        zf = 0.0012 * np.clip(1.0 - dd / np.maximum(lobe, 1e-6), 0, 1) + 2e-4
        z[y0:y1, x0:x1] = np.where(fan, np.maximum(z[y0:y1, x0:x1], zf), z[y0:y1, x0:x1])
        # dağıtıcı kollar: tepe noktasından yelpaze kenarına (ana kol ortada uzar)
        tips = []
        das = []
        for da in (-0.55, 0.0, 0.55):
            a_ = base_ang + da + rng.uniform(-0.08, 0.08)
            u_ = np.array([np.cos(a_), np.sin(a_)])
            tip = None
            for rr in np.arange(2.0, La + 1.2 * Rl, 0.5):
                q_ = apex + u_ * rr
                if ndimage.map_coordinates(z, [[(q_[1] - off) / sc], [(q_[0] - off) / sc]], order=1)[0] <= 0:
                    break
                tip = q_
            if tip is not None and np.hypot(*(tip - apex)) > 10.0 and ndimage.map_coordinates(z, [[(tip[1] + u_[1] - off) / sc], [(tip[0] + u_[0] - off) / sc]], order=1)[0] <= 0:
                tips.append(tip)
                das.append(da)
        if 0.0 not in das or len(das) < 2:
            continue
        for da, tip in zip(das, tips):
            # ikinci derece Bézier: tepe → kontrol (ana yön) → uç
            ca, sa = np.cos(0.55 * da), np.sin(0.55 * da)
            dvr = np.array([dv[0] * ca - dv[1] * sa, dv[0] * sa + dv[1] * ca])   # kollar tepe noktasında hemen ayrılır
            ctrl = apex + dvr * (np.hypot(*(tip - apex)) * 0.5)
            u = np.linspace(0, 1, max(int(np.hypot(*(tip - apex)) / 2), 4))[:, None]
            curve = (1 - u) ** 2 * apex + 2 * (1 - u) * u * ctrl + u ** 2 * tip
            # kol boyunca set: kara kalır
            ccx = np.clip(np.round((curve[:, 0] - off) / sc).astype(int), 0, w - 1)
            ccy = np.clip(np.round((curve[:, 1] - off) / sc).astype(int), 0, h - 1)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    yy_ = np.clip(ccy + oy, 0, h - 1)
                    xx_ = np.clip(ccx + ox, 0, w - 1)
                    z[yy_, xx_] = np.maximum(z[yy_, xx_], 6e-4)
            if da == 0.0:
                # ana gövde: tepe noktasına kadar aynı, sonra ortadaki kola uzar
                newp = np.vstack([curve[::-1], p[ka + 1:]])
                q0 = float(r.flows[ka])
                r.points = newp
                nn = len(curve)
                r.flows = np.concatenate([np.full(nn, q0), np.asarray(r.flows, float)[ka + 1:]])
                r.widths = np.concatenate([np.full(nn, float(r.widths[ka])), np.asarray(r.widths, float)[ka + 1:]])
                r.belt = np.concatenate([np.zeros(nn), np.asarray(r.belt, float)[ka + 1:]]) if len(r.belt) else r.belt
                r.mouth_type = "delta"
            else:
                q_d = 0.3 * float(r.flows[ka])
                wdd = float(_width_of(np.array([q_d]))[0])
                pts = curve[::-1]
                new_rivers.append(RiverSegment(id=next_id, points=pts, widths=np.full(len(pts), min(wdd, float(r.widths[ka]))),
                                               elevations=None, is_main_stem=False, parent_id=r.id, flow_max=q_d,
                                               flows=np.full(len(pts), q_d), distributary=True, mouth_type="dagitici",
                                               belt=np.zeros(len(pts))))
                next_id += 1
        info.append(dict(tur="delta", nehir=r.id, nokta=[round(float(p[0, 0]), 1), round(float(p[0, 1]), 1)],
                         tepe=[round(float(apex[0]), 1), round(float(apex[1]), 1)]))
    rivers.extend(new_rivers)
    land = z > 0.0
    return z, land, info


def _deconflict(rivers):
    """İlişkisiz iki nehir 1,5 px'ten yaklaşırsa küçüğü düzeltilir: çakışma kaynak yarısındaysa baş kırpılır,
    değilse küçük nehrin o kesimi diğerinden uzaklaştırılır; küçük ve kolsuz dereler gerekirse atılır."""
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    for _ in range(5):
        byid = {r.id: r for r in rivers}
        has_child = {r.parent_id for r in rivers if r.parent_id >= 0}
        geoms = [LineString(np.asarray(r.points, float)) for r in rivers]
        tree = STRtree(geoms)
        A, B = tree.query(geoms, predicate="dwithin", distance=1.5)
        drop = set()
        changed = False
        for a, b in zip(A, B):
            if a >= b:
                continue
            ra, rb = rivers[a], rivers[b]
            if ra.parent_id == rb.id or rb.parent_id == ra.id or ra.id in drop or rb.id in drop:
                continue
            if ra.distributary and rb.distributary and ra.parent_id == rb.parent_id:
                continue
            x, y = (ra, rb) if ra.flow_max <= rb.flow_max else (rb, ra)
            px = np.asarray(x.points, float)
            Y = np.asarray(y.points, float)
            d, j = cKDTree(Y).query(px)
            hit = np.where(d < 2.5)[0]
            if len(hit) == 0:
                continue
            n = len(px)
            L = float(_cum_len(px)[-1])
            if geoms[a].crosses(geoms[b]) and n > 6:
                # kesişme: küçük nehir kesiştiği yerde büyüğüne katılır (yakalanma); aşağı kesimi atılır
                kc = int(hit.max()) + 1
                kc = min(kc, n - 3)
                M, _, _ = _nearest_on_polyline(Y, px[kc])
                x.points = np.vstack([M, px[kc:]])
                for attr in ("widths", "flows", "elevations"):
                    v_ = np.asarray(getattr(x, attr), float)
                    setattr(x, attr, np.concatenate([[v_[kc]], v_[kc:]]))
                if len(x.belt):
                    x.belt = np.concatenate([[0.0], np.asarray(x.belt, float)[kc:]])
                for c in rivers:
                    if c.parent_id == x.id and len(c.points):
                        _, dpx, _ = _nearest_on_polyline(np.asarray(x.points, float), np.asarray(c.points[0], float))
                        if dpx > 20:
                            c.parent_id = y.id
                x.parent_id = y.id
                x.is_main_stem = False
                x.mouth_type = "kol"
                changed = True
                continue
            if hit.min() > 0.4 * n and x.id not in has_child or (hit.min() > 0.4 * n and hit.min() > 6):
                k = max(int(hit.min()) - 2, 2)
                x.points = px[:k]
                x.widths = list(np.asarray(x.widths)[:k]); x.flows = list(np.asarray(x.flows)[:k])
                x.elevations = list(np.asarray(x.elevations)[:k])
                if len(x.belt):
                    x.belt = list(np.asarray(x.belt)[:k])
                changed = True
            elif L < 150 and x.id not in has_child:
                drop.add(x.id)
                changed = True
            else:
                # uzaklaştır: çakışan noktaları diğer nehirden 2,5 px uzağa it
                for k in hit:
                    if k == 0 and x.parent_id >= 0:
                        continue
                    v = px[k] - Y[j[k]]
                    nv = np.hypot(*v)
                    if nv < 1e-6:
                        t_ = np.gradient(px, axis=0)[k]
                        v = np.array([-t_[1], t_[0]])
                        nv = np.hypot(*v)
                    px[k] = Y[j[k]] + v / nv * 2.6
                x.points = px
                changed = True
        if drop:
            rivers = [r for r in rivers if r.id not in drop]
        if not changed:
            break
    # son çare: hâlâ 1 px'ten yakın ilişkisiz çiftlerde küçük ve kolsuz olan atılır
    has_child = {r.parent_id for r in rivers if r.parent_id >= 0}
    geoms = [LineString(np.asarray(r.points, float)) for r in rivers]
    A, B = STRtree(geoms).query(geoms, predicate="dwithin", distance=1.0)
    drop = set()
    for a, b in zip(A, B):
        if a >= b:
            continue
        ra, rb = rivers[a], rivers[b]
        if ra.parent_id == rb.id or rb.parent_id == ra.id or (ra.distributary and rb.distributary and ra.parent_id == rb.parent_id):
            continue
        x = ra if ra.flow_max <= rb.flow_max else rb
        if x.id not in has_child:
            drop.add(x.id)
    return [r for r in rivers if r.id not in drop]


def _rasterize_rivers(rivers, H, W):
    """Nehir çizgilerini orta düzeyde rasterleştirir (katman_nehir.png ile çizim aynı yolu kullanır)."""
    img = np.zeros((H, W), np.uint8)
    for r in rivers:
        p = np.asarray(r.points, float)
        wd = np.asarray(r.widths, float)
        if len(p) < 2:
            continue
        th = np.maximum(1, np.round(wd)).astype(int)
        val = np.clip(1 + np.round(wd * 10), 1, 255).astype(np.uint8)
        # aynı kalınlıktaki ardışık parçaları tek polyline olarak çiz
        i = 0
        n = len(p)
        while i < n - 1:
            j = i + 1
            while j < n - 1 and th[j] == th[i]:
                j += 1
            seg = np.round(p[i:j + 1] * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [seg], False, int(val[i]), thickness=int(th[i]), lineType=cv2.LINE_8, shift=4)
            i = j
        # orta hat pikselleri her zaman işaretli (çizim = veri, N-V1)
        d1, ex = _resample(p, 0.5, wd[:, None] if len(wd) == len(p) else None)
        xs = np.clip(np.round(d1[:, 0]).astype(int), 0, W - 1)
        ys = np.clip(np.round(d1[:, 1]).astype(int), 0, H - 1)
        cur = img[ys, xs]
        img[ys, xs] = np.where(cur > 0, cur, int(val[0]))
    return img


def _finish(cfg, tect, z, land, lake, lake_meta, cirques, acc, rivers, h, w, H, W, sc, mouth_info=None):
    off = 0.5 * (sc - 1)
    # 10. yatak oyması
    carved = z.copy()
    pts_all, bed_all, hw_all, belt_all = [], [], [], []
    for r in rivers:
        p = np.asarray(r.points, float)
        sx = (p[:, 0] - off) / sc
        sy = (p[:, 1] - off) / sc
        zs = ndimage.map_coordinates(z, [sy, sx], order=1, mode="nearest")
        wd = np.asarray(r.widths, float)
        depth = 0.0006 + 0.0020 * (wd / GENISLIK_MAKS)
        bed = zs - depth
        bed = np.minimum.accumulate(bed[::-1])[::-1]
        bed = np.maximum(bed, 2e-4)
        bed = np.minimum.accumulate(bed[::-1])[::-1]
        r.elevations = bed
        pts_all.append(np.column_stack([sy, sx]))
        bed_all.append(bed)
        hw_all.append(wd / (2 * sc))
        bl = np.asarray(r.belt, float)
        belt_all.append((bl if len(bl) == len(p) else np.zeros(len(p))) / sc)
    if pts_all:
        PS = np.vstack(pts_all)
        BD = np.concatenate(bed_all)
        HWd = np.concatenate(hw_all)
        BLT = np.concatenate(belt_all)
        iy = np.clip(np.round(PS[:, 0]).astype(int), 0, h - 1)
        ix = np.clip(np.round(PS[:, 1]).astype(int), 0, w - 1)
        o = np.argsort(-BD)               # en alçak yatak en son yazılır (kazanır)
        idx_img = -np.ones((h, w), np.int64)
        idx_img[iy[o], ix[o]] = o
        dist, inds = ndimage.distance_transform_edt(idx_img < 0, return_indices=True)
        near = idx_img[inds[0], inds[1]]
        bank = 0.0015
        target = BD[near] + bank * np.maximum(dist - HWd[near], 0.0)
        zone = (dist <= 4.0 + HWd[near]) & land & (lake == 0)
        carved = np.where(zone, np.minimum(carved, target), carved)
        # taşkın düzlüğü: menderesli ova kesiminde nehrin yanal göçüyle düzleşmiş vadi tabanı (kenarda yumuşak geçiş)
        bl = BLT[near]
        fpz = (bl > 0.5) & (dist <= bl * 1.3) & land & (lake == 0)
        if fpz.any():
            t_fp = BD[near] + 0.0005 + 0.00004 * dist
            wgt = np.clip((bl * 1.3 - dist) / np.maximum(bl * 0.7, 1e-6), 0.0, 1.0)
            wgt = wgt * wgt * (3 - 2 * wgt)
            flat = carved * (1 - wgt) + np.minimum(carved, t_fp) * wgt
            carved = np.where(fpz, np.minimum(carved, flat), carved)
        # oyma farkı yumuşatılır: piksel çukurları ve basamaklar kalmaz
        dlt = ndimage.gaussian_filter(carved - z, 1.2)
        cds = ndimage.distance_transform_edt(land)
        dlt = dlt * np.clip((cds - 1.5) / 4.0, 0.0, 1.0)      # kıyıda oyma yok: kıyı çizgisi yerinde kalır
        carved = np.where(land & (lake == 0), z + np.minimum(dlt, 0.0), carved)
        carved = np.where(land, np.maximum(carved, 1e-4), carved).astype(np.float32)
        # kıyı ovasında doğal set: nehir boyunca kara, deniz seviyesinin biraz üstünde kalır (orta düzey kübik
        # büyütmede yatak denize düşmez)
        rv_px = np.zeros((h, w), bool)
        rv_px[iy, ix] = True
        rv_px = ndimage.binary_dilation(rv_px, iterations=1) & land & (lake == 0) & (cds <= 8)
        carved = np.where(rv_px, np.maximum(carved, 8e-4), carved).astype(np.float32)

    # 10b. son yükseklikte (orta düzey, kübik) ağız ve deniz/göl denetimi
    el44 = cv2.resize(carved, (W, H), interpolation=cv2.INTER_CUBIC)
    land44 = el44 > 0
    lake44 = cv2.resize((lake > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    bad44 = ~land44 | lake44
    _, near_ok = ndimage.distance_transform_edt(bad44, return_indices=True)
    cd44 = ndimage.distance_transform_edt(land44)
    for r in rivers:
        p = np.asarray(r.points, float)
        wd = np.asarray(r.widths, float)
        fl = np.asarray(r.flows, float)
        bd = np.asarray(r.elevations, float)
        if r.mouth_type == "kol" and not r.distributary and len(p) >= 8:
            d1k, _ = _resample(p[3:], 0.5)
            if (el44[np.clip(np.round(d1k[:, 1]).astype(int), 0, H - 1), np.clip(np.round(d1k[:, 0]).astype(int), 0, W - 1)] <= 0).any():
                r.mouth_type = "deniz"          # kol bir deniz koluna ulaşıyor: orada denize dökülür
                r.parent_id = -1
                r.is_main_stem = True
        if r.mouth_type in ("deniz", "halic", "delta", "dagitici") and len(p) >= 4:
            # ağız tarafında denize değen kısım kesilir (nehir kıyıya ilk ulaştığı yerde dökülür)
            d1, _ = _resample(p, 0.5)
            sea = el44[np.clip(np.round(d1[:, 1]).astype(int), 0, H - 1), np.clip(np.round(d1[:, 0]).astype(int), 0, W - 1)] <= 0
            if sea.any():
                s1 = _cum_len(d1)
                sp = _cum_len(p)
                s_last = s1[np.where(sea)[0].max()]
                if s_last <= sp[-1] - 8.0:      # nehir denize ilk ulaştığı yerde biter
                    k = min(int(np.searchsorted(sp, s_last + 0.75)), len(p) - 3)
                    p, wd, fl, bd = p[k:], wd[k:], fl[k:], bd[k:]
                    r.belt = np.asarray(r.belt, float)[k:] if len(r.belt) else r.belt
            blt = np.asarray(r.belt, float) if len(r.belt) else np.zeros(len(p))
            dvec = p[0] - p[1]
            dvec /= max(np.hypot(*dvec), 1e-9)
            q = p[0].copy()
            for _ in range(200):
                nq = q + 0.25 * dvec
                if el44[int(np.clip(round(nq[1]), 0, H - 1)), int(np.clip(round(nq[0]), 0, W - 1))] <= 0:
                    break
                q = nq
                if cd44[int(np.clip(round(q[1]), 0, H - 1)), int(np.clip(round(q[0]), 0, W - 1))] <= 1.0:
                    break
            qy, qx = int(np.clip(round(q[1]), 1, H - 2)), int(np.clip(round(q[0]), 1, W - 2))
            if cd44[qy, qx] > 1.0:
                best = None
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if el44[qy + dy, qx + dx] > 0 and cd44[qy + dy, qx + dx] <= 1.0:
                            dd_ = np.hypot(qx + dx - (q[0] + dvec[0]), qy + dy - (q[1] + dvec[1]))
                            if best is None or dd_ < best[0]:
                                best = (dd_, np.array([qx + dx, qy + dy], float))
                if best is not None:
                    q = best[1]
            if np.hypot(*(q - p[0])) > 0.2:
                p = np.vstack([q, p]); wd = np.concatenate([[wd[0]], wd]); fl = np.concatenate([[fl[0]], fl]); bd = np.concatenate([[bd[0]], bd])
                blt = np.concatenate([[blt[0]], blt]) if len(blt) else blt
            r.belt = blt
        # ara noktalar denizde ya da gölde kalmasın: en yakın geçerli kara pikseline taşı
        iy = np.clip(np.round(p[:, 1]).astype(int), 0, H - 1)
        ix = np.clip(np.round(p[:, 0]).astype(int), 0, W - 1)
        badp = bad44[iy, ix]
        badp[0] = False if r.mouth_type in ("deniz", "gol") else badp[0]
        if badp.any():
            jj = np.where(badp)[0]
            p[jj, 0] = near_ok[1][iy[jj], ix[jj]]
            p[jj, 1] = near_ok[0][iy[jj], ix[jj]]
        r.points, r.widths, r.flows, r.elevations = p, wd, fl, bd
    _relink(rivers)
    rivers = _deconflict(rivers)
    _relink(rivers)
    for r in rivers:   # kısa nehirler ince kalır (dağıtıcı kollar ve kesilmiş parçalar dahil)
        if _cum_len(np.asarray(r.points, float))[-1] < 300.0:
            r.widths = np.minimum(np.asarray(r.widths, float), GENISLIK_KISA)

    # nehir maskeleri (sim)
    river_mask = np.zeros((h, w), np.float32)
    for r in rivers:
        p = np.asarray(r.points, float)
        sy = np.clip(np.round((p[:, 1] - off) / sc).astype(int), 0, h - 1)
        sx = np.clip(np.round((p[:, 0] - off) / sc).astype(int), 0, w - 1)
        np.maximum.at(river_mask, (sy, sx), np.asarray(r.widths, np.float32))
    major = river_mask >= 3.0

    # göller
    lakes = []
    glacial = np.zeros((h, w), bool)
    for lm in lake_meta:
        m = lake == lm["id"]
        if not m.any():
            continue
        ys, xs = np.where(m)
        y0, y1, x0, x1 = max(ys.min() - 2, 0), min(ys.max() + 3, h), max(xs.min() - 2, 0), min(xs.max() + 3, w)
        sub = m[y0:y1, x0:x1].astype(np.float32)
        up = cv2.resize(sub, ((x1 - x0) * int(sc), (y1 - y0) * int(sc)), interpolation=cv2.INTER_LINEAR)
        up = cv2.GaussianBlur(up, (0, 0), 0.8)
        cnts, _ = cv2.findContours((up >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        poly = []
        if cnts:
            c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
            poly = (c + np.array([x0 * sc, y0 * sc])).round(1).tolist()
        if lm["glacial"]:
            glacial |= m
        lakes.append(LakeInfo(id=lm["id"], center=(float(xs.mean() * sc + off), float(ys.mean() * sc + off)),
                              area_px=int(m.sum() * sc * sc), is_glacial=lm["glacial"], elevation=round(lm["level"], 5),
                              polygon=poly, is_salt=lm["salt"]))
    for r in rivers:
        if r.mouth_type == "gol" and r.lake_in:
            for lk in lakes:
                if lk.id == r.lake_in:
                    lk.inflow_rivers.append(r.id)
        if r.lake_out:
            for lk in lakes:
                if lk.id == r.lake_out:
                    lk.outflow_river = r.id

    # kıyı tipi
    dist_land = ndimage.distance_transform_edt(land)
    dist_sea = ndimage.distance_transform_edt(~land)
    coast_band = (dist_land <= 8) & (dist_sea <= 8)
    gy, gx = np.gradient(carved)
    sl = np.hypot(gx, gy)
    sea_smooth = ndimage.uniform_filter((~land).astype(np.float32), size=27)
    coastal_type = np.zeros((h, w), np.int32)
    is_cliff = coast_band & ((sl > 0.012) | (tect.ridge_field > 0.22) | (carved > 0.14))
    is_bay = coast_band & ~is_cliff & ((sea_smooth < 0.44) | (river_mask > 0.45))
    coastal_type[is_cliff] = 1
    coastal_type[coast_band & ~is_cliff & ~is_bay] = 2
    coastal_type[is_bay] = 3

    for r in rivers:
        r.points = np.round(np.asarray(r.points, float), 2).tolist()
        r.widths = np.round(np.asarray(r.widths, float), 3).tolist()
        r.flows = np.round(np.asarray(r.flows, float), 2).tolist()
        r.elevations = np.round(np.asarray(r.elevations, float), 5).tolist()
    raster = _rasterize_rivers(rivers, H, W)
    return HydrologyOutput(carved_elevation=carved, river_mask=river_mask, major_river_mask=major, lake_mask=lake.astype(np.int32),
                           glacial_lake_mask=glacial, flow_acc=acc.reshape(h, w).astype(np.float32), coastal_type=coastal_type,
                           rivers=rivers, lakes=lakes, river_raster=raster, mouth_info=mouth_info or [])
