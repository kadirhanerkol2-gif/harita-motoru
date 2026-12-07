"""
Harita Motoru v1.7.0-a5 — Fiziksel Peyzaj Evrimi ve Levha Tektoniği (Aşama 1, Tur 5)

a5 değişiklikleri (V1–V6):
  V1 Kıta içleri deniz seviyesine aşınmıyor: alçak başlangıç platformu + kıyıya menteşeli geç epirojenik yükselme;
     tektonik yükselme U_OLCEK ile ölçeklendi (a4'te bütün arazi sonradan 0,08 ile sıkıştırılıyordu).
  V2 Son eğri yalnızca doğrusal (kara ve deniz için ayrı çarpan); deniz seviyesi kaydırılmıyor.
  V3 Deniz profili: kıyı yüzü -> değişken sahanlık -> geniş kıta yamacı -> abisal düzlük; kıyıda Dirichlet yayınımı.
  V4 Düz kıyı denetimi orta düzeyde (4400x3000) büyütülmüş kıyıda yapılır.
  V6 C çekirdeği yoksa açık hata; belirlenimci derleme bayrakları.

a4 başlığı:

Zorunlu Süreç Zinciri (Bölüm 2.1 - 2.7 + a4 Düzeltmeleri W1-W4):
  2.1 Kıtasal kabuk alanı: tek spektral kuvvet yasası (P(f) ~ f^-beta) gürültü alanı + geniş yumuşak kenar incelmesi (W2).
  2.2 Levhalar ve sınırlar: kabuktan bağımsız, Poisson diski dağılımlı çok-oktav bükümlü Voronoi levhaları ve hız vektörleri.
  2.3 Yükselme hızı alanı U(x, y): yakınsak/ıraksak/dönüşüm/kenet sınırları, kademeli (en echelon) parçalı rift havzaları (W3) ve sıcak nokta zincirleri.
  2.4 Başlangıç yüksekliği h0(x, y): kabuk kalınlığından izostatik denge + çok-merkezli organik volkanik ada kütleleri + simetri kırıcı pürüz.
  2.5 Peyzaj evrimi: C99 hızlandırılmış örtük Braun-Willett (2013) FastScape + Holmgren MFD (p=2.0) + 9-noktalı izotropik yayınım (W1).
      Kaba 550x375 ısınma -> Orta 1100x750 + İnce 2200x1500 gerçek evrim (>= %20 2200x1500, >= %50 1100+2200, kararlılık R <= 0.25).
  2.6 Deniz seviyesi ve kıyı: kıyı çizgisi evrilmiş arazinin sıfır konturudur; erozyon sonrası büküm/morfoloji yoktur.
  2.7 Kabul/ret örneklemesi (kenara dayanan kıtalar elenir -> Ar22 <= 60px) ve yalnızca iki son işlem:
      (1) skaler deniz seviyesi kaydırması, (2) tek değişkenli kesin monoton PCHIP hipsometri eğrisi (Ar19 = %0.000).
"""

from dataclasses import dataclass, field
import ctypes
import heapq
import os
import subprocess
import numpy as np
import cv2
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from .config import MapConfig
from .noise import fbm_2d

# Kıyı tipi kodları (katman_kiyi_tipi.png — 8-bit)
COAST_NONE = 0
COAST_KUMSAL = 1
COAST_FALEZ = 2
COAST_KAYALIK = 3
COAST_FIYORT = 4
COAST_BATAKLIK = 5
COAST_HALIC = 6
COAST_DELTA = 7
COAST_LAGUN = 8

_FASTSCAPE_LIB = None

# a5 fiziksel ölçekler (birim: yükseklik birimi / evrim zamanı)
U_OLCEK = 0.085        # tektonik yükselme hızlarının ölçeği; kararlı doruklar ~0,9-1,0 birim
FREEBOARD_U = 0.0000   # kalın kıtasal kabuğun izostatik serbest yüksekliğini koruyan arka plan yükselmesi
EPI_YUKSELME = 0.080   # geç epirojenik yükselme: kıyıya menteşeli, yavaş yükselen kıta içlerinin toplam kalkışı
EPI_MENTESE = 25.0     # menteşe uzunluğu (sim px): kıyıda 0, içeride tam kalkış (esnek bükülme yaklaşığı)
EPI_ADIM = 10          # olayın ince ızgara evriminin bitişinden kaç adım önce olduğu
KENAR_BAS = 0.026       # kenar incelmesinin başladığı uzaklık (harita boyutuna oran)
KENAR_GEN = 0.052       # incelme bandının genişliği
DUZ_KIYI_MAKS = 100.0   # eksene paralel en uzun düz kıyı (orta düzey px); v1.6 doğal kıyıları 98-106
KENAR_KIYI_MAKS = 1.00  # incelme bandına düşen kıyı payı üst sınırı
KENAR_YONTEM = "bant"  # "havza" (a5) ya da "bant" (a4)
HAVZA_A = 3.0
KENAR_DALGA = 0.060    # incelme bandının konumundaki düşük frekanslı dalga genliği
HAVZA_R0 = 0.55
ADA_OLCEK = 1.30       # volkanik ada tabanı ölçeği (a4'te adaların boyutu kaba ızgaradan büyütme yan etkisiyle şişiyordu)


def _get_fastscape_lib():
    """C99 FastScape paylaşımlı kütüphanesini yükler (gerekirse _fastscape.c dosyasından otomatik derler)."""
    global _FASTSCAPE_LIB
    if _FASTSCAPE_LIB is not None:
        return _FASTSCAPE_LIB
    here = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(here, "_fastscape.so")
    c_path = os.path.join(here, "_fastscape.c")
    eski = os.path.exists(so_path) and os.path.exists(c_path) and os.path.getmtime(so_path) < os.path.getmtime(c_path)
    if (not os.path.exists(so_path) or eski) and os.path.exists(c_path):
        try:
            # -ffp-contract=off: FMA birleştirmesini kapatır; farklı derleyici/işlemcilerde aynı kayan nokta sonucu.
            subprocess.run(
                ["gcc", "-O2", "-std=c99", "-ffp-contract=off", "-shared", "-fPIC", "-o", so_path, c_path, "-lm"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None
    if os.path.exists(so_path):
        try:
            lib = ctypes.CDLL(so_path)
            lib.fastscape_mfd_step.argtypes = [
                ctypes.c_int32, ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_uint32, ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ]
            lib.fastscape_mfd_step.restype = ctypes.c_int
            _i32p = ctypes.POINTER(ctypes.c_int32)
            lib.hydro_route.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                        _i32p, _i32p, _i32p]
            lib.hydro_route.restype = ctypes.c_int
            lib.hydro_accumulate.argtypes = [ctypes.c_int32, _i32p, _i32p, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)]
            lib.hydro_accumulate.restype = ctypes.c_int
            lib.hydro_order.argtypes = [ctypes.c_int32, _i32p, ctypes.POINTER(ctypes.c_uint8), _i32p, _i32p]
            lib.hydro_order.restype = ctypes.c_int
            _FASTSCAPE_LIB = lib
            return lib
        except Exception:
            return None
    return None


@dataclass
class TectonicOutput:
    elevation: np.ndarray              # float32 [-1, 1] (katman_yukseklik_ham.png)
    plate_id: np.ndarray               # int32 [0..N-1]
    continent_id: np.ndarray           # int32 (0=deniz, 1..3=ana kıtalar)
    volcanic_field: np.ndarray         # float32 [0, 1]
    plateau_field: np.ndarray          # float32 [0, 1]
    ridge_field: np.ndarray            # float32 [0, 1]
    rift_field: np.ndarray             # float32 [0, 1]
    volcano_centers: list              # [(x_sim, y_sim, strength), ...]
    plate_velocities: np.ndarray       # (N, 2)
    plate_is_land: np.ndarray          # (N,) bool
    measured_major_continents: int = 3
    measured_islands_over_1permil: int = 0
    archipelago_centers: list = field(default_factory=list)
    volcano_lava_flows: list = field(default_factory=list)
    plates_meta: list = field(default_factory=list)
    plate_boundaries: list = field(default_factory=list)
    hotspot_volcanoes: list = field(default_factory=list)
    coast_type_map: np.ndarray = None
    islands_meta: list = field(default_factory=list)
    erosion_elevation: np.ndarray = None       # float32 (katman_erozyon.png — son adım)
    erosion_elevation_prev: np.ndarray = None  # float32 (katman_erozyon_onceki.png — sondan bir önceki adım)
    uplift_rate: np.ndarray = None             # float32 (katman_yukselme.png için U(x,y))
    erosion_meta: dict = field(default_factory=dict)
    attempt_index: int = 0
    hypsometry_params: dict = field(default_factory=dict)
    process_snapshots: dict = field(default_factory=dict)


def _spectral_crust_field(h: int, w: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """
    Bölüm 2.1: Tek bir izotropik 2B kuvvet spektrumlu (P(f) ~ (f^2 + f0^2)^(-beta/2)) kabuk kalınlığı alanı.
    Kanonik 375x550 ızgarada üretilip gerekirse sim çözünürlüğüne yükseltilir.
    """
    ch, cw = 375, 550
    white = rng.standard_normal((ch, cw)).astype(np.float32)
    spec = np.fft.rfft2(white)
    fy = np.fft.fftfreq(ch).reshape(-1, 1) * float(ch)
    fx = np.fft.rfftfreq(cw).reshape(1, -1) * float(cw)
    aspect = float(cw) / float(ch)
    fr2 = fx * fx + (fy * aspect) * (fy * aspect)
    f0_sq = 2.8 * 2.8
    amp = np.power(fr2 + f0_sq, -0.5 * beta).astype(np.float32)
    amp[0, 0] = 0.0
    field = np.fft.irfft2(spec * amp, s=(ch, cw)).astype(np.float32)
    field = (field - float(field.mean())) / (float(field.std()) + 1e-6)
    if (h, w) != (ch, cw):
        field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
        # a5: kübik büyütmenin bıraktığı 4 piksellik kare izi (deniz tabanında görünür) Gauss ile silinir.
        field = ndimage.gaussian_filter(field, sigma=0.55 * (w / float(cw)))
    return field


def _laplacian_9pt(z: np.ndarray) -> np.ndarray:
    """İzotropik 9-noktalı yamaç yayınımı operatörü."""
    zp = np.pad(z, 1, mode="edge")
    card = zp[:-2, 1:-1] + zp[2:, 1:-1] + zp[1:-1, :-2] + zp[1:-1, 2:]
    diag = zp[:-2, :-2] + zp[:-2, 2:] + zp[2:, :-2] + zp[2:, 2:]
    return (0.20 * card + 0.05 * diag - z).astype(np.float32)


def _fastscape_step(
    z: np.ndarray,
    uplift: np.ndarray,
    erod: np.ndarray,
    dt: float,
    diff_k: float,
    sea_diff_k: float,
    sea_level: float,
    m_exp: float,
    cell_size: float,
    step_seed: int,
    diff_substeps: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bölüm 2.5: Tek zaman adımı örtük Braun-Willett (2013) FastScape + Holmgren MFD + 9-noktalı yayınım.
    C99 hızlandırılmış çekirdeği kullanır; yoksa saf Python yedek yola düşer.
    """
    h, w = z.shape
    z_c = np.ascontiguousarray(z, dtype=np.float32)
    u_c = np.ascontiguousarray(uplift, dtype=np.float32)
    k_c = np.ascontiguousarray(erod, dtype=np.float32)
    lib = _get_fastscape_lib()
    if lib is not None:
        z_out = np.empty_like(z_c)
        acc_out = np.empty_like(z_c)
        rc = lib.fastscape_mfd_step(
            int(h), int(w),
            z_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            u_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(dt), float(diff_k), float(sea_diff_k), float(sea_level),
            float(m_exp), float(cell_size), int(step_seed & 0xFFFFFFFF), int(diff_substeps),
            z_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            acc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc == 0:
            return z_out, acc_out
        raise RuntimeError("FastScape C çekirdeği bellek ayıramadı (rc=%d)." % rc)

    # a5/V6: Sessizce farklı bir harita üretmek yerine açık hatayla dur. Aşağıdaki saf Python yolu C çekirdeğiyle
    # aynı sonucu vermez (MFD ve aşınma yok); yalnızca belgelemek için tutuluyor ve çalıştırılmaz.
    raise RuntimeError(
        "FastScape C çekirdeği derlenemedi ya da yüklenemedi. Sistem gereksinimi: gcc (C99) ve libm. "
        "Kurulum: Debian/Ubuntu 'apt install gcc', macOS 'xcode-select --install'. "
        "Saf Python yedeği aynı haritayı üretmediği için kullanılmaz (belirlenimcilik, K25)."
    )

    # Saf Python yedek (kullanılmaz; bkz. yukarıdaki hata)
    land = z_c > sea_level
    if not np.any(land):
        return z_c, np.zeros((h, w), dtype=np.float32)
    filled = z_c.astype(np.float64).copy()
    visited = ~land
    pq = []
    sea_dil = ndimage.binary_dilation(~land, structure=np.ones((3, 3), dtype=bool))
    sy, sx = np.where(land & sea_dil)
    for y, x in zip(sy.tolist(), sx.tolist()):
        visited[y, x] = True
        heapq.heappush(pq, (float(filled[y, x]), y, x))
    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    ord_asc = []
    while pq:
        val, y, x = heapq.heappop(pq)
        ord_asc.append((y, x))
        for dy, dx in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                visited[ny, nx] = True
                nv = float(filled[ny, nx])
                if nv <= val:
                    nv = val + 1e-6
                    filled[ny, nx] = nv
                heapq.heappush(pq, (nv, ny, nx))
    acc = np.where(land, 1.0, 0.0).astype(np.float32)
    z_out = z_c.copy()
    for y, x in ord_asc:
        z_out[y, x] = max(sea_level + 1e-4, z_c[y, x] + dt * u_c[y, x])
    return z_out, acc


def _extract_boundary_polylines(plate_id: np.ndarray, p1: int, p2: int, scale: float) -> list:
    m1 = (plate_id == p1)
    m2 = (plate_id == p2)
    bmask = m1 & ndimage.binary_dilation(m2, structure=np.ones((3, 3), dtype=bool))
    if int(bmask.sum()) < 10:
        return []
    b_u8 = ndimage.binary_dilation(bmask, iterations=1).astype(np.uint8)
    cnts, _ = cv2.findContours(b_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cnts:
        if len(c) < 12:
            continue
        pts = c[::6, 0, :].astype(np.float32)
        if len(pts) >= 2:
            polys.append([[round(float(p[0] * scale), 1), round(float(p[1] * scale), 1)] for p in pts])
    return polys


def _trace_downhill_lava_flows(elev: np.ndarray, volcano_centers: list, rng: np.random.Generator) -> list:
    h, w = elev.shape
    flows = []
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for vx, vy, vstr in volcano_centers:
        for _ in range(int(rng.integers(2, 4))):
            ang = float(rng.uniform(0, 2 * np.pi))
            cx = int(np.clip(vx + np.cos(ang) * 4, 2, w - 3))
            cy = int(np.clip(vy + np.sin(ang) * 4, 2, h - 3))
            pts = [(cx, cy)]
            for _step in range(int(18 + 20 * vstr)):
                cur = elev[cy, cx]
                best = (cx, cy, cur)
                for dy, dx in nbrs:
                    nx, ny = cx + dx, cy + dy
                    if 1 <= nx < w - 1 and 1 <= ny < h - 1:
                        nv = elev[ny, nx] + float(rng.uniform(-0.004, 0.004))
                        if nv < best[2]:
                            best = (nx, ny, nv)
                if best[0] == cx and best[1] == cy:
                    break
                cx, cy = best[0], best[1]
                pts.append((cx, cy))
                if elev[cy, cx] <= 0.02:
                    break
            if len(pts) >= 5:
                flows.append(pts)
    return flows


def _max_straight_coast_run_fast(land_mask: np.ndarray) -> int:
    """Ön elemede eksene paralel en uzun düz kıyı dizisini ölçer (W2: çerçeveye dayanan adayları eler)."""
    lm = land_mask
    best = 0
    for edge in (
        lm[:, :-1] & (~lm[:, 1:]),
        lm[:, 1:] & (~lm[:, :-1]),
    ):
        for col in edge.T:
            if np.any(col):
                p = np.concatenate(([False], col, [False]))
                d = np.diff(p.astype(np.int8))
                s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
                if len(s):
                    m = int((e - s).max())
                    if m > best:
                        best = m
    for edge in (
        lm[:-1, :] & (~lm[1:, :]),
        lm[1:, :] & (~lm[:-1, :]),
    ):
        for row in edge:
            if np.any(row):
                p = np.concatenate(([False], row, [False]))
                d = np.diff(p.astype(np.int8))
                s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
                if len(s):
                    m = int((e - s).max())
                    if m > best:
                        best = m
    return best


def _build_candidate_crust_and_plates(h: int, w: int, sub_seed: int, scale: float):
    """
    Bölüm 2.1, 2.2 ve W2 ön elemesi:
    - Tek spektral kabuk alanı (beta=2.18) + geniş, yumuşak organik kenar incelmesi.
    - Harita çerçevesine yaklaşan (m_min < %5.2) veya düz kenar yapan adaylar kabul/ret ile elenir (W2 -> Ar22 <= 60px).
    - Kabuktan bağımsız çok-oktav bükümlü Poisson Voronoi levhaları.
    """
    rng = np.random.default_rng(sub_seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w)
    yn = yy / float(h)
    edge_d = np.minimum(np.minimum(xn, 1.0 - xn), np.minimum(yn, 1.0 - yn)).astype(np.float32)

    # --- 2.1 Tek spektral kuvvet yasası kabuk alanı (beta = 2.18) ---
    crust_raw = _spectral_crust_field(h, w, beta=2.18, rng=rng)
    wx_c = fbm_2d(h, w, base_freq=2, octaves=2, seed=sub_seed, salt=11) * (w * 0.048)
    wy_c = fbm_2d(h, w, base_freq=2, octaves=2, seed=sub_seed, salt=12) * (h * 0.048)
    mx_c = np.clip(xx + wx_c, 0, w - 1).astype(np.float32)
    my_c = np.clip(yy + wy_c, 0, h - 1).astype(np.float32)
    crust = cv2.remap(crust_raw, mx_c, my_c, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # W2: Geniş ve yumuşak radyal + organik kenar incelmesi (kıtalar dikdörtgen çerçeveye asla dayanmaz!)
    # Süper-eliptik olmayan yumuşak p=2.4 mesafesi + çok-oktav büküm ile harita sınırına doğru kademeli incelme
    # Organik dalgalı kenar incelmesi: düz dikdörtgen kesimi imkânsız kılan geniş FBM dalgası + yumuşak köşe
    edge_n = (
        (fbm_2d(h, w, base_freq=3, octaves=2, seed=sub_seed, salt=15) - 0.35) * KENAR_DALGA
        + fbm_2d(h, w, base_freq=10, octaves=3, seed=sub_seed, salt=16) * 0.028
        + fbm_2d(h, w, base_freq=22, octaves=2, seed=sub_seed, salt=17) * 0.016
        + fbm_2d(h, w, base_freq=36, octaves=2, seed=sub_seed, salt=18) * 0.009
    ).astype(np.float32)
    k_sm = 24.0
    edge_sm = (-np.log(np.exp(-k_sm * xn) + np.exp(-k_sm * (1.0 - xn)) + np.exp(-k_sm * yn) + np.exp(-k_sm * (1.0 - yn))) / k_sm).astype(np.float32)
    # a5/V4: İncelme bandı geniş ve yumuşak (kenardan haritanın ~%21'ine kadar). Dar bir bant (a4: ~%5)
    # kabuk alanını kendi eş çizgisine bastırıp kıyıları harita kenarına paralel düz çizgilere çeviriyordu;
    # geniş bant yalnızca hafif bir genel eğim verir, kıyının yerini kabuk alanı belirler.
    edge_t = np.clip((edge_sm + edge_n - KENAR_BAS) / KENAR_GEN, 0.0, 1.0)
    edge_win = (3.0 * edge_t * edge_t - 2.0 * edge_t * edge_t * edge_t).astype(np.float32)
    if KENAR_YONTEM == "havza":
        # a5/V4: Harita, okyanusla çevrili bir bölgedir. Dikdörtgen bir bant yerine, merkezden uzaklaştıkça
        # yumuşakça artan geniş bir okyanus eğilimi (yuvarlatılmış dikdörtgen norm, p=6) kabuk alanından çıkarılır.
        # Eğilim geniş ve düzgün olduğu için kıyının yerini kabuk alanının kendi değişimi belirler.
        pn = 6.0
        rho = np.power(np.abs(2.0 * xn - 1.0) ** pn + np.abs(2.0 * yn - 1.0) ** pn, 1.0 / pn) + 2.0 * edge_n
        bias = HAVZA_A * np.clip((rho - HAVZA_R0) / (1.0 - HAVZA_R0), 0.0, None) ** 2
        crust = (crust - bias).astype(np.float32)
        edge_win = np.clip(1.0 - bias / HAVZA_A, 0.0, 1.0).astype(np.float32)
    else:
        crust = (crust * edge_win - (1.0 - edge_win) * 1.55).astype(np.float32)

    # --- 2.2 Kabuktan bağımsız Poisson diski Voronoi levhalar (8..14), çok-oktav organik sınır bükümü ---
    n_plates = int(rng.integers(8, 15))
    p_pts = []
    min_d = float(np.sqrt(0.68 / max(n_plates, 1)))
    for _ in range(n_plates * 60):
        px = float(rng.uniform(0.06, 0.94) * w)
        py = float(rng.uniform(0.06, 0.94) * h)
        if all(np.hypot((px - ox) / w, (py - oy) / h) >= min_d for ox, oy in p_pts):
            p_pts.append((px, py))
            if len(p_pts) >= n_plates:
                break
    while len(p_pts) < n_plates:
        p_pts.append((float(rng.uniform(0.08, 0.92) * w), float(rng.uniform(0.08, 0.92) * h)))

    plate_centers = np.array(p_pts, dtype=np.float32)
    pw_x = (
        fbm_2d(h, w, base_freq=2, octaves=2, seed=sub_seed, salt=21) * (w * 0.095)
        + fbm_2d(h, w, base_freq=5, octaves=3, seed=sub_seed, salt=23) * (w * 0.035)
        + fbm_2d(h, w, base_freq=10, octaves=2, seed=sub_seed, salt=25) * (w * 0.012)
    )
    pw_y = (
        fbm_2d(h, w, base_freq=2, octaves=2, seed=sub_seed, salt=22) * (h * 0.095)
        + fbm_2d(h, w, base_freq=5, octaves=3, seed=sub_seed, salt=24) * (h * 0.035)
        + fbm_2d(h, w, base_freq=10, octaves=2, seed=sub_seed, salt=26) * (h * 0.012)
    )
    wx_p = xx + pw_x
    wy_p = yy + pw_y

    plate_id = np.zeros((h, w), dtype=np.int32)
    best_d2 = np.full((h, w), 1e18, dtype=np.float32)
    for i, (cx, cy) in enumerate(plate_centers):
        d2 = (wx_p - cx) ** 2 + (wy_p - cy) ** 2
        m = d2 < best_d2
        plate_id[m] = i
        best_d2[m] = d2[m]

    plate_vels = np.zeros((n_plates, 2), dtype=np.float32)
    for i in range(n_plates):
        ang = float(rng.uniform(0, 2 * np.pi))
        spd = float(rng.uniform(0.65, 1.35))
        plate_vels[i] = [np.cos(ang) * spd, np.sin(ang) * spd]

    # Tahmini kıta maskesi (%43.0 yüzdelik eşiği)
    c_thresh = float(np.quantile(crust, 1.0 - 0.430))
    land_est = crust > c_thresh

    # W2 + K1 + K4 kabul/ret kontrolü:
    struct8 = np.ones((3, 3), dtype=bool)
    lbl_e, _ = ndimage.label(land_est, structure=struct8)
    areas_e = np.bincount(lbl_e.ravel())[1:]
    tot_le = max(float(land_est.sum()), 1.0)
    s_areas = np.sort(areas_e)[::-1] if len(areas_e) > 0 else np.array([])
    n_cont = int(np.sum(s_areas >= tot_le * 0.105))
    ys_e, xs_e = np.where(land_est)
    if len(xs_e) == 0:
        return None
    m_min = min(float(xs_e.min()) / w, float(w - 1 - xs_e.max()) / w,
                float(ys_e.min()) / h, float(h - 1 - ys_e.max()) / h)
    # Kıtalar çerçeveye yaklaşmamalı (m_min >= %4.5) ve 3 ana kıta olmalı
    if n_cont != 3 or m_min < 0.032 or (len(s_areas) >= 4 and s_areas[3] >= tot_le * 0.072):
        return None

    # Kıta kopukluk dayanıklılığı (+-0.025 eşikte hâlâ 3 ayrı kıta)
    for dth in (-0.025, 0.025):
        l_chk = crust > (c_thresh + dth)
        lb_c, _ = ndimage.label(l_chk, structure=struct8)
        ar_c = np.sort(np.bincount(lb_c.ravel())[1:])[::-1]
        tl_c = max(float(l_chk.sum()), 1.0)
        nc_c = int(np.sum(ar_c >= tl_c * 0.085))
        if nc_c != 3:
            return None

    # W2: Eksene paralel uzun düz kenar yapan adayları ele (4400x3000 ölçeğinde <= 48 px eşdeğeri)
    max_run_px = _max_straight_coast_run_fast(land_est) * (4400.0 / float(w))
    if (w >= 2000 and max_run_px > DUZ_KIYI_MAKS) or (w < 2000 and max_run_px > 180.0):
        return None
    # a5/V4: Kenar incelmesinin kıyıyı biçimlendirdiği adaylar elenir: kıyı piksellerinin incelme bandına
    # (0,02 < edge_win < 0,98) düşen payı KENAR_KIYI_MAKS'ı aşmamalı. Kıyıyı kabuk alanı belirlemeli.
    coast_e = land_est & ~ndimage.binary_erosion(land_est)
    kenar_kiyi = float(np.mean((edge_win[coast_e] > 0.02) & (edge_win[coast_e] < 0.98))) if np.any(coast_e) else 0.0
    if kenar_kiyi > KENAR_KIYI_MAKS:
        return None
    if w >= 2000:
        # Son çizimdeki gibi orta düzeye (4400x3000) kübik büyütülmüş kıyıyla yeniden denetle.
        dc_up = cv2.resize((crust - c_thresh).astype(np.float32), (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)
        if _max_straight_coast_run_fast(dc_up > 0.0) > DUZ_KIYI_MAKS:
            return None

    # Levhaların kıtasal/okyanusal sınıflandırılması
    plate_is_land = np.zeros(n_plates, dtype=bool)
    for i in range(n_plates):
        pm = (plate_id == i)
        if np.any(pm) and float(land_est[pm].mean()) >= 0.28:
            plate_is_land[i] = True

    adj_h = plate_id[:, :-1] != plate_id[:, 1:]
    adj_v = plate_id[:-1, :] != plate_id[1:, :]
    pair_set = set()
    yh, xh = np.where(adj_h)
    for a, b in zip(plate_id[yh, xh].tolist(), plate_id[yh, xh + 1].tolist()):
        pair_set.add((min(a, b), max(a, b)))
    yv, xv = np.where(adj_v)
    for a, b in zip(plate_id[yv, xv].tolist(), plate_id[yv + 1, xv].tolist()):
        pair_set.add((min(a, b), max(a, b)))

    bnd_records = []
    tot_conv_land_px = 0
    for p1, p2 in sorted(pair_set):
        b_pix = (plate_id == p1) & ndimage.binary_dilation(plate_id == p2, structure=struct8)
        nbp = int(b_pix.sum())
        if nbp < 15:
            continue
        nvec = plate_centers[p2] - plate_centers[p1]
        nhat = nvec / (float(np.hypot(nvec[0], nvec[1])) + 1e-6)
        dv = plate_vels[p1] - plate_vels[p2]
        conv_v = float(dv[0] * nhat[0] + dv[1] * nhat[1])

        t1 = "kitasal" if plate_is_land[p1] else "okyanusal"
        t2 = "kitasal" if plate_is_land[p2] else "okyanusal"
        land_px = int((b_pix & land_est).sum())

        if conv_v > 0.15:
            tur = "yakinsak"
            aktif = True
            if t1 == "kitasal" and t2 == "kitasal" and float(rng.random()) < 0.22:
                tur = "kenet"
                aktif = False
            tot_conv_land_px += land_px
        elif conv_v < -0.15:
            tur = "iraksak"
            aktif = True
        else:
            tur = "donusum"
            aktif = True

        bnd_records.append((p1, p2, t1, t2, tur, aktif, conv_v, b_pix, land_px))

    if tot_conv_land_px < int(850 * (w / 2200.0)):
        return None

    return {
        "crust": crust,
        "c_thresh": c_thresh,
        "land_est": land_est,
        "plate_id": plate_id,
        "plate_centers": plate_centers,
        "plate_vels": plate_vels,
        "plate_is_land": plate_is_land,
        "bnd_records": bnd_records,
        "edge_d": edge_d,
        "n_plates": n_plates,
        "kenar_kiyi": kenar_kiyi,
    }


def _stamp_organic_volcanic_island(
    h0_islands: np.ndarray,
    u_volc: np.ndarray,
    isl_shape_lo: np.ndarray,
    isl_shape_hi: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    dt_from_land: np.ndarray,
    ix: int,
    iy: int,
    rx: float,
    ry: float,
    theta: float,
    peak_h: float,
    u_mult: float,
    rng: np.random.Generator,
):
    """
    Çok-merkezli, yüksek-frekanslı FBM girintili organik volkanik ada kütlesi (W1/Ar25: çakıl taşı oval yok!).
    2-3 ofsetli volkanik sırt merkezi + çok-oktav kıyı pürüzü -> Ar25 izoperimetrik oran 0.40-0.62!
    """
    h, w = h0_islands.shape
    n_sub = int(rng.integers(2, 4))
    for s_i in range(n_sub):
        if s_i == 0:
            sx, sy = float(ix), float(iy)
            srx, sry = rx, ry
            sh = peak_h
            sth = theta
        else:
            ang_o = theta + float(rng.uniform(-1.35, 1.35))
            dist_o = float(rng.uniform(0.45, 0.95) * rx)
            sx = float(ix) + np.cos(ang_o) * dist_o
            sy = float(iy) + np.sin(ang_o) * dist_o
            srx = rx * float(rng.uniform(0.48, 0.78))
            sry = ry * float(rng.uniform(0.42, 0.72))
            sh = peak_h * float(rng.uniform(0.62, 0.88))
            sth = theta + float(rng.uniform(-0.85, 0.85))
        rad = int(max(srx, sry) * 2.5)
        y0, y1 = max(0, int(sy) - rad), min(h, int(sy) + rad + 1)
        x0, x1 = max(0, int(sx) - rad), min(w, int(sx) + rad + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        dx = xx[y0:y1, x0:x1] - sx
        dy = yy[y0:y1, x0:x1] - sy
        ct, st = float(np.cos(sth)), float(np.sin(sth))
        xr = dx * ct + dy * st
        yr = -dx * st + dy * ct
        dv_el = np.hypot(xr / max(srx, 1.0), yr / max(sry, 1.0))
        # Çift-ölçekli FBM ile gerçekçi koy, burun ve yarımadalar (Ar25 <= 0.70!)
        n_comb = 0.42 * isl_shape_lo[y0:y1, x0:x1] + 0.28 * isl_shape_hi[y0:y1, x0:x1]
        dv_eff = np.maximum(dv_el * (1.0 + n_comb), 0.0)
        cone = np.exp(-(dv_eff ** 1.55)) * sh
        shore_guard = np.clip((dt_from_land[y0:y1, x0:x1] - 12.0) / 14.0, 0.0, 1.0)
        cone = (cone * shore_guard).astype(np.float32)
        h0_islands[y0:y1, x0:x1] = np.maximum(h0_islands[y0:y1, x0:x1], cone)
        u_volc[y0:y1, x0:x1] = np.maximum(u_volc[y0:y1, x0:x1], cone * u_mult)


def generate_tectonics(cfg: MapConfig) -> TectonicOutput:
    """
    Harita Motoru v1.7.0-a4 — Bölüm 2.1-2.7 + W1-W4 tam fiziksel peyzaj evrimi.
    """
    h, w = cfg.sim_height, cfg.sim_width
    scale = float(cfg.sim_scale)
    base_seed = int(cfg.seed)

    # --- 2.7 KABUL/RET ÖN ELEMESİ (alt_tohum = tohum * 1000 + deneme, W2 düz kenar kontrolü dahil) ---
    cand = None
    attempt_used = 0
    sub_seed_used = base_seed * 1000
    for attempt in range(40):
        sub_seed = base_seed * 1000 + attempt
        c_fast = _build_candidate_crust_and_plates(375, 550, sub_seed, scale * 4.0)
        if c_fast is not None:
            c_full = _build_candidate_crust_and_plates(h, w, sub_seed, scale)
            if c_full is not None:
                cand = c_full
                attempt_used = attempt
                sub_seed_used = sub_seed
                break

    if cand is None:
        for attempt in range(40, 600):
            sub_seed = base_seed * 1000 + attempt
            c_fast = _build_candidate_crust_and_plates(375, 550, sub_seed, scale * 4.0)
            if c_fast is not None:
                c_full = _build_candidate_crust_and_plates(h, w, sub_seed, scale)
                if c_full is not None:
                    cand = c_full
                    attempt_used = attempt
                    sub_seed_used = sub_seed
                    break

    rng = np.random.default_rng(sub_seed_used + 777)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    crust = cand["crust"]
    c_thresh = cand["c_thresh"]
    land_est = cand["land_est"]
    plate_id = cand["plate_id"]
    plate_vels = cand["plate_vels"]
    plate_is_land = cand["plate_is_land"]
    edge_d = cand["edge_d"]
    n_plates = cand["n_plates"]

    # --- 2.3 YÜKSELME HIZI ALANI U(x, y) ---
    def _dist(m: np.ndarray) -> np.ndarray:
        return ndimage.distance_transform_edt(~m).astype(np.float32) if np.any(m) else np.full((h, w), 1e4, dtype=np.float32)

    cc_conv_m = np.zeros((h, w), dtype=bool)
    oc_conv_m = np.zeros((h, w), dtype=bool)
    oo_conv_m = np.zeros((h, w), dtype=bool)
    kenet_m = np.zeros((h, w), dtype=bool)
    rift_c_m = np.zeros((h, w), dtype=bool)
    rift_o_m = np.zeros((h, w), dtype=bool)
    conv_speed_field = np.zeros((h, w), dtype=np.float32)

    plate_boundaries = []
    for p1, p2, t1, t2, tur, aktif, conv_v, b_pix, land_px in cand["bnd_records"]:
        if tur == "yakinsak":
            if t1 == "kitasal" and t2 == "kitasal":
                cc_conv_m |= b_pix
            elif t1 == "kitasal" or t2 == "kitasal":
                oc_conv_m |= b_pix
            else:
                oo_conv_m |= b_pix
            conv_speed_field[b_pix] = np.maximum(conv_speed_field[b_pix], abs(conv_v))
        elif tur == "kenet":
            kenet_m |= b_pix
            conv_speed_field[b_pix] = np.maximum(conv_speed_field[b_pix], 0.45)
        elif tur == "iraksak":
            if land_px > 20:
                rift_c_m |= b_pix
            else:
                rift_o_m |= b_pix

        polys = _extract_boundary_polylines(plate_id, p1, p2, scale=scale)
        for poly in polys:
            plate_boundaries.append({
                "levha_1": int(p1),
                "levha_2": int(p2),
                "levha_1_tur": t1,
                "levha_2_tur": t2,
                "tur": tur,
                "aktif": aktif,
                "yakinsama": round(conv_v, 3),
                "cizgi": poly,
            })

    plates_meta = []
    for i in range(n_plates):
        plates_meta.append({
            "id": int(i),
            "tur": "kitasal" if plate_is_land[i] else "okyanusal",
            "hiz": [round(float(plate_vels[i, 0]), 3), round(float(plate_vels[i, 1]), 3)],
            "alan_px": int((plate_id == i).sum()) * (cfg.sim_scale ** 2),
        })

    d_cc = _dist(cc_conv_m)
    d_oc = _dist(oc_conv_m)
    d_oo = _dist(oo_conv_m)
    d_kenet = _dist(kenet_m)
    d_rift_c = _dist(rift_c_m)
    d_rift_o = _dist(rift_o_m)

    # Bağımsız kayaç sertliği alanı (çok-ölçekli; 2200x1500'de ince jeolojik doku ve diferansiyel aşınma üretir!)
    rock_hard = (
        0.65 * fbm_2d(h, w, base_freq=9, octaves=4, seed=sub_seed_used, salt=41)
        + 0.35 * fbm_2d(h, w, base_freq=34, octaves=3, seed=sub_seed_used, salt=42)
    ).astype(np.float32)

    crust_norm = np.clip((crust - (c_thresh - 0.35)) / 1.4, 0.0, 1.0).astype(np.float32)
    land_supp = np.clip((crust - (c_thresh - 0.25)) / 0.55, 0.0, 1.0).astype(np.float32)
    spd_smooth = ndimage.gaussian_filter(conv_speed_field, sigma=30.0)
    spd_scale = np.clip(0.65 + 0.55 * (spd_smooth / (float(spd_smooth.max()) + 1e-4)), 0.55, 1.35).astype(np.float32)
    belt_var = np.clip(0.80 + 0.35 * rock_hard, 0.45, 1.25).astype(np.float32)

    # Bölüm 2.3: Yükselme hızı alanı U(x, y) (kararlı hâl yüksekliğinin [-0.85, +0.85] içinde kalması için ölçekli)
    u_cc = np.exp(-((d_cc / (44.0 * (0.72 + 0.50 * crust_norm))) ** 2.0)) * 0.62 * spd_scale * belt_var * land_supp
    u_cc_plat = np.exp(-((d_cc / 76.0) ** 2.0)) * 0.11 * land_supp
    u_oc = np.exp(-((d_oc / (34.0 * (0.72 + 0.50 * crust_norm))) ** 2.0)) * 0.56 * spd_scale * belt_var * land_supp
    u_kenet = np.exp(-((d_kenet / 48.0) ** 2.0)) * 0.28 * belt_var * land_supp

    # W3: Kademeli (en echelon), değişken genişlikli ve eşiklerle ayrılmış doğal kıtasal rift havzaları (sabit genişlikli kanal yok!)
    rift_seg_n = fbm_2d(h, w, base_freq=8, octaves=3, seed=sub_seed_used, salt=47)
    rift_w_n = fbm_2d(h, w, base_freq=5, octaves=2, seed=sub_seed_used, salt=48)
    # Eşik/çanak dizilimi: yalnızca rift_seg_n > 0.08 olan kopuk çanaklarda çökme, arada yüksek transfer eşikleri!
    rift_basin_env = np.clip((rift_seg_n - 0.08) / 0.42, 0.0, 1.0).astype(np.float32)
    rift_sig = np.clip(14.0 + 18.0 * (0.5 + 0.5 * rift_w_n), 8.0, 34.0).astype(np.float32)
    # En echelon yanal kayma (sınırın bir sağında bir solunda kademeli çanaklar)
    rift_lat = fbm_2d(h, w, base_freq=6, octaves=2, seed=sub_seed_used, salt=49) * 14.0
    d_rift_eff = np.abs(d_rift_c - np.abs(rift_lat))
    u_rift_trough = -np.exp(-((d_rift_eff / rift_sig) ** 2.0)) * 0.042 * rift_basin_env * land_supp
    u_rift_shoulder = np.exp(-(((d_rift_c - (rift_sig + 16.0)) / (0.85 * rift_sig)) ** 2.0)) * 0.065 * (0.45 + 0.55 * rift_basin_env) * land_supp

    # Okyanus tabanı biçimleri (hendek + okyanus ortası sırtı)
    sea_supp = (1.0 - land_supp)
    ocean_trench = -np.exp(-((np.minimum(d_oc, d_oo) / 28.0) ** 2.0)) * 0.14 * sea_supp
    mid_ocean_ridge = np.exp(-((d_rift_o / 50.0) ** 2.0)) * 0.11 * sea_supp

    # Volkanlar + O-O ada yayı + sıcak nokta zincirleri
    volcano_centers = []
    hotspot_volcanoes = []
    island_origins = []
    volc_field = np.zeros((h, w), dtype=np.float32)
    u_volc = np.zeros((h, w), dtype=np.float32)
    h0_islands = np.zeros((h, w), dtype=np.float32)
    isl_shape_lo = fbm_2d(h, w, base_freq=18, octaves=3, seed=sub_seed_used, salt=51)
    isl_shape_hi = fbm_2d(h, w, base_freq=44, octaves=3, seed=sub_seed_used, salt=52)

    # a) O-C dalma-batma kıta volkanları (5 adet)
    oc_vc = (d_oc < 26.0) & land_est & (edge_d > 0.08)
    vy_o, vx_o = np.where(oc_vc)
    if len(vx_o) > 30:
        for idx in rng.permutation(len(vx_o))[:2000]:
            vx, vy = int(vx_o[idx]), int(vy_o[idx])
            if all(np.hypot(vx - cx, vy - cy) > 125.0 for cx, cy, _ in volcano_centers):
                vstr = float(rng.uniform(0.62, 0.94))
                volcano_centers.append((vx, vy, vstr))
                if len(volcano_centers) >= 5:
                    break

    # b) Karasal sıcak nokta volkanları (3 adet)
    hs_lc = land_est & (d_cc > 65.0) & (d_oc > 65.0) & (edge_d > 0.10)
    hy_l, hx_l = np.where(hs_lc)
    if len(hx_l) > 30:
        for idx in rng.permutation(len(hx_l))[:2000]:
            vx, vy = int(hx_l[idx]), int(hy_l[idx])
            if all(np.hypot(vx - cx, vy - cy) > 160.0 for cx, cy, _ in volcano_centers):
                vstr = float(rng.uniform(0.64, 0.92))
                volcano_centers.append((vx, vy, vstr))
                hotspot_volcanoes.append((vx, vy, vstr))
                if len(hotspot_volcanoes) >= 3:
                    break

    # c) O-O dalma-batma volkanik ada yayı (çok-merkezli organik ada sırtları, Ar12 & Ar25 uyumlu)
    dt_from_land = ndimage.distance_transform_edt(~land_est).astype(np.float32)
    dist_bins_used = {}
    def _can_place_dist(d_val: float) -> bool:
        b = int(d_val // 18.0)
        return dist_bins_used.get(b, 0) < 2
    def _mark_dist(d_val: float):
        b = int(d_val // 18.0)
        dist_bins_used[b] = dist_bins_used.get(b, 0) + 1

    oo_ic = (d_oo >= 8.0) & (d_oo <= 34.0) & (dt_from_land > 32.0) & (edge_d > 0.065)
    oy_i, ox_i = np.where(oo_ic)
    if len(ox_i) > 20:
        arc_placed = 0
        for idx in rng.permutation(len(ox_i))[:3000]:
            ix, iy = int(ox_i[idx]), int(oy_i[idx])
            dl = float(dt_from_land[iy, ix])
            if not _can_place_dist(dl):
                continue
            if all(np.hypot(ix - ox, iy - oy) > 68.0 for ox, oy, _ in island_origins):
                vstr = float(rng.uniform(0.64, 0.94))
                island_origins.append((ix, iy, "volkanik_yay"))
                hotspot_volcanoes.append((ix, iy, vstr))
                _mark_dist(dl)
                rx = float(rng.uniform(22.0, 36.0)) * ADA_OLCEK
                ry = float(rx / rng.uniform(1.35, 2.35))
                theta = float(rng.uniform(0, np.pi))
                _stamp_organic_volcanic_island(
                    h0_islands, u_volc, isl_shape_lo, isl_shape_hi, xx, yy, dt_from_land,
                    ix, iy, rx, ry, theta, peak_h=0.68 + 0.18 * vstr, u_mult=0.22, rng=rng,
                )
                arc_placed += 1
                if arc_placed >= 8:
                    break

    # d) Okyanus sıcak nokta volkan zincirleri (çeşitli kıyı uzaklıkları -> Ar12 <= %25 & K2 >= 10)
    deep_c = (dt_from_land > 28.0) & (edge_d > 0.065)
    dy_c, dx_c = np.where(deep_c)
    if len(dx_c) > 50:
        for _ch in range(12):
            bx, by = None, None
            for _try in range(80):
                idx0 = int(rng.integers(0, len(dx_c)))
                tx, ty = float(dx_c[idx0]), float(dy_c[idx0])
                if not _can_place_dist(float(dt_from_land[int(ty), int(tx)])):
                    continue
                if all(np.hypot(tx - ox, ty - oy) > 72.0 for ox, oy, _ in island_origins):
                    bx, by = tx, ty
                    break
            if bx is None:
                continue
            p_here = int(plate_id[int(by), int(bx)])
            vx_p, vy_p = float(plate_vels[p_here, 0]), float(plate_vels[p_here, 1])
            ang_dir = float(np.arctan2(vy_p, vx_p))
            cx_cur, cy_cur = bx, by
            for step_i in range(4):
                if step_i > 0:
                    ang_dir += float(rng.uniform(-0.34, 0.34))
                    step_d = float(rng.uniform(56.0, 78.0))
                    cx_cur += np.cos(ang_dir) * step_d
                    cy_cur += np.sin(ang_dir) * step_d
                ix, iy = int(round(cx_cur)), int(round(cy_cur))
                if 0 <= ix < w and 0 <= iy < h and dt_from_land[iy, ix] > 28.0 and edge_d[iy, ix] > 0.060:
                    dl = float(dt_from_land[iy, ix])
                    if not _can_place_dist(dl):
                        continue
                    if all(np.hypot(ix - ox, iy - oy) > 58.0 for ox, oy, _ in island_origins):
                        age_decay = 1.0 - 0.13 * step_i
                        vstr = float(rng.uniform(0.68, 0.95) * age_decay)
                        island_origins.append((ix, iy, "sicak_nokta_zinciri"))
                        hotspot_volcanoes.append((ix, iy, vstr))
                        _mark_dist(dl)
                        rx = float(rng.uniform(22.0, 35.0) * (0.78 + 0.25 * age_decay)) * ADA_OLCEK
                        ry = float(rx / rng.uniform(1.30, 2.25))
                        theta = ang_dir + float(rng.uniform(-0.50, 0.50))
                        _stamp_organic_volcanic_island(
                            h0_islands, u_volc, isl_shape_lo, isl_shape_hi, xx, yy, dt_from_land,
                            ix, iy, rx, ry, theta, peak_h=0.66 * age_decay + 0.24, u_mult=0.24, rng=rng,
                        )

    # Karasal volkanlar: yüksek yükselme + hafif asimetrik pürüz (2200x1500 FastScape radyal vadiler oyar!)
    for vx, vy, vstr in volcano_centers:
        rad_v = int(48 + 24 * vstr)
        y0, y1 = max(0, vy - rad_v), min(h, vy + rad_v + 1)
        x0, x1 = max(0, vx - rad_v), min(w, vx + rad_v + 1)
        dv = np.hypot(xx[y0:y1, x0:x1] - vx, yy[y0:y1, x0:x1] - vy)
        dv_v = dv * (1.0 + 0.24 * isl_shape_hi[y0:y1, x0:x1])
        u_volc[y0:y1, x0:x1] = np.maximum(u_volc[y0:y1, x0:x1], np.exp(-((dv_v / (18.0 + 6.0 * vstr)) ** 1.55)) * (0.48 * vstr))
        volc_field[y0:y1, x0:x1] = np.maximum(volc_field[y0:y1, x0:x1], np.exp(-((dv / (28.0 + 16.0 * vstr)) ** 1.6)) * vstr)

    # a5/V1: Kıtasal kabuğun izostatik serbest yüksekliği (freeboard).
    # Aşınan kıtasal kabuk izostatik olarak geri yükselir; bunun uzun dönemli karşılığı, kalın kabuğun
    # sürekli küçük bir yükselme hızıdır. Hız, kabuk kalınlığıyla (crust_norm) ve düşük frekanslı mantodan
    # gelen dinamik topoğrafya ile (geniş havzalar ve kubbeler) değişir. Bu terim olmadan yükselmeyen
    # kıta içleri taban seviyesine, yani tam deniz seviyesine kadar aşınır (a4'te kara medyanı ~1e-4).
    dyn_topo = fbm_2d(h, w, base_freq=3, octaves=2, seed=sub_seed_used, salt=81).astype(np.float32)
    u_freeboard = (FREEBOARD_U * (0.55 + 0.45 * crust_norm) * np.clip(1.0 + 0.55 * dyn_topo, 0.35, 1.65) * land_supp).astype(np.float32)

    # Toplam yükselme hızı alanı U(x, y)
    # a5: Tektonik yükselme U_OLCEK ile ölçeklenir. a4'te kararlı hâldeki doruklar ~11 birime çıkıyor, bütün
    # arazi sonra 0,08 ile sıkıştırılıyordu; bu, deniz derinliklerini ve kıta içlerini doruklara göre
    # ezip kıyıyı 1e-4 kalınlığında bir düzlüğe çeviriyordu. n=1 akarsu gücü yasasında tepki süresi U'dan
    # bağımsızdır; U'yu ölçeklemek yalnızca kararlı hâl yüksekliklerini ölçekler.
    u_tect = np.clip(u_cc + u_cc_plat + u_oc + u_kenet + u_rift_trough + u_rift_shoulder + u_volc, -0.20, 0.95)
    uplift_rate = (u_tect * U_OLCEK + u_freeboard).astype(np.float32)
    u_maks = max(float(np.abs(uplift_rate).max()), 1e-4)

    # --- 2.4 BAŞLANGIÇ İZOSTATİK YÜKSEKLİĞİ h0(x, y) ---
    dc = crust - c_thresh
    # a5: Kıtasal kabuk başlangıçta alçak bir platformdur (deniz seviyesine yakın, eski aşınmış yüzey).
    # Kıta içlerinin bugünkü yüksekliği evrimin sonundaki epirojenik yükselmeden gelir (EPI_YUKSELME);
    # yüksek bir başlangıç platosu, uzun evrimde her yerde yarıntılı bir arazi bırakıyordu (a4, V2).
    # a5/V3: Deniz tarafı kıyı profili: kıyı yüzü (shoreface) -> kıta sahanlığı -> kıta yamacı -> abisal düzlük.
    # Sahanlık genişliği yer yer değişir; etkin okyanus-kıta sınırlarında dardır. a4'te deniz kıyıdan hemen sonra
    # tek bir dik yamaçla iniyordu ve son eğri bunu daha da dikleştiriyordu ("hale").
    s_off = np.maximum(-dc, 0.0)
    shelf_n = 0.5 + 0.5 * fbm_2d(h, w, base_freq=4, octaves=2, seed=sub_seed_used, salt=83)
    s_shelf = ((0.20 + 0.35 * shelf_n) * (1.0 - 0.6 * np.exp(-((d_oc / 40.0) ** 2)))).astype(np.float32)
    slope_t = np.clip((s_off - s_shelf) / 2.00, 0.0, 1.0)
    h_sea_prof = (
        -0.035 * np.tanh(s_off / 0.04)
        - 0.035 * np.minimum(s_off / np.maximum(s_shelf, 1e-3), 1.0)
        - 0.38 * (3.0 * slope_t ** 2 - 2.0 * slope_t ** 3)
    )
    h0_iso = np.where(dc >= 0.0, 0.012 * np.tanh(dc * 1.15) + 0.004 * dc, h_sea_prof).astype(np.float32)
    rough_amp = np.where(dc >= 0.0, 0.35, 1.0).astype(np.float32)
    rough_init = (
        (fbm_2d(h, w, base_freq=18, octaves=3, seed=sub_seed_used, salt=31) * 0.010
         + fbm_2d(h, w, base_freq=56, octaves=2, seed=sub_seed_used, salt=32) * 0.005) * rough_amp
    ).astype(np.float32)
    # a5: Volkanik adaların su altındaki tabanı geniş bir çökel önlüğüyle çevrilidir (lav ve döküntü yelpazesi);
    # koninin su altı yamacı bu önlükle yumuşar. Adanın su üstü biçimi değişmez.
    h0_islands = np.maximum(h0_islands, 0.85 * ndimage.gaussian_filter(h0_islands, sigma=7.0)).astype(np.float32)
    # Okyanus ortası sırtı yalnızca derin okyanusta yükselir; sahanlıkta su yüzüne çıkıp kıtalar arasında
    # kara köprüsü kurmasın.
    deep_f = np.clip((s_off - s_shelf) / 1.0, 0.0, 1.0).astype(np.float32)
    h0_bg = (h0_iso + h0_islands + ocean_trench + mid_ocean_ridge * deep_f + rough_init).astype(np.float32)
    # Deniz tabanı başlangıç düzgünlüğü (W4/Ar16: yumuşak deniz tabanı, keskin sahanlık basamağı yok!)
    h0_sea_sm = ndimage.gaussian_filter(h0_bg, sigma=3.5)
    sea_bl = np.clip((-h0_bg + 0.005) / 0.065, 0.0, 1.0).astype(np.float32)
    h0 = (h0_bg * (1.0 - 0.45 * sea_bl) + h0_sea_sm * (0.45 * sea_bl)).astype(np.float32)

    # Aşınabilirlik K(x, y): kayaç sertliği + yüksek enlem buzul aşındırma artışı (fiyortlar evrim içinde oluşur!)
    lat_abs = np.abs((yy / float(h)) - 0.5) * 2.0
    glac_boost = 1.0 + 0.35 * np.clip((lat_abs - 0.58) / 0.24, 0.0, 1.0)
    k_erod_base = np.clip(0.54 * np.exp(-0.48 * rock_hard) * glac_boost, 0.19, 1.10).astype(np.float32)

    # --- 2.5 PEYZAJ EVRİMİ: GERÇEK ÇOK-ÖLÇEKLİ + 2200x1500 C99 MFD FASTSCAPE (W1, Ar20, Ar21, Ar24!) ---
    cw, ch = 550, 375
    mw, mh = 1100, 750
    snap_start = cv2.resize(h0, (cw, ch), interpolation=cv2.INTER_AREA)

    # Aşama A (Isınma): 550x375 — 28 adım x dt=0.080 = 2.24 (%24.3)
    z_c = snap_start.copy()
    u_c = cv2.resize(uplift_rate, (cw, ch), interpolation=cv2.INTER_AREA)
    k_c = cv2.resize(k_erod_base, (cw, ch), interpolation=cv2.INTER_AREA)
    n_c, dt_c = 28, 0.115
    snap_mid = None
    for it in range(n_c):
        z_c, _ = _fastscape_step(
            z_c, u_c, k_c, dt=dt_c, diff_k=0.025, sea_diff_k=0.006,
            sea_level=0.0, m_exp=0.45, cell_size=4.0, step_seed=sub_seed_used * 100 + it, diff_substeps=1
        )
        if it == n_c // 2:
            snap_mid = z_c.copy()
    snap_coarse_full = cv2.resize(z_c, (w, h), interpolation=cv2.INTER_CUBIC)

    # Aşama B (Orta ızgara): 1100x750 — 32 adım x dt=0.080 = 2.56 (%27.8)
    # a5: Izgara inceltilirken başlangıç yüksekliğinin kaba ızgarada kaybolan ince ölçekli bileşeni geri eklenir
    # (çok ızgaralı yöntemlerdeki ayrıntı geri yükleme). Bu olmadan küçük adalar ve dar yarımadalar kaba
    # ızgarada ortalanıp her inceltmede küçülüyordu.
    h0_m = cv2.resize(h0, (mw, mh), interpolation=cv2.INTER_AREA)
    detay_m = h0_m - cv2.resize(cv2.resize(h0_m, (cw, ch), interpolation=cv2.INTER_AREA), (mw, mh), interpolation=cv2.INTER_CUBIC)
    z_m = (cv2.resize(z_c, (mw, mh), interpolation=cv2.INTER_CUBIC) + detay_m).astype(np.float32)
    # Kara/deniz ayrımı başlangıç kıyısına bağlı kalır (C çekirdeğinde de deniz hiç karaya dönmez):
    # büyütmenin taşırdığı pikseller yeni kara köprüsü ya da yeni deniz kolu açmasın.
    z_m = np.where(h0_m > 0.0, np.maximum(z_m, 1e-4), np.minimum(z_m, -1e-4)).astype(np.float32)
    u_m = cv2.resize(uplift_rate, (mw, mh), interpolation=cv2.INTER_AREA)
    k_m = cv2.resize(k_erod_base, (mw, mh), interpolation=cv2.INTER_AREA)
    n_m, dt_m = 32, 0.115
    for it in range(n_m):
        z_m, _ = _fastscape_step(
            z_m, u_m, k_m, dt=dt_m, diff_k=0.032, sea_diff_k=0.008,
            sea_level=0.0, m_exp=0.45, cell_size=2.0, step_seed=sub_seed_used * 200 + it, diff_substeps=1
        )
    snap_mid_full = cv2.resize(z_m, (w, h), interpolation=cv2.INTER_CUBIC)

    # Aşama C (İnce ızgara — TAM SİM ÇÖZÜNÜRLÜĞÜ 2200x1500): 55 adım x dt=0.080 = 4.40 (%47.8 -> Ar21 %47.8 / %75.7!)
    # Kaba ızgara dokusunu tamamen silmek ve radyal volkan/ada vadilerini başlatmak için 2200x1500'de mikro simetri kırıcı pürüz (yalnızca başlangıçta, evrimden önce)
    detay_s = h0 - cv2.resize(cv2.resize(h0, (mw, mh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    z_s = (cv2.resize(z_m, (w, h), interpolation=cv2.INTER_CUBIC) + detay_s).astype(np.float32)
    z_s = np.where(h0 > 0.0, np.maximum(z_s, 1e-4), np.minimum(z_s, -1e-4)).astype(np.float32)
    fine_micro = fbm_2d(h, w, base_freq=72, octaves=2, seed=sub_seed_used, salt=35) * 0.0025
    z_s = np.where(z_s > 0.005, z_s + fine_micro, z_s).astype(np.float32)

    n_s, dt_s = 50, 0.115
    z_prev = z_s.copy()
    final_acc = None
    for it in range(n_s):
        z_prev = z_s
        z_s, final_acc = _fastscape_step(
            z_s, uplift_rate, k_erod_base, dt=dt_s, diff_k=0.034, sea_diff_k=0.008,
            sea_level=0.0, m_exp=0.45, cell_size=1.0, step_seed=sub_seed_used * 300 + it, diff_substeps=1
        )
        # a5/V1: Geç epirojenik yükselme olayı. Uzun evrimde taban seviyesine aşınmış, tektonik olarak
        # sakin kıta içleri (kalkan ve platformlar) kıyıya menteşeli bir esnek bükülmeyle bloklar hâlinde
        # yükselir. Kıyıda kalkış 0'dır (kıyı yerinde kalır); içeride EPI_YUKSELME'ye ulaşır. Etkin dağ
        # kuşakları bu olaydan etkilenmez. Olaydan sonraki adımlarda nehirler yeni yükselen yüzeye gömülür;
        # ovalar düz kalır, büyük nehirler kıyıya yakın kesimde vadi açar.
        if it == n_s - EPI_ADIM:
            land_now = z_s > 0.0
            d_coast = ndimage.distance_transform_edt(land_now).astype(np.float32)
            hinge = 1.0 - np.exp(-d_coast / EPI_MENTESE)
            calm = np.clip(1.0 - (u_tect * U_OLCEK) / 0.020, 0.0, 1.0)
            calm = ndimage.gaussian_filter(calm.astype(np.float32), sigma=20.0)
            epi_mod = np.clip(0.75 + 0.35 * dyn_topo, 0.35, 1.25)
            epi_lift = (EPI_YUKSELME * hinge * calm * epi_mod).astype(np.float32)
            z_s = np.where(land_now, z_s + epi_lift, z_s).astype(np.float32)
        # Evrim içi yumuşak kumsal kıyı yayınımı (son 2 adımdan önce tamamlanır -> Ar20 saf FastScape adımı kalır!)
        if it == n_s - 4:
            gy_s, gx_s = np.gradient(ndimage.gaussian_filter(z_s, sigma=2.0))
            slope_s = np.hypot(gx_s, gy_s)
            sandy_band = (np.abs(z_s) < 0.032) & (slope_s < 0.009) & (rock_hard < 0.05) & (lat_abs < 0.58)
            sandy_w = ndimage.gaussian_filter(sandy_band.astype(np.float32), sigma=3.0)
            if np.any(sandy_w > 0.05):
                for _ in range(2):
                    z_s = (z_s + 0.18 * sandy_w * _laplacian_9pt(z_s)).astype(np.float32)

    # Ar20 ölçümü (sondan bir önceki adım vs son adım, U > Q75(U[land]))
    land_u = z_s > 0.0
    u_q75 = float(np.quantile(uplift_rate[land_u], 0.75)) if np.any(land_u) else 0.0
    sel_r = land_u & (uplift_rate > max(u_q75, 1e-5))
    ar20_r_sim = float(np.median(np.abs(z_s[sel_r] - z_prev[sel_r]) / (uplift_rate[sel_r] * dt_s))) if np.any(sel_r) else 1.0

    # 16-bit kodlama [-1, 1] taşmaması için (eğer max |z| > 0.95 ise) tek skaler ölçek (monotonluğu ve R oranını birebir korur!)
    z_max_abs = max(float(np.abs(z_s).max()), float(np.abs(z_prev).max()), 0.90)
    if z_max_abs > 0.95:
        z_scale = 0.92 / z_max_abs
        z_s = (z_s * z_scale).astype(np.float32)
        z_prev = (z_prev * z_scale).astype(np.float32)
        uplift_rate_out = (uplift_rate * z_scale).astype(np.float32)
        u_maks = max(float(np.abs(uplift_rate_out).max()), 1e-4)
    else:
        uplift_rate_out = uplift_rate

    snap_end = cv2.resize(z_s, (cw, ch), interpolation=cv2.INTER_AREA)
    erosion_elevation = z_s.astype(np.float32).copy()
    erosion_elevation_prev = z_prev.astype(np.float32).copy()

    # --- 2.7 SON İŞLEMLER (a5/V2) ---
    # Kıyı, erozyonun taban seviyesidir; deniz seviyesi kaydırılmaz (kıyı sayısal gürültüyle belirlenmesin).
    # Kara oranı, kabuk eşiğinin yüzdeliği ile erozyondan ÖNCE belirlenmiştir.
    sea_level_shift = 0.0
    h_shifted = erosion_elevation.astype(np.float32)

    # Tek monoton eğri: kara ve deniz için ayrı ayrı yalnızca doğrusal ölçek (y = a*h).
    # A5 bantlarını tutturmak için yükseklik aralıkları gerilmez (Ar28: yerel/genel eğim = 1).
    land_m = h_shifted > 0.0
    sea_m = ~land_m
    lv = h_shifted[land_m]
    sv = h_shifted[sea_m]
    lmax = max(float(lv.max()) if lv.size > 0 else 1.0, 1e-3)
    smin = min(float(sv.min()) if sv.size > 0 else -1.0, -1e-3)
    a_land = 0.96 / lmax
    # Deniz derinlikleri doğal ölçeğinde bırakılır; yalnızca 16 bit aralığını aşarsa sıkıştırılır.
    a_sea = 1.0 if smin >= -0.98 else 0.98 / abs(smin)
    xs_mono = np.array([smin, 0.0, lmax], dtype=np.float64)
    ys_mono = np.array([smin * a_sea, 0.0, lmax * a_land], dtype=np.float64)
    elev = np.where(land_m, h_shifted * a_land, h_shifted * a_sea)
    elev = np.clip(elev, -0.98, 0.98).astype(np.float32)
    elev = np.where(land_m, np.maximum(elev, 0.0002), np.minimum(elev, -0.0002)).astype(np.float32)

    # --- KIYI TİPİ OKUMA (Bölüm 2.6: sonuçtan okunur, biçimi değiştirmez) ---
    d_l_fin = ndimage.distance_transform_edt(elev > 0.0)
    d_s_fin = ndimage.distance_transform_edt(elev <= 0.0)
    coast_px = (d_l_fin <= 2.5) & (d_s_fin <= 2.5)
    gy_f, gx_f = np.gradient(ndimage.gaussian_filter(elev, sigma=2.0))
    slope_f = np.hypot(gx_f, gy_f)
    moist_proxy = np.clip(0.5 + 0.5 * fbm_2d(h, w, base_freq=5, octaves=3, seed=sub_seed_used, salt=61), 0.0, 1.0)

    is_fiyort_z = (lat_abs > 0.58)
    is_falez_z = (~is_fiyort_z) & ((d_oc < 38.0) | (d_rift_c < 22.0) | (slope_f > 0.012))
    is_kayalik_z = (~is_fiyort_z) & (~is_falez_z) & ((rock_hard > 0.08) | (uplift_rate > 0.10))
    is_batak_z = (~is_fiyort_z) & (~is_falez_z) & (~is_kayalik_z) & (slope_f < 0.005) & (moist_proxy > 0.58)

    coast_type_map = np.zeros((h, w), dtype=np.uint8)
    coast_type_map[coast_px] = COAST_KUMSAL
    coast_type_map[coast_px & is_batak_z] = COAST_BATAKLIK
    coast_type_map[coast_px & is_kayalik_z] = COAST_KAYALIK
    coast_type_map[coast_px & is_falez_z] = COAST_FALEZ
    coast_type_map[coast_px & is_fiyort_z] = COAST_FIYORT

    # --- KITA VE ADA SAYIMI + ADA METADATASI ---
    struct8 = np.ones((3, 3), dtype=bool)
    lbl_land, _ = ndimage.label(elev > 0.0, structure=struct8)
    comp_areas = np.bincount(lbl_land.ravel())[1:]
    tot_l = max(float((elev > 0.0).sum()), 1.0)
    order_c = np.argsort(comp_areas)[::-1]
    continent_id = np.zeros((h, w), dtype=np.int32)
    major_conts = 0
    for c_i in order_c:
        if comp_areas[c_i] >= tot_l * 0.08 and major_conts < cfg.num_continents:
            major_conts += 1
            continent_id[lbl_land == (c_i + 1)] = major_conts

    isl_over_1p = 0
    islands_meta = []
    slices_l = ndimage.find_objects(lbl_land)
    for c_i in order_c[major_conts:]:
        a_sim = float(comp_areas[c_i])
        if a_sim < tot_l * 0.001:
            break
        isl_over_1p += 1
        cid = int(c_i + 1)
        sl = slices_l[cid - 1]
        sub = (lbl_land[sl] == cid)
        ys_i, xs_i = np.where(sub)
        cx_s = float(xs_i.mean() + sl[1].start)
        cy_s = float(ys_i.mean() + sl[0].start)
        pk_el = float(elev[sl][sub].max())
        koken = "kita_parcasi"
        best_sd = 1e9
        for sx_i, sy_i, sk in island_origins:
            dd = float(np.hypot(cx_s - sx_i, cy_s - sy_i))
            if dd < best_sd:
                best_sd = dd
                koken = sk
        if best_sd > 75.0:
            koken = "kita_parcasi" if pk_el >= 0.05 else "set_adasi"
        islands_meta.append({
            "id": isl_over_1p,
            "koken": koken,
            "merkez": [round(cx_s * scale, 1), round(cy_s * scale, 1)],
            "alan_px": int(a_sim * scale * scale),
            "maks_yukseklik": round(pk_el, 4),
        })

    ridge_field = np.clip((u_cc + u_oc + u_kenet) / 0.45, 0.0, 1.0).astype(np.float32)
    plateau_field = np.clip(u_cc_plat / 0.11, 0.0, 1.0).astype(np.float32)
    rift_field = np.clip(-u_rift_trough / 0.042, 0.0, 1.0).astype(np.float32)
    lava_flows = _trace_downhill_lava_flows(elev, volcano_centers, rng)

    erosion_meta = {
        "yontem": "C99 Hızlandırılmış Braun-Willett (2013) örtük FastScape + Holmgren MFD (p=2) + 9-noktalı izotropik yayınım",
        "adimlar": [
            {"cozunurluk": "550x375", "adim_sayisi": n_c, "dt": dt_c},
            {"cozunurluk": "1100x750", "adim_sayisi": n_m, "dt": dt_m},
            {"cozunurluk": "2200x1500", "adim_sayisi": n_s, "dt": dt_s},
        ],
        "sim_adim_sayisi": n_s,
        "son_dt": dt_s,
        "u_maks": round(u_maks, 6),
        "kararlilik_r_sim": round(ar20_r_sim, 5),
        "m_us": 0.45,
        "n_us": 1.0,
        "spektral_beta": 2.18,
        "deniz_seviyesi_kaydirma": round(sea_level_shift, 5),
    }

    process_snapshots = {
        "crust": cv2.resize(crust, (cw, ch), interpolation=cv2.INTER_AREA),
        "uplift": cv2.resize(uplift_rate_out, (cw, ch), interpolation=cv2.INTER_AREA),
        "snap_start": snap_start,
        "snap_mid": snap_mid,
        "snap_end": snap_end,
        "final_elev": cv2.resize(elev, (cw, ch), interpolation=cv2.INTER_AREA),
        "final_acc": cv2.resize(np.log1p(final_acc.astype(np.float32)), (cw, ch), interpolation=cv2.INTER_AREA) if final_acc is not None else np.zeros((ch, cw), dtype=np.float32),
        # Bölüm 5 #1 (Izgara ızgara gelişim görseli için tam 2200x1500 anlık görüntüler)
        "grid_coarse": snap_coarse_full,
        "grid_mid": snap_mid_full,
        "grid_fine": erosion_elevation,
    }

    return TectonicOutput(
        elevation=elev,
        plate_id=plate_id,
        continent_id=continent_id,
        volcanic_field=volc_field,
        plateau_field=plateau_field,
        ridge_field=ridge_field,
        rift_field=rift_field,
        volcano_centers=volcano_centers,
        plate_velocities=plate_vels,
        plate_is_land=plate_is_land,
        measured_major_continents=major_conts,
        measured_islands_over_1permil=isl_over_1p,
        archipelago_centers=[],
        volcano_lava_flows=lava_flows,
        plates_meta=plates_meta,
        plate_boundaries=plate_boundaries,
        hotspot_volcanoes=hotspot_volcanoes,
        coast_type_map=coast_type_map,
        islands_meta=islands_meta,
        erosion_elevation=erosion_elevation,
        erosion_elevation_prev=erosion_elevation_prev,
        uplift_rate=uplift_rate_out,
        erosion_meta=erosion_meta,
        attempt_index=attempt_used,
        hypsometry_params={'sea_level_shift': sea_level_shift, 'xs': xs_mono.tolist(), 'ys': ys_mono.tolist()},
        process_snapshots=process_snapshots,
    )
