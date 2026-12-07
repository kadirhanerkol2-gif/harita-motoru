"""İklim simülasyonu: Kıta farklılaşması, kurak kuşak (Hadley), hakim rüzgârlar ve yağmur gölgesi (v1.2.0)."""

from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from .config import MapConfig
from .noise import fbm_2d
from .tectonics import TectonicOutput


@dataclass
class ClimateOutput:
    temperature: np.ndarray   # float32 [0.0, 1.0] (0=kutup/buzul, 1=ekvatoral/kavurucu)
    moisture: np.ndarray      # float32 [0.0, 1.0] (0=tam kurak çöl, 1=aşırı yağışlı)
    wind_u: np.ndarray        # float32 hakim rüzgâr x bileşeni
    wind_v: np.ndarray        # float32 hakim rüzgâr y bileşeni
    rain_shadow: np.ndarray   # float32 [0.0, 1.0] dağ arkası yağmur gölgesi şiddeti
    aridity_belt: np.ndarray  # float32 [0.0, 1.0] subtropikal alçalma kuşağı etkisi
    continent_archetypes: dict # {continent_id: "serin_orman" | "kurak_step_col" | "iliman_ova_sakura"}


def generate_climate(cfg: MapConfig, tect: TectonicOutput) -> ClimateOutput:
    """Enlem, okyanus akıntıları, yükseklik soğuması, kurak kuşak ve dağ arkası yağmur gölgesini hesaplar."""
    h, w = cfg.sim_height, cfg.sim_width
    s_base = int(cfg.seed) % 100000
    elev = tect.elevation
    is_land = elev > 0.0

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Enlem: y=0 -> +76° Kuzey, y=h -> -76° Güney (orta kuşak 0.3..0.7 ılıman/sıcak, kutuplar <0.12 ve >0.88 soğuk)
    lat_deg = 76.0 - (yy / float(h - 1)) * 152.0
    abs_lat = np.abs(lat_deg)

    temp_warp = fbm_2d(h, w, base_freq=4, octaves=4, seed=s_base, salt=101)
    eff_lat = np.clip(abs_lat + temp_warp * 7.0, 0.0, 84.0)

    # Temel enlem sıcaklığı: orta kuşak ılıman/sıcak, yüksek enlemler serin/soğuk
    lat_temp = 0.87 * (np.cos(np.radians(eff_lat * 0.96)) ** 1.25)
    # Yükseklik soğuması (lapse rate): yalnızca gerçek yüksek sıradağ doruklarını dondurur
    alt_cooling = (np.clip(elev, 0.0, 1.0) ** 1.30) * 0.50
    volc_warmth = tect.volcanic_field * 0.05

    # 3 Kıtayı ortalama enlemlerine göre 3 farklı iklim arketipine ayır (2.6 şartı):
    cont_stats = []
    for cid in range(1, max(tect.measured_major_continents, 1) + 1):
        cm = is_land & (tect.continent_id == cid)
        if np.any(cm):
            mean_abs_lat = float(abs_lat[cm].mean())
            cont_stats.append((mean_abs_lat, cid))

    # Kutba en yakın -> serin_orman; ortadaki -> iliman_ova_sakura; ekvatora en yakın -> kurak_step_col
    cont_stats.sort(reverse=True)
    archetype_order = ["serin_orman", "iliman_ova_sakura", "kurak_step_col"]
    continent_archetypes = {}
    for idx, (_, cid) in enumerate(cont_stats):
        continent_archetypes[cid] = archetype_order[idx % len(archetype_order)]

    cont_temp_bias = np.zeros((h, w), dtype=np.float32)
    cont_moist_bias = np.zeros((h, w), dtype=np.float32)
    for cid, arch in continent_archetypes.items():
        cm = tect.continent_id == cid
        if arch == "serin_orman":
            cont_temp_bias[cm] = -0.14
            cont_moist_bias[cm] = 0.25
        elif arch == "kurak_step_col":
            cont_temp_bias[cm] = 0.11
            cont_moist_bias[cm] = -0.27
        else:  # iliman_ova_sakura
            cont_temp_bias[cm] = 0.01
            cont_moist_bias[cm] = 0.03

    # Kıta sınırında sert iklim basamağı olmaması için bias alanlarını yumuşat
    cont_temp_bias = ndimage.gaussian_filter(cont_temp_bias, sigma=14.0)
    cont_moist_bias = ndimage.gaussian_filter(cont_moist_bias, sigma=14.0)

    temperature = np.clip(
        lat_temp - alt_cooling + volc_warmth + cont_temp_bias + temp_warp * 0.035,
        0.04,
        0.99,
    ).astype(np.float32)

    # 2. Subtropikal Kurak Kuşak (22° - 35° Hadley alçalma kuşağı) ve Ekvatoral ITCZ
    aridity_belt = np.exp(-((eff_lat - 28.0) ** 2) / (2.0 * 7.5 ** 2)).astype(np.float32)
    itcz_boost = np.exp(-((eff_lat - 4.0) ** 2) / (2.0 * 8.0 ** 2)).astype(np.float32)

    # 3. Hakim Rüzgâr Kuşakları
    lat_rad = np.radians(lat_deg)
    wind_u = -np.cos(3.0 * lat_rad).astype(np.float32)
    wind_v = (0.28 * np.sin(2.0 * lat_rad)).astype(np.float32)

    # 4. Orografik Yağış ve Yağmur Gölgesi (Rain Shadow)
    dist_to_coast = ndimage.distance_transform_edt(is_land).astype(np.float32)
    elev_land = np.clip(elev, 0.0, 1.0)
    barrier = np.clip((elev_land - 0.22) / 0.50, 0.0, 1.0) ** 1.25

    m_west = np.ones((h, w), dtype=np.float32)
    shadow_west = np.zeros((h, w), dtype=np.float32)
    m_east = np.ones((h, w), dtype=np.float32)
    shadow_east = np.zeros((h, w), dtype=np.float32)

    step = 4
    xs = np.arange(0, w, step)
    grad_x = np.gradient(elev_land, axis=1)

    cur_m = np.full(h, 0.84, dtype=np.float32)
    cur_sh = np.zeros(h, dtype=np.float32)
    for x in xs:
        land_col = is_land[:, x]
        b_col = barrier[:, x]
        gx_col = grad_x[:, x]
        cur_m = np.where(land_col, cur_m * (0.991 - 0.18 * b_col), np.minimum(0.86, cur_m + 0.07))
        cur_sh = np.where(land_col, np.clip(cur_sh * 0.968 + b_col * 0.25, 0.0, 1.0), cur_sh * 0.72)
        oro = np.clip(gx_col * 9.0, -0.18, 0.24)
        col_val = np.clip(cur_m + oro - cur_sh * 0.28, 0.02, 1.0)
        for dx in range(step):
            if x + dx < w:
                m_west[:, x + dx] = col_val
                shadow_west[:, x + dx] = cur_sh

    cur_m = np.full(h, 0.84, dtype=np.float32)
    cur_sh = np.zeros(h, dtype=np.float32)
    for x in reversed(xs):
        land_col = is_land[:, x]
        b_col = barrier[:, x]
        gx_col = -grad_x[:, x]
        cur_m = np.where(land_col, cur_m * (0.991 - 0.18 * b_col), np.minimum(0.86, cur_m + 0.07))
        cur_sh = np.where(land_col, np.clip(cur_sh * 0.968 + b_col * 0.25, 0.0, 1.0), cur_sh * 0.72)
        oro = np.clip(gx_col * 9.0, -0.18, 0.24)
        col_val = np.clip(cur_m + oro - cur_sh * 0.28, 0.02, 1.0)
        for dx in range(step):
            if x + dx < w:
                m_east[:, x + dx] = col_val
                shadow_east[:, x + dx] = cur_sh

    w_weight = np.clip((wind_u + 1.0) * 0.5, 0.0, 1.0)
    advected_moisture = w_weight * m_west + (1.0 - w_weight) * m_east
    rain_shadow = (w_weight * shadow_west + (1.0 - w_weight) * shadow_east).astype(np.float32)
    rain_shadow = ndimage.gaussian_filter(rain_shadow, sigma=6.0)

    coastal_humidity = np.exp(-dist_to_coast / 85.0) * 0.20
    moist_noise = fbm_2d(h, w, base_freq=7, octaves=4, seed=s_base, salt=105) * 0.12

    raw_moisture = (
        advected_moisture * 0.68
        + coastal_humidity
        + itcz_boost * 0.18
        - aridity_belt * 0.26
        - rain_shadow * 0.26
        + cont_moist_bias
        + moist_noise
    )

    # Kara üzerindeki nemi dengeli [0.03, 0.97] aralığına kalibre et (kıta farklarını koruyarak)
    land_vals = raw_moisture[is_land]
    q03, q50, q97 = np.quantile(land_vals, [0.03, 0.50, 0.97])
    calibrated = np.where(
        raw_moisture <= q50,
        0.04 + 0.45 * (raw_moisture - q03) / max(q50 - q03, 1e-4),
        0.49 + 0.46 * (raw_moisture - q50) / max(q97 - q50, 1e-4),
    )
    moisture = np.where(is_land, np.clip(calibrated, 0.02, 0.98), 0.95).astype(np.float32)
    moisture = ndimage.gaussian_filter(moisture, sigma=2.2).astype(np.float32)

    return ClimateOutput(
        temperature=temperature,
        moisture=moisture,
        wind_u=wind_u,
        wind_v=wind_v,
        rain_shadow=np.clip(rain_shadow, 0.0, 1.0).astype(np.float32),
        aridity_belt=aridity_belt,
        continent_archetypes=continent_archetypes,
    )
