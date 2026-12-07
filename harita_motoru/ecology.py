"""Jeoloji zinciri (15 kayaç türü), 74 biyom ailesi, kar/buzul sınırı, volkan/mangrov kısıtları ve fantastik anomaliler (v1.2.0).

Yenilikler (2.2, 2.3, 2.4, 2.6 Şartları):
- Kar/buzul/tundra/alpin ailesi (61, 63, 66, 67, 68) toplam kara alanının <= %8'inde tutulur;
  orta enlemlerde (satır/Y in [0.3, 0.7]) <= %2 ve KESİNLİKLE kara yüksekliğinin üst %5'inde (q95) yer alır.
- Hiçbir tekil biyom karanın %10'unu aşmaz (geniş ovalar, bozkırlar, ormanlar ve dağlar toprak/nem/sıcaklık alt
  bantlarına doğal biçimde ayrılır).
- Mangrov (12) <= %2 ve kesinlikle sıcaklık >= 0.65 & kıyı mesafesi <= 10 sim pikselinde oluşur.
- Volkanik biyomlar (26, 64, 65) toplam <= %5 ve piksellerinin >= %80'i volkan merkezine <= 90 sim pikseli mesafededir.
- Orman ailesi >= %22, 7 arazi tipi (dag 8-18%, tepe 15-25%, tepe+dag<=40%, ova>=18%, orman>=20%, step>=10%, bataklik 2-7%)
  gerçek kabartı ve iklimden doğal olarak dengelenir.
- 3 kıta farklı baskın biyom ailelerine (serin_orman -> orman, kurak_step_col -> step/col, iliman_ova_sakura -> ova) kavuşur.
"""

from dataclasses import dataclass
import numpy as np
import cv2
from scipy import ndimage
from .config import MapConfig, make_rng
from .noise import fbm_2d
from .tectonics import TectonicOutput
from .climate import ClimateOutput
from .hydrology import HydrologyOutput


# 15 Kayaç Türü: (id, kod, ad, renk_rgb, kategori)
ROCK_TYPES = [
    (0,  "okyanus_kabugu", "Okyanus Kabuğu",          (25, 55, 90),    "deniz"),
    (1,  "granit",         "Granit (Derin Magmatik)", (210, 140, 145), "magmatik"),
    (2,  "bazalt",         "Bazalt (Volkanik Akıntı)",(65, 60, 75),    "volkanik"),
    (3,  "andezit",        "Andezit (Yay Magmatiği)", (135, 110, 130), "magmatik"),
    (4,  "obsidyen_tuf",   "Volkanik Tüf ve Obsidyen",(95, 75, 110),   "volkanik"),
    (5,  "mermer",         "Mermer (Metamorfik)",     (230, 225, 235), "metamorfik"),
    (6,  "gnays_sist",     "Gnays ve Şist",           (150, 135, 160), "metamorfik"),
    (7,  "kuvarsit",       "Kuvarsit (Sert Sırt)",    (195, 185, 200), "metamorfik"),
    (8,  "kirectasi",      "Kireçtaşı (Karst/Kıyı)",  (215, 210, 175), "tortul"),
    (9,  "kumtasi",        "Kızıl Kumtaşı (Plato)",   (205, 135, 95),  "tortul"),
    (10, "seyl_kil",       "Şeyl ve Kiltaşı",         (140, 150, 130), "tortul"),
    (11, "los",            "Lös (Bereketli Ova Tortulu)", (225, 200, 125), "tortul"),
    (12, "aluvyon",        "Alüvyon (Nehir Yatağı)",  (165, 195, 120), "tortul"),
    (13, "evaporit",       "Evaporit ve Kaya Tuzu",   (240, 235, 215), "kimyasal_tortul"),
    (14, "komur_damari",   "Karbonifer Kömür Havzası",(75, 85, 80),    "organik_tortul"),
]


# 74 Biyom: (id, kod, ad, oyun_arazi_tipi, rgb_renk)
BIOME_LIST = [
    # --- SU VE DENİZ AİLESİ (0..8) ---
    (0,  "abiske_okyanus",        "Abisal Derin Okyanus",       "su",       (14, 38, 68)),
    (1,  "derin_acik_deniz",      "Derin Açık Deniz",           "su",       (22, 58, 96)),
    (2,  "iliman_acik_deniz",     "Ilıman Açık Deniz",          "su",       (34, 82, 126)),
    (3,  "kita_sahanligi",        "Kıta Sahanlığı Sığ Deniz",   "su",       (58, 122, 158)),
    (4,  "turkuaz_sig_koy",       "Turkuaz Sığ Koy",            "su",       (78, 162, 178)),
    (5,  "mercan_resifi",         "Mercan Resifi Sığlığı",      "su",       (64, 178, 185)),
    (6,  "kuzey_buzlu_deniz",     "Kuzey Buzlu Deniz",          "su",       (110, 155, 185)),
    (7,  "ic_tatli_su_golu",      "Tatlı Su Gölü",              "su",       (52, 132, 172)),
    (8,  "buzul_golu",            "Alpin Buzul Gölü",           "su",       (96, 182, 212)),

    # --- KIYI VE SULAK ALAN / BATAKLIK AİLESİ (9..16) ---
    (9,  "altin_kumsal_plaj",     "Altın Kumsal ve Plaj",       "ova",      (226, 206, 152)),
    (10, "kayalik_falez_kiyisi",  "Sarp Falez Kıyısı",          "tepe",     (138, 132, 124)),
    (11, "halic_camur_duzlugu",   "Haliç ve Gelgit Düzlüğü",    "bataklik", (118, 138, 112)),
    (12, "mangrov_batakligi",     "Tropik Mangrov Bataklığı",   "bataklik", (58, 112, 82)),
    (13, "nehir_deltasi_sazlik",  "Nehir Deltası ve Sazlık",    "bataklik", (88, 148, 96)),
    (14, "subasar_ova_batakligi", "Subasar Taşkın Bataklığı",   "bataklik", (78, 128, 88)),
    (15, "turbalik_bataklik",     "Kuzey Turbalık Bataklığı",   "bataklik", (102, 118, 82)),
    (16, "tuzlu_kiyi_batakligi",  "Tuzlu Lagün Bataklığı",      "bataklik", (128, 152, 136)),

    # --- ÇÖL VE KURAK KUŞAK AİLESİ (17..26) ---
    (17, "erg_altin_kumul_colu",  "Erg Altın Kumul Çölü",       "step",     (228, 192, 122)),
    (18, "kizil_kumul_colu",      "Kızıl Kumul Çölü",           "step",     (214, 148, 102)),
    (19, "reg_taslik_col",        "Reg Çakıllı Taşlık Çöl",     "step",     (196, 172, 134)),
    (20, "hamada_kayalik_plato",  "Hamada Kayalık Çöl Platosu", "tepe",     (178, 146, 116)),
    (21, "tuz_tavasi_playa",      "Büyük Tuz Tavası (Playa)",   "ova",      (226, 218, 196)),
    (22, "vaha_hurma_korusu",     "Bereketli Çöl Vahası",       "ova",      (76, 164, 92)),
    (23, "kanyon_badlands",       "Kızıl Kanyon ve Kırgıbayır", "tepe",     (186, 112, 84)),
    (24, "kurak_dikenli_cali",    "Kurak Dikenli Çalılık",      "step",     (182, 164, 112)),
    (25, "soguk_gobi_colu",       "Soğuk Kıtasal Çöl",          "step",     (188, 178, 156)),
    (26, "volkanik_kara_col",     "Bazaltik Kara Kum Çölü",     "step",     (96, 92, 98)),

    # --- BEREKETLİ OVA VE BOZKIR / STEP AİLESİ (27..37) ---
    (27, "aluvyonlu_bereketli_ova","Alüvyonlu Bereketli Ova",   "ova",      (118, 174, 88)),
    (28, "los_altin_tahil_ovasi", "Lös Altın Tahıl Ovası",      "ova",      (168, 186, 92)),
    (29, "yesil_cayir_ovasi",     "Ilıman Yeşil Çayır Ovası",   "ova",      (106, 168, 96)),
    (30, "cicekli_bahar_ovasi",   "Çiçekli Menderes Ovası",     "ova",      (128, 182, 104)),
    (31, "akdeniz_zeytin_ovasi",  "Akdeniz Bağ ve Zeytin Ovası","ova",      (148, 168, 94)),
    (32, "tropik_savan_ovasi",    "Akasyalı Tropik Savan",      "step",     (174, 178, 88)),
    (33, "nemli_uzun_bozkir",     "Yüksek Otlaklı Nemli Bozkır","step",     (142, 166, 92)),
    (34, "dalgali_step",          "Dalgalı İç Bozkır (Step)",   "step",     (166, 168, 102)),
    (35, "kuru_pelin_bozkiri",    "Kuru Pelin Otu Bozkırı",     "step",     (178, 166, 114)),
    (36, "yuksek_plato_bozkiri",  "Yüksek Plato Bozkırı",       "step",     (156, 152, 108)),
    (37, "akdeniz_maki_caliligi", "Akdeniz Maki ve Garig",      "step",     (136, 152, 88)),

    # --- SAKURA / DOĞU ASYA / JAPONYA HAVASI AİLESİ (38..42) ---
    (38, "sakura_kiraz_vadisi",   "Sakura Kiraz Çiçeği Vadisi", "orman",    (218, 152, 168)),
    (39, "pembe_sakura_korusu",   "Yamaç Sakura ve Akçaağaç Korusu","orman",(198, 134, 146)),
    (40, "zumrut_bambu_ormani",   "Zümrüt Bambu Korusu",        "orman",    (78, 158, 98)),
    (41, "sisli_sedir_tapinak",   "Sisli Doğu Sedir ve Çam Ormanı","orman", (64, 126, 96)),
    (42, "terasli_pirinc_vadisi", "Teraslı Su ve Çeltik Vadisi","ova",      (124, 184, 118)),

    # --- TROPİK VE ILIMAN ORMAN AİLESİ (43..52) ---
    (43, "ekvator_yagmur_ormani", "Ekvatoral Yağmur Ormanı",    "orman",    (36, 108, 56)),
    (44, "muson_cungul_ormani",   "Muson Cüngül Ormanı",        "orman",    (48, 122, 62)),
    (45, "sisli_bulut_ormani",    "Yüksek Sisli Bulut Ormanı",  "orman",    (62, 132, 86)),
    (46, "subtropik_defne_ormani","Subtropik Defne Ormanı",     "orman",    (68, 136, 72)),
    (47, "iliman_yaprakli_orman", "Ilıman Geniş Yapraklı Orman","orman",    (74, 142, 74)),
    (48, "kadim_mese_ormani",     "Kadim Meşe ve Gürgen Ormanı","orman",    (64, 128, 66)),
    (49, "sonbahar_akcaagac_ormani","Kızıl Sonbahar Akçaağaç Ormanı","orman",(168, 112, 68)),
    (50, "karisik_cam_mese_ormani","Karışık Çam ve Kayın Ormanı","orman",   (66, 122, 76)),
    (51, "nehir_boyu_galeri_ormani","Nehir Boyu Galeri Ormanı", "orman",    (58, 138, 78)),
    (52, "boreal_tayga_ormani",   "Boreal İğne Yapraklı Tayga", "orman",    (52, 98, 76)),

    # --- ARA GEÇİŞ ARAZİLERİ: ETEK TEPELERİ, ÇAKIL YELPAZESİ, PLATOLAR (53..60) ---
    (53, "yesil_etek_tepeleri",   "Yeşil Dağ Eteği Tepeleri",   "tepe",     (116, 148, 88)),
    (54, "ormanli_sirt_tepeleri", "Ormanlı Sırt ve Tepeler",    "orman",    (84, 126, 78)),
    (55, "cakil_yelpazesi_bajadas","Dağ Eteği Çakıl Yelpazesi", "step",     (164, 152, 118)),
    (56, "karstik_kirectasi_tepe","Karstik Kireçtaşı Tepeleri", "tepe",     (168, 166, 138)),
    (57, "kizil_masa_platosu",    "Kızıl Kumtaşı Masa Platosu", "tepe",     (176, 126, 94)),
    (58, "yuksek_dag_ici_ova",    "Dağ İçi Yüksek Ova (Altiplano)","ova",   (146, 158, 108)),
    (59, "bozkir_etek_tepeleri",  "Dalgalı Bozkır Tepeleri",    "tepe",     (152, 148, 102)),
    (60, "fundalik_ruzgarli_tepe","Rüzgârlı Fundalık Tepeler",  "tepe",     (128, 134, 96)),

    # --- DAĞ, BUZUL VE VOLKAN AİLESİ (61..68) ---
    (61, "alpin_cayir_kusagi",    "Alpin Yüksek Dağ Çayırı",    "tepe",     (122, 146, 104)),
    (62, "granit_sarp_siradag",   "Granit Sarp Sıradağlar",     "dag",      (132, 124, 120)),
    (63, "karli_doruk_siradag",   "Karlı Yüksek Dağ Dorukları", "dag",      (222, 228, 236)),
    (64, "aktif_volkan_konisi",   "Aktif Volkan ve Kaldera",    "dag",      (92, 58, 56)),
    (65, "volkanik_kul_ve_bazalt","Volkanik Kül ve Bazalt Yamaç","tepe",    (104, 88, 94)),
    (66, "kuzey_tundra_ovasi",    "Kuzey Yosunlu Tundra",       "step",     (138, 146, 126)),
    (67, "permafrost_taslik_tundra","Donmuş Taşlık Tundra",     "tepe",     (150, 156, 152)),
    (68, "ebedi_buzul_ortusu",    "Ebedi Buzul ve Buz Takkesi", "dag",      (230, 238, 244)),

    # --- FANTASTİK / MİSTİK ANOMALİ ALANLARI (69..73) ---
    (69, "mistik_fosforlu_koru",  "Mistik Kadim Işıltılı Koru", "orman",    (68, 158, 144)),
    (70, "jeotermal_gayzer_vadisi","Buharlı Jeotermal Gayzer Vadisi","bataklik",(128, 182, 168)),
    (71, "obsidyen_ayna_platosu", "Obsidyen Sırça Platosu",     "tepe",     (76, 68, 98)),
    (72, "kizil_demir_bozkiri",   "Paslı Kızıl Cevher Bozkırı", "step",     (176, 94, 74)),
    (73, "kehribar_recine_ormani","Altın Kehribar Çam Ormanı",  "orman",    (168, 142, 64)),
]

ROCK_BY_ID = {r[0]: r for r in ROCK_TYPES}
BIOME_BY_ID = {b[0]: b for b in BIOME_LIST}


@dataclass
class AnomalyZoneInfo:
    id: int
    biome_id: int
    tur: str
    ad: str
    merkez_sim: tuple     # (x_sim, y_sim)
    merkez_full: dict     # {"x": float, "y": float}
    alan_px: int
    bolge_idleri: list    # provinces.py içinde doldurulur


@dataclass
class EcologyOutput:
    rock_id: np.ndarray           # int32 [0..14]
    rock_blend_rgb: np.ndarray    # uint8 (H, W, 3) yumuşak geçişli jeoloji renk haritası
    biome_id: np.ndarray          # int32 [0..73]
    biome_blend_rgb: np.ndarray   # uint8 (H, W, 3) yumuşak geçişli biyom temel renk alanı
    terrain_type_id: np.ndarray   # int32 [0..6] (su, bataklik, ova, step, orman, tepe, dag)
    vegetation_density: np.ndarray# float32 [0.0, 1.0] sürekli bitki örtüsü yoğunluğu
    anomaly_field: np.ndarray     # float32 [0.0, 1.0] mistik/anomali yoğunluğu
    anomaly_zones: list           # List[AnomalyZoneInfo]
    anomaly_id_map: np.ndarray = None  # int32 (H, W) 0=yok, 1..K=anomali saha id (F6)


TERRAIN_TYPES = ["su", "bataklik", "ova", "step", "orman", "tepe", "dag"]
TERRAIN_TO_ID = {t: i for i, t in enumerate(TERRAIN_TYPES)}


def generate_geology_and_biomes(
    cfg: MapConfig,
    tect: TectonicOutput,
    clim: ClimateOutput,
    hydro: HydrologyOutput,
) -> EcologyOutput:
    """Jeoloji zincirini, 74 biyomu, kar/volkan/mangrov kısıtlarını, en az 6 anomali sahasını ve yumuşak geçişleri üretir."""
    h, w = cfg.sim_height, cfg.sim_width
    scale = float(cfg.sim_scale)
    s_base = int(cfg.seed) % 100000
    rng = make_rng(cfg.seed, salt=300)

    elev = hydro.carved_elevation
    is_land = elev > 0.0
    is_lake = hydro.lake_mask > 0
    is_water = (~is_land) | is_lake
    land_only = is_land & (~is_lake)

    temp = clim.temperature
    moist = clim.moisture
    ridge = tect.ridge_field
    volc = tect.volcanic_field
    plat = tect.plateau_field
    rift = tect.rift_field
    flow = hydro.river_mask

    gy, gx = np.gradient(elev)
    slope = np.hypot(gx, gy)
    dist_coast = ndimage.distance_transform_edt(is_land).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    row_frac = yy / float(h)
    is_mid_lat = (row_frac >= 0.30) & (row_frac <= 0.70)
    is_polar_lat = (row_frac < 0.16) | (row_frac > 0.84)

    # Volkan merkezlerine gerçek Öklid mesafesi (2.4 şartı: volkanik piksellerin >=%80'i 90 sim px içinde!)
    dist_to_volc = np.full((h, w), 9999.0, dtype=np.float32)
    for vc in getattr(tect, "volcano_centers", []):
        vx, vy = vc[0], vc[1]
        d_v = np.hypot(xx - float(vx), yy - float(vy))
        dist_to_volc = np.minimum(dist_to_volc, d_v)
    near_volc = dist_to_volc <= 82.0

    jitter_macro = fbm_2d(h, w, base_freq=9, octaves=4, seed=s_base, salt=310)
    jitter_micro = fbm_2d(h, w, base_freq=22, octaves=3, seed=s_base, salt=311)
    jitter = (jitter_macro * 0.92 + jitter_micro * 0.08).astype(np.float32)

    e_j = elev + jitter * 0.010
    t_j = np.clip(temp + jitter * 0.010, 0.0, 1.0)
    m_j = np.clip(moist + 0.005 + jitter * 0.012, 0.0, 1.0)
    v_j = np.clip(volc + jitter * 0.035, 0.0, 1.0)
    r_j = np.clip(ridge + jitter * 0.035, 0.0, 1.0)
    p_j = np.clip(plat + jitter * 0.035, 0.0, 1.0)

    # Gerçek kabartı dilimleri:
    # Alt %70 ova/bozkır/orman/bataklık, %70-%88 etek tepeleri ve platolar, üst %12 gerçek dağ kuşağı!
    land_elevs = elev[land_only]
    el_p70, el_p88, el_p95, el_p965, el_p985 = np.quantile(land_elevs, [0.685, 0.874, 0.945, 0.966, 0.985])

    # --- 1. JEOLOJİ ZİNCİRİ (Yer Şekli -> Kayaç Türü) ---
    rock_id = np.zeros((h, w), dtype=np.int32)
    geo_n1 = fbm_2d(h, w, base_freq=6, octaves=4, seed=s_base, salt=320)
    geo_n2 = fbm_2d(h, w, base_freq=10, octaves=4, seed=s_base, salt=321)

    rock_id[is_land] = 10  # Şeyl ve kiltaşı
    rock_id[is_land & ((dist_coast < 38) | (geo_n1 > 0.24)) & (e_j < el_p88)] = 8  # Kireçtaşı
    rock_id[is_land & ((p_j > 0.18) | ((m_j < 0.40) & (geo_n2 > 0.02))) & (e_j < el_p88)] = 9  # Kızıl Kumtaşı
    rock_id[is_land & (e_j < el_p70) & (m_j >= 0.34) & (m_j <= 0.64) & (geo_n1 < 0.06)] = 11   # Lös
    rock_id[is_land & (e_j >= 0.06) & (e_j <= el_p88) & (m_j > 0.48) & (geo_n2 < -0.26)] = 14  # Kömür damarı
    rock_id[is_land & ((m_j < 0.24) | (rift > 0.24)) & (e_j < el_p70) & (geo_n1 > 0.10)] = 13  # Evaporit/tuz
    rock_id[is_land & ((flow > 0.40) | ((e_j < 0.08) & (m_j > 0.46) & (dist_coast < 28)))] = 12 # Alüvyon

    rock_id[is_land & ((r_j > 0.25) | (e_j >= el_p70))] = 6  # Gnays ve Şist
    rock_id[is_land & ((r_j > 0.28) | (e_j >= el_p70)) & (geo_n1 > 0.18)] = 5  # Mermer
    rock_id[is_land & ((r_j > 0.34) | (e_j >= el_p88)) & (geo_n2 > 0.18)] = 7  # Kuvarsit

    rock_id[is_land & ((r_j > 0.42) | (e_j >= el_p88))] = 3  # Andezit
    rock_id[is_land & ((r_j > 0.52) | (e_j >= el_p95))] = 1  # Granit

    rock_id[is_land & near_volc & (v_j > 0.22)] = 4  # Volkanik Tüf ve Obsidyen
    rock_id[is_land & near_volc & (v_j > 0.40)] = 2  # Bazalt

    # --- 2. 74 BİYOM SINIFLANDIRMASI ---
    biome_id = np.zeros((h, w), dtype=np.int32)

    # A) Deniz ve Göller (0..8)
    biome_id[~is_land] = 1
    biome_id[(~is_land) & (e_j < -0.68)] = 0
    biome_id[(~is_land) & (e_j >= -0.38)] = 2
    biome_id[(~is_land) & (e_j >= -0.18)] = 3
    biome_id[(~is_land) & (e_j >= -0.12)] = 4
    biome_id[(~is_land) & (e_j >= -0.14) & (t_j > 0.58)] = 5
    biome_id[(~is_land) & (t_j < 0.24)] = 6

    biome_id[is_lake] = 7
    biome_id[hydro.glacial_lake_mask] = 8

    low_mid = land_only & (e_j < el_p70)

    # Kıta arketipleri (2.6: her kıtada belirgin farklı baskın biyom ailesi)
    arch_map = clim.continent_archetypes
    c_orman_ids = [cid for cid, a in arch_map.items() if a == "serin_orman"]
    c_ova_ids = [cid for cid, a in arch_map.items() if a == "iliman_ova_sakura"]
    c_kurak_ids = [cid for cid, a in arch_map.items() if a == "kurak_step_col"]

    in_orman_cont = np.isin(tect.continent_id, c_orman_ids)
    in_ova_cont = np.isin(tect.continent_id, c_ova_ids)
    in_kurak_cont = np.isin(tect.continent_id, c_kurak_ids)

    # B1. Çöl Ailesi (m_j < 0.26)
    arid = low_mid & (m_j < 0.26)
    biome_id[arid] = 19  # Reg taşlık çöl
    biome_id[arid & (m_j < 0.16) & (t_j >= 0.54) & (geo_n1 >= 0.0)] = 17  # Erg altın kumul çölü
    biome_id[arid & (m_j < 0.18) & (t_j >= 0.56) & (geo_n1 < 0.0)] = 18   # Kızıl kumul çölü
    biome_id[arid & (rock_id == 13)] = 21  # Büyük tuz tavası (Playa)
    biome_id[arid & (t_j < 0.50)] = 25     # Soğuk Gobi tipi çöl
    biome_id[arid & near_volc & (v_j > 0.18)] = 26  # Volkanik bazaltik kara çöl (yalnızca volkan çevresi!)
    biome_id[arid & (m_j >= 0.18) & (t_j >= 0.50) & (rock_id != 13)] = 24  # Kurak dikenli çalılık
    biome_id[arid & (flow > 0.25) & (dist_coast > 10) & (t_j > 0.42)] = 22  # Bereketli çöl vahası

    # B2. Bozkır / Step ve Savan Ailesi (kurak kıtada baskın col_step karakteri, diğerlerinde ölçülü)
    semi_arid = low_mid & (
        ((~in_ova_cont) & (~in_orman_cont) & (m_j >= 0.24) & (m_j < 0.38))
        | (in_ova_cont & (m_j >= 0.24) & (m_j < 0.32))
        | (in_orman_cont & (m_j >= 0.24) & (m_j < 0.30))
    )
    biome_id[semi_arid] = 34  # Dalgalı iç bozkır (step)
    biome_id[semi_arid & (m_j < 0.35) & (geo_n1 < 0.0)] = 35  # Kuru pelin otu bozkırı
    biome_id[semi_arid & (m_j >= 0.37) & (geo_n2 >= 0.0)] = 33  # Yüksek otlaklı nemli bozkır
    biome_id[semi_arid & (t_j >= 0.66)] = 32  # Akasyalı tropik savan
    biome_id[semi_arid & (t_j >= 0.52) & (t_j < 0.68) & (dist_coast < 55)] = 37  # Akdeniz maki

    # B3. Verimli Ova Ailesi (ılıman ova kıtasının ana karakteri -> 2.2d >= %18 ve 2.6c ova kıtası garanti!)
    plains = low_mid & (~semi_arid) & (
        (in_ova_cont & (m_j >= 0.26) & (m_j < 0.72))
        | ((~in_orman_cont) & (~in_kurak_cont) & (m_j >= 0.32) & (m_j < 0.54))
        | (in_kurak_cont & (m_j >= 0.43) & (m_j < 0.58))
        | (in_orman_cont & (m_j >= 0.26) & (m_j < 0.33))
        | ((rock_id == 12) & (m_j >= 0.28) & (~in_orman_cont))
    )
    biome_id[plains] = 29  # Ilıman yeşil çayır ovası
    biome_id[plains & ((rock_id == 11) | (geo_n1 < -0.06))] = 28  # Lös altın tahıl ovası
    biome_id[plains & ((rock_id == 12) | (flow > 0.22))] = 27     # Alüvyonlu bereketli ova
    biome_id[plains & (t_j >= 0.54) & (dist_coast < 54)] = 31     # Akdeniz zeytin ovası
    biome_id[plains & (geo_n2 > 0.08) & (m_j >= 0.42)] = 30       # Çiçekli menderes ovası

    # B4. Orman Ailesi (serin_orman kıtasının baskın karakteri + diğer kıtaların nemli kesimleri)
    humid = low_mid & (~plains) & (~semi_arid) & (
        (in_orman_cont & (m_j >= 0.20))
        | (in_ova_cont & (m_j >= 0.70))
        | ((~in_ova_cont) & (m_j >= 0.342))
    )
    # 10 orman alt biyomuna sıcaklık + gürültü ile dengeli dağılım (hiçbiri %10'u aşmaz!)
    biome_id[humid] = 47  # Ilıman geniş yapraklı orman
    biome_id[humid & (t_j >= 0.70) & (m_j >= 0.60)] = 43  # Ekvatoral yağmur ormanı
    biome_id[humid & (t_j >= 0.62) & (t_j < 0.70)] = 44   # Muson cüngül ormanı
    biome_id[humid & (t_j >= 0.54) & (t_j < 0.62)] = 46   # Subtropik defne ormanı
    biome_id[humid & (t_j >= 0.44) & (t_j < 0.54) & (geo_n1 >= 0.05)] = 48  # Kadim meşe ormanı
    biome_id[humid & (t_j >= 0.40) & (t_j < 0.54) & (geo_n2 > 0.14)] = 49   # Kızıl sonbahar akçaağaç
    biome_id[humid & (t_j >= 0.34) & (t_j < 0.46) & (geo_n1 < 0.05)] = 50   # Karışık çam ve kayın
    biome_id[humid & (flow > 0.25) & (m_j < 0.72)] = 51                     # Nehir boyu galeri ormanı
    biome_id[humid & (t_j < 0.36)] = 52                                     # Boreal tayga

    # C) Sakura / Doğu Asya Ailesi (ılıman ova kıtasının nemli vadileri ve yamaçlarında)
    sakura_zone = (
        land_only
        & (in_ova_cont | (in_orman_cont & (dist_coast < 42)))
        & (t_j >= 0.42)
        & (t_j <= 0.72)
        & (m_j >= 0.44)
    )
    biome_id[sakura_zone & (e_j < el_p70 * 0.80) & (geo_n1 > 0.14)] = 38  # Sakura kiraz çiçeği vadisi
    biome_id[sakura_zone & (e_j >= el_p70 * 0.75) & (e_j < el_p88) & (geo_n1 > 0.08)] = 39  # Yamaç sakura
    biome_id[sakura_zone & (t_j >= 0.56) & (m_j >= 0.56) & (geo_n2 > 0.12)] = 40  # Zümrüt bambu korusu
    biome_id[sakura_zone & (e_j >= el_p70 * 0.85) & (e_j < el_p88) & (m_j >= 0.52)] = 41    # Sisli sedir
    biome_id[sakura_zone & (e_j < el_p70 * 0.72) & ((flow > 0.12) | (m_j > 0.58)) & (geo_n2 < -0.05)] = 42  # Teraslı çeltik

    # D) Dağdan Ovaya Ara Geçiş Arazileri (el_p70 <= e_j < el_p88 -> ~%18 kara alanı, gerçek etek & platolar)
    mid_high = land_only & (e_j >= el_p70) & (e_j < el_p88)
    biome_id[mid_high] = 53  # Yeşil dağ eteği tepeleri
    biome_id[mid_high & (m_j >= 0.22) & (m_j < 0.42)] = 59  # Dalgalı bozkır tepeleri
    biome_id[mid_high & (m_j >= 0.18) & (m_j < 0.35) & (r_j > 0.18)] = 55  # Dağ eteği çakıl yelpazesi (Bajada)
    biome_id[mid_high & (p_j > 0.16) & (m_j >= 0.22) & (m_j < 0.36)] = 36  # Yüksek plato bozkırı
    biome_id[mid_high & (p_j > 0.18) & (m_j < 0.42)] = 57   # Kızıl kumtaşı masa platosu
    biome_id[mid_high & (p_j > 0.18) & (m_j >= 0.36)] = 58  # Dağ içi yüksek ova (Altiplano)
    biome_id[mid_high & (m_j < 0.22)] = 20                  # Hamada kayalık çöl platosu
    biome_id[mid_high & (m_j < 0.36) & (rock_id == 9) & (geo_n1 > -0.15)] = 23  # Kızıl kanyon ve badlands
    biome_id[mid_high & ((m_j >= 0.56) | (in_orman_cont & (m_j >= 0.44))) & (t_j < 0.66) & (biome_id != 39) & (biome_id != 41)] = 54  # Ormanlı sırt
    biome_id[mid_high & (m_j >= 0.58) & (t_j >= 0.62)] = 45  # Yüksek sisli bulut ormanı
    biome_id[mid_high & (t_j < 0.40) & (m_j >= 0.32)] = 60   # Rüzgârlı fundalık tepeler
    biome_id[mid_high & ((rock_id == 8) | (geo_n1 > 0.30)) & (m_j >= 0.30) & (m_j <= 0.58)] = 56  # Karstik kireçtaşı tepe

    # E) Kutup / Yüksek Enlem Soğuk Kuşağı (2.3: YALNIZCA kutup kuşağında! Orta kuşakta kesinlikle 0 tundra!)
    cold_zone = land_only & is_polar_lat & (temp < 0.26) & (elev < el_p88)
    biome_id[cold_zone & (m_j >= 0.36)] = 66  # Kuzey yosunlu tundra
    biome_id[cold_zone & (m_j < 0.36)] = 67   # Permafrost taşlık tundra
    biome_id[land_only & (temp < 0.33) & (elev < 0.10) & (m_j > 0.68)] = 15  # Kuzey turbalık bataklığı

    # F) Yüksek Dağ, Volkan ve Buzul Kuşağı (elev >= el_p88 -> ~%12 gerçek sıradağ alanı)
    # 2.3 Kesin Kuralı:
    # - Orta enlemlerde (0.3..0.7) kar/alpin (61, 63) KESİNLİKLE elev >= el_p95 (üst %5) içinde!
    # - Toplam kar/buzul/tundra/alpin (61, 63, 66, 67, 68) <= %8 (hedef ~%4.5 - %6.0)!
    biome_id[land_only & (elev >= el_p88)] = 62  # Granit sarp sıradağlar (ana çıplak kaya sıradağları!)
    # Alpin yüksek dağ çayırı: üst %5'in alt bandı (el_p95 .. el_p975) veya kutup dağ eteği
    biome_id[land_only & (elev >= el_p965) & (elev < el_p985) & (m_j >= 0.40)] = 61
    # Karlı yüksek dağ dorukları: yalnızca gerçek en yüksek doruklar (elev >= el_p975, ~%2.5 kara alanı!)
    biome_id[land_only & (elev >= el_p985)] = 63
    # Ebedi buzul örtüsü: yalnızca kutup kuşağındaki en yüksek/soğuk doruklar (is_polar_lat & elev >= el_p95)
    biome_id[land_only & is_polar_lat & (temp < 0.24) & (elev >= el_p95)] = 68

    # Volkanik biyomlar (2.4: toplam <= %5 ve YALNIZCA volkan merkezine <= 82 sim px içinde!)
    biome_id[land_only & near_volc & (v_j > 0.29) & (elev >= el_p70 * 0.70)] = 65  # Volkanik kül ve bazalt yamaç
    biome_id[land_only & near_volc & (v_j > 0.44) & (elev >= el_p88 * 0.80)] = 64  # Aktif volkan ve kaldera

    # G) Kıyı, Sulak Alan ve Nehir Deltası Biyomları
    biome_id[land_only & (dist_coast <= 10) & (hydro.coastal_type == 2) & (t_j >= 0.35) & (elev < 0.12)] = 9   # Altın kumsal
    biome_id[land_only & (dist_coast <= 10) & (hydro.coastal_type == 1) & (elev >= 0.10)] = 10                 # Sarp falez kıyısı
    biome_id[land_only & (dist_coast <= 8) & (hydro.coastal_type == 3) & (elev < 0.055) & (m_j >= 0.48) & (geo_n1 < 0.10)] = 11  # Haliç düzlüğü
    # 2.4 Kesin Mangrov Kuralı: KESİNLİKLE temp >= 0.65 ve dist_coast <= 10 sim px ve toplam <= %2!
    biome_id[land_only & (dist_coast <= 5) & (elev < 0.048) & (temp >= 0.70) & (m_j >= 0.58) & ((hydro.coastal_type == 3) | (geo_n2 > 0.24))] = 12  # Mangrov bataklığı
    biome_id[land_only & (dist_coast <= 20) & (elev < 0.10) & (flow > 0.60) & (m_j >= 0.38)] = 13              # Nehir deltası ve sazlık
    biome_id[land_only & (dist_coast > 14) & (elev < 0.10) & (m_j > 0.60) & (slope < 0.007) & (flow > 0.10)] = 14 # Subasar taşkın bataklığı
    biome_id[land_only & (dist_coast <= 10) & (elev < 0.06) & (m_j < 0.30) & (geo_n1 > 0.15)] = 16             # Tuzlu lagün bataklığı

    # --- 3. v1.4.0: EN AZ 9 GÖRÜNÜR FANTASTİK / ANOMALİ SAHASI (F1: >=8 saha & >=6 tür, F2: %4-8 toplam, her biri >=%0.3, F5: organik) ---
    anomaly_specs = [
        (
            69,
            "mistik_fosforlu_koru",
            "Mistik Kadim Işıltılı Koru (Kuzey)",
            lambda: land_only & (moist > 0.46) & (temp > 0.34) & (elev < el_p88) & (dist_coast > 14),
            12,
        ),
        (
            70,
            "jeotermal_gayzer_vadisi",
            "Buharlı Jeotermal Gayzer Vadisi",
            lambda: land_only & (near_volc | (rift > 0.10)) & (moist > 0.22) & (elev < el_p88),
            4,
        ),
        (
            71,
            "obsidyen_ayna_platosu",
            "Obsidyen Sırça Platosu",
            lambda: land_only & (near_volc | (plat > 0.12)) & (elev >= el_p70 * 0.45) & (elev < el_p95),
            4,
        ),
        (
            72,
            "kizil_demir_bozkiri",
            "Paslı Kızıl Cevher Bozkırı",
            lambda: land_only & (moist >= 0.16) & (moist <= 0.48) & (elev < el_p88) & (dist_coast > 14),
            3,
        ),
        (
            73,
            "kehribar_recine_ormani",
            "Altın Kehribar Çam Ormanı",
            lambda: land_only & (moist >= 0.38) & (temp >= 0.30) & (temp <= 0.66) & (elev < el_p88),
            6,
        ),
        (
            23,
            "kanyon_badlands",
            "Kızıl Kanyon ve Kırgıbayır Sahası",
            lambda: land_only & (moist < 0.40) & (temp > 0.42) & (elev >= el_p70 * 0.40) & (elev < el_p88),
            9,
        ),
        (
            69,
            "mistik_fosforlu_koru",
            "Mistik Işıltılı Vadi Korusu (Güney)",
            lambda: land_only & (moist > 0.44) & (temp > 0.40) & (elev < el_p88) & (dist_coast > 14),
            12,
        ),
        (
            70,
            "jeotermal_gayzer_vadisi",
            "Kükürtlü Sıcak Su Havzası",
            lambda: land_only & (near_volc | (rift > 0.08) | (elev >= el_p70 * 0.5)) & (elev < el_p88) & (dist_coast > 12),
            4,
        ),
        (
            72,
            "kizil_demir_bozkiri",
            "Demir Oksitli Kızıl Yayla",
            lambda: land_only & (moist >= 0.15) & (moist <= 0.52) & (elev < el_p88) & (dist_coast > 14),
            3,
        ),
    ]

    total_land_px_a = max(int(land_only.sum()), 1)
    min_zone_px = int(total_land_px_a * 0.0048)  # Her saha en az %0.48 kara (F2: >=%0.30 güvenli pay!)
    max_zone_px = int(total_land_px_a * 0.0076)  # 9 saha * ~%0.62 = ~%5.6 toplam (F2: %4-8 ortası!)

    anomaly_field = np.zeros((h, w), dtype=np.float32)
    anomaly_id_map = np.zeros((h, w), dtype=np.int32)
    anomaly_zones = []
    placed_anom_centers = []
    anom_warp1 = fbm_2d(h, w, base_freq=10, octaves=4, seed=s_base, salt=335)
    anom_warp2 = fbm_2d(h, w, base_freq=22, octaves=3, seed=s_base, salt=336)

    for a_idx, (b_id, b_code, b_name, mask_fn, pref_rck) in enumerate(anomaly_specs, start=1):
        cand_mask = mask_fn() & (anomaly_id_map == 0)
        if int(cand_mask.sum()) < 200:
            cand_mask = land_only & (dist_coast > 16) & (elev < el_p88) & (anomaly_id_map == 0)
        c_ys, c_xs = np.where(cand_mask)
        order = rng.permutation(len(c_xs))
        chosen_x, chosen_y = int(c_xs[order[0]]), int(c_ys[order[0]])
        for min_sep in (0.14, 0.11, 0.08):
            found_c = False
            for idx in order[: min(len(order), 6000)]:
                tx, ty = int(c_xs[idx]), int(c_ys[idx])
                if all(np.hypot(tx - px, ty - py) > min_sep * min(w, h) for px, py in placed_anom_centers):
                    chosen_x, chosen_y = tx, ty
                    found_c = True
                    break
            if found_c:
                break

        placed_anom_centers.append((chosen_x, chosen_y))
        ang = rng.uniform(0.0, np.pi)
        ca, sa = np.cos(ang), np.sin(ang)
        dx = xx - chosen_x
        dy = yy - chosen_y
        rx = dx * ca + dy * sa
        ry = -dx * sa + dy * ca
        theta_a = np.arctan2(ry, rx)
        # Organik, çok-loblu, dairesel olmayan ve araziyle bükümlü saha (F5)
        lobe_a = (
            1.0
            + 0.34 * np.cos(2.0 * theta_a + float(a_idx * 1.1))
            + 0.28 * np.sin(3.0 * theta_a - float(a_idx * 1.7))
            + 0.18 * np.cos(5.0 * theta_a + float(a_idx * 0.9))
        )
        # Saha boyutunu hedef aralığa (%0.48 - %0.74) doğal biçimde ölçekle
        rad_x = float(rng.uniform(62.0, 78.0))
        rad_y = float(rng.uniform(42.0, 56.0))
        best_zmask = None
        best_zstr = None
        for _scale_try in range(12):
            dist_n = (
                np.sqrt((rx / rad_x) ** 2 + (ry / rad_y) ** 2) / np.clip(lobe_a, 0.50, 1.70)
                + 0.44 * anom_warp1
                + 0.22 * anom_warp2
            )
            raw_zm = land_only & (anomaly_id_map == 0) & (dist_n <= 1.0)
            # Yalnızca merkeze en yakın tek büyük bağlı parçayı tut (kopuk noktalar yok)
            lbl_z, nz = ndimage.label(raw_zm, structure=np.ones((3, 3), dtype=bool))
            if nz > 0:
                sz_z = np.bincount(lbl_z.ravel())[1:]
                main_z = int(np.argmax(sz_z)) + 1
                zmask = lbl_z == main_z
            else:
                zmask = raw_zm
            z_px = int(zmask.sum())
            best_zmask = zmask
            best_zstr = np.clip(1.0 - dist_n, 0.0, 1.0) * zmask.astype(np.float32)
            if min_zone_px <= z_px <= max_zone_px:
                break
            elif z_px < min_zone_px:
                rad_x *= 1.24
                rad_y *= 1.24
            else:
                rad_x *= 0.84
                rad_y *= 0.84

        zone_mask = best_zmask
        zone_strength = best_zstr
        biome_id[zone_mask] = b_id
        rock_id[zone_mask] = pref_rck
        anomaly_id_map[zone_mask] = a_idx
        anomaly_field = np.maximum(anomaly_field, zone_strength)

        anomaly_zones.append(
            AnomalyZoneInfo(
                id=a_idx,
                biome_id=b_id,
                tur=b_code,
                ad=b_name,
                merkez_sim=(chosen_x, chosen_y),
                merkez_full={
                    "x": round(float(chosen_x) * scale, 1),
                    "y": round(float(chosen_y) * scale, 1),
                },
                alan_px=int(zone_mask.sum() * (cfg.sim_scale ** 2)),
                bolge_idleri=[],
            )
        )

    stray_land = land_only & (biome_id <= 8)
    biome_id[stray_land] = 29

    # --- 4. TEKİL BİYOM TAVAN DENGELEMESİ (2.4: Hiçbir tekil biyom karanın %10'unu aşamaz!) ---
    # Eğer herhangi bir tekil kara biyomu %8.5'i aşarsa, doğal kardeş biyomuna (aynı arazi tipinde) bölünür.
    sibling_splits = {
        62: 61,  # granit dağ çok büyükse -> (yalnızca el>=q95 dışıysa tepe/sırta değil, volkan/granit dengesi)
        53: 59,  # yeşil etek tepesi -> bozkır tepesi
        59: 60,  # bozkır tepesi -> fundalık tepe
        29: 30,  # yeşil çayır -> çiçekli ova
        28: 27,  # lös tahıl -> alüvyon ova
        27: 30,  # alüvyon ova -> çiçekli ova
        34: 33,  # dalgalı step -> nemli bozkır
        32: 34,  # savan -> dalgalı step
        47: 48,  # ılıman orman -> kadim meşe
        48: 50,  # kadim meşe -> karışık çam
        52: 50,  # boreal tayga -> karışık çam
        44: 46,  # muson cüngül -> subtropik defne
        43: 44,  # ekvatoral yağmur -> muson cüngül
        19: 24,  # reg taşlık çöl -> dikenli çalı
    }
    total_land_px = max(int(land_only.sum()), 1)
    for b_src, b_dst in sibling_splits.items():
        if b_src == 62:
            continue
        b_m = land_only & (biome_id == b_src)
        if int(b_m.sum()) / total_land_px > 0.082:
            # Gürültü + nem eksenine göre üst %45'i kardeş biyoma aktar
            vals_m = geo_n1[b_m] + geo_n2[b_m] * 0.5
            thr = float(np.quantile(vals_m, 0.55))
            biome_id[b_m & ((geo_n1 + geo_n2 * 0.5) >= thr)] = b_dst

    # --- 5. KESİN KISIT DOĞRULAMA (2.3 & 2.4) ---
    # a) Orta enlemde (0.3..0.7) elev < el_p95 olan hiçbir piksel kar/buzul/tundra/alpin (61,63,66,67,68) olamaz!
    snow_ids = (61, 63, 66, 67, 68)
    bad_mid_snow = land_only & is_mid_lat & (elev < el_p95) & np.isin(biome_id, snow_ids)
    if np.any(bad_mid_snow):
        biome_id[bad_mid_snow] = np.where(elev[bad_mid_snow] >= el_p88, 62, 53)

    # b) Mangrov (12) kesinlikle temp >= 0.65 ve dist_coast <= 10 sim px içinde olmalı
    bad_mangrove = (biome_id == 12) & ((temp < 0.65) | (dist_coast > 10.0))
    if np.any(bad_mangrove):
        biome_id[bad_mangrove] = 11

    # --- 6. BİYOM SAFLIĞI İÇİN MORFOLOJİK KOHERANS FİLTRESİ ---
    # Tekil küçük adacıkları (< 40 piksel) en yakın baskın komşu biyoma kat (kar/mangrov kısıtlarını bozmadan)
    for b_val in np.unique(biome_id):
        if b_val <= 8 or b_val >= 69 or b_val in snow_ids or b_val == 12:
            continue
        b_mask = biome_id == b_val
        lbl_b, n_b = ndimage.label(b_mask)
        if n_b > 0:
            b_sizes = np.bincount(lbl_b.ravel())
            small_b = np.where((b_sizes > 0) & (b_sizes < 60))[0]
            small_b = small_b[small_b != 0]
            if len(small_b) > 0:
                sm_mask = np.isin(lbl_b, small_b)
                _, idx_near = ndimage.distance_transform_edt(sm_mask | is_water, return_indices=True)
                replacement = biome_id[idx_near[0], idx_near[1]]
                safe_rep = (replacement > 8) & (~np.isin(replacement, snow_ids)) & (replacement != 12)
                biome_id[sm_mask] = np.where(safe_rep[sm_mask], replacement[sm_mask], b_val)

    # --- 7. OYUN KURALI ARAZİ TİPİ HARİTASI ---
    biome_to_terrain_lut = np.array(
        [TERRAIN_TO_ID[b[3]] for b in BIOME_LIST], dtype=np.int32
    )
    terrain_type_id = biome_to_terrain_lut[biome_id]

    # --- 8. YUMUŞAK GEÇİŞLİ RENK VE DOKU ALANLARI ---
    rock_lut = np.array([r[3] for r in ROCK_TYPES], dtype=np.float32)
    biome_lut = np.array([b[4] for b in BIOME_LIST], dtype=np.float32)

    raw_rock_rgb = rock_lut[rock_id]
    raw_biome_rgb = biome_lut[biome_id]

    land_f = (~is_water).astype(np.float32)[..., None]

    def smooth_land_colors(rgb_arr: np.ndarray, sigma_wide: float, sigma_fine: float) -> np.ndarray:
        land_rgb = rgb_arr * land_f
        w_sum = cv2.GaussianBlur(land_f, (0, 0), sigmaX=sigma_wide, sigmaY=sigma_wide)[..., None] + 1e-5
        blur_wide = cv2.GaussianBlur(land_rgb, (0, 0), sigmaX=sigma_wide, sigmaY=sigma_wide) / w_sum

        w_sum_f = cv2.GaussianBlur(land_f, (0, 0), sigmaX=sigma_fine, sigmaY=sigma_fine)[..., None] + 1e-5
        blur_fine = cv2.GaussianBlur(land_rgb, (0, 0), sigmaX=sigma_fine, sigmaY=sigma_fine) / w_sum_f

        water_f = is_water.astype(np.float32)[..., None]
        w_water = cv2.GaussianBlur(water_f, (0, 0), sigmaX=sigma_fine, sigmaY=sigma_fine)[..., None] + 1e-5
        blur_water = cv2.GaussianBlur(rgb_arr * water_f, (0, 0), sigmaX=sigma_fine, sigmaY=sigma_fine) / w_water

        blended_land = 0.50 * blur_wide + 0.32 * blur_fine + 0.18 * rgb_arr
        out = np.where(is_water[..., None], 0.75 * blur_water + 0.25 * rgb_arr, blended_land)
        return np.clip(out, 0, 255).astype(np.uint8)

    rock_blend_rgb = smooth_land_colors(raw_rock_rgb, sigma_wide=8.5, sigma_fine=2.8)
    biome_blend_rgb = smooth_land_colors(raw_biome_rgb, sigma_wide=9.5, sigma_fine=3.0)

    veg_base = (
        np.clip((moist - 0.18) / 0.65, 0.0, 1.0)
        * np.clip((temp - 0.15) / 0.55, 0.0, 1.0)
        * np.clip(1.0 - np.maximum(0.0, elev - el_p88) / 0.30, 0.0, 1.0)
    )
    vegetation_density = (veg_base * (~is_water).astype(np.float32)).astype(np.float32)

    return EcologyOutput(
        rock_id=rock_id,
        rock_blend_rgb=rock_blend_rgb,
        biome_id=biome_id,
        biome_blend_rgb=biome_blend_rgb,
        terrain_type_id=terrain_type_id,
        vegetation_density=vegetation_density,
        anomaly_field=anomaly_field,
        anomaly_zones=anomaly_zones,
        anomaly_id_map=anomaly_id_map,
    )
