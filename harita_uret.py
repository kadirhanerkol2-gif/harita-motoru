#!/usr/bin/env python3
"""Harita Motoru v1.7.0-b — Tek Komutla Çalışan Uçtan Uca Dünya Haritası & Döşeme Piramidi Üreteci."""

import argparse
import json
import os
import time
import numpy as np
from scipy import ndimage

from harita_motoru.config import MapConfig
from harita_motoru.tectonics import generate_tectonics
from harita_motoru.climate import generate_climate
from harita_motoru.hydrology import generate_hydrology
from harita_motoru.ecology import (
    generate_geology_and_biomes,
    BIOME_LIST,
    ROCK_TYPES,
    TERRAIN_TYPES,
)
from harita_motoru.provinces import generate_provinces
from harita_motoru.renderer import render_all_outputs


def build_world_json(
    cfg: MapConfig,
    tect,
    clim,
    hydro,
    eco,
    provs,
    render_info: dict,
) -> dict:
    """Oyunun okuyacağı tüm harita, bölge, su, kaynak, anomali sahaları, piramit ve katman bilgilerini JSON olarak derler."""
    is_land = (hydro.carved_elevation > 0.0) & (hydro.lake_mask == 0)

    struct8 = np.ones((3, 3), dtype=bool)
    lbl_land, _ = ndimage.label(is_land, structure=struct8)
    comp_areas = np.bincount(lbl_land.ravel())[1:]
    total_land_px = float(is_land.sum())
    one_permil_px = total_land_px * 0.001
    sorted_areas = np.sort(comp_areas)[::-1] if len(comp_areas) > 0 else np.array([])

    major_continents = int(min(cfg.num_continents, np.sum(sorted_areas >= total_land_px * 0.08)))
    islands_over_1permil = int(np.sum(sorted_areas[major_continents:] >= one_permil_px))
    total_islands = int(max(0, len(sorted_areas) - major_continents))

    px_biomes = set(eco.biome_id.ravel().tolist())
    prov_biomes = set(p.biyom for p in provs.provinces)
    missing_px_biomes = [b[1] for b in BIOME_LIST if b[0] not in px_biomes]
    missing_prov_biomes = [b[1] for b in BIOME_LIST if b[1] not in prov_biomes]

    return {
        "motor_surumu": cfg.engine_version,
        "tohum": cfg.seed,
            "arazi_denemesi": getattr(tect, "attempt_index", 0),
            "erozyon": getattr(tect, "erosion_meta", {}),
        "boyutlar": {"genislik": cfg.width, "yukseklik": cfg.height},
        "parametreler": cfg.to_dict(),
        "piramit_tanim_dosyasi": "piramit_tanim.json",
        "piramit": render_info.get("piramit", {}),
        "ozet_istatistikler": {
            "kara_orani": round(float(is_land.mean()), 4),
            "hedef_kita_sayisi": cfg.num_continents,
            "olculen_ana_kita_kutlesi_sayisi": major_continents,
            "olculen_binde_birden_buyuk_ada_sayisi": islands_over_1permil,
            "olculen_toplam_ada_sayisi": total_islands,
            "toplam_bolge_sayisi": len(provs.provinces),
            "kara_bolge_sayisi": provs.land_province_count,
            "deniz_ve_gol_bolge_sayisi": provs.sea_province_count,
            "aktif_biyom_sayisi": int(len(prov_biomes)),
            "piksel_bazli_aktif_biyom_sayisi": int(len(px_biomes)),
            "pikselde_cikmayan_biyomlar": missing_px_biomes,
            "bolgede_cikmayan_biyomlar": missing_prov_biomes,
            "aktif_kayac_sayisi": int(len(set(eco.rock_id.ravel().tolist()))),
            "nehir_segment_sayisi": len(hydro.rivers),
            "ana_nehir_sayisi": sum(1 for r in hydro.rivers if r.is_main_stem),
            "gol_sayisi": len(hydro.lakes),
            "buzul_golu_sayisi": sum(1 for lk in hydro.lakes if lk.is_glacial),
            "volkan_sayisi": len(tect.volcano_centers),
            "anomali_sahasi_sayisi": len(eco.anomaly_zones),
            "kalite_olcumleri": provs.metrics,
        },
        "anomali_sahalari": [
            {
                "id": az.id,
                "tur": az.tur,
                "ad": az.ad,
                "merkez": az.merkez_full,
                "alan_px": az.alan_px,
                "kapsadigi_bolge_idleri": az.bolge_idleri,
            }
            for az in eco.anomaly_zones
        ],
        "kural_arazi_tipleri": TERRAIN_TYPES,
        "kayac_turleri": [
            {"id": r[0], "kod": r[1], "ad": r[2], "kategori": r[4]} for r in ROCK_TYPES
        ],
        "biyom_katalogu": [
            {"id": b[0], "kod": b[1], "ad": b[2], "arazi_tipi": b[3], "renk_rgb": list(b[4])}
            for b in BIOME_LIST
        ],
        "gorsel_katmanlar": {
            "tam_harita": "ornek_harita_tam.png",
            "tam_harita_2200": "ornek_harita_tam_2200.png",
            "piramit_tanim": "piramit_tanim.json",
            "doku_katalogu": "doku_katalogu.png",
            "arazi_tipi_kontrol": "arazi_tipi_kontrol.png",
            "katman_teshis_sayfasi": "katman_teshis_sayfasi.png",
            "yukseklik_raster": "katman_yukseklik.png",
            "yukseklik_ham_raster": "katman_yukseklik_ham.png",
            "erozyon_raster": "katman_erozyon.png",
            "erozyon_onceki_raster": "katman_erozyon_onceki.png",
            "yukselme_raster": "katman_yukselme.png",
            "levha_raster": "katman_levha.png",
            "kiyi_tipi_raster": "katman_kiyi_tipi.png",
            "biyom_renk_raster": "katman_biyom_renk.png",
            "bolge_kimlik_raster": "katman_bolge_kimlik.png",
            "anomali_raster": "katman_anomali.png",
            "baskin_malzeme_raster": "katman_baskin_malzeme.png",
            "gecis_raster": "katman_gecis.png",
        },
        "bolgeler": [p.to_dict() for p in provs.provinces],
        "kayaliklar": getattr(provs, "rocky_islets", []) or [],
        "su": {
            "nehirler": [
                {
                    "id": r.id,
                    "ana_govde": r.is_main_stem,
                    "bagli_oldugu_nehir_id": r.parent_id,
                    "maks_akis": r.flow_max,
                    "cizgi": r.points,
                    "genislik": r.widths,
                    "akis": r.flows,
                    "yukseklik_profili": r.elevations,
                    "dagitici": bool(r.distributary),
                    "agiz_turu": r.mouth_type,
                    "dokuldugu_gol": r.lake_in or None,
                    "kaynak_gol": r.lake_out or None,
                }
                for r in hydro.rivers
            ],
            "nehir_cizgi_yonu": "ağızdan (0) kaynağa (son); dağıtıcı kollarda 0 = denizdeki ağız, son = delta tepe noktası",
            "agizlar": getattr(hydro, "mouth_info", []),
            "goller": [
                {
                    "id": lk.id,
                    "merkez": {"x": lk.center[0], "y": lk.center[1]},
                    "alan_px": lk.area_px,
                    "buzul_golu": lk.is_glacial,
                    "yukseklik": lk.elevation,
                    "cokgen": lk.polygon,
                    "tuz_golu": bool(lk.is_salt),
                    "giren_nehirler": list(lk.inflow_rivers),
                    "cikan_nehir": lk.outflow_river if lk.outflow_river >= 0 else None,
                }
                for lk in hydro.lakes
            ],
        },
        "levhalar": tect.plates_meta or [],
        "levha_sinirlari": tect.plate_boundaries or [],
        "adalar": getattr(tect, "islands_meta", []) or [],
        "volkanlar": [
            {
                "id": i + 1,
                "x": round(vx * cfg.sim_scale, 1),
                "y": round(vy * cfg.sim_scale, 1),
                "siddet": round(strength, 3),
            }
            for i, (vx, vy, strength) in enumerate(tect.volcano_centers)
        ],
    }


def set_province_river_flags(cfg, hydro, provs):
    """N-V3: bölgenin `nehir` alanı, katman_nehir.png'de (çizilen nehir) pikseli olan bölgelerde true."""
    import cv2
    pmap = cv2.resize(provs.province_map.astype(np.float32), (cfg.width, cfg.height), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    ids = set(np.unique(pmap[hydro.river_raster > 0]).tolist())
    for p in provs.provinces:
        p.nehir = p.id in ids


def main():
    parser = argparse.ArgumentParser(description="Harita Motoru v1.7.0-b — Prosedürel Dünya Haritası & Döşeme Piramidi Üreteci")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik rastgelelik tohumu (varsayılan: 42)")
    parser.add_argument("--width", type=int, default=4400, help="Tam harita genişliği (varsayılan: 4400)")
    parser.add_argument("--height", type=int, default=3000, help="Tam harita yüksekliği (varsayılan: 3000)")
    parser.add_argument("--land-ratio", type=float, default=0.43, help="Hedef kara oranı (varsayılan: 0.43)")
    parser.add_argument("--continents", type=int, default=3, help="Ana kıta sayısı (1..3, varsayılan: 3)")
    parser.add_argument("--provinces", type=int, default=2140, help="Hedef toplam bölge sayısı (varsayılan: 2140)")
    parser.add_argument("--rivers", type=int, default=95, help="Hedef ana nehir ağzı sayısı (varsayılan: 95)")
    parser.add_argument("--volcanoes", type=int, default=10, help="Aktif volkan merkezi sayısı (varsayılan: 10)")
    parser.add_argument("--resources-table", type=str, default=None, help="Dışsal kaynak kuralları JSON dosyası yolu")
    parser.add_argument("--output-dir", type=str, default="cikti", help="Çıktı klasörü (varsayılan: cikti)")
    parser.add_argument("--overview-only", action="store_true", help="Yalnızca hızlı 2200x1500 tam harita üret (piramit atla)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cfg = MapConfig(
        seed=args.seed,
        width=args.width,
        height=args.height,
        target_land_ratio=args.land_ratio,
        num_continents=args.continents,
        target_provinces=args.provinces,
        num_rivers=args.rivers,
        volcano_count=args.volcanoes,
    )

    t_start = time.time()
    print(f"[1/6] Levha tektoniği ve topoğrafya üretiliyor (tohum={cfg.seed})...", flush=True)
    tect = generate_tectonics(cfg)
    print(f"[2/6] İklim ve yağmur gölgesi hesaplanıyor...", flush=True)
    clim = generate_climate(cfg, tect)
    print(f"[3/6] Hidroloji, vadi oyması ve göller hesaplanıyor...", flush=True)
    hydro = generate_hydrology(cfg, tect, clim)
    print(f"[4/6] Jeoloji, 74 biyom ve fantastik sahalar üretiliyor...", flush=True)
    eco = generate_geology_and_biomes(cfg, tect, clim, hydro)
    print(f"[5/6] Çokgen bölgeler (provinces) ve kaynaklar oluşturuluyor...", flush=True)
    provs = generate_provinces(cfg, tect, clim, hydro, eco, resources_json_path=args.resources_table)
    set_province_river_flags(cfg, hydro, provs)
    print(f"[6/6] v1.5.0 El boyaması parşömen çizimi ve 8800x6000 döşeme piramidi üretiliyor...", flush=True)
    render_info = render_all_outputs(cfg, tect, clim, hydro, eco, provs, args.output_dir, full_pyramid=not args.overview_only)

    if not args.overview_only:
        world_data = build_world_json(cfg, tect, clim, hydro, eco, provs, render_info)
        json_path = os.path.join(args.output_dir, "ornek_harita_veri.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(world_data, f, ensure_ascii=False)
        print(f"Tamamlandı! Toplam süre: {time.time() - t_start:.2f}s | JSON: {json_path}", flush=True)
    else:
        print(f"Hızlı özet tamamlandı! Süre: {time.time() - t_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
