"""Harita motoru yapılandırma ve parametre şeması (v1.5.0)."""

from dataclasses import dataclass, asdict
import numpy as np


def make_rng(seed: int, salt: int = 0) -> np.random.Generator:
    """Belirlenimci (deterministic) alt rastgelelik üreteci döndürür."""
    ss = np.random.SeedSequence([int(seed), int(salt)])
    return np.random.default_rng(ss)


@dataclass
class MapConfig:
    seed: int = 42
    width: int = 4400
    height: int = 3000
    sim_scale: int = 2
    target_land_ratio: float = 0.43
    num_continents: int = 3
    target_provinces: int = 2140
    num_rivers: int = 95
    volcano_count: int = 10
    engine_version: str = "1.7.0-b"

    @property
    def sim_width(self) -> int:
        return self.width // self.sim_scale

    @property
    def sim_height(self) -> int:
        return self.height // self.sim_scale

    def to_dict(self) -> dict:
        return asdict(self)
