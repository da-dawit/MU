"""Configuration for Step 1. The yaml in Step 1/configs is canonical; IDEA.md defers to it."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import yaml

N_SIDES = 4                 # up, down, left, right  (side k <-> move action k+1)
N_ACTIONS = 5               # stay, up, down, left, right
N_PLANES = 5                # agent, food, hazard, wall, novel_hazard
N_HAZ_MAX = 6               # hazard slots (5 regular in the dangerous regime + 1 novel)
N_BODY_SENSORS = 13         # e, d[4], skin[4], warmth[4]
BODY_DIM = 18 + N_BODY_SENSORS   # + missing bits (zero when sensor_dropout is off)


@dataclass
class WorldConfig:
    grid: int = 10
    n_walls: int = 8
    n_food_init: int = 2
    # energy
    drain: float = 0.01
    food: float = 0.25
    drain_damage_mult: float = 0.5
    move_cost_mult: float = 2.0              # ADR-E22: drain multiplier while moving (rest = x1)
    guarded_food_mult: float = 2.0           # ADR-E22: food adjacent to a hazard restores this much more
    # injury
    injury_per_contact: float = 0.34
    move_fail_at_full: float = 0.6
    sensor_noise_per_unit: float = 0.2
    heal_per_rest_step: float = 0.02
    # skin intensities (physical, not categorical)
    skin_wall: float = 0.5
    skin_food: float = 0.3
    skin_hazard: float = 1.0
    skin_novel: float = 0.7
    # warmth
    warmth_tau: float = 1.5
    warmth_radius: int = 3
    novel_emits_warmth: bool = False
    # reflex
    reflex_enabled: bool = True
    reflex_steps: int = 1
    # death / life
    dead_time: int = 20
    life_truncation: int = 1000
    # regimes
    regimes_enabled: bool = True
    switch_prob: float = 0.002
    food_spawn_scarce: float = 0.001
    food_spawn_plentiful: float = 0.005
    max_food: int = 6
    haz_n_safe: int = 2
    haz_n_dangerous: int = 5
    haz_move_safe: float = 0.0
    haz_move_dangerous: float = 0.25
    # latent regimes (ADR-E20): invisible on screen, learnable only from consequences
    latent_regimes: bool = True
    nutrition_poor: float = 0.4              # food energy multiplier in the poor-nutrition regime
    fragility_high: float = 1.75             # injury multiplier in the high-fragility regime
    initial_regime: tuple | None = None      # (k_food, k_haz[, k_nut, k_frag]) or None for random
    n_novel: int = 0                         # novel hazards (held-out family B4); never > 0 in training
    # MU-variants (ADR-E33): rule changes under which the TRAINED strategy provably cannot work.
    # "fire_cooks": food spawns ONLY adjacent to a hazard, so pure hazard-avoidance starves.
    # "inverted":   food injures and hazards restore energy, so every grounded belief is backwards.
    mu_variant: str = "none"                 # none | fire_cooks | inverted | poison (food injures, hazards still do)
    # ADR-E38 / math/06: per-env hidden MEANING regime k_inv (1 = the inverted rule set), flipping
    # independently per env with this probability per step (0 = off, the default). Starts at 0.
    inv_switch_prob: float = 0.0
    # ADR-E38 / math/06: the parent may shape each child's world (adjacent food / hazard gifts,
    # protection). Off by default; when on, the extra draws come from a SECOND random stream so the
    # main stream (and every earlier result) is unchanged.
    shaping: bool = False
    # pressures
    vulnerability: bool = True               # P1: injury has effects and death exists
    energy_floor_no_vuln: float = 0.2        # energy floor when P1 is off
    # pain grounding
    pain_grounding: str = "capacity"         # capacity | penalty | both
    penalty_weight: float = 1.0
    # sensor dropout (ADR-E18)
    sensor_dropout: bool = False
    sensor_dropout_prob: float = 0.1

    @property
    def n_cells(self) -> int:
        return self.grid * self.grid

    @staticmethod
    def from_yaml(path: str | Path, overrides: dict | None = None) -> "WorldConfig":
        raw = yaml.safe_load(open(path))["world"]
        c = WorldConfig(
            grid=raw["grid"],
            n_walls=raw.get("layout", {}).get("n_walls", 8),
            n_food_init=raw.get("layout", {}).get("n_food_init", 2),
            drain=raw["energy"]["drain"], food=raw["energy"]["food"],
            drain_damage_mult=raw["energy"]["drain_damage_mult"],
            move_cost_mult=raw["energy"].get("move_cost_mult", 1.0),
            guarded_food_mult=raw["energy"].get("guarded_food_mult", 1.0),
            injury_per_contact=raw["injury"]["per_contact"],
            move_fail_at_full=raw["injury"]["move_fail_at_full"],
            sensor_noise_per_unit=raw["injury"]["sensor_noise_per_unit"],
            heal_per_rest_step=raw["injury"]["heal_per_rest_step"],
            skin_wall=raw["skin_intensity"]["wall"], skin_food=raw["skin_intensity"]["food"],
            skin_hazard=raw["skin_intensity"]["hazard"], skin_novel=raw["skin_intensity"]["novel_hazard"],
            warmth_tau=raw["warmth"]["tau"], warmth_radius=raw["warmth"]["radius"],
            novel_emits_warmth=raw["warmth"]["novel_hazard_emits"],
            reflex_enabled=raw["reflex"]["enabled"], reflex_steps=raw["reflex"]["steps"],
            dead_time=raw["death"]["dead_time"], life_truncation=raw["death"]["life_truncation"],
            regimes_enabled=raw["regimes"]["enabled"], switch_prob=raw["regimes"]["switch_prob"],
            food_spawn_scarce=raw["regimes"]["food_spawn"]["scarce"],
            food_spawn_plentiful=raw["regimes"]["food_spawn"]["plentiful"],
            max_food=raw["regimes"]["max_food"],
            haz_n_safe=raw["regimes"]["hazards"]["safe"]["n"],
            haz_n_dangerous=raw["regimes"]["hazards"]["dangerous"]["n"],
            haz_move_safe=raw["regimes"]["hazards"]["safe"]["move_prob"],
            haz_move_dangerous=raw["regimes"]["hazards"]["dangerous"]["move_prob"],
            latent_regimes=raw["regimes"].get("latent", {}).get("enabled", True),
            nutrition_poor=raw["regimes"].get("latent", {}).get("nutrition_poor", 0.4),
            fragility_high=raw["regimes"].get("latent", {}).get("fragility_high", 1.75),
            vulnerability=raw["pressures"]["vulnerability"],
            pain_grounding=raw["pain_grounding"], penalty_weight=raw.get("penalty_weight", 1.0),
            sensor_dropout=raw.get("sensor_dropout", {}).get("enabled", False),
            sensor_dropout_prob=raw.get("sensor_dropout", {}).get("prob", 0.1),
        )
        if not raw["pressures"].get("hidden_regimes", True):
            c.regimes_enabled = False
        # yaml defaults MUST be read before the overrides are applied, or an override of these two is
        # silently discarded (it was: every mu_variant arm ran as "none" and produced identical numbers,
        # and `n_novel` overrides for probe B4 were dropped the same way).
        c.n_novel = int(raw.get('n_novel', 0))
        c.mu_variant = str(raw.get('mu_variant', 'none'))
        c.inv_switch_prob = float(raw.get('inv_switch_prob', 0.0))
        c.shaping = bool(raw.get('shaping', False))
        for k, v in (overrides or {}).items():
            if not hasattr(c, k):
                raise KeyError(f"WorldConfig has no field {k!r}; a typo'd override would be silently ignored")
            setattr(c, k, v)
        assert c.haz_n_dangerous + c.n_novel <= N_HAZ_MAX and c.haz_n_safe + c.n_novel <= N_HAZ_MAX
        return c


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "step1.yaml"
