"""Physical generators and observation variants for the post-N1 design."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from tools.virtual_experiment.vtn_campaign import laws, rate_rescue
from tools.virtual_experiment.vtn_v3 import dynamics
from model import STEFAN_BOLTZMANN


pilot = dynamics.pilot
HORIZON_S = 36 * 3600
CONTACT_FACTORS = {"contact_low": .5, "contact_high": 2.}
STRUCTURES = ("nominal", *CONTACT_FACTORS, "cadd_high", "interstage", "warm_30")
OBSERVATIONS = ("O0", "ideal", "temperature_quarter", "timing_improved", "electrical_quarter")


class ColdContact(pilot.EqualContacts):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def contact(self, stage2_k, fixture_k):
        preload, resistance, flow = super().contact(stage2_k, fixture_k)
        fraction = min(1., max(0., ((stage2_k + fixture_k) / 2 - 20.) / 20.))
        multiplier = self.factor + (1. - self.factor) * fraction**2 * (3. - 2.*fraction)
        return preload, resistance / multiplier, flow * multiplier


@lru_cache(maxsize=2)
def _cold_contact(factor):
    return ColdContact(factor)


class PostForwardModel(dynamics.ForwardModel):
    def __init__(self, calibration, scenario, law):
        model_id = scenario.get("model", "M0")
        structure = scenario.get("structure", "nominal")
        if model_id not in ("M0", "M1") or structure not in STRUCTURES:
            raise ValueError(f"Unknown post-N1 generator {model_id}/{structure}")
        self.generator_id = model_id
        self.structure_id = structure
        self.alpha, tau = (.1, 10.) if model_id == "M1" else (0., 0.)
        self.storage_scale = 1.2 if structure == "cadd_high" else 1.
        self.warm_secant_lower_w = 30. if structure == "warm_30" else 40.
        cooling = pilot.WarmMap(pilot.CoupledMap(), lower=30.) if structure == "warm_30" else None
        super().__init__(calibration, scenario, law, hidden=(self.alpha, tau),
                         storage=self.storage_scale, cooling=cooling)
        if structure in CONTACT_FACTORS:
            self.copper = _cold_contact(CONTACT_FACTORS[structure])
        self.interstage_area_m2 = .010 if structure == "interstage" else 0.
        if self.interstage_area_m2:
            self.flow_keys = (*self.flow_keys, "interstage_radiation_energy_j")

    def powers(self, state, heater, port):
        result = super().powers(state, heater, port)
        if self.interstage_area_m2:
            t1 = np.interp(state[0], self.enthalpies[0], self.grid)
            t2 = np.interp(state[1], self.enthalpies[1], self.grid)
            transfer = STEFAN_BOLTZMANN * self.interstage_area_m2 * (t1**4 - t2**4)
            result[0] -= transfer
            result[1] += transfer
            return np.r_[result, transfer]
        return result

    def net_energy(self, integrals, heater_energy):
        if self.interstage_area_m2:
            energy = super().net_energy(integrals[:-1], heater_energy)
            energy[0] -= integrals[-1]
            energy[1] += integrals[-1]
            return energy
        return super().net_energy(integrals, heater_energy)

    def metadata(self, calibration, scenario):
        resolved = super().metadata(calibration, scenario)
        resolved["stage2_extra_capacity_j_k"] *= self.storage_scale
        return dict(resolved, generator_id=self.generator_id, structure_id=self.structure_id,
                    hidden_storage_fraction=self.alpha, hidden_time_constant_s=self.tau if self.hidden else None,
                    Cadd_factor=self.storage_scale, interstage_area_m2=self.interstage_area_m2,
                    warm_secant_lower_w=self.warm_secant_lower_w,
                    contact_cold_factor=CONTACT_FACTORS.get(self.structure_id, 1.))


@dataclass(frozen=True)
class ObservationModel:
    name: str

    def __post_init__(self):
        if self.name not in OBSERVATIONS:
            raise ValueError(f"Unknown post-N1 observation profile {self.name}")

    @property
    def apertures(self):
        return (0., 0.) if self.name == "ideal" else (pilot.APERTURE_S, pilot.IV_APERTURE_S)

    def frame(self, seed, horizon_s):
        obs, temperature, electrical, missing = dynamics.observation_frame(seed, horizon_s)
        if self.name == "ideal":
            obs["temperature_delivery_s"] = obs["time_s"].copy()
            obs["iv_delivery_s"] = obs["time_s"].copy()
            temperature.fill(0.)
            electrical.fill(1.)
            missing.fill(False)
        elif self.name == "temperature_quarter":
            temperature *= .25
        elif self.name == "electrical_quarter":
            electrical = 1. + .25*(electrical - 1.)
        elif self.name == "timing_improved":
            long_delay = (obs["sample_id"] + 1) % 20 == 0
            obs["temperature_delivery_s"] = obs["time_s"] + np.where(long_delay, .100, .050)
        return obs, temperature, electrical, missing

    def fill(self, obs, temperature, electrical, missing, solution, model, heater, indices):
        if self.name != "ideal":
            pilot.fill_observations(obs, temperature, electrical, missing, solution, model, heater, indices)
            return
        # At the tick boundary the instantaneous IV pair belongs to the interval
        # that just ended, before the controller computes its new command.
        states = solution(obs["time_s"][indices])[:len(model.nodes)]
        temperatures = pilot.temperature_samples(model, states)
        resistance = np.interp(temperatures[:, 2], [4., 300.], [8., 10.])
        values = (*temperatures[:, :3].T, np.sqrt(heater*resistance), np.sqrt(heater/resistance))
        for key, value in zip(dynamics.OBS_CHANNELS, values, strict=True):
            obs[key][indices] = value

    def metadata(self):
        info = {"id": self.name, "estimator_observation_budget": "O0"}
        if self.name == "ideal":
            info.update(diagnostic_ideal=True, temperature_aperture_s=0., electrical_aperture_s=0.,
                        temperature_delays_s=[0., 0.], electrical_delay_s=0., long_delay_period=None,
                        missing_period=None, missing_scope="none", common_offset_std_k=0.,
                        channel_offset_std_k=0., temperature_noise_std_k=0., drift_range_k=[0., 0.],
                        electrical_bias_range=[0., 0.], electrical_noise_std=0.,
                        relative_sync_residual_s=0., iv_at_command_boundary="left_limit")
        elif self.name == "temperature_quarter":
            info.update(common_offset_std_k=.005/4, channel_offset_std_k=.009/4,
                        temperature_noise_std_k=.002/4, drift_range_k=[-.005/4, .005/4])
        elif self.name == "electrical_quarter":
            info.update(electrical_bias_range=[-.0025/4, .0025/4], electrical_noise_std=.0005/4)
        elif self.name == "timing_improved":
            info.update(temperature_delays_s=[.050, .100], relative_sync_residual_s=0.)
        return info


def resolve_law(row, *, refined=False):
    if isinstance(row, dynamics.Law):
        return row
    if row["law_id"] in rate_rescue.CONTROLLERS:
        return rate_rescue.resolve_law(row, refined=refined)
    return laws.resolve_law(row, table_refinements=1 + int(refined))


def simulate(calibration, scenario, law, seed, *, horizon_s=HORIZON_S, refined=False, replay=None,
             stop_at_plateau=True):
    profile = ObservationModel(scenario.get("observation", "O0"))
    numerical_settings = (.5, 1e-9, 1e-11) if refined else (1., 1e-8, 1e-10)
    return dynamics.simulate(
        calibration, scenario, resolve_law(law, refined=refined), seed,
        horizon_s=horizon_s, refined=refined, replay=replay, model_factory=PostForwardModel,
        observation_model=profile, stop_at_plateau=stop_at_plateau,
        max_horizon_s=HORIZON_S, numerical_settings=numerical_settings,
    )
