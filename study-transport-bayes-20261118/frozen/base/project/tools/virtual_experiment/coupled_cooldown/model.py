"""Thermal properties and signed flows for the test-only cooldown model."""

import csv
import math

import numpy as np


STEFAN_BOLTZMANN = 5.670374419e-8
FIXTURE_MASS_KG = 0.30
VTN_MASS_KG = 10.0
CONTACT_REFERENCE_K = 293.0
CONTACT_REFERENCE_FORCE_N = 2500.0
CONTACT_REFERENCE_RESISTANCE_K_W = 2.70
BRIDGE_REFERENCE_CONDUCTANCE_W_K = 0.006

# D (µm) and S (µm/N), copied from the documented A1 Cu/SS304 model.
# Subtracting D(293 K) below shifts the mounting reference from 300 to 293 K.
JOINT = np.array([
    [4.2, 5.254415, .017191026], [20, 5.228072, .017199780],
    [40, 5.227474, .017105011], [57, 5.257010, .016945448],
    [77, 5.019092, .016957586], [100, 4.475484, .017013720],
    [150, 3.200264, .017239027], [200, 2.202812, .017542299],
    [250, 1.180121, .017891294], [293, .164704, .018246737],
    [300, 0, .018265828],
])


def _integral(grid, values):
    return np.r_[0.0, np.cumsum(np.diff(grid) * (values[:-1] + values[1:]) / 2)]


class HeatDomainError(ValueError):
    """A thermal state is outside the material or contact model."""


def _interpolate(value, points, values):
    value = np.asarray(value)
    if (not np.isfinite(value).all() or np.any(value < points[0])
            or np.any(value > points[-1])):
        raise HeatDomainError("Значение вне диапазона модели материала")
    return np.interp(value, points, values)


class Copper:
    def __init__(self, catalog):
        with catalog.open(newline="") as file:
            rows = {row[1]: row for row in csv.reader(file) if row[0] == "ofhc_rrr100"}
        lower = max(float(rows[name][2]) for name in ("cp", "k"))
        upper = min(float(rows[name][3]) for name in ("cp", "k"))
        self.grid_k = np.linspace(lower, upper, 29601)
        temperature = self.grid_k
        self.heat_capacity = 10**np.polynomial.polynomial.polyval(
            np.log10(temperature), np.array(rows["cp"][5:], dtype=float)
        )
        a, b, c, d, e, f, g, h, i = map(float, rows["k"][5:])
        root = np.sqrt(temperature)
        self.conductivity = 10**(
            (a + c*root + e*temperature + g*temperature*root + i*temperature**2)
            / (1 + b*root + d*temperature + f*temperature*root + h*temperature**2)
        )
        self.enthalpy = _integral(temperature, self.heat_capacity)
        self.conductivity_integral = _integral(temperature, self.conductivity)
        self.contact_reference_conductivity = np.interp(
            CONTACT_REFERENCE_K, temperature, self.conductivity
        )
        self.contact_reference_contraction, self.contact_reference_compliance = [
            np.interp(CONTACT_REFERENCE_K, JOINT[:, 0], JOINT[:, index]) for index in (1, 2)
        ]

    def specific_enthalpy(self, temperature_k):
        return _interpolate(temperature_k, self.grid_k, self.enthalpy)

    def temperature(self, specific_j_kg):
        return _interpolate(specific_j_kg, self.enthalpy, self.grid_k)

    def specific_heat_capacity(self, temperature_k):
        return _interpolate(temperature_k, self.grid_k, self.heat_capacity)

    def contact(self, stage2_k, fixture_k):
        joint_k = (stage2_k + fixture_k) / 2
        if not JOINT[0, 0] <= joint_k <= JOINT[-1, 0]:
            raise HeatDomainError("Температура стыка вне диапазона модели")
        contraction = np.interp(joint_k, JOINT[:, 0], JOINT[:, 1])
        compliance = np.interp(joint_k, JOINT[:, 0], JOINT[:, 2])
        force_n = (CONTACT_REFERENCE_FORCE_N*self.contact_reference_compliance
                   - (contraction-self.contact_reference_contraction)) / compliance
        if not force_n > 0:
            raise HeatDomainError("Потерян прижим синтетического стыка")
        factor = (
            np.interp(joint_k, self.grid_k, self.conductivity)
            / self.contact_reference_conductivity
            * math.sqrt(force_n / CONTACT_REFERENCE_FORCE_N)
        )
        resistance_k_w = CONTACT_REFERENCE_RESISTANCE_K_W / factor
        return force_n, resistance_k_w, (fixture_k-stage2_k) / resistance_k_w

    def bridge(self, vtn_k, fixture_k):
        integrals = _interpolate(
            [vtn_k, fixture_k], self.grid_k, self.conductivity_integral
        )
        return (BRIDGE_REFERENCE_CONDUCTANCE_W_K / self.conductivity[-1]
                * (integrals[0]-integrals[1]))


def cold_storage_weight(temperature_k):
    """Dimensionless shape of the test-only excess stage2 heat capacity."""
    return (temperature_k / (temperature_k + 4.2)) / (1 + (temperature_k / 25.)**6)


class ColdStorage:
    """Stage2 specific enthalpy with an effective, temperature-dependent excess."""

    def __init__(self, copper, mass_kg, amplitude_j_k):
        if (not np.isfinite(amplitude_j_k) or amplitude_j_k <= 0
                or not np.isfinite(mass_kg) or mass_kg <= 0):
            raise ValueError("Неположительная или недопустимая поправка энтальпии stage2")
        self.grid_k = copper.grid_k
        extra_cp = amplitude_j_k / mass_kg * cold_storage_weight(self.grid_k)
        self.heat_capacity = copper.heat_capacity + extra_cp
        self.enthalpy = copper.enthalpy + _integral(self.grid_k, extra_cp)

    def specific_enthalpy(self, temperature_k):
        return _interpolate(temperature_k, self.grid_k, self.enthalpy)

    def temperature(self, specific_j_kg):
        return _interpolate(specific_j_kg, self.enthalpy, self.grid_k)

    def specific_heat_capacity(self, temperature_k):
        return _interpolate(temperature_k, self.grid_k, self.heat_capacity)


def radiation(temperature_k, area_m2):
    return STEFAN_BOLTZMANN * area_m2 * (300.0**4-temperature_k**4)


def cold_balance(cooling_w, contact_w, heater_w, cold_radiation_w):
    return contact_w+cold_radiation_w-cooling_w, heater_w-contact_w
