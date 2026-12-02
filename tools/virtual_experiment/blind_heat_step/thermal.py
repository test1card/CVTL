"""Known test-only enthalpies for the two thermal nodes."""

import csv
from pathlib import Path

import numpy as np


MASS_KG = (2.0, 1.0)
SAMPLE_S = 0.4
TEMPERATURE_RESOLUTION_K = 0.001
OBSERVATION_FIELDS = ("time_s", "stage1_k", "stage2_k")


class Enthalpy:
    def __init__(self, catalog: Path):
        with catalog.open(newline="") as file:
            row = next(
                row for row in csv.reader(file) if row[:2] == ["ofhc_rrr100", "cp"]
            )
        lower, upper = map(float, row[2:4])
        self.grid_k = np.linspace(lower, upper, 14801)
        coefficients = np.array(row[5:], dtype=float)
        self.capacity_j_kg_k = 10 ** np.polynomial.polynomial.polyval(
            np.log10(self.grid_k), coefficients
        )
        energy_increments = (
            np.diff(self.grid_k) * (self.capacity_j_kg_k[:-1] + self.capacity_j_kg_k[1:]) / 2
        )
        self.specific_energy_j_kg = np.r_[0.0, np.cumsum(energy_increments)]

    @staticmethod
    def _interpolate(value, coordinates, result):
        value = np.asarray(value)
        if (not np.isfinite(value).all() or np.any(value < coordinates[0])
                or np.any(value > coordinates[-1])):
            raise ValueError("Значение вне области энтальпии OFHC")
        return np.interp(value, coordinates, result)

    def energy(self, stage, temperature_k):
        return MASS_KG[stage] * self._interpolate(
            temperature_k, self.grid_k, self.specific_energy_j_kg
        )

    def temperature(self, stage, energy_j):
        return self._interpolate(
            energy_j, MASS_KG[stage] * self.specific_energy_j_kg, self.grid_k
        )

    def capacity(self, stage, temperature_k):
        return MASS_KG[stage] * self._interpolate(
            temperature_k, self.grid_k, self.capacity_j_kg_k
        )
