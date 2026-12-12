"""OED2: Adaptive Bayesian experimental design and speed-accuracy benchmark for CVTL."""

from .contracts import (
    AssemblyPriorSpec,
    BeliefSnapshot,
    BenchmarkOutcome,
    BenchmarkScenario,
    ControlAction,
    ControllerProtocol,
    InputEvent,
    ObservationLedger,
    PlantActuatorStatus,
    PlantConfig,
    PlantState,
    StoppingDecision,
    TruthReference,
    WindowDecision,
)
from .physics import B2A_NAT17_MID_T_GRID_K, DEFAULT_T_GRID_K, validate_t_grid_k

__all__ = [
    "B2A_NAT17_MID_T_GRID_K",
    "DEFAULT_T_GRID_K",
    "AssemblyPriorSpec",
    "BeliefSnapshot",
    "BenchmarkOutcome",
    "BenchmarkScenario",
    "ControlAction",
    "ControllerProtocol",
    "InputEvent",
    "ObservationLedger",
    "PlantActuatorStatus",
    "PlantConfig",
    "PlantState",
    "StoppingDecision",
    "TruthReference",
    "WindowDecision",
    "validate_t_grid_k",
]
