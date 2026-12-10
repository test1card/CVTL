import Lean

/-!
Optional common temperature calibration in BayesV2Model, model.py blob
0675b2b51106c40609d8e3711d2b8941dece69f9. The extra coordinate exists at
dimension base+1 (lines 345–372). The adapter constructs base only
(adapter.py:648–665). Parameters here are physical theta coordinates. Finite
theta and the bound on the first 2*k+4 entries are checked before using the
sensor offsets (604–625). The optional ln_eta bound is on a separate coordinate.

On an admissible input, _simulate_core assigns individual+common to each sensed
node and conditionally copies node 1 to the heater. For the fixed sensor list,
initialSensor selects the final offset assignment for each node (including that
copy), or none for an unassigned node. preprocess includes the floor and clip. With the other
parameters fixed, the solver uses those initial values (625–656). The observation
projection below matches interpolation followed by addition of the same offsets
(_predict, 720–731). Experiments may differ in forcing, schedules and sensors.

This is an exact-arithmetic factorization of the data model. Floating-point
evaluation, the parameter prior and external calibration measurements are separate.
-/
namespace CVTL.Identifiability.OffsetGauge

open Lean.Grind

variable {F Sensor Other : Type} [Field F]

structure Parameter (F Sensor Other : Type) where
  other : Other
  individual : Sensor → F
  common : F

def effective (p : Parameter F Sensor Other) (sensor : Sensor) : F :=
  p.individual sensor + p.common

def shift (p : Parameter F Sensor Other) (s : F) : Parameter F Sensor Other :=
  ⟨p.other, fun i => p.individual i + s, p.common - s⟩

theorem effectiveShift (p : Parameter F Sensor Other) (s : F) :
    effective (shift p s) = effective p := by
  funext sensor
  unfold effective shift
  grind

theorem distinctShift (p : Parameter F Sensor Other) {s : F} (nonzero : s ≠ 0) :
    shift p s ≠ p := by
  intro same
  have common := congrArg Parameter.common same
  change p.common - s = p.common at common
  grind

/-- Precisely characterize equal offset sums when every other coordinate agrees.
    This does not assume the observations identify those sums. -/
theorem sameSumsIffShift (p q : Parameter F Sensor Other) :
    p.other = q.other ∧ effective p = effective q ↔ ∃ s, shift p s = q := by
  constructor
  · intro ⟨others, sums⟩
    refine ⟨p.common - q.common, ?_⟩
    have each : (fun i => p.individual i + (p.common - q.common)) = q.individual := by
      funext i
      have h := congrFun sums i
      unfold effective at h
      grind
    cases p; cases q
    simp_all [shift]
    grind
  · rintro ⟨s, rfl⟩
    exact ⟨rfl, (effectiveShift p s).symm⟩

/-- Each reading selects a sensor, so experiments can use different subsets and
    times. Reference temperatures, forcing and interpolation are fixed per design. -/
structure Experiment (F Sensor Other Node Run Reading : Type) where
  initialSensor : Node → Option Sensor
  initialK : Node → F
  preprocess : Node → F → F
  solve : Other → (Node → F) → Run
  sample : Run → Reading → F
  sensor : Reading → Sensor
  runAccepted : Run → Prop

variable {Node Run Reading Design : Type}

def initialValues (e : Experiment F Sensor Other Node Run Reading) (p : Parameter F Sensor Other)
    (node : Node) : F :=
  let offset := (e.initialSensor node).elim 0 (effective p)
  e.preprocess node (e.initialK node - offset)

theorem initialValuesShift (e : Experiment F Sensor Other Node Run Reading)
    (p : Parameter F Sensor Other) (s : F) : initialValues e (shift p s) = initialValues e p := by
  funext node
  unfold initialValues
  rw [effectiveShift]

def trajectory (e : Experiment F Sensor Other Node Run Reading) (p : Parameter F Sensor Other) : Run :=
  e.solve p.other (initialValues e p)

def predicted (e : Experiment F Sensor Other Node Run Reading) (p : Parameter F Sensor Other) (reading : Reading) : F :=
  e.sample (trajectory e p) reading + effective p (e.sensor reading)

theorem trajectoryShift (e : Experiment F Sensor Other Node Run Reading) (p : Parameter F Sensor Other) (s : F) :
    trajectory e (shift p s) = trajectory e p := by
  unfold trajectory
  rw [initialValuesShift]
  rfl

theorem predictedShift (e : Experiment F Sensor Other Node Run Reading) (p : Parameter F Sensor Other) (s : F) :
    predicted e (shift p s) = predicted e p := by
  funext reading
  unfold predicted
  rw [trajectoryShift, effectiveShift]

variable (design : Design → Experiment F Sensor Other Node Run Reading)

/-- The clipping/finite-range checks for the other physical coordinates and the
    optional noise scale belong to permitted. The exact scalars in the offset
    group represent finite offsets; this statement does not assert f64 closure. -/
def Admissible (permitted : Other → Prop) (p : Parameter F Sensor Other) : Prop :=
  permitted p.other ∧ ∀ d, (design d).runAccepted (trajectory (design d) p)

theorem admissibleShift (permitted : Other → Prop) (p : Parameter F Sensor Other) (s : F) :
    Admissible design permitted (shift p s) ↔ Admissible design permitted p := by
  unfold Admissible
  simp only [trajectoryShift]
  rfl

/-- kernel may encode a joint probability law across all readings and experiments,
    including temporally/cross-channel correlated noise and masks. It can use the
    unchanged nuisance parameters (e.g. ln_eta). The experiment index need not
    be finite, and no independence assumption is used. -/
def observationLaw {Law : Type} (kernel : Other → (Design → Reading → F) → Law)
    (p : Parameter F Sensor Other) : Law :=
  kernel p.other (fun d => predicted (design d) p)

theorem jointLawShift {Law : Type} (kernel : Other → (Design → Reading → F) → Law)
    (p : Parameter F Sensor Other) (s : F) :
    observationLaw design kernel (shift p s) = observationLaw design kernel p := by
  unfold observationLaw
  simp only [predictedShift]
  rfl

/-- From any admissible physical vector and any nonzero admissible exact shift
    comes a distinct physical vector with the same entire joint observation law. -/
theorem nonidentifiable {Law : Type} (kernel : Other → (Design → Reading → F) → Law)
    (permitted : Other → Prop) {p : Parameter F Sensor Other} (admitted : Admissible design permitted p)
    {s : F} (nonzero : s ≠ 0) :
    ∃ q, Admissible design permitted q ∧ q ≠ p ∧
      observationLaw design kernel q = observationLaw design kernel p :=
  ⟨shift p s, (admissibleShift design permitted p s).2 admitted,
    distinctShift p nonzero, jointLawShift design kernel p s⟩

end CVTL.Identifiability.OffsetGauge
