import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Tactic.Ring

/-! Exact real rate equations for the four object enthalpies. The three
cumulative energy ledgers are passive. The shared solution relation fixes the
initial state and boundary design; uniqueness on its admitted time domain is
explicit. Fluxes may vary with time and experimental design. -/
namespace CVTL.Identifiability.TargetGauges

open MeasureTheory

structure Four where
  heater : ℝ
  hot : ℝ
  mid : ℝ
  tail : ℝ

structure Rates where
  power : ℝ
  wire : ℝ
  heaterHot : ℝ
  hotMid : ℝ
  midTail : ℝ
  bgHot : ℝ
  bgMid : ℝ
  bgTail : ℝ
  b0 : ℝ
  contact : ℝ

def thermal (tee : Bool) (r : Rates) : Four :=
  ⟨r.power + r.wire - r.heaterHot, r.heaterHot + r.bgHot - r.hotMid,
   r.hotMid + r.bgMid - r.midTail + (if tee then r.b0 - r.contact else 0),
   r.midTail + r.bgTail + (if tee then 0 else r.b0 - r.contact)⟩

def background (r : Rates) : ℝ := r.bgHot + r.bgMid + r.bgTail + r.wire + r.b0

/-- Contact and B0 shift together; an additional wire increment can compensate
a heater-power decrement. bgHot includes the cold-lead term if present and
must stay fixed, as it does when cold-lead loss is disabled for a wire shift. -/
def shift (c w : ℝ) (r : Rates) : Rates :=
  { r with power := r.power - w, wire := r.wire + w, contact := r.contact + c, b0 := r.b0 + c }

theorem thermalShift (tee : Bool) (c w : ℝ) (r : Rates) :
    thermal tee (shift c w r) = thermal tee r := by
  cases tee <;> simp [thermal, shift]

/-- Exact composite rule for a constant integrand, once oriented panel widths
sum to the endpoint difference. Literal stored weights may have sum other than
one; that sum then multiplies the effective gain. -/
theorem constantPanels {n k : ℕ} (width : Fin n → ℝ) (weight : Fin k → ℝ)
    (g length : ℝ) (cover : ∑ i, width i = length) :
    (∑ i, width i * ∑ j, (g * weight j)) = length * (g * ∑ j, weight j) := by
  rw [← Finset.mul_sum, ← Finset.sum_mul, cover]

/-- For constant conductance on the interior, panel widths telescope. The gain
includes the sum of quadrature weights (one for normalized ideal weights).
With boundary values in the interior, the same formula holds for differences
when a contact temperature is outside and its unchanged tail cancels. -/
theorem constantContactMove (gain contact t₂ t₂' : ℝ) :
    gain * (contact - t₂') = gain * (contact - t₂) + (-gain * (t₂' - t₂)) := by ring

/-- At fixed intercept temperatures and common wire conductance the increment
does not depend on the evolving heater temperature. Temperatures here already
include the smooth lower-bound transform. -/
theorem wireMove (g heater intercept intercept' : ℝ) :
    g * (intercept' - heater) = g * (intercept - heater) + g * (intercept' - intercept) := by ring

theorem powerCompensation {P : ℝ} (nonzero : P ≠ 0) (scale w : ℝ) :
    P * (scale - w / P) = P * scale - w := by
  field_simp [nonzero]

/-- The contact-temperature primitive is shared by the two parameter points.
In the interior it is gain times contact temperature. An unchanged tail
contribution can be included in this primitive as well. -/
def contactRates (other : Rates) (primitive gain t₂ b₀ : ℝ) : Rates :=
  { other with contact := primitive - gain * t₂, b0 := b₀ }

theorem contactRealization (other : Rates) (primitive gain t₂ t₂' b₀ : ℝ) :
    contactRates other primitive gain t₂' (b₀ - gain * (t₂' - t₂)) =
      shift (-gain * (t₂' - t₂)) 0 (contactRates other primitive gain t₂ b₀) := by
  simp [contactRates, shift]
  constructor <;> ring

def wireRates (other : Rates) (g heater intercept P scale : ℝ) : Rates :=
  { other with power := P * scale, wire := g * (intercept - heater) }

theorem wireRealization (other : Rates) (g heater intercept intercept' scale : ℝ)
    {P : ℝ} (nonzero : P ≠ 0) :
    wireRates other g heater intercept' P (scale - g * (intercept' - intercept) / P) =
      shift 0 (g * (intercept' - intercept)) (wireRates other g heater intercept P scale) := by
  simp [wireRates, shift, powerCompensation nonzero, wireMove g heater intercept intercept']

/-- Production fits an unconstrained power fraction f and applies
h log(1 + exp((1+f)/h)), h=0.02. Every positive compensated scale is attainable. -/
theorem powerScaleAttainable (h scale : ℝ) (hh : 0 < h) (hs : 0 < scale) :
    ∃ f : ℝ, h * Real.log (1 + Real.exp ((1 + f) / h)) = scale := by
  have hp : 0 < Real.exp (scale / h) - 1 :=
    sub_pos.mpr (Real.one_lt_exp_iff.mpr (div_pos hs hh))
  refine ⟨h * Real.log (Real.exp (scale / h) - 1) - 1, ?_⟩
  have inside : (1 + (h * Real.log (Real.exp (scale / h) - 1) - 1)) / h =
      Real.log (Real.exp (scale / h) - 1) := by field_simp; ring
  rw [inside, Real.exp_log hp]
  rw [show 1 + (Real.exp (scale / h) - 1) = Real.exp (scale / h) by ring, Real.log_exp]
  field_simp

abbrev Trajectory := ℝ → Four
abbrev Field := ℝ → Four → Four
abbrev Flux := ℝ → Four → Rates

theorem sameTrajectory (tee : Bool) (flux : Flux) (c w : ℝ)
    (solution : Field → Trajectory → Prop)
    (unique : ∀ F u v, solution F u → solution F v → u = v)
    {u v : Trajectory}
    (hu : solution (fun t x => thermal tee (flux t x)) u)
    (hv : solution (fun t x => thermal tee (shift c w (flux t x))) v) : u = v := by
  apply unique _ _ _ hu
  simpa only [thermalShift] using hv

/-- A fixed (possibly dependent) noise source, sampling and masks are shared
across designs. This gives a probability law when the observation is measurable. -/
theorem observationLaw {D Ω Y : Type*} [MeasurableSpace Ω] [MeasurableSpace Y]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {u v : D → Trajectory} (same : ∀ d, u d = v d)
    (observe : (D → Trajectory) → Ω → Y) (hm : Measurable (observe u)) :
    Measurable (observe v) ∧ Measure.map (observe u) μ = Measure.map (observe v) μ := by
  obtain rfl := funext same
  exact ⟨hm, rfl⟩

/-- The window integral equals the endpoint difference of a cumulative
energy ledger initialized at any origin. This matches the subtraction of saved
ledger values before division by the window duration. -/
theorem ledgerDifference (rate : ℝ → ℝ) (origin a b : ℝ)
    (h₁ : IntervalIntegrable rate volume origin a)
    (h₂ : IntervalIntegrable rate volume a b) :
    (∫ t in origin..b, rate t) - (∫ t in origin..a, rate t) = ∫ t in a..b, rate t := by
  rw [← intervalIntegral.integral_add_adjacent_intervals h₁ h₂]
  ring

noncomputable def targets (r : ℝ → Rates) (a b : ℝ) : ℝ × ℝ :=
  let qc := (∫ t in a..b, (r t).contact) / (b - a)
  let bg := (∫ t in a..b, background (r t)) / (b - a)
  (qc, qc - bg)

/-- Given the common thermal trajectory, every positive-duration window has
these shifts in the two published quantities. The assumptions are integrability
of the original rates on just this window. -/
theorem targetShift (r : ℝ → Rates) (c w : ℝ) {a b : ℝ} (h : a < b)
    (hc : IntervalIntegrable (fun t => (r t).contact) volume a b)
    (hb : IntervalIntegrable (fun t => background (r t)) volume a b) :
    targets (fun t => shift c w (r t)) a b =
      ((targets r a b).1 + c, (targets r a b).2 - w) := by
  have bg (t : ℝ) : background (shift c w (r t)) = background (r t) + (c + w) := by
    simp only [background, shift]
    ring
  have cq (t : ℝ) : (shift c w (r t)).contact = (r t).contact + c := rfl
  simp only [targets, bg, cq]
  rw [intervalIntegral.integral_add hc intervalIntegrable_const,
    intervalIntegral.integral_add hb intervalIntegrable_const]
  simp only [intervalIntegral.integral_const, smul_eq_mul]
  have hn := ne_of_gt (sub_pos.mpr h)
  apply Prod.ext <;> dsimp <;> field_simp [hn]
  all_goals ring

/-- A nonzero realizable shift changes a published window target despite
equality of the joint observation law on every retained design. The realization
premise is pointwise equality of *rates*, before solving or observing. -/
theorem targetLawCounterexample {D Ω Y : Type*} [MeasurableSpace Ω] [MeasurableSpace Y]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (tee : D → Bool) (f g : D → Flux)
    {c w : ℝ} (nonzero : c ≠ 0 ∨ w ≠ 0)
    (realized : ∀ d t x, g d t x = shift c w (f d t x))
    (solution : D → Field → Trajectory → Prop)
    (unique : ∀ d F u v, solution d F u → solution d F v → u = v)
    (u v : D → Trajectory)
    (hu : ∀ d, solution d (fun t x => thermal (tee d) (f d t x)) (u d))
    (hv : ∀ d, solution d (fun t x => thermal (tee d) (g d t x)) (v d))
    (observe : (D → Trajectory) → Ω → Y) (hm : Measurable (observe u))
    (d : D) {a b : ℝ} (h : a < b)
    (hc : IntervalIntegrable (fun t => (f d t (u d t)).contact) volume a b)
    (hb : IntervalIntegrable (fun t => background (f d t (u d t))) volume a b) :
    Measurable (observe v) ∧ Measure.map (observe u) μ = Measure.map (observe v) μ ∧
      targets (fun t => g d t (v d t)) a b ≠ targets (fun t => f d t (u d t)) a b := by
  have same (i : D) : u i = v i :=
    sameTrajectory (tee i) (f i) c w (solution i) (unique i) (hu i)
      (by simpa only [realized] using hv i)
  obtain ⟨hm', law⟩ := observationLaw μ same observe hm
  refine ⟨hm', law, ?_⟩
  simp only [← same d, realized]
  rw [targetShift _ c w h hc hb]
  intro eq
  rcases nonzero with nc | nw
  · have := congrArg Prod.fst eq
    exact nc (by simpa using this)
  · have := congrArg Prod.snd eq
    exact nw (by simpa using this)

end CVTL.Identifiability.TargetGauges
