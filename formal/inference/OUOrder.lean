import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Scalar white + Ornstein–Uhlenbeck innovations in sciml/observation.py.
The first retained observation uses the stationary prior. A masked row leaves
the state and previous retained time unchanged. The transition below starts
after a retained observation and uses the next retained time in row order.
-/

namespace CVTL.Inference.OUOrder

/-- Scalar decay in the supplied row order. Times and the positive correlation time
share the same units. -/
noncomputable def rowDecay (τ a b : ℝ) : ℝ := Real.exp (-(max (b-a) 0)/τ)

/-- Stationary OU correlation as a function of two physical times. -/
noncomputable def stationaryDecay (τ a b : ℝ) : ℝ := Real.exp (-|b-a|/τ)

theorem rowDecay_eq_iff {τ a b : ℝ} (hτ : 0 < τ) :
    rowDecay τ a b = stationaryDecay τ a b ↔ a ≤ b := by
  by_cases hab : a ≤ b
  · simp [rowDecay, stationaryDecay,
      abs_of_nonneg (sub_nonneg.mpr hab), hab]
  · have neg : b-a < 0 := sub_neg.mpr (lt_of_not_ge hab)
    have exponent : -|b-a|/τ < 0 := div_neg_of_neg_of_pos (neg_lt_zero.mpr (abs_pos.mpr neg.ne)) hτ
    have strict := Real.exp_lt_one_iff.mpr exponent
    simp [rowDecay, stationaryDecay, max_eq_right neg.le, hab, strict.ne']

/-- Test the adjacent transitions of an entire column after applying its
mask. Equal timestamps are allowed, and a column of length zero or one
has no transition to test. -/
theorem retained_order_iff {τ : ℝ} (hτ : 0 < τ) (retained : List ℝ) :
    retained.IsChain (fun a b => rowDecay τ a b = stationaryDecay τ a b) ↔
      retained.Pairwise (· ≤ ·) := by
  simp_rw [rowDecay_eq_iff hτ]
  exact List.isChain_iff_pairwise

/-- For distinct observation rows the independent white noises have zero
cross-covariance. A reversed adjacent retained pair increases the implied
OU cross-covariance by exactly the following positive amount in K². -/
theorem reversed_covariance {τ variance a b : ℝ} (hτ : 0 < τ)
    (hv : 0 < variance) (reversed : b < a) :
    variance * rowDecay τ a b - variance * stationaryDecay τ a b =
      variance * (1 - Real.exp (-(a-b)/τ)) ∧
    0 < variance * rowDecay τ a b - variance * stationaryDecay τ a b := by
  have neg := sub_neg.mpr reversed
  have e : -(a-b)/τ < 0 := div_neg_of_neg_of_pos (neg_lt_zero.mpr (sub_pos.mpr reversed)) hτ
  have eq : variance * rowDecay τ a b - variance * stationaryDecay τ a b =
      variance * (1 - Real.exp (-(a-b)/τ)) := by
    simp [rowDecay, stationaryDecay, max_eq_right neg.le, abs_of_neg neg, neg_sub, mul_sub]
  exact ⟨eq, eq ▸ mul_pos hv (sub_pos.mpr (Real.exp_lt_one_iff.mpr e))⟩

theorem ordered_compose {a b c τ : ℝ} (ab : a ≤ b) (bc : b ≤ c) :
    rowDecay τ a b * rowDecay τ b c = rowDecay τ a c := by
  simp only [rowDecay, max_eq_left (sub_nonneg.mpr ab), max_eq_left (sub_nonneg.mpr bc),
    max_eq_left (sub_nonneg.mpr (ab.trans bc)), ← Real.exp_add]
  congr 1
  ring

/-- Product of transitions through any finite list of intermediate times. -/
noncomputable def through (τ a : ℝ) (interior : List ℝ) (b : ℝ) : ℝ :=
  match interior with
  | [] => rowDecay τ a b
  | t :: ts => rowDecay τ a t * through τ t ts b

/-- Skipping any number of chronologically intermediate rows gives the
same decay as propagating through them without updating on an observation. -/
theorem skip_intermediate {τ a b : ℝ} (interior : List ℝ)
    (ordered : (a :: (interior ++ [b])).Pairwise (· ≤ ·)) :
    through τ a interior b = rowDecay τ a b := by
  induction interior generalizing a with
  | nil => rfl
  | cons t ts ih =>
    obtain ⟨first, tail⟩ := List.pairwise_cons.mp ordered
    have at' : a ≤ t := first t (by simp)
    have tb : t ≤ b := (List.pairwise_cons.mp tail).1 b (by simp)
    exact (congrArg (rowDecay τ a t * ·) (ih tail)).trans (ordered_compose at' tb)

/-- Conditional variance propagation for the scalar OU state between two
measurements. The centered innovation has variance v(1−φ²). -/
def predictVariance (v φ P : ℝ) : ℝ := φ^2 * P + v*(1-φ^2)

theorem predictVariance_compose (v P φ ψ : ℝ) :
    predictVariance v ψ (predictVariance v φ P) = predictVariance v (φ*ψ) P := by
  unfold predictVariance
  ring

theorem skip_one_prediction {a b c τ : ℝ} (ab : a ≤ b) (bc : b ≤ c) (m P v : ℝ) :
    rowDecay τ b c * (rowDecay τ a b * m) = rowDecay τ a c * m ∧
    predictVariance v (rowDecay τ b c) (predictVariance v (rowDecay τ a b) P) =
      predictVariance v (rowDecay τ a c) P := by
  have compose := ordered_compose (τ := τ) ab bc
  constructor
  · rw [← compose]
    ring
  · rw [predictVariance_compose, compose]

end CVTL.Inference.OUOrder
