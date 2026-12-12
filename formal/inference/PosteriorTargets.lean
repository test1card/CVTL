import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CVTL.Inference.PosteriorTargets

/-- In a normalized posterior, a log-score contrast can ignore additive
constants common to every parameter. For a common covariance scale η per
experiment, the per-hypothesis term n log η must still be retained. Here
quad is computed from noise-normalized residuals and base covariance. -/
noncomputable def logScore (quad logDet logEta logNormal : ℝ) (n : ℕ) : ℝ :=
  -quad / 2 - n * logEta - (logDet + n * logNormal) / 2

theorem contrast_cancels_fixed_determinants
    (q0 q1 d0 d1 logEta logNormal : ℝ) (n : ℕ) :
    logScore q1 d1 logEta logNormal n - logScore q0 d0 logEta logNormal n =
      (q0 - q1) / 2 + (d0 - d1) / 2 := by
  unfold logScore
  ring

theorem finite_weight_scale {η : ℝ} (pos : 0 < η) (n : ℕ) :
    Real.exp (-(n : ℝ) * Real.log η) = 1 / η ^ n := by
  rw [neg_mul, Real.exp_neg, Real.exp_nat_mul, Real.exp_log pos, one_div]

def cdf {Θ : Type*} (mass : Set Θ → ℝ) (flux : Θ → ℝ) (t : ℝ) : ℝ :=
  mass {θ | flux θ ≤ t}

/-- The baseline and changed parameter distributions can be dependent across
all measured targets. The hypotheses bound all events of the same model.
Δ is probability mass; δ is a deterministic flux error budget in watts. -/
theorem cdf_bracket {Θ : Type*} {p q : Set Θ → ℝ} {exact displayed : Θ → ℝ}
    {Δ δ t : ℝ} (mono : Monotone p) (law : ∀ s, |q s - p s| ≤ Δ)
    (flux : ∀ θ, |displayed θ - exact θ| ≤ δ) :
    cdf p exact (t - δ) - Δ ≤ cdf q displayed t ∧
      cdf q displayed t ≤ cdf p exact (t + δ) + Δ := by
  have lowerSet : {θ | exact θ ≤ t - δ} ⊆ {θ | displayed θ ≤ t} := by
    intro θ h
    change exact θ ≤ t - δ at h
    change displayed θ ≤ t
    linarith [(abs_le.mp (flux θ)).2]
  have upperSet : {θ | displayed θ ≤ t} ⊆ {θ | exact θ ≤ t + δ} := by
    intro θ h
    change displayed θ ≤ t at h
    change exact θ ≤ t + δ
    linarith [(abs_le.mp (flux θ)).1]
  have h := abs_le.mp (law {θ | displayed θ ≤ t})
  unfold cdf
  constructor <;> linarith [mono lowerSet, mono upperSet, h.1, h.2]

/-- A closed interval containing the infimum of all thresholds at which the
changed CDF reaches α. A strict comparison on the lower side handles jumps
and avoids assuming a positive density at the requested quantile. -/
theorem quantile_bracket {Θ : Type*} {p q : Set Θ → ℝ} {exact displayed : Θ → ℝ}
    {Δ δ α lo hi : ℝ} (mono : Monotone p) (law : ∀ s, |q s - p s| ≤ Δ)
    (flux : ∀ θ, |displayed θ - exact θ| ≤ δ)
    (below : cdf p exact (lo + δ) + Δ < α)
    (above : α ≤ cdf p exact (hi - δ) - Δ) :
    let thresholds := {t | α ≤ cdf q displayed t}
    lo ≤ sInf thresholds ∧ sInf thresholds ≤ hi := by
  dsimp only
  have hit : hi ∈ {t | α ≤ cdf q displayed t} :=
    above.trans (cdf_bracket mono law flux).1
  have lower : lo ∈ lowerBounds {t | α ≤ cdf q displayed t} := by
    intro x hx
    by_contra! h
    have order : cdf p exact (x + δ) ≤ cdf p exact (lo + δ) := by
      apply mono
      intro θ hθ
      change exact θ ≤ x + δ at hθ
      change exact θ ≤ lo + δ
      linarith
    have hb := (cdf_bracket (t := x) mono law flux).2
    change α ≤ cdf q displayed x at hx
    linarith
  exact ⟨le_csInf ⟨hi, hit⟩ lower, csInf_le ⟨lo, lower⟩ hit⟩

end CVTL.Inference.PosteriorTargets
