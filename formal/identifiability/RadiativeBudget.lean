import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Conditional sensitivity of a two-path affine background in watts.
The positive gain and the interval for the effective warm fraction are inputs. -/

namespace CVTL.Identifiability.RadiativeBudget

theorem signedResidual (base K f f₀ : ℝ) :
    (base + K * f) - (base + K * f₀) = K * (f - f₀) := by ring

theorem residualInterval {base K f f₀ lo hi : ℝ} (hK : 0 ≤ K)
    (hl : lo ≤ f) (hu : f ≤ hi) :
    K * (lo - f₀) ≤ (base + K * f) - (base + K * f₀) ∧
      (base + K * f) - (base + K * f₀) ≤ K * (hi - f₀) := by
  rw [signedResidual]
  exact ⟨mul_le_mul_of_nonneg_left (sub_le_sub_right hl _) hK,
    mul_le_mul_of_nonneg_left (sub_le_sub_right hu _) hK⟩

theorem absoluteBudget {base K f f₀ b : ℝ} (hK : 0 < K) :
    |(base + K * f) - (base + K * f₀)| ≤ b ↔ |f - f₀| ≤ b / K := by
  rw [signedResidual, abs_mul, abs_of_pos hK, le_div_iff₀ hK, mul_comm]

/-- The midpoint achieves the minimum uniform residual radius among fixed corrections. -/
theorem midpointMinimax {base K lo hi : ℝ} (hK : 0 < K) (ord : lo ≤ hi) :
    (∀ f, lo ≤ f → f ≤ hi →
      |(base + K * f) - (base + K * ((lo + hi) / 2))| ≤ K * (hi - lo) / 2) ∧
    (∀ f₀ b, (∀ f, lo ≤ f → f ≤ hi →
      |(base + K * f) - (base + K * f₀)| ≤ b) → K * (hi - lo) / 2 ≤ b) := by
  constructor
  · intro f hl hu
    rw [signedResidual, abs_mul, abs_of_pos hK]
    have h : |f - (lo + hi) / 2| ≤ (hi - lo) / 2 := abs_le.mpr ⟨by linarith, by linarith⟩
    calc
      _ ≤ K * ((hi - lo) / 2) := mul_le_mul_of_nonneg_left h hK.le
      _ = _ := by ring
  · intro f₀ b covers
    have left := covers lo le_rfl ord
    have right := covers hi ord le_rfl
    rw [signedResidual, abs_le] at left right
    linarith [left.1, right.2]

end CVTL.Identifiability.RadiativeBudget
