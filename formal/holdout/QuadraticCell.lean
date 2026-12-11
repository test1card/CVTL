import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace CVTL.QuadraticCell
open Set

def quadratic (A B C t : ℝ) : ℝ := A*t^2+B*t+C

/-- Two affine reconstructions give these coefficients on the normalized cell. -/
theorem affineProduct (u₀ du i₀ di t : ℝ) :
    (u₀+du*t)*(i₀+di*t) = quadratic (du*di) (u₀*di+i₀*du) (u₀*i₀) t := by
  unfold quadratic
  ring

/-- A property preserved by increasing the value of the quadratic need only
be checked at both endpoints and at a strictly interior convex vertex. -/
private theorem reduceToMinimum (A B C : ℝ) (P : ℝ → Prop)
    (up : ∀ {x y}, P x → x ≤ y → P y) :
    (∀ t ∈ Icc (0:ℝ) 1, P (quadratic A B C t)) ↔
      P (quadratic A B C 0) ∧ P (quadratic A B C 1) ∧
      (0 < A → -B/(2*A) ∈ Ioo (0:ℝ) 1 → P (quadratic A B C (-B/(2*A)))) := by
  constructor
  · exact fun h => ⟨h 0 ⟨le_rfl, zero_le_one⟩, h 1 ⟨zero_le_one, le_rfl⟩,
      fun _ hV => h _ ⟨hV.1.le, hV.2.le⟩⟩
  rintro ⟨atZero, atOne, atVertex⟩ t ⟨ht₀, ht₁⟩
  by_cases hA : 0 < A
  · let v := -B/(2*A)
    have hB : B = -2*A*v := by dsimp [v]; field_simp
    have diff (x y : ℝ) : quadratic A B C y - quadratic A B C x =
        A*(y-x)*(y+x-2*v) := by unfold quadratic; rw [hB]; ring
    by_cases left : v ≤ 0
    · apply up atZero
      apply sub_nonneg.mp
      rw [diff]
      exact mul_nonneg (mul_nonneg hA.le (by linarith)) (by linarith)
    by_cases right : 1 ≤ v
    · apply up atOne
      apply sub_nonpos.mp
      rw [diff]
      exact mul_nonpos_of_nonneg_of_nonpos (mul_nonneg hA.le (by linarith)) (by linarith)
    · apply up (atVertex hA ⟨lt_of_not_ge left, lt_of_not_ge right⟩)
      apply sub_nonneg.mp
      rw [diff, show t+v-2*v = t-v by ring, mul_assoc]
      exact mul_nonneg hA.le (mul_self_nonneg _)
  · have chord := mul_nonneg (mul_nonneg (neg_nonneg.mpr (le_of_not_gt hA)) ht₀)
        (sub_nonneg.mpr ht₁)
    rcases le_total (quadratic A B C 0) (quadratic A B C 1) with h|h
    · apply up atZero
      have tilt := mul_nonneg ht₀ (sub_nonneg.mpr h)
      unfold quadratic at tilt ⊢
      nlinarith only [chord, tilt]
    · apply up atOne
      have tilt := mul_nonneg (sub_nonneg.mpr ht₁) (sub_nonneg.mpr h)
      unfold quadratic at tilt ⊢
      nlinarith only [chord, tilt]

/-- Exact strict threshold test, including constant, linear and concave cells. -/
theorem positiveOnUnit (A B C threshold : ℝ) :
    (∀ t ∈ Icc (0:ℝ) 1, threshold < quadratic A B C t) ↔
      threshold < quadratic A B C 0 ∧ threshold < quadratic A B C 1 ∧
      (0 < A → -B/(2*A) ∈ Ioo (0:ℝ) 1 → threshold < quadratic A B C (-B/(2*A))) :=
  reduceToMinimum A B C (threshold < ·) (fun h le => h.trans_le le)

/-- Exact non-strict threshold test, allowing tangency at the threshold. -/
theorem nonnegativeOnUnit (A B C threshold : ℝ) :
    (∀ t ∈ Icc (0:ℝ) 1, threshold ≤ quadratic A B C t) ↔
      threshold ≤ quadratic A B C 0 ∧ threshold ≤ quadratic A B C 1 ∧
      (0 < A → -B/(2*A) ∈ Ioo (0:ℝ) 1 → threshold ≤ quadratic A B C (-B/(2*A))) :=
  reduceToMinimum A B C (threshold ≤ ·) (fun h le => h.trans le)

/-- Linear interpolation between two endpoint values on a physical time cell. -/
noncomputable def interpolate (a b y₀ y₁ t : ℝ) : ℝ :=
  y₀+(y₁-y₀)*((t-a)/(b-a))

/-- The measured voltage and raw current may have either terminal orientation.
For any positive duration, a lower threshold on their oriented product reduces
to the signed endpoint powers and the normalized strictly interior minimum.
Take `P := (threshold ≤ ·)` or `P := (threshold < ·)`. -/
theorem affinePowerOnCell {a b : ℝ} (duration : a < b)
    (u₀ u₁ i₀ i₁ currentSign : ℝ) (P : ℝ → Prop)
    (up : ∀ {x y}, P x → x ≤ y → P y) :
    let A := currentSign*(u₁-u₀)*(i₁-i₀)
    let B := currentSign*(u₀*(i₁-i₀)+i₀*(u₁-u₀))
    let C := currentSign*u₀*i₀
    (∀ t ∈ Icc a b, P (currentSign*interpolate a b u₀ u₁ t*interpolate a b i₀ i₁ t)) ↔
      P (currentSign*u₀*i₀) ∧ P (currentSign*u₁*i₁) ∧
      (0 < A → -B/(2*A) ∈ Ioo (0:ℝ) 1 → P (quadratic A B C (-B/(2*A)))) := by
  intro A B C
  have pos := sub_pos.mpr duration
  have formula (t : ℝ) : currentSign*interpolate a b u₀ u₁ t*interpolate a b i₀ i₁ t =
      quadratic A B C ((t-a)/(b-a)) := by unfold interpolate quadratic A B C; ring
  have normalize : (∀ t ∈ Icc a b, P (quadratic A B C ((t-a)/(b-a)))) ↔
      (∀ x ∈ Icc (0:ℝ) 1, P (quadratic A B C x)) := by
    constructor
    · intro h x hx
      have inside : a+(b-a)*x ∈ Icc a b :=
        ⟨by linarith only [mul_nonneg pos.le hx.1],
         by linarith only [mul_le_mul_of_nonneg_left hx.2 pos.le]⟩
      have atTime := h _ inside
      rwa [show (a+(b-a)*x-a)/(b-a) = x by field_simp; ring] at atTime
    · intro h t ht
      exact h _ ⟨div_nonneg (sub_nonneg.mpr ht.1) pos.le,
        (div_le_one pos).mpr (sub_le_sub_right ht.2 a)⟩
  have left : quadratic A B C 0 = currentSign*u₀*i₀ := by unfold quadratic C; ring
  have right : quadratic A B C 1 = currentSign*u₁*i₁ := by unfold quadratic A B C; ring
  simp_rw [formula]
  rw [normalize, reduceToMinimum A B C P up, left, right]

end CVTL.QuadraticCell
