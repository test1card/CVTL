import MaterialInverseReal

/-! Real-arithmetic interpretation of the loop and the returned midpoint in
    crates/cvtl-materials/src/lib.rs:91–108. No claim about f64 stagnation,
    branch rounding, endpoint search or catalog measurements is made here. -/
namespace CVTL.MaterialInverseReal

open Set CVTL.MaterialEnthalpy
noncomputable section

def rustArea (a b f : ℝ) : ℝ :=
  f * (a * (1 - f / 2) + b * f / 2) / (a / 2 + b / 2)

theorem rustAreaEq {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (f : ℝ) :
    rustArea a b f = area a b f := by
  have pos : 0 < a / 2 + b / 2 := by linarith
  unfold rustArea area
  field_simp [ne_of_gt pos, ne_of_gt (add_pos ha hb)]
  ring

private theorem areaIncreasing {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    StrictMonoOn (area a b) (Icc 0 1) := by
  intro u hu v hv uv
  have inc := strictlyIncreasing (width := (1 : ℝ)) 0 (by norm_num) ha hb hu.1 uv hv.2
  unfold h cp at inc
  unfold area
  apply (div_lt_div_iff_of_pos_right (add_pos ha hb)).2
  linarith only [inc]

def bracket (a b q : ℝ) : ℕ → ℝ × ℝ
  | 0 => (0, 1)
  | n + 1 =>
    let (lo, hi) := bracket a b q n
    let mid := (lo + hi) / 2
    if rustArea a b mid < q then (mid, hi) else (lo, mid)

/-- The strict comparison used in Rust keeps equality on the upper side. After
    n exact iterations the bracket contains the solution and has width 2⁻ⁿ. -/
theorem bracketInvariant {a b q : ℝ} (ha : 0 < a) (hb : 0 < b) (hq : q ∈ Icc 0 1)
    (n : ℕ) :
    let (lo, hi) := bracket a b q n
    0 ≤ lo ∧ lo ≤ rootFraction a b q ∧ rootFraction a b q ≤ hi ∧ hi ≤ 1 ∧
      hi - lo = (1 / 2 : ℝ) ^ n := by
  obtain ⟨sol, eqn⟩ := normalizedInverse ha hb hq
  induction n with
  | zero => exact ⟨le_rfl, sol.1, sol.2, le_rfl, by norm_num⟩
  | succ n ih =>
    generalize bounds : bracket a b q n = pair at ih
    obtain ⟨lo, hi⟩ := pair
    obtain ⟨lo0, lf, fh, hi1, width⟩ := ih
    let mid := (lo + hi) / 2
    have lm : lo ≤ mid := by dsimp [mid]; linarith
    have mh : mid ≤ hi := by dsimp [mid]; linarith
    have within : mid ∈ Icc 0 1 := ⟨lo0.trans lm, mh.trans hi1⟩
    simp only [bracket, bounds]
    change (let result := if rustArea a b mid < q then (mid, hi) else (lo, mid)
            0 ≤ result.1 ∧ result.1 ≤ rootFraction a b q ∧ rootFraction a b q ≤ result.2 ∧
              result.2 ≤ 1 ∧ result.2 - result.1 = (1 / 2 : ℝ) ^ (n + 1))
    rw [rustAreaEq ha hb, pow_succ]
    split
    · rename_i smaller
      have lower : mid ≤ rootFraction a b q := by
        by_contra! contra
        have := areaIncreasing ha hb sol within contra
        linarith
      exact ⟨lo0.trans lm, lower, fh, hi1, by dsimp [mid]; linarith⟩
    · rename_i larger
      have upper : rootFraction a b q ≤ mid := by
        by_contra! contra
        have := areaIncreasing ha hb within sol contra
        linarith
      exact ⟨lo0, lf, upper, mh.trans hi1, by dsimp [mid]; linarith⟩

/-- Normalized midpoint error for the hard-coded 64 iterations, in exact arithmetic. -/
theorem midpoint64 {a b q : ℝ} (ha : 0 < a) (hb : 0 < b) (hq : q ∈ Icc 0 1) :
    let (lo, hi) := bracket a b q 64
    |(lo + hi) / 2 - rootFraction a b q| ≤ (1 / 2 : ℝ) ^ 65 := by
  generalize he : bracket a b q 64 = pair
  obtain ⟨lo, hi⟩ := pair
  have inv := bracketInvariant ha hb hq 64
  rw [he] at inv
  obtain ⟨_, lf, fh, _, w⟩ := inv
  apply abs_le.mpr
  constructor <;> norm_num at w ⊢ <;> linarith

/-- Rust maps the midpoint to temperature by affine interpolation of the knots. -/
theorem temperature64 {a b q x₀ x₁ : ℝ} (ha : 0 < a) (hb : 0 < b) (hq : q ∈ Icc 0 1)
    (width : x₀ < x₁) :
    let mid := ((bracket a b q 64).1 + (bracket a b q 64).2) / 2
    |(x₀ * (1 - mid) + x₁ * mid) - (x₀ + (x₁ - x₀) * rootFraction a b q)| ≤
      (x₁ - x₀) * (1 / 2 : ℝ) ^ 65 := by
  have normalized := midpoint64 ha hb hq
  generalize he : bracket a b q 64 = pair at normalized ⊢
  obtain ⟨lo, hi⟩ := pair
  change |(lo + hi) / 2 - rootFraction a b q| ≤ _ at normalized
  dsimp only
  have difference : x₀ * (1 - (lo + hi) / 2) + x₁ * ((lo + hi) / 2) -
        (x₀ + (x₁ - x₀) * rootFraction a b q) =
        (x₁ - x₀) * ((lo + hi) / 2 - rootFraction a b q) := by ring
  rw [difference, abs_mul, abs_of_nonneg (sub_nonneg.mpr width.le)]
  exact mul_le_mul_of_nonneg_left normalized (sub_nonneg.mpr width.le)

end
end CVTL.MaterialInverseReal
