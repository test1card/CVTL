import GlobalJacobian

/-! Conditional bridge from local validated enclosures to a full-domain
Jacobian certificate. Application to CVTL requires enclosed trajectories and derivatives. -/
namespace CVTL.Identifiability.GlobalJacobian

open Set

variable {Θ Y : Type*} [NormedAddCommGroup Θ] [NormedSpace ℝ Θ]
  [NormedAddCommGroup Y] [NormedSpace ℝ Y]
  {J : Θ → Θ →L[ℝ] Y} {A : Y →L[ℝ] Θ}

/-- Variation of the corrected Jacobian on one convex cell. B bounds the
    derivative of A ∘ J itself, permitting a directional/weighted enclosure.
    No second derivative is required outside this cell. -/
theorem correctedCellBound {C : Set Θ} {center θ : Θ} {B r ε : ℝ}
    {H : Θ → Θ →L[ℝ] (Θ →L[ℝ] Θ)} (convex : Convex ℝ C)
    (centerIn : center ∈ C) (inside : θ ∈ C) (radius : ‖θ - center‖ ≤ r)
    (derivative : ∀ x ∈ C, HasFDerivWithinAt (fun p => A.comp (J p)) (H x) C x)
    (curvature : ∀ x ∈ C, ‖H x‖ ≤ B)
    (residual : ‖A.comp (J center) - ContinuousLinearMap.id ℝ Θ‖ ≤ ε) :
    ‖A.comp (J θ) - ContinuousLinearMap.id ℝ Θ‖ ≤ ε + B * r := by
  have nonneg : 0 ≤ B := (norm_nonneg (H center)).trans (curvature center centerIn)
  have variation := convex.norm_image_sub_le_of_norm_hasFDerivWithin_le derivative curvature centerIn inside
  calc
    _ ≤ ‖A.comp (J θ) - A.comp (J center)‖ +
          ‖A.comp (J center) - ContinuousLinearMap.id ℝ Θ‖ := norm_sub_le_norm_sub_add_norm_sub ..
    _ ≤ B * r + ε := add_le_add (variation.trans (mul_le_mul_of_nonneg_left radius nonneg)) residual
    _ = _ := add_comm _ _

def chord (x y : Θ) (t : ℝ) : Θ := x + t • (y - x)

private theorem chordLength (x y : Θ) {u v : ℝ} (ordered : u ≤ v) :
    ‖chord x y v - chord x y u‖ = (v - u) * ‖y - x‖ := by
  have delta : chord x y v - chord x y u = (v - u) • (y - x) := by
    rw [sub_smul]
    unfold chord
    abel
  rw [delta, norm_smul, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr ordered)]

/-- A finite certificate for a parameter chord. Adjacent cells share the
    value of μ at their common endpoint, but may use distinct within-cell
    derivatives there. No global derivative or Hessian on seams is required.
    Convexity ensures the chord between the supplied endpoints stays in C. -/
inductive ChordPartition (μ : Θ → Y) (A : Y →L[ℝ] Θ) (κ : ℝ) (x y : Θ) : ℝ → ℝ → Prop where
  | cell {u v : ℝ} (ordered : u ≤ v) (C : Set Θ) (Jc : Θ → Θ →L[ℝ] Y) (convex : Convex ℝ C)
      (left : chord x y u ∈ C) (right : chord x y v ∈ C)
      (diff : ∀ p ∈ C, HasFDerivWithinAt μ (Jc p) C p)
      (bound : ∀ p ∈ C, ‖A.comp (Jc p) - ContinuousLinearMap.id ℝ Θ‖ ≤ κ) :
      ChordPartition μ A κ x y u v
  | join {u m v : ℝ} :
      ChordPartition μ A κ x y u m → ChordPartition μ A κ x y m v →
      ChordPartition μ A κ x y u v

private def defect (μ : Θ → Y) (A : Y →L[ℝ] Θ) (p : Θ) := A (μ p) - p

private theorem partitionBound {μ : Θ → Y} {κ u v : ℝ} {x y : Θ}
    (partition : ChordPartition μ A κ x y u v) :
    ‖defect μ A (chord x y v) - defect μ A (chord x y u)‖ ≤ κ * (v - u) * ‖y - x‖ := by
  induction partition with
  | @cell u v ordered C Jc convex left right diff bound =>
    have corrected : ∀ p ∈ C, HasFDerivWithinAt (A ∘ μ) (A.comp (Jc p)) C p :=
      fun p hp => A.hasFDerivAt.comp_hasFDerivWithinAt p (diff p hp)
    have rem := convex.norm_image_sub_le_of_norm_hasFDerivWithin_le' corrected bound left right
    rw [chordLength x y ordered, ← mul_assoc] at rem
    apply le_trans (le_of_eq ?_) rem
    congr 1
    change (A _ - _) - (A _ - _) =
      (A _ - A _) - (chord x y v - chord x y u)
    abel
  | @join u m v _ _ ih₁ ih₂ =>
    calc
      _ ≤ ‖defect μ A (chord x y v) - defect μ A (chord x y m)‖ +
          ‖defect μ A (chord x y m) - defect μ A (chord x y u)‖ := norm_sub_le_norm_sub_add_norm_sub ..
      _ ≤ _ := (add_le_add ih₂ ih₁).trans (le_of_eq (by ring))

theorem separationOnPartitionedChord {μ : Θ → Y} {κ : ℝ} {x y : Θ}
    (partition : ChordPartition μ A κ x y 0 1) :
    (1 - κ) * ‖y - x‖ ≤ ‖A (μ y - μ x)‖ := by
  have bound := partitionBound partition
  simp only [chord, one_smul, zero_smul, add_zero, sub_zero, mul_one, defect] at bound
  have endPoint : x + (y - x) = y := by abel
  have difference : A (μ y) - y - (A (μ x) - x) = A (μ y - μ x) - (y - x) := by
    rw [map_sub]; abel
  rw [endPoint, difference] at bound
  have reverse := norm_sub_norm_le (y - x) (A (μ y - μ x))
  rw [norm_sub_rev (y - x) (A (μ y - μ x))] at reverse
  linarith

theorem injectiveOnPartitioned {D : Set Θ} {μ : Θ → Y} {κ : ℝ}
    (partition : ∀ x ∈ D, ∀ y ∈ D, ChordPartition μ A κ x y 0 1)
    (strict : κ < 1) : InjOn μ D := by
  intro x hx y hy same
  have bound := separationOnPartitionedChord (partition x hx y hy)
  rw [same, sub_self, map_zero, norm_zero] at bound
  by_contra different
  have normPos := norm_pos_iff.mpr (sub_ne_zero.mpr (Ne.symm different))
  exact (not_lt_of_ge bound) (mul_pos (sub_pos.mpr strict) normPos)

end CVTL.Identifiability.GlobalJacobian
