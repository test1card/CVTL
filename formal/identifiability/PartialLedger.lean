import SignedStorage

namespace CVTL.Identifiability.PartialLedger
open Set
noncomputable section

abbrev Band := ℝ × ℝ

def radius (b : Band) := (b.2-b.1)/2

def oriented (subtract : Bool) (b : Band) : Band :=
  if subtract then (-b.2,-b.1) else b

theorem signedRadius (subtract : Bool) (b : Band) : radius (oriented subtract b) = radius b := by
  cases subtract <;> simp [oriented, radius]
  ring

/-- Each row denotes one physical contribution in joules. Uncertainty shared
between contributions can instead be bounded as one signed joint term. -/
def wattBand {ι : Type*} (terms : Finset ι) (subtract : ι → Bool) (energy : ι → Band) (L : ℝ) : Band :=
  ((∑ i ∈ terms, (oriented (subtract i) (energy i)).1)/L,
   (∑ i ∈ terms, (oriented (subtract i) (energy i)).2)/L)

/-- Simultaneous interval validity suffices for containment even when the
energies share a calibration. -/
theorem signedSumMem {ι : Type*} (terms : Finset ι) (subtract : ι → Bool)
    (energy : ι → Band) (trueJ : ι → ℝ) {L : ℝ} (duration : 0 < L)
    (valid : ∀ i ∈ terms, trueJ i ∈ Icc (energy i).1 (energy i).2) :
    (∑ i ∈ terms, (if subtract i then -trueJ i else trueJ i))/L ∈
      Icc (wattBand terms subtract energy L).1 (wattBand terms subtract energy L).2 := by
  have limits := SignedStorage.sumStorage terms (fun i => if subtract i then -trueJ i else trueJ i)
    (fun i => (oriented (subtract i) (energy i)).1) (fun i => (oriented (subtract i) (energy i)).2)
    (by
      intro i hi
      have h := valid i hi
      cases s : subtract i
      · simpa only [s, oriented, Bool.false_eq_true, ↓reduceIte] using h
      · exact ⟨neg_le_neg h.2, neg_le_neg h.1⟩)
  exact ⟨div_le_div_of_nonneg_right limits.1 duration.le, div_le_div_of_nonneg_right limits.2 duration.le⟩

theorem wattRadius {ι : Type*} (terms : Finset ι) (subtract : ι → Bool) (energy : ι → Band) (L : ℝ) :
    radius (wattBand terms subtract energy L) = (∑ i ∈ terms, radius (energy i))/L := by
  change (((∑ i ∈ terms, (oriented (subtract i) (energy i)).2)/L) -
    ((∑ i ∈ terms, (oriented (subtract i) (energy i)).1)/L))/2 = _
  rw [← sub_div, ← Finset.sum_sub_distrib, div_right_comm, Finset.sum_div]
  exact congrArg (· / L) (Finset.sum_congr rfl fun i _ => signedRadius (subtract i) (energy i))

/-- The two row sets partition the prespecified ledger. Unknown radii are
future allowances in joules. The equivalence is exact for interval addition. -/
theorem remainingBudget {ι : Type*} [DecidableEq ι] (known missing : Finset ι) (distinct : Disjoint known missing)
    (subtract : ι → Bool) (energy : ι → Band) {L U : ℝ} (duration : 0 < L) :
    radius (wattBand (known ∪ missing) subtract energy L) ≤ U ↔
      (∑ i ∈ missing, radius (energy i)) ≤ L*U - ∑ i ∈ known, radius (energy i) := by
  rw [wattRadius, Finset.sum_union distinct, div_le_iff₀ duration, mul_comm U, le_sub_iff_add_le, add_comm]

/-- A negative residual rules out every completion with ordered missing
bands under the same interval-addition rule, even at zero missing radii. -/
theorem negativeResidual {ι : Type*} [DecidableEq ι] (known missing : Finset ι) (distinct : Disjoint known missing)
    (subtract : ι → Bool) (energy : ι → Band) {L U : ℝ} (duration : 0 < L)
    (ordered : ∀ i ∈ missing, (energy i).1 ≤ (energy i).2)
    (negative : L*U - (∑ i ∈ known, radius (energy i)) < 0) :
    U < radius (wattBand (known ∪ missing) subtract energy L) := by
  apply lt_of_not_ge
  intro met
  have nonneg : 0 ≤ ∑ i ∈ missing, radius (energy i) :=
    Finset.sum_nonneg fun i hi => div_nonneg (sub_nonneg.mpr (ordered i hi)) (by norm_num)
  exact (not_lt_of_ge (nonneg.trans ((remainingBudget known missing distinct subtract energy duration).mp met))) negative

/-- A known 1 J radius and missing 2 J radius exactly meet a 1.5 W target
on a 2 s window, even when the missing term enters with a minus sign. -/
example :
    let bands : Bool → Band := fun b => if b then (4,8) else (-1,1)
    radius (wattBand ({false} ∪ {true}) id bands 2) ≤ 3/2 := by
  intro bands
  apply (remainingBudget {false} {true} (by decide) id bands (by norm_num)).2
  norm_num [bands, radius]

/-- Rowwise interval arithmetic applied to the same [0,2] J source twice
allows a ±2 J difference. Its exact physical contribution x−x is zero. -/
example (x : ℝ) :
    wattBand ({false} ∪ {true}) id (fun _ => (0,2)) 1 = (-2,2) ∧ x-x = 0 := by
  norm_num [wattBand, oriented]

end
end CVTL.Identifiability.PartialLedger
