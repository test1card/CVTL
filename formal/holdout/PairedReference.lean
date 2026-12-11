import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.Linarith

namespace CVTL.Holdout.PairedReference

open Set

/-- A negative value favors the first frozen estimate under absolute error.
    Both estimates are compared with the same latent value. -/
noncomputable def difference (a b truth : ℝ) : ℝ := |a - truth| - |b - truth|

theorem monotone_of_le {a b : ℝ} (hab : a ≤ b) : Monotone (difference a b) := by
  have formula (t : ℝ) : difference a b t = 2 * min (max t a) b - a - b := by
    unfold difference
    rcases le_total t a with h | h
    · rw [max_eq_right h, min_eq_left hab, abs_of_nonneg (sub_nonneg.mpr h),
        abs_of_nonneg (sub_nonneg.mpr (h.trans hab))]
      ring
    · rw [max_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
      rcases le_total t b with k | k
      · rw [min_eq_left k, abs_of_nonneg (sub_nonneg.mpr k)]; ring
      · rw [min_eq_right k, abs_of_nonpos (sub_nonpos.mpr k)]; ring
  intro x y hxy
  rw [formula, formula]
  linarith only [min_le_min (max_le_max hxy (le_refl a)) (le_refl b)]

theorem antitone_of_le {a b : ℝ} (hba : b ≤ a) : Antitone (difference a b) := by
  intro x y hxy
  have h := monotone_of_le hba hxy
  dsimp only [difference] at h ⊢
  linarith only [h]

/-- Every value in this interval occurs for some possible shared truth.
    Its two bounds are exactly the evaluations at the two reference endpoints. -/
theorem sharpRange (a b : ℝ) {lo hi : ℝ} (ordered : lo ≤ hi) :
    difference a b '' Icc lo hi =
      Icc (min (difference a b lo) (difference a b hi))
        (max (difference a b lo) (difference a b hi)) := by
  have cont : ContinuousOn (difference a b) (Icc lo hi) :=
    ((continuous_const.sub continuous_id).abs.sub (continuous_const.sub continuous_id).abs).continuousOn
  rcases le_total a b with hab | hba
  · have mono := monotone_of_le hab
    rw [min_eq_left (mono ordered), max_eq_right (mono ordered)]
    exact cont.image_Icc_of_monotoneOn ordered (mono.monotoneOn _)
  · have anti := antitone_of_le hba
    rw [min_eq_right (anti ordered), max_eq_left (anti ordered)]
    exact cont.image_Icc_of_antitoneOn ordered (anti.antitoneOn _)

theorem sharedBounds (a b : ℝ) {truth lo hi : ℝ} (valid : lo ≤ truth ∧ truth ≤ hi) :
    min (difference a b lo) (difference a b hi) ≤ difference a b truth ∧
    difference a b truth ≤ max (difference a b lo) (difference a b hi) := by
  rw [← mem_Icc, ← sharpRange a b (valid.1.trans valid.2)]
  exact mem_image_of_mem _ valid

/-- Equal-weight mean on a fixed, nonempty family of paired rows. Joint
    validity of their reference bands suffices, including dependent row truths. -/
theorem meanBounds {ι : Type*} (rows : Finset ι) (planned : rows.Nonempty)
    (a b truth lo hi : ι → ℝ) (valid : ∀ i ∈ rows, lo i ≤ truth i ∧ truth i ≤ hi i) :
    let d := fun i => difference (a i) (b i)
    ((∑ i ∈ rows, min (d i (lo i)) (d i (hi i))) / rows.card ≤
      (∑ i ∈ rows, d i (truth i)) / rows.card) ∧
    ((∑ i ∈ rows, d i (truth i)) / rows.card ≤
      (∑ i ∈ rows, max (d i (lo i)) (d i (hi i))) / rows.card) := by
  dsimp only
  have n : (0 : ℝ) < rows.card := by exact_mod_cast Finset.card_pos.mpr planned
  have each i (hi' : i ∈ rows) := sharedBounds (a i) (b i) (valid i hi')
  exact ⟨(div_le_div_iff_of_pos_right n).mpr (Finset.sum_le_sum (fun i h => (each i h).1)),
    (div_le_div_iff_of_pos_right n).mpr (Finset.sum_le_sum (fun i h => (each i h).2))⟩

end CVTL.Holdout.PairedReference
