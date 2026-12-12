import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Data.Finset.Powerset
import Mathlib.Tactic.Linarith

namespace CVTL.Holdout.MarginalCoverage
open MeasureTheory Set

/-- At fixed n, a bound on the expected number of hits gives a bound for
at least k hits with unrestricted dependence among the cycles. -/
theorem countTail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (K : Ω → ℕ) {n k : ℕ} (hk : 0 < k) {p : ℝ}
    (integrable : Integrable (fun ω => (K ω : ℝ)) μ)
    (budget : (∫ ω, (K ω : ℝ) ∂μ) ≤ n*p) :
    μ.real {ω | k ≤ K ω} ≤ min 1 (n*p/k) := by
  have markov := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun ω => (K ω : ℝ))
    (ae_of_all _ (fun ω => Nat.cast_nonneg _)) integrable (k : ℝ)
  simp only [Nat.cast_le] at markov
  exact le_min measureReal_le_one ((le_div_iff₀ (Nat.cast_pos.mpr hk)).mpr
    ((mul_comm ..).trans_le (markov.trans budget)))

open scoped Classical in
/-- The expected hit count equals the sum of the marginal hit probabilities.
The budget may hold for their average even when individual cycles differ. -/
theorem marginalTail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {n k : ℕ} (hk : 0 < k) (hit : Fin n → Set Ω) (measurable : ∀ i, MeasurableSet (hit i))
    {p : ℝ} (budget : (∑ i, μ.real (hit i)) ≤ n*p) :
    μ.real {ω | k ≤ (Finset.univ.filter (fun i => ω ∈ hit i)).card} ≤ min 1 (n*p/k) := by
  let indicator (i : Fin n) := (hit i).indicator (1 : Ω → ℝ)
  have terms (i : Fin n) : Integrable (indicator i) μ :=
    (integrable_const 1).indicator (measurable i)
  have count : (fun ω => ((Finset.univ.filter (fun i => ω ∈ hit i)).card : ℝ)) =
      (fun ω => ∑ i, indicator i ω) := by
    funext ω
    simp [indicator, Set.indicator]
  apply countTail μ _ hk
  · rw [count]
    exact integrable_finsetSum Finset.univ (fun i _ => terms i)
  · rw [count, integral_finsetSum Finset.univ (fun i _ => terms i)]
    simpa only [indicator, integral_indicator_one (measurable _)] using budget

/-- Fraction of the uniform fixed-k subsets that contain a particular cycle. -/
theorem fixedCountMarginal {n k : ℕ} (hk : 0 < k) (kn : k ≤ n) (i : Fin n) :
    let subsets := (Finset.univ : Finset (Fin n)).powersetCard k
    (((subsets.filter (i ∈ ·)).card : ℝ) / subsets.card) = k/n := by
  have count := Finset.card_filter_powersetCard_subset ({i} : Finset (Fin n)) Finset.univ k
    (Finset.subset_univ _) (by simpa only [Finset.card_singleton] using Nat.succ_le_of_lt hk)
  simp only [Finset.singleton_subset_iff, Finset.card_singleton, Finset.card_univ,
    Fintype.card_fin] at count
  dsimp only
  rw [count, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]
  cases n with
  | zero => omega
  | succ n =>
    cases k with
    | zero => omega
    | succ k =>
      have identity := Nat.add_one_mul_choose_eq n k
      have positive := Nat.choose_pos kn
      apply (div_eq_div_iff (Nat.cast_ne_zero.mpr positive.ne') (by positivity)).mpr
      simpa only [Nat.succ_sub_one, ← Nat.cast_mul, mul_comm] using congrArg Nat.cast identity

private theorem equalAtoms {α : Type*} [MeasurableSpace α] [MeasurableSingletonClass α]
    (F : Finset α) (c : NNReal) (E : Set α) [DecidablePred (· ∈ E)] :
    (∑ x ∈ F, c • Measure.dirac x).real E = ((F.filter (· ∈ E)).card : ℝ)*c := by
  classical
  induction F using Finset.induction_on with
  | empty => simp [measureReal_def]
  | @insert x F hx ih =>
    rw [Finset.sum_insert hx, measureReal_add_apply, ih, measureReal_nnreal_smul_apply,
      Measure.dirac_real_apply]
    by_cases h : x ∈ E
    · simp [Finset.filter_insert, h, hx, add_mul, Set.indicator]
      ring
    · simp [Finset.filter_insert, h, Set.indicator]

/-- Sharpness even under separate per-cycle marginal caps. The construction
draws a uniform k-subset with probability w = min(1,np/k) and otherwise draws
the empty set. Outcomes with the same number of successes are equiprobable. -/
theorem sharpMarginals {n k : ℕ} (hk : 0 < k) (kn : k ≤ n) {p : ℝ} (hp : 0 ≤ p) :
    ∃ μ : Measure (Finset (Fin n)), IsProbabilityMeasure μ ∧
      (∀ i : Fin n, μ.real {s | i ∈ s} ≤ p) ∧
      μ.real {s | k ≤ s.card} = min 1 (n*p/k) ∧
      (∀ s t : Finset (Fin n), s.card = t.card → μ.real {s} = μ.real {t}) := by
  classical
  let F := (Finset.univ : Finset (Fin n)).powersetCard k
  let w : NNReal := ⟨min 1 (n*p/k), le_min zero_le_one (by positivity)⟩
  have hw : w ≤ 1 := by exact_mod_cast (min_le_left (1:ℝ) (n*p/k))
  have nonempty : (F.card : ℝ) ≠ 0 := by
    simp only [F, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]
    exact Nat.cast_ne_zero.mpr (Nat.choose_pos kn).ne'
  let μ : Measure (Finset (Fin n)) := (1-w) • Measure.dirac ∅ +
    ∑ s ∈ F, (w/F.card : NNReal) • Measure.dirac s
  have eval (E : Set (Finset (Fin n))) : μ.real E =
      (if ∅ ∈ E then 1-(w:ℝ) else 0) + w*((F.filter (· ∈ E)).card/F.card : ℝ) := by
    rw [show μ = _ from rfl, measureReal_add_apply, equalAtoms, measureReal_nnreal_smul_apply,
      Measure.dirac_real_apply, NNReal.coe_sub hw]
    by_cases empty : ∅ ∈ E <;> simp [Set.indicator, empty] <;> ring
  refine ⟨μ, isProbabilityMeasure_iff_real.mpr ?_, ?_, ?_, ?_⟩
  · rw [eval]
    simp [div_self nonempty]
  · intro i
    rw [eval]
    simp only [mem_ofPred_eq, Finset.notMem_empty, ite_false, zero_add]
    rw [show ((F.filter (i ∈ ·)).card/F.card : ℝ) = k/n from fixedCountMarginal hk kn i]
    have hn : (0:ℝ) < n := Nat.cast_pos.mpr (hk.trans_le kn)
    have h : (w:ℝ) ≤ n*p/k := min_le_right _ _
    have bound := (le_div_iff₀ (Nat.cast_pos.mpr hk)).mp h
    rw [← mul_div_assoc, div_le_iff₀ hn]
    linarith only [bound]
  · rw [eval]
    have allHits : F.filter (fun s => k ≤ s.card) = F :=
      Finset.filter_eq_self.mpr fun s hs => (Finset.mem_powersetCard.mp hs).2.ge
    simp [allHits, Nat.not_le.mpr hk, div_self nonempty]
    rfl
  · intro s t sameCard
    rw [eval, eval]
    have empty : ((∅ : Finset (Fin n)) = s) ↔ ∅ = t := by
      simp only [eq_comm (a := (∅ : Finset (Fin n))), ← Finset.card_eq_zero, sameCard]
    by_cases hit : t.card = k <;> simp [F, Finset.filter_eq', Finset.mem_powersetCard, empty, sameCard, hit]

theorem marginalPlanningThreshold :
    min 1 ((124 : ℝ) * (19 / 20) / 122) = 589 / 610 := by
  norm_num [min_def]

end CVTL.Holdout.MarginalCoverage
