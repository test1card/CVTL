import Mathlib.Data.Nat.Choose.Sum
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Tactic.Ring
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Tactic.Linarith

namespace CVTL.Holdout.CycleCoverage

/-- Upper binomial tail: chance that at least k of n iid Bernoulli(p)
cycles succeed, by conditioning on the last cycle. -/
def tail (p : ℝ) : ℕ → ℕ → ℝ
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => p * tail p n k + (1 - p) * tail p n (k + 1)

/-- Conditioning recurrence is sufficient to identify the exact tail. -/
theorem exactTail (p : ℝ) (P : ℕ → ℕ → ℝ)
    (all : ∀ n, P n 0 = 1) (empty : ∀ k, P 0 (k+1) = 0)
    (step : ∀ n k, P (n+1) (k+1) = p * P n k + (1-p) * P n (k+1))
    (n k : ℕ) : P n k = tail p n k := by
  induction n generalizing k with
  | zero => cases k with
    | zero => exact all 0
    | succ k => exact empty k
  | succ n ih => cases k with
    | zero => exact all _
    | succ k => rw [step, ih k, ih (k+1), tail]

private theorem weighted {p a b c d : ℝ} (hp : 0 ≤ p) (h1 : p ≤ 1)
    (ha : a ≤ c) (hb : b ≤ d) :
    p*a + (1-p)*b ≤ p*c + (1-p)*d :=
  add_le_add (mul_le_mul_of_nonneg_left ha hp)
    (mul_le_mul_of_nonneg_left hb (sub_nonneg.mpr h1))

theorem stricter {p : ℝ} (hp : 0 ≤ p) (h1 : p ≤ 1) (n k : ℕ) :
    tail p n (k+1) ≤ tail p n k := by
  induction n generalizing k with
  | zero => cases k <;> simp [tail]
  | succ n ih =>
    cases k with
    | zero =>
      change p * tail p n 0 + (1-p) * tail p n 1 ≤ 1
      have h := weighted hp h1 (le_refl (tail p n 0)) (ih 0)
      simp [tail] at h ⊢
      linarith
    | succ k => exact weighted hp h1 (ih k) (ih (k+1))

theorem monotone {p q : ℝ} (hp : 0 ≤ p) (hpq : p ≤ q) (hq : q ≤ 1)
    (n k : ℕ) : tail p n k ≤ tail q n k := by
  induction n generalizing k with
  | zero => cases k <;> simp [tail]
  | succ n ih =>
    cases k with
    | zero => exact le_refl _
    | succ k =>
      change p * _ + (1-p) * _ ≤ q * _ + (1-q) * _
      apply (weighted hp (hpq.trans hq) (ih k) (ih (k+1))).trans
      have h := stricter (hp.trans hpq) hq n k
      nlinarith [mul_nonneg (sub_nonneg.mpr hpq) (sub_nonneg.mpr h)]

/-- Reject coverage p ≤ target on a prespecified threshold k of n.
Every null parameter has rejection probability at most alpha. -/
theorem falsePass {p target alpha : ℝ} (hp : 0 ≤ p) (null : p ≤ target)
    (h1 : target ≤ 1) (n k : ℕ) (design : tail target n k ≤ alpha) :
    tail p n k ≤ alpha :=
  (monotone hp null h1 n k).trans design

/-- Finite product-law expectation of a payoff on the number of successes.
Each branch multiplies the remaining path weight by the same Bernoulli factor. -/
def iidExpectation (p : ℝ) : ℕ → (ℕ → ℝ) → ℝ
  | 0, f => f 0
  | n+1, f => p * iidExpectation p n (fun j => f (j+1)) +
      (1-p) * iidExpectation p n f

private theorem constantOne (p : ℝ) (n : ℕ) :
    iidExpectation p n (fun _ => 1) = 1 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [iidExpectation, ih]

/-- On the explicit iid Bernoulli product tree the tail equals the
expectation of the indicator of at least k successes. -/
theorem iidTail (p : ℝ) (n k : ℕ) :
    iidExpectation p n (fun j => if k ≤ j then 1 else 0) = tail p n k := by
  apply exactTail p (fun n k => iidExpectation p n (fun j => if k ≤ j then 1 else 0))
  · intro m
    simpa using constantOne p m
  · intro k
    simp [iidExpectation]
  · intro m r
    simp [iidExpectation]

/-- Lower-tail diagnostic for a prespecified maximum u of successes. -/
theorem falseFail {p target alpha : ℝ} (ht : 0 ≤ target) (null : target ≤ p)
    (h1 : p ≤ 1) (n u : ℕ) (design : 1 - tail target n (u+1) ≤ alpha) :
    1 - tail p n (u+1) ≤ alpha := by
  linarith [monotone ht null h1 n (u+1)]

/-- On the joint reference-validity event, each directional decision based
on the conservative observed endpoints implies the corresponding latent event. -/
theorem bracketDecision {lower latent upper passCut failCut : ℕ}
    (hl : lower ≤ latent) (hu : latent ≤ upper) :
    (passCut ≤ lower → passCut ≤ latent) ∧ (upper ≤ failCut → latent ≤ failCut) :=
  ⟨fun h => h.trans hl, fun h => hu.trans h⟩

private def mass (p : ℝ) (n j : ℕ) : ℝ :=
  n.choose j * p^j * (1-p)^(n-j)

private theorem massStep (p : ℝ) (n j : ℕ) (hj : j ≤ n) :
    mass p (n+1) (j+1) = p * mass p n j + (1-p)*mass p n (j+1) := by
  by_cases he : j = n
  · subst j
    simp [mass, pow_succ]
    ring
  · have hd : n-j = (n-(j+1))+1 := by omega
    simp only [mass, Nat.choose_succ_succ, Nat.cast_add, Nat.add_sub_add_right]
    rw [hd, pow_succ (1-p), pow_succ p]
    ring

private theorem expectationSum (p : ℝ) (n : ℕ) (f : ℕ → ℝ) :
    iidExpectation p n f = ∑ j ∈ Finset.range (n+1), mass p n j * f j := by
  induction n generalizing f with
  | zero => simp [iidExpectation, mass]
  | succ n ih =>
    rw [iidExpectation, ih, ih, Finset.mul_sum, Finset.mul_sum,
      Finset.sum_range_succ' (fun j => mass p (n+1) j * f j)]
    have shift : (∑ j ∈ Finset.range (n+1), (1-p) * (mass p n j * f j)) =
        (∑ j ∈ Finset.range (n+1), (1-p) * (mass p n (j+1) * f (j+1))) +
          (1-p) * (mass p n 0 * f 0) := by
      rw [Finset.sum_range_succ (fun j => (1-p) * (mass p n (j+1) * f (j+1)))]
      rw [Finset.sum_range_succ' (fun j => (1-p) * (mass p n j * f j))]
      simp [mass]
    rw [shift, ← add_assoc, ← Finset.sum_add_distrib]
    apply congrArg₂ (· + ·)
    · apply Finset.sum_congr rfl
      intro j hj
      rw [massStep p n j (by simpa using Finset.mem_range.mp hj)]
      ring
    · simp [mass, pow_succ]
      ring

theorem closedTail (p : ℝ) (n k : ℕ) :
    tail p n k = ∑ j ∈ (Finset.range (n+1)).filter (k ≤ ·),
      (n.choose j : ℝ) * p^j * (1-p)^(n-j) := by
  rw [← iidTail, expectationSum, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro j hj
  by_cases h : k ≤ j <;> simp [h, mass]

private theorem complementExpectation (p : ℝ) (n : ℕ) (f : ℕ → ℝ) :
    iidExpectation p n (fun j => 1 - f j) = 1 - iidExpectation p n f := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    simp only [iidExpectation]
    rw [ih (fun j => f (j+1)), ih f]
    ring

/-- Exact lower-tail probability of at most u successes under the iid law. -/
theorem iidLowerTail (p : ℝ) (n u : ℕ) :
    iidExpectation p n (fun j => if j ≤ u then 1 else 0) = 1 - tail p n (u+1) := by
  rw [← iidTail, ← complementExpectation]
  congr 1
  funext j
  by_cases h : j ≤ u
  · simp [h, show ¬ u+1 ≤ j by omega]
  · simp [h, show u+1 ≤ j by omega]

/-- On the validity event of a closed reference band, containment certifies
coverage by the frozen interval, and disjointness certifies a miss. -/
theorem referenceDecision {lo hi refLo refHi truth : ℝ}
    (valid : refLo ≤ truth ∧ truth ≤ refHi) :
    ((lo ≤ refLo ∧ refHi ≤ hi) → lo ≤ truth ∧ truth ≤ hi) ∧
      ((refHi < lo ∨ hi < refLo) → ¬ (lo ≤ truth ∧ truth ≤ hi)) := by
  constructor
  · intro inside
    exact ⟨inside.1.trans valid.1, valid.2.trans inside.2⟩
  · intro apart hit
    rcases apart with below | above
    · exact (not_lt_of_ge (hit.1.trans valid.2)) below
    · exact (not_lt_of_ge (valid.1.trans hit.2)) above

/-- Take the conjunction over the predeclared rows. A certified miss
rules out the complete conjunction, even if some other rows are unresolved. -/
theorem jointCounts {Cycle Row : Type*} (cycles : Finset Cycle) (rows : Cycle → Finset Row)
    (definite actual possible : Cycle → Row → Prop)
    (valid : ∀ c ∈ cycles, ∀ i ∈ rows c,
      (definite c i → actual c i) ∧ (actual c i → possible c i)) :
    haveI := Classical.propDecidable
    let count := fun p : Cycle → Row → Prop =>
      (cycles.filter fun c => ∀ i ∈ rows c, p c i).card
    count definite ≤ count actual ∧ count actual ≤ count possible := by
  classical
  dsimp only
  constructor
  · apply Finset.card_le_card
    intro c hc
    simp only [Finset.mem_filter] at hc ⊢
    exact ⟨hc.1, fun i hi => (valid c hc.1 i hi).1 (hc.2 i hi)⟩
  · apply Finset.card_le_card
    intro c hc
    simp only [Finset.mem_filter] at hc ⊢
    exact ⟨hc.1, fun i hi => (valid c hc.1 i hi).2 (hc.2 i hi)⟩

/-- When a wrong observed decision implies the analogous latent decision
on the joint reference-validity event, add the reference risk once. -/
theorem riskWithReferences {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (observedWrong latentWrong invalidReferences : Set Ω)
    (h : observedWrong ⊆ latentWrong ∪ invalidReferences) :
    μ observedWrong ≤ μ latentWrong + μ invalidReferences :=
  (MeasureTheory.measure_mono h).trans (MeasureTheory.measure_union_le _ _)

end CVTL.Holdout.CycleCoverage
