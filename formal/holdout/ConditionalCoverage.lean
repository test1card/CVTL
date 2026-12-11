import CycleCoverage

namespace CVTL.Holdout.ConditionalCoverage
open CycleCoverage Set

/-- History is newest first. At a positive-probability prefix, q gives the
conditional probability of success on the next cycle. -/
abbrev Kernel := List Bool → ℝ

/-- Only conditional probabilities at reachable prefixes strictly before the
fixed horizon require bounds. A branch of probability zero carries no premise. -/
def Bounded (q : Kernel) (l u : ℝ) : ℕ → List Bool → Prop
  | 0, _ => True
  | n+1, h => q h ∈ Icc l u ∧
      (0 < q h → Bounded q l u n (true::h)) ∧ (q h < 1 → Bounded q l u n (false::h))

/-- Finite-tree expectation of a payoff on the number of successes in the
next n cycles. Branch weights may depend on the complete previous history. -/
def expectation (q : Kernel) : ℕ → List Bool → (ℕ → ℝ) → ℝ
  | 0, _, f => f 0
  | n+1, h, f => q h * expectation q n (true::h) (fun j => f (j+1)) +
      (1-q h) * expectation q n (false::h) f

def upperTail (q : Kernel) (n : ℕ) (h : List Bool) (k : ℕ) : ℝ :=
  expectation q n h (fun j => if k ≤ j then 1 else 0)

private theorem always (q : Kernel) (n : ℕ) (h : List Bool) :
    expectation q n h (fun _ => 1) = 1 := by
  induction n generalizing h with
  | zero => rfl
  | succ n ih => simp [expectation, ih]

private theorem complement (q : Kernel) (n : ℕ) (h : List Bool) (f : ℕ → ℝ) :
    expectation q n h (fun j => 1-f j) = 1-expectation q n h f := by
  induction n generalizing h f with
  | zero => rfl
  | succ n ih =>
    simp only [expectation]
    rw [ih (true::h) (fun j => f (j+1)), ih (false::h) f]
    ring

private theorem weightedBranch {w a b : ℝ} (nonneg : 0 ≤ w) (below : 0 < w → a ≤ b) :
    w*a ≤ w*b := by
  rcases nonneg.eq_or_lt with he|hp
  · simp [← he]
  · exact mul_le_mul_of_nonneg_left (below hp) nonneg

private theorem weightOrder {p q a b : ℝ} (pq : p ≤ q) (ba : b ≤ a) :
    p*a+(1-p)*b ≤ q*a+(1-q)*b := by
  nlinarith only [mul_nonneg (sub_nonneg.mpr pq) (sub_nonneg.mpr ba)]

/-- Bound the actual success-count tail by the binomial tails at the two
conditional limits. No common success probability across branches is required. -/
theorem conditionalSandwich {q : Kernel} {l u : ℝ} (lo : 0 ≤ l) (hi : u ≤ 1)
    (n : ℕ) (h : List Bool) (bounded : Bounded q l u n h) (k : ℕ) :
    tail l n k ≤ upperTail q n h k ∧ upperTail q n h k ≤ tail u n k := by
  induction n generalizing h k with
  | zero => cases k <;> simp [upperTail, expectation, tail]
  | succ n ih =>
    obtain ⟨prob, yes, no⟩ := bounded
    have nonneg := lo.trans prob.1
    have atMostOne := prob.2.trans hi
    cases k with
    | zero => simp [upperTail, always, tail]
    | succ k =>
      have step : upperTail q (n+1) h (k+1) =
          q h * upperTail q n (true::h) k + (1-q h) * upperTail q n (false::h) (k+1) := by
        simp [upperTail, expectation]
      rw [step, tail, tail]
      constructor
      · apply (weightOrder prob.1 (stricter lo (prob.1.trans atMostOne) n k)).trans
        exact add_le_add (weightedBranch nonneg (fun hp => (ih _ (yes hp) _).1))
          (weightedBranch (sub_nonneg.mpr atMostOne) (fun hp => (ih _ (no (sub_pos.mp hp)) _).1))
      · apply le_trans _ (weightOrder prob.2 (stricter (nonneg.trans prob.2) hi n k))
        exact add_le_add (weightedBranch nonneg (fun hp => (ih _ (yes hp) _).2))
          (weightedBranch (sub_nonneg.mpr atMostOne) (fun hp => (ih _ (no (sub_pos.mp hp)) _).2))

/-- Fixed-n upper rejection probability under q(history) ≤ p₀. -/
theorem upperRejection {q : Kernel} {p₀ : ℝ} (h₁ : p₀ ≤ 1) (n k : ℕ)
    (null : Bounded q 0 p₀ n []) : upperTail q n [] k ≤ tail p₀ n k :=
  (conditionalSandwich le_rfl h₁ n [] null k).2

/-- Fixed-n lower rejection probability under q(history) ≥ p₀. -/
theorem lowerRejection {q : Kernel} {p₀ : ℝ} (h₀ : 0 ≤ p₀) (n k : ℕ)
    (null : Bounded q p₀ 1 n []) :
    expectation q n [] (fun j => if j ≤ k then 1 else 0) ≤ 1-tail p₀ n (k+1) := by
  have indicators (j : ℕ) : (if j ≤ k then (1:ℝ) else 0) =
      1-(if k+1 ≤ j then 1 else 0) := by
    by_cases h : j ≤ k
    · simp [h, show ¬k+1 ≤ j by omega]
    · simp [h, show k+1 ≤ j by omega]
  simp_rw [indicators]
  rw [complement]
  exact sub_le_sub_left (conditionalSandwich h₀ le_rfl n [] null (k+1)).1 1

/-- Draw once with probability p, then repeat the latest outcome. -/
def sharedBit (p : ℝ) : Kernel
  | [] => p
  | true::_ => 1
  | false::_ => 0

/-- After n+1 cycles all mass lies at zero and at n+1 successes. -/
theorem sharedBitLaw (p : ℝ) (n : ℕ) (f : ℕ → ℝ) :
    expectation (sharedBit p) (n+1) [] f = p*f (n+1)+(1-p)*f 0 := by
  have frozen (b : Bool) (m : ℕ) (h : List Bool) (g : ℕ → ℝ) :
      expectation (sharedBit p) m (b::h) g = g (if b then m else 0) := by
    induction m generalizing h g with
    | zero => cases b <;> rfl
    | succ m ih => cases b <;> simp [expectation, sharedBit, ih]
  simp [expectation, sharedBit, frozen]

/-- At every positive fixed sample size one common bit has all-pass probability
p, whereas independent Bernoulli(p) cycles have all-pass probability p^(n+1). -/
theorem sharedBitAllPass (p : ℝ) (n : ℕ) :
    upperTail (sharedBit p) (n+1) [] (n+1) = p ∧ tail p (n+1) (n+1) = p^(n+1) := by
  refine ⟨by simp [upperTail, sharedBitLaw], ?_⟩
  have onlyLast (m : ℕ) : (Finset.range (m+1)).filter (m ≤ ·) = {m} := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_singleton]
    omega
  rw [closedTail, onlyLast]
  simp

/-- With one shared fair bit on two cycles, both marginal success chances are
1/2, but the all-success probability is 1/2 while the binomial value is 1/4. -/
theorem commonBit :
    let q := sharedBit (1/2)
    q [] = 1/2 ∧ q [] * q [true] + (1-q [])*q [false] = 1/2 ∧
      upperTail q 2 [] 2 = 1/2 ∧ tail (1/2) 2 2 = 1/4 ∧ ¬ Bounded q 0 (1/2) 2 [] := by
  norm_num [sharedBit, upperTail, expectation, tail, Bounded]

/-- At an iid success probability of 95%, 59 is the first all-pass threshold
with an upper tail at most 5%. An upper conditional cap of 95.05% would
already exceed 5% at 59 cycles, even with perfectly valid references. -/
theorem allPassPlanningThreshold :
    (1 / 20 : ℝ) < (19 / 20 : ℝ)^58 ∧
      (19 / 20 : ℝ)^59 ≤ 1 / 20 ∧
      (1 / 20 : ℝ) < (1901 / 2000 : ℝ)^59 := by
  norm_num

end CVTL.Holdout.ConditionalCoverage
