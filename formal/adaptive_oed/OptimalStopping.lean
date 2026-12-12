import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Optimal Stopping Classification & Soundness (OED2 M5)

Formalizes the 4 mutually exclusive stopping states (`Continue`, `TargetReached`,
`DiminishingReturns`, `Incomplete`) and the stopping decision function `decideStop`.

Key proved properties:
1. Mutual exclusivity & strict separation: `DiminishingReturns` and `Incomplete` are NEVER
   classified as `TargetReached` (`diminishingReturns_ne_targetReached`,
   `incomplete_ne_targetReached`, `not_targetMet_of_diminishingReturns`,
   `not_targetMet_of_incomplete`);
2. `TargetReached` holds if and only if ALL required preconditions hold simultaneously:
   `coverage ≥ min_cov ∧ max_sd ≤ target_sd ∧ calibrated = true` (`targetReached_iff`,
   `targetReached_implies_all_preconditions`, `uncalibrated_never_targetReached`);
3. Soundness of diminishing-returns stopping: `DiminishingReturns` implies
   `best_marginal_gain < gain_threshold` (and `allowDiminishingStop = true` and target not met);
4. Soundness of `Incomplete`: implies horizon exhausted or no feasible menu, and target not met.
-/

namespace CVTL.AdaptiveOED.OptimalStopping

/-- Four mutually exclusive stopping verdicts matching PLAN.md §7 and `contracts.py`. -/
inductive StoppingStatus where
  | Continue
  | TargetReached
  | DiminishingReturns
  | Incomplete
  deriving DecidableEq, Repr

/-- Pre-declared stopping criteria fixed before viewing run outcomes. -/
structure StoppingCriteria where
  minCoverage : ℝ
  targetSd : ℝ
  gainThreshold : ℝ
  allowDiminishingStop : Bool

/-- Observable belief/menu diagnostics evaluated at a control tick. -/
structure StoppingInput where
  coverage : ℝ
  maxSd : ℝ
  calibrated : Bool
  bestMarginalGain : ℝ
  horizonExhausted : Bool
  feasibleMenuNonempty : Bool

/-- Conjunction of all required scientific preconditions for `TargetReached`. -/
def TargetPreconditions (crit : StoppingCriteria) (inp : StoppingInput) : Prop :=
  crit.minCoverage ≤ inp.coverage ∧
  inp.maxSd ≤ crit.targetSd ∧
  inp.calibrated = true

open scoped Classical
noncomputable section

/-- Stopping decision function implementing PLAN.md §7 hierarchy:
    1. `TargetReached` iff coverage, uncertainty, and calibration gates ALL pass;
    2. Else `Incomplete` if horizon is exhausted or no feasible action exists;
    3. Else `DiminishingReturns` if permitted and marginal gain is below threshold;
    4. Else `Continue`. -/
def decideStop (crit : StoppingCriteria) (inp : StoppingInput) : StoppingStatus :=
  if TargetPreconditions crit inp then
    StoppingStatus.TargetReached
  else if inp.horizonExhausted || !inp.feasibleMenuNonempty then
    StoppingStatus.Incomplete
  else if crit.allowDiminishingStop ∧ inp.bestMarginalGain < crit.gainThreshold then
    StoppingStatus.DiminishingReturns
  else
    StoppingStatus.Continue

/-! ### Mutual exclusivity and strict separation -/

theorem diminishingReturns_ne_targetReached :
    StoppingStatus.DiminishingReturns ≠ StoppingStatus.TargetReached := by
  decide

theorem incomplete_ne_targetReached :
    StoppingStatus.Incomplete ≠ StoppingStatus.TargetReached := by
  decide

theorem continue_ne_targetReached :
    StoppingStatus.Continue ≠ StoppingStatus.TargetReached := by
  decide

theorem diminishingReturns_ne_incomplete :
    StoppingStatus.DiminishingReturns ≠ StoppingStatus.Incomplete := by
  decide

/-- `TargetReached` occurs if and only if all three preconditions hold simultaneously:
    `coverage ≥ minCoverage ∧ maxSd ≤ targetSd ∧ calibrated = true`. -/
theorem targetReached_iff (crit : StoppingCriteria) (inp : StoppingInput) :
    decideStop crit inp = StoppingStatus.TargetReached ↔
      TargetPreconditions crit inp := by
  unfold decideStop
  split_ifs with h1 h2 h3
  · exact ⟨fun _ => h1, fun _ => rfl⟩
  · exact ⟨False.elim, fun ht => absurd ht h1⟩
  · exact ⟨False.elim, fun ht => absurd ht h1⟩
  · exact ⟨False.elim, fun ht => absurd ht h1⟩

/-- Explicit forward implication: `TargetReached` certifies `coverage ≥ min_cov`,
    `max_sd ≤ target_sd`, and `calibrated = true` simultaneously. -/
theorem targetReached_implies_all_preconditions (crit : StoppingCriteria) (inp : StoppingInput)
    (h : decideStop crit inp = StoppingStatus.TargetReached) :
    crit.minCoverage ≤ inp.coverage ∧ inp.maxSd ≤ crit.targetSd ∧ inp.calibrated = true :=
  (targetReached_iff crit inp).mp h

/-- An uncalibrated belief (`calibrated = false`) is NEVER classified as `TargetReached`. -/
theorem uncalibrated_never_targetReached (crit : StoppingCriteria) (inp : StoppingInput)
    (huncal : inp.calibrated = false) :
    decideStop crit inp ≠ StoppingStatus.TargetReached := by
  intro h
  have hcal := (targetReached_implies_all_preconditions crit inp h).2.2
  rw [huncal] at hcal
  exact Bool.noConfusion hcal

/-- Strict separation: whenever `decideStop` returns `DiminishingReturns`, it is strictly
    distinct from `TargetReached` and at least one target precondition is unmet. -/
theorem diminishingReturns_never_targetReached (crit : StoppingCriteria) (inp : StoppingInput)
    (h : decideStop crit inp = StoppingStatus.DiminishingReturns) :
    decideStop crit inp ≠ StoppingStatus.TargetReached ∧ ¬ TargetPreconditions crit inp := by
  refine ⟨by rw [h]; exact diminishingReturns_ne_targetReached, ?_⟩
  intro ht
  have htr := (targetReached_iff crit inp).mpr ht
  rw [h] at htr
  exact diminishingReturns_ne_targetReached htr

/-- Strict separation: whenever `decideStop` returns `Incomplete`, it is strictly
    distinct from `TargetReached` and at least one target precondition is unmet. -/
theorem incomplete_never_targetReached (crit : StoppingCriteria) (inp : StoppingInput)
    (h : decideStop crit inp = StoppingStatus.Incomplete) :
    decideStop crit inp ≠ StoppingStatus.TargetReached ∧ ¬ TargetPreconditions crit inp := by
  refine ⟨by rw [h]; exact incomplete_ne_targetReached, ?_⟩
  intro ht
  have htr := (targetReached_iff crit inp).mpr ht
  rw [h] at htr
  exact incomplete_ne_targetReached htr

/-- Soundness of diminishing-returns stopping: `decideStop = DiminishingReturns` implies
    `bestMarginalGain < gainThreshold`, `allowDiminishingStop = true`, and target not met. -/
theorem diminishingReturns_sound (crit : StoppingCriteria) (inp : StoppingInput)
    (h : decideStop crit inp = StoppingStatus.DiminishingReturns) :
    inp.bestMarginalGain < crit.gainThreshold ∧
      crit.allowDiminishingStop = true ∧
      ¬ TargetPreconditions crit inp := by
  unfold decideStop at h
  split_ifs at h with h1 h2 h3
  · exact ⟨h3.2, h3.1, h1⟩

/-- Soundness of `Incomplete`: implies either the horizon is exhausted or the feasible
    action menu is empty, and target preconditions are not met. -/
theorem incomplete_sound (crit : StoppingCriteria) (inp : StoppingInput)
    (h : decideStop crit inp = StoppingStatus.Incomplete) :
    (inp.horizonExhausted = true ∨ inp.feasibleMenuNonempty = false) ∧
      ¬ TargetPreconditions crit inp := by
  unfold decideStop at h
  split_ifs at h with h1 h2
  · simp only [Bool.or_eq_true, Bool.not_eq_true'] at h2
    exact ⟨h2, h1⟩

end

end CVTL.AdaptiveOED.OptimalStopping
