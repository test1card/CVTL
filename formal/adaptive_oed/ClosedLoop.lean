import ThermalState
import ObservationLedger
import PosteriorUpdate
import PredictiveRisk
import WindowOptimality
import ControlPolicy
import OptimalStopping
import Mathlib.Data.Rat.Defs
import Mathlib.Data.Rat.Lemmas

/-!
# Closed-Loop Adaptive OED2 Step Soundness & Executable Certificate Checker (OED2 M5)

Integrates all 7 verification modules (`ThermalState`, `ObservationLedger`,
`PosteriorUpdate`, `PredictiveRisk`, `WindowOptimality`, `ControlPolicy`,
`OptimalStopping`) into:
1. `closed_loop_step_sound`: composite theorem certifying that one adaptive OED2 control
   tick simultaneously preserves:
   - real/virtual positive heat capacities, signed energy conservation, and unipolar
     cooling-speed bound;
   - causal deduplicated observation ledger (`NoDup`, zero future leakage, monotonic count);
   - symmetric strictly positive-definite linear-Gaussian precision update with Loewner
     monotonicity;
   - shortest sufficient window minimality or sound `budget_unreachable` verdict;
   - physically admissible control command (optimal over admissible menu or verified safe
     fallback on empty menu / deadline miss);
   - sound stopping classification (`TargetReached` iff all gates pass; `DiminishingReturns`
     and `Incomplete` strictly separated from `TargetReached`);
   - certified error budget transfer from numerical + model + statistical bounds.
2. `checkStepCertificate`: lightweight executable rational/decidable certificate checker
   verified via kernel `decide` on both valid and adversarial (duplicate, future-leakage,
   envelope-violation, false-target-reached) step certificates, together with its soundness
   theorem `checkStepCertificate_sound`.
-/

namespace CVTL.AdaptiveOED.ClosedLoop

open ThermalState ObservationLedger PosteriorUpdate PredictiveRisk WindowOptimality
  ControlPolicy OptimalStopping

/-! ### Composite closed-loop step specification and soundness theorem -/

section CompositeStep

open scoped Classical
noncomputable section

/-- Bundled inputs for one closed-loop adaptive OED2 tick. -/
structure ClosedLoopStepInput (m n nGrid : ℕ) where
  -- Thermal state & step
  realState : RealFixtureState
  virtState : VirtualBodyState
  cp : ℝ → ℝ
  energyStep : RealEnergyStep
  q2LoadW : ℝ
  bgLoadW : ℝ
  -- Causal ledger & new incoming conversions
  tPrev : ℝ
  tNow : ℝ
  hTime : tPrev ≤ tNow
  ledger : Ledger ℝ tPrev
  incoming : List (InputEvent ℝ)
  -- Linear-Gaussian precision update
  priorPrecision : Matrix (Fin n) (Fin n) ℝ
  jacobianH : Matrix (Fin m) (Fin n) ℝ
  noiseRinv : Matrix (Fin m) (Fin m) ℝ
  -- Window error model & discrete feasible grid
  winModel : WindowErrorModel
  winGrid : WindowGrid nGrid
  winTarget : ℝ
  -- Certified target error transfer components
  qHat : ℝ
  qNum : ℝ
  qModel : ℝ
  qTrue : ℝ
  epsNum : ℝ
  epsModel : ℝ
  epsStat : ℝ
  -- Control policy
  limits : AdmissibilityLimits
  cost : Action → ℝ
  menu : List Action
  deadlineMissed : Bool
  -- Stopping rule
  stopCriteria : StoppingCriteria
  stopInput : StoppingInput

/-- Outputs produced by one closed-loop adaptive OED2 tick. -/
structure ClosedLoopStepOutput (n nGrid : ℕ) (tNow : ℝ) where
  updatedLedger : Ledger ℝ tNow
  updatedPrecision : Matrix (Fin n) (Fin n) ℝ
  chosenWindow : Option (Fin (nGrid + 1))
  chosenAction : Action
  stopVerdict : StoppingStatus

/-- Execute one verified closed-loop adaptive OED2 step. -/
def runClosedLoopStep {m n nGrid : ℕ} (inp : ClosedLoopStepInput m n nGrid) :
    ClosedLoopStepOutput n nGrid inp.tNow where
  updatedLedger := inp.ledger.ingest inp.hTime inp.incoming
  updatedPrecision := precisionUpdate inp.priorPrecision (blockObsInfo inp.jacobianH inp.noiseRinv)
  chosenWindow := shortestSufficient inp.winModel inp.winGrid inp.winTarget
  chosenAction := selectAction inp.limits inp.cost inp.menu inp.deadlineMissed
  stopVerdict := decideStop inp.stopCriteria inp.stopInput

/-- Composite closed-loop soundness theorem for one adaptive OED2 step. -/
theorem closed_loop_step_sound {m n nGrid : ℕ} (inp : ClosedLoopStepInput m n nGrid)
    (hRealCap : 0 < inp.realState.capacityJPerK)
    (hVirtCap : 0 < inp.virtState.cMinJPerK ∨
      (0 < inp.virtState.massKg ∧ 0 < inp.cp inp.virtState.tempK))
    (hPriorPD : IsPD inp.priorPrecision)
    (hNoisePSD : IsPSD inp.noiseRinv)
    (hCorridor : inp.limits.CorridorNonempty)
    (hNum : |inp.qHat - inp.qNum| ≤ inp.epsNum)
    (hModel : |inp.qNum - inp.qModel| ≤ inp.epsModel)
    (hStat : |inp.qModel - inp.qTrue| ≤ inp.epsStat) :
    let out := runClosedLoopStep inp
    -- 1. Thermal capacity positivity, signed energy conservation, and unipolar cooling bound
    (0 < inp.realState.capacityJPerK ∧
      0 < virtualCapacity inp.virtState.massKg inp.cp inp.virtState.cMinJPerK inp.virtState.tempK ∧
      inp.energyStep.enthalpyAfterJ - inp.energyStep.enthalpyBeforeJ =
        inp.energyStep.energyInJ - inp.energyStep.energyOutJ ∧
      coolingRate inp.q2LoadW inp.bgLoadW out.chosenAction.powerW inp.realState.capacityJPerK ≤
        freeCoolingRate inp.q2LoadW inp.bgLoadW inp.realState.capacityJPerK) ∧
    -- 2. Causal deduplicated ledger invariants & monotonic unique event count
    (HasUniqueIds out.updatedLedger.events ∧
      IsCausalAt inp.tNow out.updatedLedger.events ∧
      inp.ledger.events.length ≤ out.updatedLedger.events.length) ∧
    -- 3. Linear-Gaussian precision PD preservation & Loewner monotonicity
    (IsPD out.updatedPrecision ∧
      LoewnerLE inp.priorPrecision out.updatedPrecision) ∧
    -- 4. Window optimality / sound budget_unreachable verdict
    ((∀ kStar, out.chosenWindow = some kStar →
        inp.winModel.eval (inp.winGrid.point kStar.1) ≤ inp.winTarget ∧
        ∀ k : Fin (nGrid + 1), inp.winModel.eval (inp.winGrid.point k.1) ≤ inp.winTarget →
          inp.winGrid.point kStar.1 ≤ inp.winGrid.point k.1) ∧
      (out.chosenWindow = none →
        ∀ k : Fin (nGrid + 1), inp.winTarget < inp.winModel.eval (inp.winGrid.point k.1))) ∧
    -- 5. Control admissibility, exact optimality when non-fallback, and deadline safety
    (IsAdmissible inp.limits out.chosenAction ∧
      (inp.deadlineMissed = false →
        ∀ a ∈ inp.menu, IsAdmissible inp.limits a →
          inp.cost out.chosenAction ≤ inp.cost a) ∧
      (inp.deadlineMissed = true → out.chosenAction = safeFallbackAction inp.limits)) ∧
    -- 6. Stopping soundness & strict separation
    ((out.stopVerdict = StoppingStatus.TargetReached ↔
        TargetPreconditions inp.stopCriteria inp.stopInput) ∧
      (out.stopVerdict = StoppingStatus.DiminishingReturns →
        inp.stopInput.bestMarginalGain < inp.stopCriteria.gainThreshold ∧
        out.stopVerdict ≠ StoppingStatus.TargetReached) ∧
      (out.stopVerdict = StoppingStatus.Incomplete →
        out.stopVerdict ≠ StoppingStatus.TargetReached)) ∧
    -- 7. Certified target error budget transfer
    (|inp.qHat - inp.qTrue| ≤ inp.epsNum + inp.epsModel + inp.epsStat) := by
  dsimp only [runClosedLoopStep]
  have hAdm : IsAdmissible inp.limits
      (selectAction inp.limits inp.cost inp.menu inp.deadlineMissed) :=
    selectAction_admissible inp.limits inp.cost inp.menu inp.deadlineMissed hCorridor
  have hPowNonneg : 0 ≤ (selectAction inp.limits inp.cost inp.menu inp.deadlineMissed).powerW :=
    hAdm.1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- 1. Thermal invariants
    refine ⟨hRealCap, virtualCapacity_pos hVirtCap, realStep_energy_conservation inp.energyStep,
      unipolar_cooling_speed_bound hRealCap hPowNonneg⟩
  · -- 2. Causal deduplicated ledger
    exact ⟨(inp.ledger.ingest inp.hTime inp.incoming).nodup,
      (inp.ledger.ingest inp.hTime inp.incoming).causal,
      inp.ledger.ingest_count_mono inp.hTime inp.incoming⟩
  · -- 3. Linear-Gaussian precision update
    exact ⟨block_posterior_pd inp.jacobianH hPriorPD hNoisePSD,
      block_precision_loewner_mono inp.priorPrecision inp.jacobianH hNoisePSD⟩
  · -- 4. Window optimality / budget_unreachable
    refine ⟨fun kStar hk => ?_, fun hnone => (budget_unreachable_sound _ _ _).mp hnone⟩
    have hm := shortestSufficient_minimal inp.winModel inp.winGrid inp.winTarget hk
    exact ⟨hm.1, fun k hkt => (hm.2 k hkt).2⟩
  · -- 5. Control policy admissibility & optimality
    refine ⟨hAdm, ?_, ?_⟩
    · intro hnotmiss a hamem haadm
      rw [hnotmiss]
      exact selectAction_optimal inp.limits inp.cost inp.menu a hamem haadm
    · intro hmiss
      rw [hmiss]
      exact selectAction_deadline_fallback inp.limits inp.cost inp.menu
  · -- 6. Stopping soundness
    refine ⟨targetReached_iff inp.stopCriteria inp.stopInput, ?_, ?_⟩
    · intro hdim
      have hs := diminishingReturns_sound inp.stopCriteria inp.stopInput hdim
      have hsep := diminishingReturns_never_targetReached inp.stopCriteria inp.stopInput hdim
      exact ⟨hs.1, hsep.1⟩
    · intro hinc
      exact (incomplete_never_targetReached inp.stopCriteria inp.stopInput hinc).1
  · -- 7. Certified error budget transfer
    exact certified_error_budget_transfer hNum hModel hStat

end
end CompositeStep

/-! ### Lightweight executable rational certificate checker (`ℚ` / `Bool` / `decide`) -/

/-- Decidable check that a list of `EventId`s has no duplicates. -/
def nodupIds : List EventId → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && nodupIds xs

lemma nodupIds_eq_true_iff : ∀ l : List EventId, nodupIds l = true ↔ l.Nodup
  | [] => by simp [nodupIds]
  | x :: xs => by
      simp only [nodupIds, Bool.and_eq_true, Bool.not_eq_true', List.nodup_cons]
      rw [nodupIds_eq_true_iff xs]
      constructor
      · rintro ⟨hnotc, hnd⟩
        refine ⟨?_, hnd⟩
        intro hx
        have ht : xs.contains x = true := by simp [hx]
        rw [ht] at hnotc
        exact Bool.noConfusion hnotc
      · rintro ⟨hnotm, hnd⟩
        refine ⟨?_, hnd⟩
        cases hc : xs.contains x with
        | false => rfl
        | true =>
            have hx : x ∈ xs := by simpa using hc
            exact absurd hx hnotm

/-- Decidable check that every rational event is locally causal and available by `now`. -/
def allCausalAt (now : ℚ) (events : List (InputEvent ℚ)) : Bool :=
  events.all fun e => decide (e.sampleTime ≤ e.availableTime) && decide (e.availableTime ≤ now)

lemma allCausalAt_eq_true_iff (now : ℚ) (events : List (InputEvent ℚ)) :
    allCausalAt now events = true ↔ IsCausalAt now events := by
  unfold allCausalAt IsCausalAt InputEvent.isAvailableBy
  simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq]

/-- Decidable check that every rational event has nonnegative aperture (`0 ≤ aperture`). -/
def allNonnegAperture (events : List (InputEvent ℚ)) : Bool :=
  events.all fun e => decide (0 ≤ e.aperture)

lemma allNonnegAperture_eq_true_iff (events : List (InputEvent ℚ)) :
    allNonnegAperture events = true ↔ ∀ e ∈ events, 0 ≤ e.aperture := by
  unfold allNonnegAperture
  simp only [List.all_eq_true, decide_eq_true_eq]

/-- Four mutually exclusive window selection statuses matching `contracts.py` / `windows.py`. -/
inductive WindowCertStatus where
  | WithinModelBudget
  | BudgetUnreachable
  | SpanUnreachable
  | Unresolved
  deriving DecidableEq, Repr

/-- Rational window-optimality certificate over the discrete grid `L_k = lMin + k * quantum`. -/
structure WindowCertificate where
  aEff : ℚ
  bEff : ℚ
  dEff : ℚ
  lMin : ℚ
  lMax : ℚ
  quantum : ℚ
  nGrid : ℕ
  chosenIdx : ℕ
  targetErr : ℚ
  domainValid : Bool
  claimedStatus : WindowCertStatus
  deriving Repr

/-- Grid window duration `L_k = lMin + k * quantum` in `ℚ`. -/
def WindowCertificate.point (w : WindowCertificate) (k : ℕ) : ℚ :=
  w.lMin + (k : ℚ) * w.quantum

/-- Surrogate window error `U(L_k) = aEff / L_k + bEff + dEff * L_k` in `ℚ`. -/
def WindowCertificate.evalAt (w : WindowCertificate) (k : ℕ) : ℚ :=
  let L := w.point k
  w.aEff / L + w.bEff + w.dEff * L

/-- Executable O(1) rational verifier for window minimality / unreachability using discrete
    convexity (`WindowOptimality.windowError_forwardDiff_mono` and `windowError_local_min_is_global`). -/
def checkWindowCertificate (w : WindowCertificate) : Bool :=
  match w.claimedStatus with
  | WindowCertStatus.Unresolved =>
      !w.domainValid
  | WindowCertStatus.SpanUnreachable =>
      w.domainValid &&
      decide (0 ≤ w.aEff) &&
      decide (0 ≤ w.bEff) &&
      decide (0 ≤ w.dEff) &&
      decide (0 < w.lMin) &&
      decide (0 < w.quantum) &&
      decide (0 < w.targetErr) &&
      decide (w.lMax < w.lMin)
  | WindowCertStatus.WithinModelBudget =>
      w.domainValid &&
      decide (0 ≤ w.aEff) &&
      decide (0 ≤ w.bEff) &&
      decide (0 ≤ w.dEff) &&
      decide (0 < w.lMin) &&
      decide (0 < w.quantum) &&
      decide (0 < w.targetErr) &&
      decide (w.lMin ≤ w.lMax) &&
      decide (w.point w.nGrid ≤ w.lMax) &&
      decide (w.lMax < w.point (w.nGrid + 1)) &&
      decide (w.chosenIdx ≤ w.nGrid) &&
      decide (w.evalAt w.chosenIdx ≤ w.targetErr) &&
      (decide (w.chosenIdx = 0) || decide (w.targetErr < w.evalAt (w.chosenIdx - 1)))
  | WindowCertStatus.BudgetUnreachable =>
      w.domainValid &&
      decide (0 ≤ w.aEff) &&
      decide (0 ≤ w.bEff) &&
      decide (0 ≤ w.dEff) &&
      decide (0 < w.lMin) &&
      decide (0 < w.quantum) &&
      decide (0 < w.targetErr) &&
      decide (w.lMin ≤ w.lMax) &&
      decide (w.point w.nGrid ≤ w.lMax) &&
      decide (w.lMax < w.point (w.nGrid + 1)) &&
      decide (w.chosenIdx ≤ w.nGrid) &&
      decide (w.targetErr < w.evalAt w.chosenIdx) &&
      (decide (w.chosenIdx = 0) || decide (w.evalAt w.chosenIdx ≤ w.evalAt (w.chosenIdx - 1))) &&
      (decide (w.chosenIdx = w.nGrid) || decide (w.evalAt w.chosenIdx ≤ w.evalAt (w.chosenIdx + 1)))

private lemma eval_le_of_le_left_real {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    {b a : ℕ} (h : a ≤ b)
    (hLeft : ∀ j, j < b → forwardDiff m g j ≤ 0) :
    m.eval (g.point b) ≤ m.eval (g.point a) := by
  induction h with
  | refl => exact le_rfl
  | @step r _ ih =>
      have hr : r < r + 1 := Nat.lt_succ_self r
      have hstep : m.eval (g.point (r + 1)) - m.eval (g.point r) ≤ 0 := hLeft r hr
      have ih' := ih (fun j hj => hLeft j (Nat.lt_trans hj hr))
      linarith

/-- Soundness of the O(1) rational window certificate checker: passing `checkWindowCertificate`
    certifies global shortest-sufficient minimality over all `k : Fin (w.nGrid + 1)` for
    `WithinModelBudget`, global unreachability over all `k : Fin (w.nGrid + 1)` for
    `BudgetUnreachable`, `lMax < lMin` for `SpanUnreachable`, and `domainValid = false` for
    `Unresolved`. -/
theorem checkWindowCertificate_sound (w : WindowCertificate)
    (hok : checkWindowCertificate w = true) :
    (w.claimedStatus = WindowCertStatus.WithinModelBudget →
      w.chosenIdx ≤ w.nGrid ∧
      w.evalAt w.chosenIdx ≤ w.targetErr ∧
      ∀ k : Fin (w.nGrid + 1), w.evalAt k.1 ≤ w.targetErr → w.chosenIdx ≤ k.1) ∧
    (w.claimedStatus = WindowCertStatus.BudgetUnreachable →
      ∀ k : Fin (w.nGrid + 1), w.targetErr < w.evalAt k.1) ∧
    (w.claimedStatus = WindowCertStatus.SpanUnreachable →
      w.lMax < w.lMin) ∧
    (w.claimedStatus = WindowCertStatus.Unresolved →
      w.domainValid = false) := by
  cases hs : w.claimedStatus with
  | Unresolved =>
      simp only [checkWindowCertificate, hs, Bool.not_eq_true'] at hok
      refine ⟨fun h => WindowCertStatus.noConfusion h,
        fun h => WindowCertStatus.noConfusion h,
        fun h => WindowCertStatus.noConfusion h,
        fun _ => hok⟩
  | SpanUnreachable =>
      simp only [checkWindowCertificate, hs, Bool.and_eq_true, decide_eq_true_eq] at hok
      refine ⟨fun h => WindowCertStatus.noConfusion h,
        fun h => WindowCertStatus.noConfusion h,
        fun _ => hok.2,
        fun h => WindowCertStatus.noConfusion h⟩
  | WithinModelBudget =>
      simp only [checkWindowCertificate, hs, Bool.and_eq_true, Bool.or_eq_true,
        decide_eq_true_eq] at hok
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hA⟩, hB⟩, hD⟩, hlMin⟩, hq⟩, _⟩, _⟩, _⟩, _⟩, hIdx⟩, hMet⟩, hMin⟩ := hok
      refine ⟨fun _ => ⟨hIdx, hMet, ?_⟩,
        fun h => WindowCertStatus.noConfusion h,
        fun h => WindowCertStatus.noConfusion h,
        fun h => WindowCertStatus.noConfusion h⟩
      intro k hk
      by_contra hlt
      have hklt : k.1 < w.chosenIdx := Nat.lt_of_not_ge hlt
      have hne0 : w.chosenIdx ≠ 0 := by omega
      have hPrev : w.targetErr < w.evalAt (w.chosenIdx - 1) := by
        rcases hMin with hz | hgt
        · exact absurd hz hne0
        · exact hgt
      let m : WindowErrorModel :=
        { A := (w.aEff : ℝ), B := (w.bEff : ℝ), D := (w.dEff : ℝ),
          hA := by exact_mod_cast hA, hB := by exact_mod_cast hB, hD := by exact_mod_cast hD }
      let g : WindowGrid w.nGrid :=
        { lMin := (w.lMin : ℝ), q := (w.quantum : ℝ),
          hlMin := by exact_mod_cast hlMin, hq := by exact_mod_cast hq }
      have heval : ∀ j : ℕ, (w.evalAt j : ℝ) = m.eval (g.point j) := by
        intro j
        simp only [WindowCertificate.evalAt, WindowCertificate.point, WindowErrorModel.eval,
          WindowGrid.point, m, g]
        push_cast
        rfl
      have hMetR : m.eval (g.point w.chosenIdx) ≤ (w.targetErr : ℝ) := by
        rw [← heval w.chosenIdx]; exact_mod_cast hMet
      have hPrevR : (w.targetErr : ℝ) < m.eval (g.point (w.chosenIdx - 1)) := by
        rw [← heval (w.chosenIdx - 1)]; exact_mod_cast hPrev
      have hkR : m.eval (g.point k.1) ≤ (w.targetErr : ℝ) := by
        rw [← heval k.1]; exact_mod_cast hk
      have hsucc : w.chosenIdx - 1 + 1 = w.chosenIdx := by omega
      have hDiffNeg : forwardDiff m g (w.chosenIdx - 1) ≤ 0 := by
        unfold forwardDiff
        rw [hsucc]
        linarith
      have hlePrev : m.eval (g.point (w.chosenIdx - 1)) ≤ m.eval (g.point k.1) := by
        apply eval_le_of_le_left_real m g (by omega : k.1 ≤ w.chosenIdx - 1)
        intro j hj
        exact le_trans (windowError_forwardDiff_le_of_le m g (by omega : j ≤ w.chosenIdx - 1))
          hDiffNeg
      linarith
  | BudgetUnreachable =>
      simp only [checkWindowCertificate, hs, Bool.and_eq_true, Bool.or_eq_true,
        decide_eq_true_eq] at hok
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hA⟩, hB⟩, hD⟩, hlMin⟩, hq⟩, _⟩, _⟩, _⟩, _⟩, hIdx⟩, hExc⟩, hL⟩, hR⟩ := hok
      refine ⟨fun h => WindowCertStatus.noConfusion h,
        fun _ => ?_,
        fun h => WindowCertStatus.noConfusion h,
        fun h => WindowCertStatus.noConfusion h⟩
      intro k
      let m : WindowErrorModel :=
        { A := (w.aEff : ℝ), B := (w.bEff : ℝ), D := (w.dEff : ℝ),
          hA := by exact_mod_cast hA, hB := by exact_mod_cast hB, hD := by exact_mod_cast hD }
      let g : WindowGrid w.nGrid :=
        { lMin := (w.lMin : ℝ), q := (w.quantum : ℝ),
          hlMin := by exact_mod_cast hlMin, hq := by exact_mod_cast hq }
      have heval : ∀ j : ℕ, (w.evalAt j : ℝ) = m.eval (g.point j) := by
        intro j
        simp only [WindowCertificate.evalAt, WindowCertificate.point, WindowErrorModel.eval,
          WindowGrid.point, m, g]
        push_cast
        rfl
      have hLeftR : w.chosenIdx = 0 ∨ forwardDiff m g (w.chosenIdx - 1) ≤ 0 := by
        rcases hL with hz | hle
        · exact Or.inl hz
        · by_cases h0 : w.chosenIdx = 0
          · exact Or.inl h0
          · right
            have hsucc : w.chosenIdx - 1 + 1 = w.chosenIdx := by omega
            unfold forwardDiff
            rw [hsucc, ← heval w.chosenIdx, ← heval (w.chosenIdx - 1)]
            have hleR : (w.evalAt w.chosenIdx : ℝ) ≤ (w.evalAt (w.chosenIdx - 1) : ℝ) := by
              exact_mod_cast hle
            linarith
      have hRightR : w.chosenIdx = w.nGrid ∨ 0 ≤ forwardDiff m g w.chosenIdx := by
        rcases hR with htop | hle
        · exact Or.inl htop
        · right
          unfold forwardDiff
          rw [← heval (w.chosenIdx + 1), ← heval w.chosenIdx]
          have hleR : (w.evalAt w.chosenIdx : ℝ) ≤ (w.evalAt (w.chosenIdx + 1) : ℝ) := by
            exact_mod_cast hle
          linarith
      have hGlob := windowError_local_min_is_global m g
        ⟨w.chosenIdx, Nat.lt_succ_of_le hIdx⟩ hLeftR hRightR k
      have hExcR : (w.targetErr : ℝ) < m.eval (g.point w.chosenIdx) := by
        rw [← heval w.chosenIdx]; exact_mod_cast hExc
      have hGtR : (w.targetErr : ℝ) < (w.evalAt k.1 : ℝ) := by
        rw [heval k.1]; exact lt_of_lt_of_le hExcR hGlob
      exact_mod_cast hGtR

/-- Finite-menu candidate action with rational interval cost bounds `[costLo, costHi]`. -/
structure MenuOptionCert where
  modeId : String
  powerW : ℚ
  costLo : ℚ
  costHi : ℚ
  admissible : Bool
  deriving Repr

/-- Rational finite-menu optimality certificate (interval-cost non-dominance over admissible options). -/
structure MenuCertificate where
  options : List MenuOptionCert
  chosenModeId : String
  chosenPowerW : ℚ
  chosenCostLo : ℚ
  chosenCostHi : ℚ
  deriving Repr

/-- Actuator operating mode: normal slewed tracking (`Track`) vs latched hard-cutoff trip (`Trip`). -/
inductive ActuatorMode where
  | Track
  | Trip
  deriving DecidableEq, Repr

/-- Rational step certificate emitted by the online OED2 controller/replay for audit. -/
structure StepCertificate where
  -- Thermal capacities and energy balance residual
  cReal : ℚ
  cVirt : ℚ
  dHReal : ℚ
  eIn : ℚ
  eOut : ℚ
  energyTol : ℚ
  -- Causal deduplicated event ledger & history link
  now : ℚ
  events : List (InputEvent ℚ)
  badEvents : List (InputEvent ℚ) := []
  priorLedgerValid : Bool := true
  priorUniqueCount : ℕ := 0
  minRequiredSamples : ℕ := 1
  -- Applied control, physical limits, actuator mode, & deadline-miss fallback flag
  powerW : ℚ
  pEnv : ℚ
  pPrev : ℚ
  slewUp : ℚ
  slewDown : ℚ
  pNoRev : ℚ
  deadlineMissed : Bool := false
  actuatorMode : ActuatorMode := ActuatorMode.Track
  -- Stopping diagnostics & claimed verdict
  coverage : ℚ
  minCoverage : ℚ
  maxSd : ℚ
  targetSd : ℚ
  calibrated : Bool
  bestMarginalGain : ℚ
  gainThreshold : ℚ
  allowDiminishingStop : Bool
  horizonExhausted : Bool
  feasibleMenuNonempty : Bool
  claimedStop : StoppingStatus
  -- Optional rational window-optimality and finite-menu certificates
  windowCert : Option WindowCertificate := none
  menuCert : Option MenuCertificate := none
  deriving Repr

/-- Number of accepted good-quality events in the current batch. -/
def acceptedCount (c : StepCertificate) : ℕ :=
  (c.events.filter (·.isGood)).length

/-- Verified safe fallback power in `ℚ`: `max 0 (pPrev - slewDown)`. -/
def safeFallbackPowerRat (c : StepCertificate) : ℚ :=
  max 0 (c.pPrev - c.slewDown)

/-- Decidable check that a rational power command satisfies all physical admissibility bounds. -/
def isAdmissiblePowerRat (c : StepCertificate) (p : ℚ) : Bool :=
  decide (0 ≤ p) &&
  decide (p ≤ c.pEnv) &&
  decide (c.pPrev - c.slewDown ≤ p) &&
  decide (p ≤ c.pPrev + c.slewUp) &&
  decide (p ≤ c.pNoRev)

/-- Decidable check that the chosen action is an admissible, non-dominated interval-cost winner
    of the finite menu (reduces to exact `argmin` when `costLo = costHi`). -/
def checkMenuCertificate (c : StepCertificate) (m : MenuCertificate) : Bool :=
  let optionsWellFormed :=
    m.options.all fun o =>
      decide (o.costLo ≤ o.costHi) &&
      decide (o.admissible = isAdmissiblePowerRat c o.powerW)
  let chosenMatches :=
    decide (m.chosenPowerW = c.powerW) &&
    decide (m.chosenCostLo ≤ m.chosenCostHi) &&
    m.options.any fun o =>
      o.admissible &&
      decide (o.modeId = m.chosenModeId) &&
      decide (o.powerW = m.chosenPowerW) &&
      decide (o.costLo = m.chosenCostLo) &&
      decide (o.costHi = m.chosenCostHi)
  let nonDominated :=
    m.options.all fun o =>
      !o.admissible || decide (m.chosenCostLo ≤ o.costHi)
  optionsWellFormed && chosenMatches && nonDominated

/-- Decidable stopping-verdict consistency check on rational diagnostics, including
    accumulated-history validity and minimum sample count for `TargetReached`. -/
def decideStopRat (c : StepCertificate) : StoppingStatus :=
  if c.minCoverage ≤ c.coverage ∧
     c.maxSd ≤ c.targetSd ∧
     c.calibrated = true ∧
     c.priorLedgerValid = true ∧
     c.minRequiredSamples ≤ c.priorUniqueCount + acceptedCount c then
    StoppingStatus.TargetReached
  else if c.horizonExhausted || !c.feasibleMenuNonempty then
    StoppingStatus.Incomplete
  else if c.allowDiminishingStop ∧ c.bestMarginalGain < c.gainThreshold then
    StoppingStatus.DiminishingReturns
  else
    StoppingStatus.Continue

/-- Executable certificate verifier over rational/decidable step bounds. -/
def checkStepCertificate (c : StepCertificate) : Bool :=
  let thermalOk :=
    decide (0 < c.cReal) &&
    decide (0 < c.cVirt) &&
    decide (0 ≤ c.energyTol) &&
    decide (-c.energyTol ≤ c.dHReal - (c.eIn - c.eOut)) &&
    decide (c.dHReal - (c.eIn - c.eOut) ≤ c.energyTol)
  let rangeOk :=
    decide (0 ≤ c.coverage) &&
    decide (c.coverage ≤ 1) &&
    decide (0 ≤ c.minCoverage) &&
    decide (c.minCoverage ≤ 1) &&
    decide (0 ≤ c.maxSd) &&
    decide (0 < c.targetSd) &&
    decide (0 < c.minRequiredSamples) &&
    decide (0 ≤ c.pEnv) &&
    decide (0 ≤ c.pPrev) &&
    decide (0 ≤ c.slewUp) &&
    decide (0 ≤ c.slewDown) &&
    decide (0 ≤ c.pNoRev)
  let ledgerOk :=
    nodupIds ((c.events ++ c.badEvents).map (·.id)) &&
    allCausalAt c.now c.events &&
    allCausalAt c.now c.badEvents &&
    allNonnegAperture c.events &&
    allNonnegAperture c.badEvents &&
    (c.priorLedgerValid || !c.events.isEmpty) &&
    (decide (c.priorUniqueCount = 0) || c.priorLedgerValid)
  let controlOk := match c.actuatorMode with
    | ActuatorMode.Track =>
        isAdmissiblePowerRat c c.powerW &&
        (!c.deadlineMissed || decide (c.powerW = safeFallbackPowerRat c))
    | ActuatorMode.Trip =>
        decide (c.powerW = 0)
  let stopOk := decide (c.claimedStop = decideStopRat c)
  let windowOk := match c.windowCert with
    | none => true
    | some w => checkWindowCertificate w
  let menuOk := match c.menuCert with
    | none => true
    | some m =>
        if c.deadlineMissed || decide (c.actuatorMode = ActuatorMode.Trip) then true
        else checkMenuCertificate c m
  thermalOk && rangeOk && ledgerOk && controlOk && stopOk && windowOk && menuOk

/-- Soundness of the executable rational certificate checker:
    `checkStepCertificate c = true` implies every semantic thermal, range, ledger/history,
    aperture, control (`Track` slew/envelope/fallback or `Trip` hard-cutoff `powerW = 0`),
    stopping, window-optimality, and finite-menu invariant holds mathematically. -/
theorem checkStepCertificate_sound (c : StepCertificate)
    (hok : checkStepCertificate c = true) :
    (0 < c.cReal ∧ 0 < c.cVirt ∧ |c.dHReal - (c.eIn - c.eOut)| ≤ c.energyTol) ∧
    (0 ≤ c.coverage ∧ c.coverage ≤ 1 ∧ 0 ≤ c.maxSd ∧ 0 < c.targetSd ∧
      0 < c.minRequiredSamples) ∧
    (HasUniqueIds (c.events ++ c.badEvents) ∧
      IsCausalAt c.now c.events ∧ IsCausalAt c.now c.badEvents ∧
      (∀ e ∈ c.events, 0 ≤ e.aperture) ∧ (∀ e ∈ c.badEvents, 0 ≤ e.aperture) ∧
      (c.events = [] → c.priorLedgerValid = true)) ∧
    ((c.actuatorMode = ActuatorMode.Track →
        0 ≤ c.powerW ∧ c.powerW ≤ c.pEnv ∧
        c.pPrev - c.slewDown ≤ c.powerW ∧ c.powerW ≤ c.pPrev + c.slewUp ∧
        c.powerW ≤ c.pNoRev ∧
        (c.deadlineMissed = true → c.powerW = safeFallbackPowerRat c)) ∧
      (c.actuatorMode = ActuatorMode.Trip →
        c.powerW = 0 ∧ c.powerW ≤ c.pEnv ∧ c.powerW ≤ c.pNoRev)) ∧
    (c.claimedStop = decideStopRat c) ∧
    (c.claimedStop = StoppingStatus.TargetReached →
      c.minCoverage ≤ c.coverage ∧ c.maxSd ≤ c.targetSd ∧ c.calibrated = true ∧
      c.priorLedgerValid = true ∧ c.minRequiredSamples ≤ c.priorUniqueCount + acceptedCount c) ∧
    (∀ w, c.windowCert = some w → checkWindowCertificate w = true) ∧
    (∀ m, c.menuCert = some m → c.deadlineMissed = false →
      c.actuatorMode = ActuatorMode.Track → checkMenuCertificate c m = true) := by
  unfold checkStepCertificate at hok
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hcr, hcv⟩, _⟩, heLo⟩, heHi⟩,
    ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hcov0, hcov1⟩, _⟩, _⟩, hsd0⟩, htsd⟩, hminS⟩, hpenv0⟩, _⟩, _⟩, _⟩, hpnr0⟩⟩,
    ⟨⟨⟨⟨⟨⟨hnd, hca⟩, hcaBad⟩, hap⟩, hapBad⟩, hhist⟩, _⟩⟩,
    hctrl⟩,
    hstop⟩, hwin⟩, hmenu⟩ := hok
  refine ⟨⟨hcr, hcv, abs_le.mpr ⟨heLo, heHi⟩⟩,
    ⟨hcov0, hcov1, hsd0, htsd, hminS⟩,
    ⟨(nodupIds_eq_true_iff _).mp hnd,
      (allCausalAt_eq_true_iff _ _).mp hca,
      (allCausalAt_eq_true_iff _ _).mp hcaBad,
      (allNonnegAperture_eq_true_iff _).mp hap,
      (allNonnegAperture_eq_true_iff _).mp hapBad,
      ?_⟩,
    ⟨?_, ?_⟩,
    hstop, ?_, ?_, ?_⟩
  · intro hemp
    rcases hhist with hvalid | hne
    · exact hvalid
    · simp [hemp] at hne
  · intro htrack
    rw [htrack] at hctrl
    unfold isAdmissiblePowerRat at hctrl
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hctrl
    obtain ⟨⟨⟨⟨⟨hp0, hpenv⟩, hpdn⟩, hpup⟩, hpnr⟩, hdl⟩ := hctrl
    refine ⟨hp0, hpenv, hpdn, hpup, hpnr, ?_⟩
    intro hmiss
    rcases hdl with hnot | heq
    · rw [hmiss] at hnot; exact Bool.noConfusion hnot
    · exact heq
  · intro htrip
    rw [htrip] at hctrl
    simp only [decide_eq_true_eq] at hctrl
    exact ⟨hctrl, by rw [hctrl]; exact hpenv0, by rw [hctrl]; exact hpnr0⟩
  · intro htr
    rw [hstop] at htr
    unfold decideStopRat at htr
    split_ifs at htr with h1 h2 h3
    · exact h1
  · intro w hw
    rw [hw] at hwin
    exact hwin
  · intro m hm hndmiss htrack
    rw [hm, hndmiss, htrack] at hmenu
    simpa using hmenu

/-! ### Kernel-verified executable certificate tests (`by decide +kernel`) -/

abbrev sampleEvent1 : InputEvent ℚ :=
  { id := ⟨"T2", 101⟩, sampleTime := 10, availableTime := mkRat 51 5,
    aperture := mkRat 1 10, value := 42, isGood := true }

abbrev sampleEvent2 : InputEvent ℚ :=
  { id := ⟨"T2", 102⟩, sampleTime := 11, availableTime := mkRat 56 5,
    aperture := mkRat 1 10, value := 41, isGood := true }

abbrev sampleNegApertureEvent : InputEvent ℚ :=
  { id := ⟨"T2", 103⟩, sampleTime := 11, availableTime := mkRat 57 5,
    aperture := mkRat (-1) 10, value := 0, isGood := false }

abbrev sampleValidCert : StepCertificate :=
  { cReal := 120
    cVirt := 25
    dHReal := -5
    eIn := 10
    eOut := 15
    energyTol := mkRat 1 1000
    now := 12
    events := [sampleEvent1, sampleEvent2]
    badEvents := []
    priorLedgerValid := true
    priorUniqueCount := 100
    minRequiredSamples := 10
    powerW := 5
    pEnv := 38
    pPrev := 6
    slewUp := mkRat 1 2
    slewDown := 2
    pNoRev := 12
    deadlineMissed := false
    coverage := 1
    minCoverage := mkRat 19 20
    maxSd := mkRat 1 10
    targetSd := mkRat 3 20
    calibrated := true
    bestMarginalGain := mkRat 1 100
    gainThreshold := mkRat 1 20
    allowDiminishingStop := true
    horizonExhausted := false
    feasibleMenuNonempty := true
    claimedStop := StoppingStatus.TargetReached }

/-- Valid closed-loop step certificate passes executable kernel verification. -/
theorem sampleValidCert_passes : checkStepCertificate sampleValidCert = true := by
  decide +kernel

/-- Duplicate conversion ID is rejected by the executable certificate checker. -/
theorem sampleBadDupCert_rejected :
    checkStepCertificate { sampleValidCert with events := [sampleEvent1, sampleEvent1] } = false := by
  decide +kernel

/-- Future event (`availableTime > now`) is rejected by the executable certificate checker. -/
theorem sampleBadFutureCert_rejected :
    checkStepCertificate { sampleValidCert with now := 11 } = false := by
  decide +kernel

/-- Uncalibrated belief claiming `TargetReached` is rejected by the executable checker. -/
theorem sampleBadStopCert_rejected :
    checkStepCertificate { sampleValidCert with calibrated := false } = false := by
  decide +kernel

/-- Power command violating no-reversal bound is rejected by the executable checker. -/
theorem sampleBadPowerCert_rejected :
    checkStepCertificate { sampleValidCert with powerW := 15, pPrev := 15 } = false := by
  decide +kernel

/-- Audit counterexample (a1): empty event list without validated prior history is rejected. -/
theorem sampleBadEmptyNoPrior_rejected :
    checkStepCertificate
      { sampleValidCert with
        events := [], priorLedgerValid := false, priorUniqueCount := 0 } = false := by
  decide +kernel

/-- Audit counterexample (a2): claiming `TargetReached` below `minRequiredSamples` is rejected. -/
theorem sampleBadBelowMinSamples_rejected :
    checkStepCertificate
      { sampleValidCert with
        events := [], priorLedgerValid := true, priorUniqueCount := 5,
        minRequiredSamples := 10 } = false := by
  decide +kernel

/-- Audit counterexample (b): out-of-range `coverage = 2` and `maxSd = -1` with empty events is rejected. -/
theorem sampleBadRangeCoverageMaxSd_rejected :
    checkStepCertificate
      { sampleValidCert with
        events := [], coverage := 2, maxSd := -1 } = false := by
  decide +kernel

/-- Audit counterexample (c): negative aperture (`aperture < 0`) in `badEvents` is rejected. -/
theorem sampleBadNegativeAperture_rejected :
    checkStepCertificate
      { sampleValidCert with badEvents := [sampleNegApertureEvent] } = false := by
  decide +kernel

/-- Valid deadline-miss fallback (`powerW = max 0 (pPrev - slewDown) = 4`) passes verification. -/
theorem sampleValidDeadlineFallback_passes :
    checkStepCertificate
      { sampleValidCert with deadlineMissed := true, powerW := 4 } = true := by
  decide +kernel

/-- Deadline miss with non-fallback power (`5 ≠ 4`) is rejected. -/
theorem sampleBadDeadlineFallback_rejected :
    checkStepCertificate
      { sampleValidCert with deadlineMissed := true, powerW := 5 } = false := by
  decide +kernel

abbrev sampleValidWindowCert : WindowCertificate :=
  { aEff := 2
    bEff := mkRat 1 20
    dEff := mkRat 1 500
    lMin := 10
    lMax := 30
    quantum := 2
    nGrid := 10
    chosenIdx := 4
    targetErr := mkRat 1 5
    domainValid := true
    claimedStatus := WindowCertStatus.WithinModelBudget }

/-- Valid shortest-sufficient window certificate (`L_4 = 18`: `U(16) > 0.2 ≥ U(18)`) passes. -/
theorem sampleValidCertWithWindow_passes :
    checkStepCertificate { sampleValidCert with windowCert := some sampleValidWindowCert } = true := by
  decide +kernel

/-- Non-minimal window index (`chosenIdx = 5` when `chosenIdx = 4` already met target) is rejected. -/
theorem sampleBadNonMinimalWindow_rejected :
    checkStepCertificate
      { sampleValidCert with
        windowCert := some { sampleValidWindowCert with chosenIdx := 5 } } = false := by
  decide +kernel

abbrev sampleValidMenuCert : MenuCertificate :=
  { options :=
      [ { modeId := "hold_pace", powerW := 5, costLo := mkRat 9 10, costHi := 1, admissible := true },
        { modeId := "slow_brake", powerW := 6, costLo := mkRat 19 20, costHi := mkRat 11 10, admissible := true },
        { modeId := "over_limit", powerW := 45, costLo := 0, costHi := 0, admissible := false } ]
    chosenModeId := "hold_pace"
    chosenPowerW := 5
    chosenCostLo := mkRat 9 10
    chosenCostHi := 1 }

/-- Valid finite-menu interval-cost winner passes kernel verification. -/
theorem sampleValidCertWithMenu_passes :
    checkStepCertificate { sampleValidCert with menuCert := some sampleValidMenuCert } = true := by
  decide +kernel

/-- Strictly dominated finite-menu choice is rejected by kernel verification. -/
theorem sampleBadDominatedMenu_rejected :
    checkStepCertificate
      { sampleValidCert with
        powerW := 6
        menuCert := some
          { options :=
              [ { modeId := "hold_pace", powerW := 5, costLo := mkRat 1 2, costHi := mkRat 3 5, admissible := true },
                { modeId := "slow_brake", powerW := 6, costLo := mkRat 9 10, costHi := 1, admissible := true } ]
            chosenModeId := "slow_brake"
            chosenPowerW := 6
            chosenCostLo := mkRat 9 10
            chosenCostHi := 1 } } = false := by
  decide +kernel

/-! ### Executable whole-trace chain verifier (`checkTraceChain`) -/

/-- Active decision steps (`claimedStop ≠ Incomplete ∧ ¬deadlineMissed ∧ actuatorMode = Track`)
    must carry both window-optimality and finite-menu certificates. -/
def activeStepHasSubcerts (c : StepCertificate) : Bool :=
  if decide (c.claimedStop ≠ StoppingStatus.Incomplete) &&
     !c.deadlineMissed &&
     decide (c.actuatorMode = ActuatorMode.Track) then
    c.windowCert.isSome && c.menuCert.isSome
  else
    true

/-- Pairwise step-to-step chain invariant:
    1. Strictly increasing timestamps (`c₁.now < c₂.now`);
    2. Exact cumulative unique-sample linking (`c₂.priorUniqueCount = c₁.priorUniqueCount + acceptedCount c₁`);
    3. Exact actuator power continuity (`c₂.pPrev = c₁.powerW`);
    4. `Trip` latching: once `c₁.actuatorMode = Trip`, `c₂` must stay in `Trip` with `c₂.powerW = 0`. -/
def checkChainLinks : List StepCertificate → Bool
  | [] => true
  | [_] => true
  | c₁ :: c₂ :: rest =>
      decide (c₁.now < c₂.now) &&
      decide (c₂.priorUniqueCount = c₁.priorUniqueCount + acceptedCount c₁) &&
      decide (c₂.pPrev = c₁.powerW) &&
      (decide (c₁.actuatorMode = ActuatorMode.Track) ||
        (decide (c₂.actuatorMode = ActuatorMode.Trip) && decide (c₂.powerW = 0))) &&
      checkChainLinks (c₂ :: rest)

/-- Soundness of `Trip` latching: once any step enters `ActuatorMode.Trip`, every subsequent
    step in a verified chain remains latched in `ActuatorMode.Trip` with `powerW = 0`. -/
theorem checkChainLinks_trip_latches :
    ∀ (c₁ : StepCertificate) (rest : List StepCertificate),
      checkChainLinks (c₁ :: rest) = true →
      c₁.actuatorMode = ActuatorMode.Trip →
      ∀ c ∈ rest, c.actuatorMode = ActuatorMode.Trip ∧ c.powerW = 0
  | _, [], _, _, _, hc => by simp at hc
  | c₁, c₂ :: rest, hok, htrip, c, hc => by
      simp only [checkChainLinks, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hok
      obtain ⟨⟨⟨⟨_, _⟩, _⟩, hlatch⟩, hrest⟩ := hok
      have hc2 : c₂.actuatorMode = ActuatorMode.Trip ∧ c₂.powerW = 0 := by
        rcases hlatch with htrack | hboth
        · rw [htrip] at htrack; exact ActuatorMode.noConfusion htrack
        · exact hboth
      rcases List.mem_cons.mp hc with rfl | hmem
      · exact hc2
      · exact checkChainLinks_trip_latches c₂ rest hrest hc2.1 c hmem

/-- Power continuity between consecutive steps in a verified chain. -/
theorem checkChainLinks_power_continuity {c₁ c₂ : StepCertificate} {rest : List StepCertificate}
    (hok : checkChainLinks (c₁ :: c₂ :: rest) = true) :
    c₂.pPrev = c₁.powerW := by
  simp only [checkChainLinks, Bool.and_eq_true, decide_eq_true_eq] at hok
  exact hok.1.1.2

/-- All `(channel, conversionId)` event IDs appearing across every step in a trace chain. -/
def chainEventIds (certs : List StepCertificate) : List EventId :=
  (certs.flatMap fun c => c.events ++ c.badEvents).map (·.id)

/-- Executable whole-trace chain verifier:
    - rejects empty traces (`[]`);
    - requires `c₀.priorUniqueCount = 0` when `requireFreshStart = true`;
    - requires every step to pass `checkStepCertificate` and `activeStepHasSubcerts`;
    - enforces strictly monotonic `now`, cumulative `priorUniqueCount`, `pPrev` continuity,
      and `Trip` latching;
    - enforces global cross-step deduplication of `(channel, conversionId)`. -/
def checkTraceChain (certs : List StepCertificate) (requireFreshStart : Bool := true) : Bool :=
  match certs with
  | [] => false
  | c₀ :: _ =>
      (!requireFreshStart || decide (c₀.priorUniqueCount = 0)) &&
      certs.all (fun c => checkStepCertificate c && activeStepHasSubcerts c) &&
      checkChainLinks certs &&
      nodupIds (chainEventIds certs)

/-- Soundness of `checkTraceChain`: passing implies non-emptiness, fresh-start initial count `0`,
    per-step certificate & active sub-certificate validity, pairwise monotonic/cumulative/power/latch
    links, and global cross-step `Nodup` of all `(channel, conversionId)` pairs. -/
theorem checkTraceChain_sound (certs : List StepCertificate) (requireFreshStart : Bool)
    (hok : checkTraceChain certs requireFreshStart = true) :
    certs ≠ [] ∧
    (requireFreshStart = true → ∀ c₀, certs.head? = some c₀ → c₀.priorUniqueCount = 0) ∧
    (∀ c ∈ certs, checkStepCertificate c = true ∧ activeStepHasSubcerts c = true) ∧
    checkChainLinks certs = true ∧
    (chainEventIds certs).Nodup := by
  cases certs with
  | nil =>
      simp [checkTraceChain] at hok
  | cons c₀ rest =>
      simp only [checkTraceChain, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
        List.all_eq_true, decide_eq_true_eq] at hok
      obtain ⟨⟨⟨hfresh, hall⟩, hlinks⟩, hnd⟩ := hok
      refine ⟨List.cons_ne_nil c₀ rest, ?_, hall, hlinks, (nodupIds_eq_true_iff _).mp hnd⟩
      intro hreq c hhead
      simp only [List.head?_cons, Option.some.injEq] at hhead
      subst hhead
      rcases hfresh with hfalse | hzero
      · rw [hreq] at hfalse
        exact Bool.noConfusion hfalse
      · exact hzero

abbrev sampleChainMenuCert : MenuCertificate :=
  { options :=
      [ { modeId := "hold_pace", powerW := 5, costLo := mkRat 9 10, costHi := 1, admissible := true },
        { modeId := "slow_brake", powerW := mkRat 11 2, costLo := mkRat 19 20, costHi := mkRat 11 10, admissible := true },
        { modeId := "over_limit", powerW := 45, costLo := 0, costHi := 0, admissible := false } ]
    chosenModeId := "hold_pace"
    chosenPowerW := 5
    chosenCostLo := mkRat 9 10
    chosenCostHi := 1 }

abbrev sampleChainStep0 : StepCertificate :=
  { sampleValidCert with
    now := 12
    events := [sampleEvent1, sampleEvent2]
    priorLedgerValid := true
    priorUniqueCount := 0
    minRequiredSamples := 4
    pPrev := 5
    powerW := 5
    claimedStop := StoppingStatus.Continue
    allowDiminishingStop := false
    windowCert := some sampleValidWindowCert
    menuCert := some sampleChainMenuCert }

abbrev sampleEvent3 : InputEvent ℚ :=
  { id := ⟨"T2", 104⟩, sampleTime := 13, availableTime := mkRat 66 5,
    aperture := mkRat 1 10, value := 40, isGood := true }

abbrev sampleEvent4 : InputEvent ℚ :=
  { id := ⟨"T2", 105⟩, sampleTime := 14, availableTime := mkRat 71 5,
    aperture := mkRat 1 10, value := 39, isGood := true }

abbrev sampleChainStep1 : StepCertificate :=
  { sampleValidCert with
    now := 15
    events := [sampleEvent3, sampleEvent4]
    priorLedgerValid := true
    priorUniqueCount := 2
    minRequiredSamples := 4
    pPrev := 5
    powerW := 5
    claimedStop := StoppingStatus.TargetReached
    windowCert := some sampleValidWindowCert
    menuCert := some sampleChainMenuCert }

/-- Valid 2-step fresh-start chain passes kernel `checkTraceChain`. -/
theorem sampleValidChain_passes :
    checkTraceChain [sampleChainStep0, sampleChainStep1] true = true := by
  decide +kernel

/-- Probe 1: empty trace chain `[]` is rejected by `checkTraceChain`. -/
theorem sampleEmptyChain_rejected :
    checkTraceChain [] true = false := by
  decide +kernel

/-- Probe 2: duplicate step `[c, c]` is rejected by `checkTraceChain`. -/
theorem sampleDuplicateStepChain_rejected :
    checkTraceChain [sampleChainStep0, sampleChainStep0] true = false := by
  decide +kernel

/-- Probe 3: single step with `windowCert = none`, `menuCert = none`, `events = []`,
    `priorUniqueCount = 1000000` is rejected by `checkTraceChain`. -/
theorem sampleBogusSingleStepChain_rejected :
    checkTraceChain
      [{ sampleValidCert with
          events := [], priorUniqueCount := 1000000,
          windowCert := none, menuCert := none }] true = false := by
  decide +kernel

/-- Astra counterexample 1: standalone `checkTraceChain` rejects a chain containing a step
    with negative `cReal = -1`. -/
theorem sampleBadStepCRealInChain_rejected :
    checkTraceChain [{ sampleChainStep0 with cReal := (-1 : ℚ) }] true = false := by
  decide +kernel

/-- Power discontinuity (`c₂.pPrev ≠ c₁.powerW`) is rejected by `checkTraceChain`. -/
theorem samplePowerDiscontinuity_rejected :
    checkTraceChain [sampleChainStep0, { sampleChainStep1 with pPrev := 6 }] true = false := by
  decide +kernel

abbrev sampleTripStep1 : StepCertificate :=
  { sampleChainStep1 with
    now := 15
    pPrev := 5
    powerW := 0
    slewDown := 2
    actuatorMode := ActuatorMode.Trip
    claimedStop := StoppingStatus.Continue
    allowDiminishingStop := false
    minRequiredSamples := 10
    windowCert := none
    menuCert := none }

abbrev sampleTripStep2 : StepCertificate :=
  { sampleChainStep1 with
    now := 18
    events := []
    priorUniqueCount := 4
    pPrev := 0
    powerW := 0
    slewDown := 2
    actuatorMode := ActuatorMode.Trip
    claimedStop := StoppingStatus.Incomplete
    horizonExhausted := true
    minRequiredSamples := 10
    windowCert := none
    menuCert := none }

/-- `ActuatorMode.Trip` allows immediate hard-cutoff `powerW = 0` bypassing `slewDown` (`5 → 0`)
    and latches `Trip` with `powerW = 0` on subsequent steps. -/
theorem sampleTripBypassesSlewDown_and_latches_passes :
    checkTraceChain [sampleChainStep0, sampleTripStep1, sampleTripStep2] true = true := by
  decide +kernel

/-- Attempting to unlatch from `ActuatorMode.Trip` back to `ActuatorMode.Track` is rejected. -/
theorem sampleTripUnlatch_rejected :
    checkTraceChain
      [sampleChainStep0, sampleTripStep1,
        { sampleTripStep2 with actuatorMode := ActuatorMode.Track }] true = false := by
  decide +kernel

/-! ### Terminal Release Verification (`checkTerminalRelease`), distinct from prefix validity -/

/-- All good-quality `T2` temperature values recorded in accepted events across the chain. -/
def chainGoodT2Values (certs : List StepCertificate) : List ℚ :=
  ((certs.flatMap (·.events)).filter fun e => decide (e.id.channel = "T2") && e.isGood).map
    (·.value)

/-- Insert a rational into an ascending-sorted list. -/
def insertRat (x : ℚ) : List ℚ → List ℚ
  | [] => [x]
  | y :: ys => if decide (x ≤ y) then x :: y :: ys else y :: insertRat x ys

/-- Ascending insertion sort over `List ℚ`. -/
def sortRats : List ℚ → List ℚ
  | [] => []
  | x :: xs => insertRat x (sortRats xs)

/-- Check that every consecutive gap in a list satisfies `b - a ≤ maxGap`. -/
def consecutiveGapsBounded (maxGap : ℚ) : List ℚ → Bool
  | [] => true
  | [_] => true
  | a :: b :: rest => decide (b - a ≤ maxGap) && consecutiveGapsBounded maxGap (b :: rest)

/-- Checks that actual certified `T2` observations across the chain span both the cold bound
    (`≤ tColdMax`) and warm bound (`≥ tWarmMin`) AND have no interior temperature gap
    exceeding `maxAllowedGap` across `[tColdMax, tWarmMin]`. -/
def hasColdWarmAndInteriorT2Support
    (certs : List StepCertificate) (tColdMax tWarmMin maxAllowedGap : ℚ) : Bool :=
  decide (tColdMax < tWarmMin) &&
  decide (0 < maxAllowedGap) &&
  let vals := chainGoodT2Values certs
  let interior := vals.filter fun t => decide (tColdMax ≤ t) && decide (t ≤ tWarmMin)
  let grid := [tColdMax] ++ sortRats interior ++ [tWarmMin]
  vals.any (fun t => decide (t ≤ tColdMax)) &&
  vals.any (fun t => decide (tWarmMin ≤ t)) &&
  consecutiveGapsBounded maxAllowedGap grid

/-- Exact terminal stopping progression: every strictly earlier step is `Continue`, and the
    final step is `TargetReached` (rejects empty chains and any non-`TargetReached` end). -/
def allPrefixStepsContinue : List StepCertificate → Bool
  | [] => false
  | [last] => decide (last.claimedStop = StoppingStatus.TargetReached)
  | c :: rest =>
      decide (c.claimedStop = StoppingStatus.Continue) &&
      allPrefixStepsContinue rest

lemma allPrefixStepsContinue_last :
    ∀ certs : List StepCertificate,
      allPrefixStepsContinue certs = true →
      ∃ last, certs.getLast? = some last ∧ last.claimedStop = StoppingStatus.TargetReached
  | [], h => by simp [allPrefixStepsContinue] at h
  | [last], h => by
      simp only [allPrefixStepsContinue, decide_eq_true_eq] at h
      exact ⟨last, rfl, h⟩
  | c₁ :: c₂ :: rest, h => by
      simp only [allPrefixStepsContinue, Bool.and_eq_true] at h
      obtain ⟨last, hlast, htr⟩ := allPrefixStepsContinue_last (c₂ :: rest) h.2
      exact ⟨last, by simpa [List.getLast?_cons_cons] using hlast, htr⟩

/-- Executable terminal-release verifier (strictly stronger than prefix validity `checkTraceChain`):
    1. Whole-trace chain integrity passes (`checkTraceChain`);
    2. All prefix steps are `Continue` and the final step is `TargetReached`;
    3. Certified `T2` events span `[tColdMax, tWarmMin]` with every interior gap
       `≤ maxAllowedTempGap`. -/
def checkTerminalRelease
    (certs : List StepCertificate)
    (tColdMax tWarmMin : ℚ)
    (maxAllowedTempGap : ℚ := 30)
    (requireFreshStart : Bool := true) : Bool :=
  checkTraceChain certs requireFreshStart &&
  allPrefixStepsContinue certs &&
  hasColdWarmAndInteriorT2Support certs tColdMax tWarmMin maxAllowedTempGap

/-- Soundness of `checkTerminalRelease`: certifies full trace-chain integrity, exact
    `TargetReached` terminal verdict, and genuine cold+warm+interior `T2` observation support
    with bounded consecutive gaps. -/
theorem checkTerminalRelease_sound
    (certs : List StepCertificate) (tColdMax tWarmMin maxAllowedTempGap : ℚ)
    (requireFreshStart : Bool)
    (hok : checkTerminalRelease certs tColdMax tWarmMin maxAllowedTempGap requireFreshStart = true) :
    checkTraceChain certs requireFreshStart = true ∧
    (∃ last, certs.getLast? = some last ∧ last.claimedStop = StoppingStatus.TargetReached) ∧
    tColdMax < tWarmMin ∧
    0 < maxAllowedTempGap ∧
    (∃ t ∈ chainGoodT2Values certs, t ≤ tColdMax) ∧
    (∃ t ∈ chainGoodT2Values certs, tWarmMin ≤ t) ∧
    consecutiveGapsBounded maxAllowedTempGap
      ([tColdMax] ++
        sortRats ((chainGoodT2Values certs).filter fun t =>
          decide (tColdMax ≤ t) && decide (t ≤ tWarmMin)) ++
        [tWarmMin]) = true := by
  unfold checkTerminalRelease hasColdWarmAndInteriorT2Support at hok
  simp only [Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨hchain, hterm⟩, ⟨hlt, hgapPos⟩, ⟨hcold, hwarm⟩, hgaps⟩ := hok
  exact ⟨hchain, allPrefixStepsContinue_last certs hterm, hlt, hgapPos, hcold, hwarm, hgaps⟩

abbrev mkT2Sample (cid : ℕ) (tS tVal : ℚ) : InputEvent ℚ :=
  { id := ⟨"T2", cid⟩, sampleTime := tS, availableTime := tS + mkRat 1 5,
    aperture := mkRat 1 10, value := tVal, isGood := true }

abbrev sampleReleaseStep0 : StepCertificate :=
  { sampleChainStep0 with
    now := 12
    events :=
      [ mkT2Sample 201 10 210,
        mkT2Sample 202 10 185,
        mkT2Sample 203 10 160,
        mkT2Sample 204 11 135,
        mkT2Sample 205 11 110 ]
    minRequiredSamples := 9
    claimedStop := StoppingStatus.Continue }

abbrev sampleReleaseStep1 : StepCertificate :=
  { sampleChainStep1 with
    now := 15
    events :=
      [ mkT2Sample 206 13 85,
        mkT2Sample 207 13 60,
        mkT2Sample 208 14 35,
        mkT2Sample 209 14 15 ]
    priorUniqueCount := 5
    minRequiredSamples := 9
    claimedStop := StoppingStatus.TargetReached }

/-- Valid 2-step terminal release spanning warm (210 K) through interior points (25 K spacing)
    to cold (15 K) passes `checkTerminalRelease` with `maxAllowedTempGap = 30 K`. -/
theorem sampleValidTerminalRelease_passes :
    checkTerminalRelease [sampleReleaseStep0, sampleReleaseStep1] 20 200 30 true = true := by
  decide +kernel

/-- Astra counterexample 3a: prefix ending with `claimedStop = Continue` fails `checkTerminalRelease`. -/
theorem sampleBadContinueTerminalRelease_rejected :
    checkTerminalRelease [sampleReleaseStep0] 20 200 30 true = false := by
  decide +kernel

/-- Astra counterexample 3b: two `297 K` `T2` events claiming `coverage = 1` & `TargetReached`
    fail `checkTerminalRelease` for lacking cold-end support. -/
theorem sampleBadTwo297KTerminalRelease_rejected :
    checkTerminalRelease
      [{ sampleChainStep1 with
          events := [mkT2Sample 301 10 297, mkT2Sample 302 11 297]
          priorUniqueCount := 0
          minRequiredSamples := 2
          coverage := 1
          claimedStop := StoppingStatus.TargetReached }] 20 200 30 true = false := by
  decide +kernel

/-- Astra `terminal.py` counterexample: 4-reading `[280, 280, 4, 4]` chain has endpoints at both
    ends (`4 ≤ 4.5` and `280 ≥ 280`) but a `275.5 K` interior gap (`> 30 K`), so it is REJECTED. -/
theorem sampleBadInteriorGapTerminalRelease_rejected :
    checkTerminalRelease
      [ { sampleChainStep0 with
            events := [mkT2Sample 401 10 280, mkT2Sample 402 11 280]
            minRequiredSamples := 4
            claimedStop := StoppingStatus.Continue },
        { sampleChainStep1 with
            events := [mkT2Sample 403 13 4, mkT2Sample 404 14 4]
            priorUniqueCount := 2
            minRequiredSamples := 4
            claimedStop := StoppingStatus.TargetReached } ]
      (mkRat 9 2) 280 30 true = false := by
  decide +kernel

end CVTL.AdaptiveOED.ClosedLoop
