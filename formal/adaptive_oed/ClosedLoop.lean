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

/-- Nominal 6-phase continuous cooldown & terminal zero-load settlement lifecycle. -/
inductive LifecyclePhase where
  | PreEngage
  | ActiveContinuousHeating
  | TerminalRampDown
  | ZeroLoadCooldownSettle
  | BaseSettled
  | RunComplete
  deriving DecidableEq, Repr

/-- Decision-time provenance classification of how a step's control action was produced.
    - `Replan`: full finite-menu optimization (`menuCert` & `windowCert` strictly required);
    - `Hold`: inner-loop smooth tracking between replans (`menuCert` optional);
    - `Fallback`: deadline-miss safe fallback (`deadlineMissed = true`, `powerW = safeFallbackPowerRat`);
    - `TerminalRamp`: deterministic nonincreasing Hermite ramp-down (`powerW ≤ pPrev`);
    - `ZeroLoadSettle`: zero-load settlement & post-settle recording (`powerW = powerAW = powerBW = 0`);
    - `Trip`: unconditional safety hard cutoff (`actuatorMode = Trip`, `powerW = powerAW = powerBW = 0`). -/
inductive DecisionKind where
  | Replan
  | Hold
  | Fallback
  | TerminalRamp
  | ZeroLoadSettle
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
  -- Causal deduplicated event ledger & history link; half-open application interval `[intervalStart, now)`
  now : ℚ
  intervalStart : ℚ := 0
  events : List (InputEvent ℚ)
  badEvents : List (InputEvent ℚ) := []
  priorLedgerValid : Bool := true
  priorUniqueCount : ℕ := 0
  minRequiredSamples : ℕ := 1
  -- Applied control, physical limits, actuator mode, decision provenance, & deadline-miss fallback flag
  powerW : ℚ
  pEnv : ℚ
  pPrev : ℚ
  slewUp : ℚ
  slewDown : ℚ
  pNoRev : ℚ
  deadlineMissed : Bool := false
  actuatorMode : ActuatorMode := ActuatorMode.Track
  decisionKind : DecisionKind := DecisionKind.Replan
  -- Nominal 6-phase lifecycle & Keithley 2604B 2:1 branch (`R_A = 50 Ω, R_B = 25 Ω`) settlement witnesses
  lifecyclePhase : LifecyclePhase := LifecyclePhase.PreEngage
  powerAW : ℚ := 0
  powerBW : ℚ := 0
  branchRatioTol : ℚ := mkRat 1 20
  branchAOffConfirmed : Bool := false
  branchBOffConfirmed : Bool := false
  settlementVerified : Bool := false
  frozenBeforePostHeat : Bool := false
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

/-- Branch sum tolerance (`max energyTol 1e-6` W) allowing `1e-9` W rational quantization. -/
def branchSumTolRat (c : StepCertificate) : ℚ :=
  max c.energyTol (mkRat 1 1000000)

/-- Keithley 2604B equal-current `R_A = 50 Ω, R_B = 25 Ω` (`P_a = 2 * P_b`) tolerance bound:
    `branchRatioTol * powerW + 1e-6` W (rejects fabricated 50/50 or 99/1 splits at identical sum!). -/
def branchRatioBoundRat (c : StepCertificate) : ℚ :=
  c.branchRatioTol * c.powerW + mkRat 1 1000000

/-- Decidable check that A/B branch powers conserve total power and respect the 2:1 hardware split. -/
def branchSplitOk (c : StepCertificate) : Bool :=
  let sumTol := branchSumTolRat c
  let ratioBound := branchRatioBoundRat c
  decide (-sumTol ≤ (c.powerAW + c.powerBW) - c.powerW) &&
  decide ((c.powerAW + c.powerBW) - c.powerW ≤ sumTol) &&
  decide (-ratioBound ≤ c.powerAW - 2 * c.powerBW) &&
  decide (c.powerAW - 2 * c.powerBW ≤ ratioBound)

/-- Cross-check good `"P_a"` / `"P_b"` measurement events inside `c.events` against
    `c.powerAW`, `c.powerBW`, `c.pPrev`, and `c.branchAOffConfirmed` / `c.branchBOffConfirmed`
    (closes Red-Team Attacks `6a` & `6b`):
    - For events inside `[intervalStart, now)` (`e.sampleTime ≥ c.intervalStart`):
      good `"P_a"` agrees with `c.powerAW` and good `"P_b"` agrees with `c.powerBW` within
      `max c.energyTol (mkRat 1 20 * c.powerW + mkRat 1 100)`;
    - For events sampled prior to `intervalStart` (`e.sampleTime < c.intervalStart`, e.g. from the
      immediately preceding interval at `pPrev` with aperture straddling one slew step):
      good `"P_a"` / `"P_b"` must lie inside the 2:1 `pPrev` slew envelope;
    - Whenever `branchAOffConfirmed = true` (`branchBOffConfirmed = true`), EVERY good `"P_a"`
      (`"P_b"`) event on the step must read `≤ 1/1000` W (`1 mW`) — cannot confirm OFF while
      measured branch power reads `5.0 W`! -/
def powerEventsConsistent (c : StepCertificate) : Bool :=
  let tolCur := max c.energyTol (mkRat 1 20 * c.powerW + mkRat 1 100)
  let tolPrev := max c.energyTol (mkRat 1 20 * c.pPrev + mkRat 1 100)
  let offMax : ℚ := mkRat 1 1000
  c.events.all fun e =>
    if !e.isGood then true
    else if decide (e.id.channel = "P_a") then
      let valOk :=
        if decide (c.intervalStart ≤ e.sampleTime) then
          decide (-tolCur ≤ e.value - c.powerAW) &&
          decide (e.value - c.powerAW ≤ tolCur)
        else
          let lo := max (0 : ℚ) (mkRat 2 3 * (c.pPrev - c.slewUp)) - tolPrev
          let hi := mkRat 2 3 * (c.pPrev + c.slewDown) + tolPrev
          decide (lo ≤ e.value) && decide (e.value ≤ hi)
      let offOk := !c.branchAOffConfirmed || decide (e.value ≤ offMax)
      valOk && offOk
    else if decide (e.id.channel = "P_b") then
      let valOk :=
        if decide (c.intervalStart ≤ e.sampleTime) then
          decide (-tolCur ≤ e.value - c.powerBW) &&
          decide (e.value - c.powerBW ≤ tolCur)
        else
          let lo := max (0 : ℚ) (mkRat 1 3 * (c.pPrev - c.slewUp)) - tolPrev
          let hi := mkRat 1 3 * (c.pPrev + c.slewDown) + tolPrev
          decide (lo ≤ e.value) && decide (e.value ≤ hi)
      let offOk := !c.branchBOffConfirmed || decide (e.value ≤ offMax)
      valOk && offOk
    else
      true

/-- True iff `c.badEvents` or non-good `c.events` contain an invalid/NaN power reading
    (`"P_a"`, `"P_b"`, or `"P_total"`). -/
def hasInvalidPowerEvidence (c : StepCertificate) : Bool :=
  c.badEvents.any (fun e =>
    decide (e.id.channel = "P_a") ||
    decide (e.id.channel = "P_b") ||
    decide (e.id.channel = "P_total")) ||
  c.events.any (fun e =>
    !e.isGood &&
    (decide (e.id.channel = "P_a") ||
      decide (e.id.channel = "P_b") ||
      decide (e.id.channel = "P_total")))

/-- True iff `c.badEvents` or non-good `c.events` contain an invalid/NaN `"T2"` reading. -/
def hasInvalidT2Evidence (c : StepCertificate) : Bool :=
  c.badEvents.any (fun e => decide (e.id.channel = "T2")) ||
  c.events.any (fun e => !e.isGood && decide (e.id.channel = "T2"))

/-- Decidable check that `decisionKind` is consistent with actuator mode, fallback, and power bounds.
    Closes Red-Team Attack `5b`: `deadlineMissed = true` requires `DecisionKind.Fallback` AND
    `menuCert = none` (never silently ignoring a contradictory or dominated `menuCert`!). -/
def decisionKindConsistent (c : StepCertificate) : Bool :=
  match c.decisionKind with
  | DecisionKind.Replan =>
      decide (c.actuatorMode = ActuatorMode.Track) && !c.deadlineMissed
  | DecisionKind.Hold =>
      decide (c.actuatorMode = ActuatorMode.Track) && !c.deadlineMissed
  | DecisionKind.Fallback =>
      decide (c.actuatorMode = ActuatorMode.Track) &&
      c.deadlineMissed &&
      c.menuCert.isNone &&
      decide (c.powerW = safeFallbackPowerRat c)
  | DecisionKind.TerminalRamp =>
      decide (c.actuatorMode = ActuatorMode.Track) &&
      !c.deadlineMissed &&
      decide (c.powerW ≤ c.pPrev)
  | DecisionKind.ZeroLoadSettle =>
      decide (c.actuatorMode = ActuatorMode.Track) &&
      !c.deadlineMissed &&
      decide (c.powerW = 0) && decide (c.powerAW = 0) && decide (c.powerBW = 0)
  | DecisionKind.Trip =>
      decide (c.actuatorMode = ActuatorMode.Trip) &&
      c.menuCert.isNone &&
      decide (c.powerW = 0) && decide (c.powerAW = 0) && decide (c.powerBW = 0)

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
    decide (0 ≤ c.pNoRev) &&
    decide (0 ≤ c.powerAW) &&
    decide (0 ≤ c.powerBW) &&
    decide (0 ≤ c.branchRatioTol) &&
    decide (c.intervalStart ≤ c.now)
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
        (!c.deadlineMissed ||
          (decide (c.decisionKind = DecisionKind.Fallback) &&
            c.menuCert.isNone &&
            decide (c.powerW = safeFallbackPowerRat c)))
    | ActuatorMode.Trip =>
        decide (c.decisionKind = DecisionKind.Trip) &&
        c.menuCert.isNone &&
        decide (c.powerW = 0)
  let stopOk := decide (c.claimedStop = decideStopRat c)
  let windowOk := match c.windowCert with
    | none => true
    | some w => checkWindowCertificate w
  -- Never silently skip an attached `menuCert`!
  let menuOk := match c.menuCert with
    | none => true
    | some m => checkMenuCertificate c m
  thermalOk && rangeOk && branchSplitOk c && powerEventsConsistent c &&
    decisionKindConsistent c && ledgerOk && controlOk && stopOk && windowOk && menuOk

/-- Soundness of the executable rational certificate checker:
    `checkStepCertificate c = true` implies every semantic thermal, range, interval ordering,
    Keithley 2:1 A/B branch conservation/split, `P_a`/`P_b` event consistency, decision-kind
    provenance, ledger/history, aperture, control (`Track` slew/envelope/fallback or `Trip`
    hard-cutoff `powerW = 0`), stopping, window-optimality, and finite-menu invariant holds. -/
theorem checkStepCertificate_sound (c : StepCertificate)
    (hok : checkStepCertificate c = true) :
    (0 < c.cReal ∧ 0 < c.cVirt ∧ |c.dHReal - (c.eIn - c.eOut)| ≤ c.energyTol) ∧
    (0 ≤ c.coverage ∧ c.coverage ≤ 1 ∧ 0 ≤ c.maxSd ∧ 0 < c.targetSd ∧
      0 < c.minRequiredSamples ∧ c.intervalStart ≤ c.now ∧
      |(c.powerAW + c.powerBW) - c.powerW| ≤ branchSumTolRat c ∧
      |c.powerAW - 2 * c.powerBW| ≤ branchRatioBoundRat c ∧
      powerEventsConsistent c = true ∧
      decisionKindConsistent c = true) ∧
    (HasUniqueIds (c.events ++ c.badEvents) ∧
      IsCausalAt c.now c.events ∧ IsCausalAt c.now c.badEvents ∧
      (∀ e ∈ c.events, 0 ≤ e.aperture) ∧ (∀ e ∈ c.badEvents, 0 ≤ e.aperture) ∧
      (c.events = [] → c.priorLedgerValid = true)) ∧
    ((c.actuatorMode = ActuatorMode.Track →
        0 ≤ c.powerW ∧ c.powerW ≤ c.pEnv ∧
        c.pPrev - c.slewDown ≤ c.powerW ∧ c.powerW ≤ c.pPrev + c.slewUp ∧
        c.powerW ≤ c.pNoRev ∧
        (c.deadlineMissed = true →
          c.decisionKind = DecisionKind.Fallback ∧
          c.menuCert = none ∧
          c.powerW = safeFallbackPowerRat c)) ∧
      (c.actuatorMode = ActuatorMode.Trip →
        c.decisionKind = DecisionKind.Trip ∧ c.menuCert = none ∧
        c.powerW = 0 ∧ c.powerW ≤ c.pEnv ∧ c.powerW ≤ c.pNoRev)) ∧
    (c.claimedStop = decideStopRat c) ∧
    (c.claimedStop = StoppingStatus.TargetReached →
      c.minCoverage ≤ c.coverage ∧ c.maxSd ≤ c.targetSd ∧ c.calibrated = true ∧
      c.priorLedgerValid = true ∧ c.minRequiredSamples ≤ c.priorUniqueCount + acceptedCount c) ∧
    (∀ w, c.windowCert = some w → checkWindowCertificate w = true) ∧
    (∀ m, c.menuCert = some m → checkMenuCertificate c m = true) := by
  unfold checkStepCertificate branchSplitOk at hok
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hcr, hcv⟩, _⟩, heLo⟩, heHi⟩,
    ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hcov0, hcov1⟩, _⟩, _⟩, hsd0⟩, htsd⟩, hminS⟩, hpenv0⟩, _⟩, _⟩, _⟩, hpnr0⟩, _⟩, _⟩, _⟩, hint⟩⟩,
    ⟨⟨⟨hbsLo, hbsHi⟩, hbrLo⟩, hbrHi⟩⟩,
    hpev⟩,
    hdk⟩,
    ⟨⟨⟨⟨⟨⟨hnd, hca⟩, hcaBad⟩, hap⟩, hapBad⟩, hhist⟩, _⟩⟩,
    hctrl⟩,
    hstop⟩, hwin⟩, hmenu⟩ := hok
  refine ⟨⟨hcr, hcv, abs_le.mpr ⟨heLo, heHi⟩⟩,
    ⟨hcov0, hcov1, hsd0, htsd, hminS, hint, abs_le.mpr ⟨hbsLo, hbsHi⟩, abs_le.mpr ⟨hbrLo, hbrHi⟩,
      hpev, hdk⟩,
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
    rcases hdl with hnot | ⟨⟨hfb, hmn⟩, heq⟩
    · rw [hmiss] at hnot; exact Bool.noConfusion hnot
    · exact ⟨hfb, Option.isNone_iff_eq_none.mp hmn, heq⟩
  · intro htrip
    rw [htrip] at hctrl
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hctrl
    obtain ⟨⟨hdkTrip, hmn⟩, hp0⟩ := hctrl
    exact ⟨hdkTrip, Option.isNone_iff_eq_none.mp hmn, hp0, by rw [hp0]; exact hpenv0,
      by rw [hp0]; exact hpnr0⟩
  · intro htr
    rw [hstop] at htr
    unfold decideStopRat at htr
    split_ifs at htr with h1 h2 h3
    · exact h1
  · intro w hw
    rw [hw] at hwin
    exact hwin
  · intro m hm
    rw [hm] at hmenu
    exact hmenu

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
    intervalStart := 10
    events := [sampleEvent1, sampleEvent2]
    badEvents := []
    priorLedgerValid := true
    priorUniqueCount := 100
    minRequiredSamples := 10
    powerW := 5
    powerAW := mkRat 10 3
    powerBW := mkRat 5 3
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

/-- Valid deadline-miss fallback (`powerW = max 0 (pPrev - slewDown) = 4`, 2:1 branch split) passes. -/
theorem sampleValidDeadlineFallback_passes :
    checkStepCertificate
      { sampleValidCert with
        deadlineMissed := true, decisionKind := DecisionKind.Fallback,
        powerW := 4, powerAW := mkRat 8 3, powerBW := mkRat 4 3 } = true := by
  decide +kernel

/-- Deadline miss with non-fallback power (`5 ≠ 4`) is rejected. -/
theorem sampleBadDeadlineFallback_rejected :
    checkStepCertificate
      { sampleValidCert with
        deadlineMissed := true, decisionKind := DecisionKind.Fallback, powerW := 5 } = false := by
  decide +kernel

/-- Fabricating a 50/50 (`0.5*P / 0.5*P`) or 99/1 (`0.99*P / 0.01*P`) A/B split at IDENTICAL
    sum `powerAW + powerBW = powerW` violates the Keithley 50 Ω / 25 Ω 2:1 equal-current split
    and is strictly REJECTED by `checkStepCertificate`. -/
theorem sampleBadABSplitSameSum_rejected :
    checkStepCertificate
      { sampleValidCert with powerW := 5, powerAW := mkRat 5 2, powerBW := mkRat 5 2 } = false ∧
    checkStepCertificate
      { sampleValidCert with powerW := 5, powerAW := mkRat 495 100, powerBW := mkRat 5 100 } = false := by
  decide +kernel

/-- Corrupted application interval (`intervalStart > now`) is rejected by `checkStepCertificate`. -/
theorem sampleBadIntervalStartAfterNow_rejected :
    checkStepCertificate
      { sampleValidCert with intervalStart := 13, now := 12 } = false := by
  decide +kernel

/-- Mismatched `DecisionKind` flags (`Trip` in `Track`, `Fallback` without `deadlineMissed`,
    `ZeroLoadSettle` at nonzero power, `TerminalRamp` with power increase) are rejected. -/
theorem sampleBadDecisionKindMismatch_rejected :
    checkStepCertificate { sampleValidCert with decisionKind := DecisionKind.Trip } = false ∧
    checkStepCertificate { sampleValidCert with decisionKind := DecisionKind.Fallback } = false ∧
    checkStepCertificate { sampleValidCert with decisionKind := DecisionKind.ZeroLoadSettle } = false ∧
    checkStepCertificate
      { sampleValidCert with
        decisionKind := DecisionKind.TerminalRamp, pPrev := 4, powerW := 5 } = false := by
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

/-- Active `Replan` steps (`decisionKind = Replan ∧ claimedStop ≠ Incomplete ∧ ¬deadlineMissed ∧
    actuatorMode = Track`) MUST carry both `windowCert` and `menuCert`. Inner-loop `Hold`,
    `Fallback`, `TerminalRamp`, `ZeroLoadSettle`, and `Trip` steps do not require `menuCert`. -/
def activeStepHasSubcerts (c : StepCertificate) : Bool :=
  if decide (c.decisionKind = DecisionKind.Replan) &&
     decide (c.claimedStop ≠ StoppingStatus.Incomplete) &&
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
    intervalStart := 12
    pPrev := 5
    powerW := 0
    powerAW := 0
    powerBW := 0
    slewDown := 2
    actuatorMode := ActuatorMode.Trip
    decisionKind := DecisionKind.Trip
    claimedStop := StoppingStatus.Continue
    allowDiminishingStop := false
    minRequiredSamples := 10
    windowCert := none
    menuCert := none }

abbrev sampleTripStep2 : StepCertificate :=
  { sampleChainStep1 with
    now := 18
    intervalStart := 15
    events := []
    priorUniqueCount := 4
    pPrev := 0
    powerW := 0
    powerAW := 0
    powerBW := 0
    slewDown := 2
    actuatorMode := ActuatorMode.Trip
    decisionKind := DecisionKind.Trip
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

/-- `DecisionKind.Hold` passes `checkTraceChain` without `menuCert`, whereas `DecisionKind.Replan`
    without `menuCert` is strictly REJECTED. -/
theorem sampleHoldWithoutMenu_passes_and_ReplanWithoutMenu_rejected :
    checkTraceChain
      [sampleChainStep0, { sampleChainStep1 with decisionKind := DecisionKind.Hold, menuCert := none }]
      true = true ∧
    checkTraceChain
      [sampleChainStep0, { sampleChainStep1 with decisionKind := DecisionKind.Replan, menuCert := none }]
      true = false := by
  decide +kernel

/-! ### Nominal 6-Phase Continuous Descent & Terminal Zero-Load Lifecycle (`checkNominalDescent`) -/

/-- Per-step nominal lifecycle invariant:
    - Orthogonal `Trip` is strictly rejected (`actuatorMode = Track`);
    - Branch powers are nonnegative, conserve total power within `branchSumTolRat`, and satisfy
      the Keithley 2604B 2:1 equal-current split (`R_A = 50 Ω, R_B = 25 Ω`, `P_a = 2 * P_b`);
    - `PreEngage`: both branches OFF (`powerAW = 0 ∧ powerBW = 0 ∧ powerW = 0`);
    - `ActiveContinuousHeating`: strictly positive heating on BOTH branches (`0 < powerAW ∧ 0 < powerBW`);
    - `TerminalRampDown`: monotonically nonincreasing total power (`powerW ≤ pPrev`);
    - `ZeroLoadCooldownSettle`: confirmed A/B OFF & zero power;
    - `BaseSettled`: confirmed A/B OFF, `settlementVerified = true`, & zero power;
    - `RunComplete`: confirmed A/B OFF, `settlementVerified = true`, `frozenBeforePostHeat = true`, & zero power. -/
def nominalStepPhaseOk (c : StepCertificate) : Bool :=
  decide (c.actuatorMode = ActuatorMode.Track) &&
  decide (0 ≤ c.powerAW) &&
  decide (0 ≤ c.powerBW) &&
  branchSplitOk c &&
  powerEventsConsistent c &&
  match c.lifecyclePhase with
  | LifecyclePhase.PreEngage =>
      decide (c.powerAW = 0) && decide (c.powerBW = 0) && decide (c.powerW = 0)
  | LifecyclePhase.ActiveContinuousHeating =>
      decide (0 < c.powerAW) && decide (0 < c.powerBW) && decide (0 < c.powerW) &&
      !hasInvalidPowerEvidence c
  | LifecyclePhase.TerminalRampDown =>
      decide (c.powerW ≤ c.pPrev)
  | LifecyclePhase.ZeroLoadCooldownSettle =>
      c.branchAOffConfirmed && c.branchBOffConfirmed &&
      decide (c.powerAW = 0) && decide (c.powerBW = 0) && decide (c.powerW = 0)
  | LifecyclePhase.BaseSettled =>
      c.branchAOffConfirmed && c.branchBOffConfirmed && c.settlementVerified &&
      !hasInvalidT2Evidence c &&
      decide (c.powerAW = 0) && decide (c.powerBW = 0) && decide (c.powerW = 0)
  | LifecyclePhase.RunComplete =>
      c.branchAOffConfirmed && c.branchBOffConfirmed && c.settlementVerified &&
      c.frozenBeforePostHeat && !hasInvalidT2Evidence c &&
      decide (c.powerAW = 0) && decide (c.powerBW = 0) && decide (c.powerW = 0)

/-- Soundness of `nominalStepPhaseOk`: unpacks all branch, 2:1 split, power-event consistency,
    phase, OFF-confirmation, invalid-evidence exclusion, settlement, and Bonney post-freeze invariants. -/
theorem nominalStepPhaseOk_sound (c : StepCertificate)
    (hok : nominalStepPhaseOk c = true) :
    c.actuatorMode = ActuatorMode.Track ∧
    0 ≤ c.powerAW ∧ 0 ≤ c.powerBW ∧ branchSplitOk c = true ∧ powerEventsConsistent c = true ∧
    (c.lifecyclePhase = LifecyclePhase.PreEngage →
      c.powerAW = 0 ∧ c.powerBW = 0 ∧ c.powerW = 0) ∧
    (c.lifecyclePhase = LifecyclePhase.ActiveContinuousHeating →
      0 < c.powerAW ∧ 0 < c.powerBW ∧ 0 < c.powerW ∧ hasInvalidPowerEvidence c = false) ∧
    (c.lifecyclePhase = LifecyclePhase.TerminalRampDown →
      c.powerW ≤ c.pPrev) ∧
    (c.lifecyclePhase = LifecyclePhase.ZeroLoadCooldownSettle →
      c.branchAOffConfirmed = true ∧ c.branchBOffConfirmed = true ∧
      c.powerAW = 0 ∧ c.powerBW = 0 ∧ c.powerW = 0) ∧
    (c.lifecyclePhase = LifecyclePhase.BaseSettled →
      c.branchAOffConfirmed = true ∧ c.branchBOffConfirmed = true ∧
      c.settlementVerified = true ∧ hasInvalidT2Evidence c = false ∧
      c.powerAW = 0 ∧ c.powerBW = 0 ∧ c.powerW = 0) ∧
    (c.lifecyclePhase = LifecyclePhase.RunComplete →
      c.branchAOffConfirmed = true ∧ c.branchBOffConfirmed = true ∧
      c.settlementVerified = true ∧ c.frozenBeforePostHeat = true ∧
      hasInvalidT2Evidence c = false ∧
      c.powerAW = 0 ∧ c.powerBW = 0 ∧ c.powerW = 0) := by
  unfold nominalStepPhaseOk at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨htrack, ha0⟩, hb0⟩, hsplit⟩, hpev⟩, hphase⟩ := hok
  refine ⟨htrack, ha0, hb0, hsplit, hpev, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro hp; rw [hp] at hphase
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hphase
    exact ⟨hphase.1.1, hphase.1.2, hphase.2⟩
  · intro hp; rw [hp] at hphase
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hphase
    exact ⟨hphase.1.1.1, hphase.1.1.2, hphase.1.2, hphase.2⟩
  · intro hp; rw [hp] at hphase
    simp only [decide_eq_true_eq] at hphase
    exact hphase
  · intro hp; rw [hp] at hphase
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hphase
    exact ⟨hphase.1.1.1.1, hphase.1.1.1.2, hphase.1.1.2, hphase.1.2, hphase.2⟩
  · intro hp; rw [hp] at hphase
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hphase
    exact ⟨hphase.1.1.1.1.1.1, hphase.1.1.1.1.1.2, hphase.1.1.1.1.2, hphase.1.1.1.2,
      hphase.1.1.2, hphase.1.2, hphase.2⟩
  · intro hp; rw [hp] at hphase
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hphase
    exact ⟨hphase.1.1.1.1.1.1.1, hphase.1.1.1.1.1.1.2, hphase.1.1.1.1.1.2, hphase.1.1.1.1.2,
      hphase.1.1.1.2, hphase.1.1.2, hphase.1.2, hphase.2⟩

/-- Ordered nominal lifecycle transitions (no phase skips, no backward moves, no reactivation):
    - `PreEngage → PreEngage | ActiveContinuousHeating`
    - `ActiveContinuousHeating → ActiveContinuousHeating | TerminalRampDown` (nonincreasing A/B/total)
    - `TerminalRampDown → TerminalRampDown` (monotonically nonincreasing A/B/total, zero reactivation)
    - `TerminalRampDown → ZeroLoadCooldownSettle` (both fresh A/B OFF confirmed & zero power)
    - `ZeroLoadCooldownSettle → ZeroLoadCooldownSettle` (both OFF & zero power)
    - `ZeroLoadCooldownSettle → BaseSettled` (positive elapsed dwell `c₁.now < c₂.now`, `settlementVerified`, both OFF & zero power)
    - `BaseSettled → BaseSettled` (`settlementVerified`, both OFF & zero power)
    - `BaseSettled → RunComplete` (`settlementVerified`, `frozenBeforePostHeat`, both OFF & zero power)
    - `RunComplete → RunComplete` (`settlementVerified`, `frozenBeforePostHeat`, both OFF & zero power). -/
def validPhaseTransition (c₁ c₂ : StepCertificate) : Bool :=
  match c₁.lifecyclePhase, c₂.lifecyclePhase with
  | LifecyclePhase.PreEngage, LifecyclePhase.PreEngage => true
  | LifecyclePhase.PreEngage, LifecyclePhase.ActiveContinuousHeating => true
  | LifecyclePhase.ActiveContinuousHeating, LifecyclePhase.ActiveContinuousHeating => true
  | LifecyclePhase.ActiveContinuousHeating, LifecyclePhase.TerminalRampDown =>
      decide (c₂.powerW ≤ c₁.powerW) &&
      decide (c₂.powerAW ≤ c₁.powerAW) &&
      decide (c₂.powerBW ≤ c₁.powerBW)
  | LifecyclePhase.TerminalRampDown, LifecyclePhase.TerminalRampDown =>
      decide (c₂.powerW ≤ c₁.powerW) &&
      decide (c₂.powerAW ≤ c₁.powerAW) &&
      decide (c₂.powerBW ≤ c₁.powerBW)
  | LifecyclePhase.TerminalRampDown, LifecyclePhase.ZeroLoadCooldownSettle =>
      c₂.branchAOffConfirmed && c₂.branchBOffConfirmed &&
      decide (c₂.powerAW = 0) && decide (c₂.powerBW = 0) && decide (c₂.powerW = 0)
  | LifecyclePhase.ZeroLoadCooldownSettle, LifecyclePhase.ZeroLoadCooldownSettle =>
      c₂.branchAOffConfirmed && c₂.branchBOffConfirmed &&
      decide (c₂.powerAW = 0) && decide (c₂.powerBW = 0) && decide (c₂.powerW = 0)
  | LifecyclePhase.ZeroLoadCooldownSettle, LifecyclePhase.BaseSettled =>
      decide (c₁.now < c₂.now) && c₂.settlementVerified &&
      c₂.branchAOffConfirmed && c₂.branchBOffConfirmed &&
      decide (c₂.powerAW = 0) && decide (c₂.powerBW = 0) && decide (c₂.powerW = 0)
  | LifecyclePhase.BaseSettled, LifecyclePhase.BaseSettled =>
      c₂.settlementVerified && c₂.branchAOffConfirmed && c₂.branchBOffConfirmed &&
      decide (c₂.powerAW = 0) && decide (c₂.powerBW = 0) && decide (c₂.powerW = 0)
  | LifecyclePhase.BaseSettled, LifecyclePhase.RunComplete =>
      c₂.settlementVerified && c₂.frozenBeforePostHeat &&
      c₂.branchAOffConfirmed && c₂.branchBOffConfirmed &&
      decide (c₂.powerAW = 0) && decide (c₂.powerBW = 0) && decide (c₂.powerW = 0)
  | LifecyclePhase.RunComplete, LifecyclePhase.RunComplete =>
      c₂.settlementVerified && c₂.frozenBeforePostHeat &&
      c₂.branchAOffConfirmed && c₂.branchBOffConfirmed &&
      decide (c₂.powerAW = 0) && decide (c₂.powerBW = 0) && decide (c₂.powerW = 0)
  | _, _ => false

/-- Pairwise nominal lifecycle phase-transition checker over an ordered trace. -/
def checkNominalPhaseLinks : List StepCertificate → Bool
  | [] => true
  | [_] => true
  | c₁ :: c₂ :: rest =>
      validPhaseTransition c₁ c₂ && checkNominalPhaseLinks (c₂ :: rest)

/-- Executable verifier for the full nominal 6-phase continuous descent & zero-load settlement:
    - Non-empty, starting in `PreEngage` or `ActiveContinuousHeating` (forbidding direct jump to late phases);
    - Every step passes `nominalStepPhaseOk` (no `Trip`, branch conservation, strict positivity in active heating);
    - Consecutive steps satisfy `validPhaseTransition` (ordered phases, nonincreasing ramp-down,
      fresh A/B OFF confirmations before settle, positive settle dwell + verified settlement before `BaseSettled`,
      frozen before post-heat);
    - Final step reaches `RunComplete` in `Track` mode with `powerW = 0`, A/B OFF confirmed,
      `settlementVerified = true`, and `frozenBeforePostHeat = true`. -/
def checkNominalDescent (certs : List StepCertificate) : Bool :=
  match certs with
  | [] => false
  | c₀ :: _ =>
      (decide (c₀.lifecyclePhase = LifecyclePhase.PreEngage) ||
        decide (c₀.lifecyclePhase = LifecyclePhase.ActiveContinuousHeating)) &&
      certs.all nominalStepPhaseOk &&
      checkNominalPhaseLinks certs &&
      match certs.getLast? with
      | none => false
      | some last =>
          decide (last.lifecyclePhase = LifecyclePhase.RunComplete) &&
          decide (last.actuatorMode = ActuatorMode.Track) &&
          decide (last.powerW = 0) &&
          decide (last.powerAW = 0) &&
          decide (last.powerBW = 0) &&
          last.branchAOffConfirmed &&
          last.branchBOffConfirmed &&
          last.settlementVerified &&
          last.frozenBeforePostHeat

/-- Soundness of `checkNominalDescent`: proves ordered nominal phase progression, zero `Trip`,
    strictly positive A & B during `ActiveContinuousHeating`, monotonically nonincreasing
    `TerminalRampDown`, fresh A/B OFF before `ZeroLoadCooldownSettle`, verified settlement before
    `BaseSettled`, and frozen digest before post-heat on `RunComplete`. -/
theorem checkNominalDescent_sound (certs : List StepCertificate)
    (hok : checkNominalDescent certs = true) :
    certs ≠ [] ∧
    (∀ c ∈ certs,
      c.actuatorMode = ActuatorMode.Track ∧
      0 ≤ c.powerAW ∧ 0 ≤ c.powerBW ∧ branchSplitOk c = true ∧
      (c.lifecyclePhase = LifecyclePhase.ActiveContinuousHeating →
        0 < c.powerAW ∧ 0 < c.powerBW ∧ 0 < c.powerW) ∧
      (c.lifecyclePhase = LifecyclePhase.TerminalRampDown → c.powerW ≤ c.pPrev) ∧
      (c.lifecyclePhase = LifecyclePhase.ZeroLoadCooldownSettle →
        c.branchAOffConfirmed = true ∧ c.branchBOffConfirmed = true ∧ c.powerW = 0) ∧
      (c.lifecyclePhase = LifecyclePhase.BaseSettled →
        c.branchAOffConfirmed = true ∧ c.branchBOffConfirmed = true ∧
        c.settlementVerified = true ∧ c.powerW = 0) ∧
      (c.lifecyclePhase = LifecyclePhase.RunComplete →
        c.branchAOffConfirmed = true ∧ c.branchBOffConfirmed = true ∧
        c.settlementVerified = true ∧ c.frozenBeforePostHeat = true ∧ c.powerW = 0)) ∧
    checkNominalPhaseLinks certs = true ∧
    (∃ last, certs.getLast? = some last ∧
      last.lifecyclePhase = LifecyclePhase.RunComplete ∧
      last.actuatorMode = ActuatorMode.Track ∧
      last.powerW = 0 ∧ last.powerAW = 0 ∧ last.powerBW = 0 ∧
      last.branchAOffConfirmed = true ∧ last.branchBOffConfirmed = true ∧
      last.settlementVerified = true ∧ last.frozenBeforePostHeat = true) := by
  cases certs with
  | nil => simp [checkNominalDescent] at hok
  | cons c₀ rest =>
      simp only [checkNominalDescent, Bool.and_eq_true, List.all_eq_true] at hok
      obtain ⟨⟨⟨_, hall⟩, hlinks⟩, hlast⟩ := hok
      refine ⟨List.cons_ne_nil c₀ rest, ?_, hlinks, ?_⟩
      · intro c hc
        have hstep := nominalStepPhaseOk_sound c (hall c hc)
        refine ⟨hstep.1, hstep.2.1, hstep.2.2.1, hstep.2.2.2.1, ?_,
          hstep.2.2.2.2.2.2.2.1, ?_, ?_, ?_⟩
        · intro hp
          have ha := hstep.2.2.2.2.2.2.1 hp
          exact ⟨ha.1, ha.2.1, ha.2.2.1⟩
        · intro hp
          have hz := hstep.2.2.2.2.2.2.2.2.1 hp
          exact ⟨hz.1, hz.2.1, hz.2.2.2.2⟩
        · intro hp
          have hb := hstep.2.2.2.2.2.2.2.2.2.1 hp
          exact ⟨hb.1, hb.2.1, hb.2.2.1, hb.2.2.2.2.2.2⟩
        · intro hp
          have hr := hstep.2.2.2.2.2.2.2.2.2.2 hp
          exact ⟨hr.1, hr.2.1, hr.2.2.1, hr.2.2.2.1, hr.2.2.2.2.2.2.2⟩
      · cases hgl : (c₀ :: rest).getLast? with
        | none => rw [hgl] at hlast; exact Bool.noConfusion hlast
        | some last =>
            rw [hgl] at hlast
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hlast
            obtain ⟨⟨⟨⟨⟨⟨⟨⟨hrc, htr⟩, hp0⟩, ha0⟩, hb0⟩, haOff⟩, hbOff⟩, hset⟩, hfrz⟩ := hlast
            exact ⟨last, rfl, hrc, htr, hp0, ha0, hb0, haOff, hbOff, hset, hfrz⟩

/-! ### Terminal Release Verification (`checkTerminalRelease`), distinct from prefix validity -/

/-- All good-quality `T2` temperature values recorded in accepted events across the chain. -/
def chainGoodT2Values (certs : List StepCertificate) : List ℚ :=
  ((certs.flatMap (·.events)).filter fun e => decide (e.id.channel = "T2") && e.isGood).map
    (·.value)

/-- All good-quality `T2` `(sampleTime, value)` pairs across the chain. -/
def chainGoodT2Timed (certs : List StepCertificate) : List (ℚ × ℚ) :=
  ((certs.flatMap (·.events)).filter fun e => decide (e.id.channel = "T2") && e.isGood).map
    fun e => (e.sampleTime, e.value)

/-- Insert a rational into an ascending-sorted list. -/
def insertRat (x : ℚ) : List ℚ → List ℚ
  | [] => [x]
  | y :: ys => if decide (x ≤ y) then x :: y :: ys else y :: insertRat x ys

/-- Ascending insertion sort over `List ℚ`. -/
def sortRats : List ℚ → List ℚ
  | [] => []
  | x :: xs => insertRat x (sortRats xs)

/-- Stable ascending insertion sort of `(sampleTime, value)` pairs by `sampleTime`. -/
def insertTimed (x : ℚ × ℚ) : List (ℚ × ℚ) → List (ℚ × ℚ)
  | [] => [x]
  | y :: ys => if decide (x.1 ≤ y.1) then x :: y :: ys else y :: insertTimed x ys

/-- Chronologically sort `(sampleTime, T2)` pairs ascending by `sampleTime`. -/
def sortTimed : List (ℚ × ℚ) → List (ℚ × ℚ)
  | [] => []
  | x :: xs => insertTimed x (sortTimed xs)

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

/-- Check that chronologically ordered `T2` samples never rise above their running minimum by
    more than `noiseTol` (allows sensor noise / GM ripple while rejecting warming reversals). -/
def noSustainedWarmingAux (noiseTol : ℚ) (runMin : ℚ) : List (ℚ × ℚ) → Bool
  | [] => true
  | (_, temp) :: rest =>
      decide (temp ≤ runMin + noiseTol) &&
      noSustainedWarmingAux noiseTol (min runMin temp) rest

/-- Chronological cooling-direction gate (`review-06/TerminalScope.lean` fix):
    1. At least 2 chronologically ordered good `T2` samples;
    2. Earliest sample starts warm (`v₀ ≥ tWarmMin - noiseTol`);
    3. Latest sample ends cold (`vLast ≤ tColdMax + noiseTol`) and strictly colder (`vLast < v₀`);
    4. Earliest warm-support timestamp (`≥ tWarmMin`) strictly precedes latest cold-support timestamp (`≤ tColdMax`);
    5. No sustained net warming reversal (`temp ≤ runMin + noiseTol` everywhere). -/
def hasCoolingDirection
    (certs : List StepCertificate)
    (tColdMax tWarmMin : ℚ)
    (noiseTol : ℚ := 1) : Bool :=
  decide (0 ≤ noiseTol) &&
  match sortTimed (chainGoodT2Timed certs) with
  | [] => false
  | [_] => false
  | (t0, v0) :: rest =>
      match ((t0, v0) :: rest).getLast? with
      | none => false
      | some (_, vLast) =>
          let warmEvents := ((t0, v0) :: rest).filter (fun p => decide (tWarmMin ≤ p.2))
          let coldEvents := ((t0, v0) :: rest).filter (fun p => decide (p.2 ≤ tColdMax))
          match warmEvents.head?, coldEvents.getLast? with
          | some (tWarmFirst, _), some (tColdLast, _) =>
              decide (tWarmMin - noiseTol ≤ v0) &&
              decide (vLast ≤ tColdMax + noiseTol) &&
              decide (vLast < v0) &&
              decide (tWarmFirst < tColdLast) &&
              noSustainedWarmingAux noiseTol v0 rest
          | _, _ => false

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

/-! ### Exact Rational Zero-Load Settlement Evidence (`checkSettlementEvidence`, Astra #5 / `7d2`) -/

/-- Anchor `t_off` at the timestamp `now` of the first `ZeroLoadCooldownSettle` step where
    both branch A and branch B OFF confirmations hold. -/
def firstZeroLoadSettleTime? : List StepCertificate → Option ℚ
  | [] => none
  | c :: rest =>
      match decide (c.lifecyclePhase = LifecyclePhase.ZeroLoadCooldownSettle) &&
          c.branchAOffConfirmed && c.branchBOffConfirmed with
      | true => some c.now
      | false => firstZeroLoadSettleTime? rest

/-- Kernel-reducible last-element helper avoiding `List.getLast` proof-term overhead. -/
def lastOption? {α : Type} : List α → Option α
  | [] => none
  | [x] => some x
  | _ :: x :: xs => lastOption? (x :: xs)

lemma lastOption?_eq_getLast? {α : Type} : ∀ l : List α, lastOption? l = l.getLast?
  | [] => rfl
  | [_] => rfl
  | _ :: x :: xs => by
      simpa [lastOption?, List.getLast?_cons_cons] using lastOption?_eq_getLast? (x :: xs)

/-- Deduplicate `T2` events by `conversionId`, retaining `(sampleTime, value)` pairs. -/
def dedupT2ByCid (seen : List ℕ) : List (InputEvent ℚ) → List (ℚ × ℚ)
  | [] => []
  | e :: rest =>
      match seen.contains e.id.conversionId with
      | true => dedupT2ByCid seen rest
      | false => (e.sampleTime, e.value) :: dedupT2ByCid (e.id.conversionId :: seen) rest

/-- All unique good causal `T2` `(sampleTime, value)` pairs across the chain
    (filters per-step causality `0 ≤ aperture ∧ sampleTime ≤ availableTime ≤ now`
    and deduplicates by `conversionId` even if called standalone). -/
def chainGoodUniqueCausalT2Timed (certs : List StepCertificate) : List (ℚ × ℚ) :=
  let raw := certs.flatMap fun c =>
    c.events.filter fun e =>
      decide (e.id.channel = "T2") && e.isGood &&
      decide (0 ≤ e.aperture) &&
      decide (e.sampleTime ≤ e.availableTime) &&
      decide (e.availableTime ≤ c.now)
  dedupT2ByCid [] raw

/-- Kernel-computable minimum on `ℚ` (`decide +kernel`-friendly, avoiding `ite` / `Classical`). -/
def ratMin (a b : ℚ) : ℚ :=
  match decide (a ≤ b) with
  | true => a
  | false => b

lemma ratMin_eq_min (a b : ℚ) : ratMin a b = min a b := by
  unfold ratMin
  by_cases h : a ≤ b
  · simp [h]
  · simp [h, le_of_not_ge h]

/-- Exact rational sum of temperature values over a list of `(sampleTime, value)` pairs. -/
def sumBlockValues : List (ℚ × ℚ) → ℚ
  | [] => 0
  | (_, v) :: rest => v + sumBlockValues rest

/-- Executable exact-rational settlement-evidence verifier over accumulated good unique causal `T2`
    events (Astra Consultation #5 / closes Red-Team Attack `7d2` and the 588 s cluster-gap attack):
    1. Anchor `t_off` at the first `ZeroLoadCooldownSettle` step with both A/B OFF confirmed;
    2. Pin trailing block duration `L = min((t_end - t_off) / 2, maxBlockDur)` with `L ≥ minBlockDur`
       (production defaults: `minBlockDur = 60 s`, `maxBlockDur = 300 s`, so `t_end - t_off ≥ 120 s`);
    3. Split chronologically sorted unique good causal `T2` events into two disjoint trailing blocks:
       - Block 1: `[t_end - 2*L, t_end - L)` (count `n1`, sum `S1`),
       - Block 2: `[t_end - L, t_end]` (count `n2`, sum `S2`);
    4. Require `n1 ≥ minBlockSamples` and `n2 ≥ minBlockSamples` (production default `10`);
    5. Require bounded leading, interior, AND trailing timestamp gaps `≤ maxGap` inside BOTH blocks
       (`[b1Start] ++ b1.times ++ [b1End]` and `[b1End] ++ b2.times ++ [tEnd]`) plus fresh latest `T2`
       (`0 ≤ tEnd - last_t2 ≤ maxGap`);
    6. Require exact division-free cross-multiplied block-mean drift
       `|S2 * n1 - S1 * n2| ≤ driftTol * n1 * n2` (default `driftTol = 1/200 K = 5 mK`). -/
def checkSettlementEvidence
    (certs : List StepCertificate)
    (minBlockSamples : ℕ := 10)
    (maxGap : ℚ := 5)
    (driftTol : ℚ := mkRat 1 200)
    (minBlockDur : ℚ := 60)
    (maxBlockDur : ℚ := 300) : Bool :=
  decide (1 ≤ minBlockSamples) &&
  decide (0 < maxGap) &&
  decide (0 ≤ driftTol) &&
  decide (0 < minBlockDur) &&
  decide (minBlockDur ≤ maxBlockDur) &&
  match firstZeroLoadSettleTime? certs, lastOption? certs with
  | some tOff, some last =>
      let tEnd := last.now
      let blockL := ratMin ((tEnd - tOff) * mkRat 1 2) maxBlockDur
      let pts := sortTimed (chainGoodUniqueCausalT2Timed certs)
      let b1Start := tEnd - 2 * blockL
      let b1End := tEnd - blockL
      let b1 := pts.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)
      let b2 := pts.filter fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd)
      let n1 := b1.length
      let n2 := b2.length
      let s1 := sumBlockValues b1
      let s2 := sumBlockValues b2
      let n1q : ℚ := (n1 : ℚ)
      let n2q : ℚ := (n2 : ℚ)
      let diff := s2 * n1q - s1 * n2q
      let bound := driftTol * n1q * n2q
      decide (minBlockDur ≤ blockL) &&
      decide (minBlockSamples ≤ n1) &&
      decide (minBlockSamples ≤ n2) &&
      consecutiveGapsBounded maxGap ([b1Start] ++ b1.map (·.1) ++ [b1End]) &&
      consecutiveGapsBounded maxGap ([b1End] ++ b2.map (·.1) ++ [tEnd]) &&
      (match lastOption? pts with
       | none => false
       | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap)) &&
      decide (-bound ≤ diff) &&
      decide (diff ≤ bound)
  | _, _ => false

/-- Soundness of `checkSettlementEvidence`: unpacks the anchored zero-load start `t_off`,
    pinned trailing block duration `L = min((t_end - t_off)/2, maxBlockDur) ≥ minBlockDur`,
    disjoint trailing blocks `[t_end - 2L, t_end - L)` and `[t_end - L, t_end]` with
    `n1, n2 ≥ minBlockSamples ≥ 1`, bounded interior + endpoint gaps `≤ maxGap` in BOTH blocks,
    fresh latest `T2` (`0 ≤ t_end - t_last ≤ maxGap`), AND both cross-multiplied and exact
    block-mean drift `|S2 / n2 - S1 / n1| ≤ driftTol`. -/
theorem checkSettlementEvidence_sound
    (certs : List StepCertificate) (minBlockSamples : ℕ)
    (maxGap driftTol minBlockDur maxBlockDur : ℚ)
    (hok : checkSettlementEvidence certs minBlockSamples maxGap driftTol minBlockDur maxBlockDur = true) :
    1 ≤ minBlockSamples ∧ 0 < maxGap ∧ 0 ≤ driftTol ∧ 0 < minBlockDur ∧
    minBlockDur ≤ maxBlockDur ∧
    ∃ tOff last,
      firstZeroLoadSettleTime? certs = some tOff ∧
      certs.getLast? = some last ∧
      let tEnd := last.now
      let blockL := min ((tEnd - tOff) / 2) maxBlockDur
      let pts := sortTimed (chainGoodUniqueCausalT2Timed certs)
      let b1Start := tEnd - 2 * blockL
      let b1End := tEnd - blockL
      let b1 := pts.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)
      let b2 := pts.filter fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd)
      let n1 := b1.length
      let n2 := b2.length
      let s1 := sumBlockValues b1
      let s2 := sumBlockValues b2
      minBlockDur ≤ blockL ∧
      2 * minBlockDur ≤ tEnd - tOff ∧
      minBlockSamples ≤ n1 ∧
      minBlockSamples ≤ n2 ∧
      consecutiveGapsBounded maxGap ([b1Start] ++ b1.map (·.1) ++ [b1End]) = true ∧
      consecutiveGapsBounded maxGap ([b1End] ++ b2.map (·.1) ++ [tEnd]) = true ∧
      (∃ tLast vLast, pts.getLast? = some (tLast, vLast) ∧
        0 ≤ tEnd - tLast ∧ tEnd - tLast ≤ maxGap) ∧
      |s2 * (n1 : ℚ) - s1 * (n2 : ℚ)| ≤ driftTol * (n1 : ℚ) * (n2 : ℚ) ∧
      |s2 / (n2 : ℚ) - s1 / (n1 : ℚ)| ≤ driftTol := by
  unfold checkSettlementEvidence at hok
  rw [lastOption?_eq_getLast?] at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨hminS, hgapPos⟩, hdriftNN⟩, hminDPos⟩, hdurOrd⟩, hbody⟩ := hok
  cases hOff : firstZeroLoadSettleTime? certs with
  | none => rw [hOff] at hbody; exact Bool.noConfusion hbody
  | some tOff =>
      cases hLast : certs.getLast? with
      | none => rw [hOff, hLast] at hbody; exact Bool.noConfusion hbody
      | some last =>
          rw [hOff, hLast] at hbody
          have hhalfEq : (last.now - tOff) * mkRat 1 2 = (last.now - tOff) / 2 := by
            have h12 : mkRat 1 2 = (1 : ℚ) / 2 := by norm_num [mkRat]
            rw [h12]
            ring
          dsimp only at hbody
          rw [ratMin_eq_min, hhalfEq, lastOption?_eq_getLast?] at hbody
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hbody
          obtain ⟨⟨⟨⟨⟨⟨⟨hL, hn1⟩, hn2⟩, hg1⟩, hg2⟩, hfresh⟩, hcrossLo⟩, hcrossHi⟩ := hbody
          set bL := min ((last.now - tOff) / 2) maxBlockDur
          set pts := sortTimed (chainGoodUniqueCausalT2Timed certs)
          set b1 := pts.filter fun p => decide (last.now - 2 * bL ≤ p.1) && decide (p.1 < last.now - bL)
          set b2 := pts.filter fun p => decide (last.now - bL ≤ p.1) && decide (p.1 ≤ last.now)
          have hcross :
              |sumBlockValues b2 * (b1.length : ℚ) - sumBlockValues b1 * (b2.length : ℚ)| ≤
              driftTol * (b1.length : ℚ) * (b2.length : ℚ) :=
            abs_le.mpr ⟨hcrossLo, hcrossHi⟩
          have hdur2 : 2 * minBlockDur ≤ last.now - tOff := by
            have hhalf : minBlockDur ≤ (last.now - tOff) / 2 := le_trans hL (min_le_left _ _)
            linarith
          have hn1pos : (0 : ℚ) < (b1.length : ℚ) :=
            Nat.cast_pos.mpr (lt_of_lt_of_le (Nat.zero_lt_one) (le_trans hminS hn1))
          have hn2pos : (0 : ℚ) < (b2.length : ℚ) :=
            Nat.cast_pos.mpr (lt_of_lt_of_le (Nat.zero_lt_one) (le_trans hminS hn2))
          have hmean :
              |sumBlockValues b2 / (b2.length : ℚ) - sumBlockValues b1 / (b1.length : ℚ)| ≤
              driftTol := by
            have hprodPos : (0 : ℚ) < (b2.length : ℚ) * (b1.length : ℚ) :=
              mul_pos hn2pos hn1pos
            rw [div_sub_div _ _ (ne_of_gt hn2pos) (ne_of_gt hn1pos),
              abs_div, abs_of_pos hprodPos, div_le_iff₀ hprodPos]
            have hcomm :
                driftTol * ((b2.length : ℚ) * (b1.length : ℚ)) =
                driftTol * (b1.length : ℚ) * (b2.length : ℚ) := by ring
            have hnum :
                sumBlockValues b2 * (b1.length : ℚ) - (b2.length : ℚ) * sumBlockValues b1 =
                sumBlockValues b2 * (b1.length : ℚ) - sumBlockValues b1 * (b2.length : ℚ) := by
              ring
            rw [hcomm, hnum]
            exact hcross
          refine ⟨hminS, hgapPos, hdriftNN, hminDPos, hdurOrd, tOff, last, rfl, rfl,
            hL, hdur2, hn1, hn2, hg1, hg2, ?_, hcross, hmean⟩
          cases hgl : pts.getLast? with
          | none => rw [hgl] at hfresh; exact Bool.noConfusion hfresh
          | some p =>
              rw [hgl] at hfresh
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hfresh
              exact ⟨p.1, p.2, rfl, hfresh.1, hfresh.2⟩

/-- Executable terminal-release verifier (strictly stronger than prefix validity `checkTraceChain`):
    1. Whole-trace chain integrity passes (`checkTraceChain`);
    2. All prefix steps are `Continue` and the final step is `TargetReached`;
    3. Certified `T2` events span `[tColdMax, tWarmMin]` with every interior gap `≤ maxAllowedTempGap`
       (core defaults: `4.5 K`, `280 K`, `5 K`);
    4. Chronological cooling direction holds (`hasCoolingDirection`, rejecting warming trajectories);
    5. Final step is in `Track` mode with `powerW = 0` (rejecting both positive-power release and `Trip`);
    6. When `requireNominalDescent = true` (default), full 6-phase `checkNominalDescent` passes;
    7. When `requireSettlementEvidence = true` (full-trace release certification), exact rational
       two-block `T2` settlement evidence (`checkSettlementEvidence`) passes. -/
def checkTerminalRelease
    (certs : List StepCertificate)
    (tColdMax : ℚ := mkRat 9 2)
    (tWarmMin : ℚ := 280)
    (maxAllowedTempGap : ℚ := 5)
    (requireFreshStart : Bool := true)
    (requireNominalDescent : Bool := true)
    (coolingNoiseTol : ℚ := 1)
    (requireSettlementEvidence : Bool := false)
    (settleMinBlockSamples : ℕ := 10)
    (settleMaxGap : ℚ := 5)
    (settleDriftTol : ℚ := mkRat 1 200) : Bool :=
  checkTraceChain certs requireFreshStart &&
  allPrefixStepsContinue certs &&
  hasColdWarmAndInteriorT2Support certs tColdMax tWarmMin maxAllowedTempGap &&
  hasCoolingDirection certs tColdMax tWarmMin coolingNoiseTol &&
  (match certs.getLast? with
   | none => false
   | some last =>
       decide (last.actuatorMode = ActuatorMode.Track) &&
       decide (last.powerW = 0)) &&
  (!requireNominalDescent || checkNominalDescent certs) &&
  (!requireSettlementEvidence ||
    checkSettlementEvidence certs settleMinBlockSamples settleMaxGap settleDriftTol)

/-- Soundness of `checkTerminalRelease`: certifies full trace-chain integrity, exact
    `TargetReached` + `Track` + `powerW = 0` terminal state, cold+warm+interior `T2` support,
    chronological cooling direction, full 6-phase `checkNominalDescent` when required, and
    exact rational two-block `T2` settlement evidence (`checkSettlementEvidence`) when required. -/
theorem checkTerminalRelease_sound
    (certs : List StepCertificate) (tColdMax tWarmMin maxAllowedTempGap : ℚ)
    (requireFreshStart requireNominalDescent : Bool) (coolingNoiseTol : ℚ)
    (requireSettlementEvidence : Bool := false)
    (settleMinBlockSamples : ℕ := 10)
    (settleMaxGap : ℚ := 5)
    (settleDriftTol : ℚ := mkRat 1 200)
    (hok : checkTerminalRelease certs tColdMax tWarmMin maxAllowedTempGap
      requireFreshStart requireNominalDescent coolingNoiseTol
      requireSettlementEvidence settleMinBlockSamples settleMaxGap settleDriftTol = true) :
    checkTraceChain certs requireFreshStart = true ∧
    (∃ last, certs.getLast? = some last ∧
      last.claimedStop = StoppingStatus.TargetReached ∧
      last.actuatorMode = ActuatorMode.Track ∧
      last.powerW = 0) ∧
    tColdMax < tWarmMin ∧
    0 < maxAllowedTempGap ∧
    (∃ t ∈ chainGoodT2Values certs, t ≤ tColdMax) ∧
    (∃ t ∈ chainGoodT2Values certs, tWarmMin ≤ t) ∧
    consecutiveGapsBounded maxAllowedTempGap
      ([tColdMax] ++
        sortRats ((chainGoodT2Values certs).filter fun t =>
          decide (tColdMax ≤ t) && decide (t ≤ tWarmMin)) ++
        [tWarmMin]) = true ∧
    hasCoolingDirection certs tColdMax tWarmMin coolingNoiseTol = true ∧
    (requireNominalDescent = true → checkNominalDescent certs = true) ∧
    (requireSettlementEvidence = true →
      checkSettlementEvidence certs settleMinBlockSamples settleMaxGap settleDriftTol = true) := by
  unfold checkTerminalRelease hasColdWarmAndInteriorT2Support at hok
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    List.any_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨⟨hchain, hterm⟩, ⟨hlt, hgapPos⟩, ⟨hcold, hwarm⟩, hgaps⟩, hcool⟩, hfinal⟩, hnom⟩, hsettle⟩ := hok
  obtain ⟨last, hlast, htr⟩ := allPrefixStepsContinue_last certs hterm
  rw [hlast] at hfinal
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hfinal
  refine ⟨hchain, ⟨last, hlast, htr, hfinal.1, hfinal.2⟩, hlt, hgapPos, hcold, hwarm, hgaps,
    hcool, ?_, ?_⟩
  · intro hreq
    rcases hnom with hfalse | hnd
    · rw [hreq] at hfalse; exact Bool.noConfusion hfalse
    · exact hnd
  · intro hreq
    rcases hsettle with hfalse | hse
    · rw [hreq] at hfalse; exact Bool.noConfusion hfalse
    · exact hse

abbrev mkT2Sample (cid : ℕ) (tS tVal : ℚ) : InputEvent ℚ :=
  { id := ⟨"T2", cid⟩, sampleTime := tS, availableTime := tS + mkRat 1 5,
    aperture := mkRat 1 10, value := tVal, isGood := true }

abbrev sampleZeroMenuCert : MenuCertificate :=
  { options :=
      [ { modeId := "zero_load_settle", powerW := 0, costLo := 0, costHi := 0, admissible := true } ]
    chosenModeId := "zero_load_settle"
    chosenPowerW := 0
    chosenCostLo := 0
    chosenCostHi := 0 }

abbrev samplePower3MenuCert : MenuCertificate :=
  { options :=
      [ { modeId := "active_3w", powerW := 3, costLo := mkRat 4 5, costHi := mkRat 9 10, admissible := true } ]
    chosenModeId := "active_3w"
    chosenPowerW := 3
    chosenCostLo := mkRat 4 5
    chosenCostHi := mkRat 9 10 }

abbrev samplePower3HalfMenuCert : MenuCertificate :=
  { options :=
      [ { modeId := "ramp_1p5w", powerW := mkRat 3 2, costLo := mkRat 4 5, costHi := mkRat 9 10, admissible := true } ]
    chosenModeId := "ramp_1p5w"
    chosenPowerW := mkRat 3 2
    chosenCostLo := mkRat 4 5
    chosenCostHi := mkRat 9 10 }

abbrev sampleReleaseStep0 : StepCertificate :=
  { sampleChainStep0 with
    now := 12
    intervalStart := 10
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
    intervalStart := 12
    events :=
      [ mkT2Sample 206 13 85,
        mkT2Sample 207 13 60,
        mkT2Sample 208 14 35,
        mkT2Sample 209 14 15 ]
    priorUniqueCount := 5
    minRequiredSamples := 9
    claimedStop := StoppingStatus.TargetReached }

/-- Valid 6-phase nominal descent & terminal zero-load release chain (`PreEngage →
    ActiveContinuousHeating → TerminalRampDown → ZeroLoadCooldownSettle → BaseSettled →
    RunComplete`) using exact Keithley 2604B 2:1 branch split (`R_A = 50 Ω, R_B = 25 Ω`)
    spanning warm (210 K) through interior points (25 K spacing) to cold (15 K). -/
abbrev sampleNominalStep0PreEngage : StepCertificate :=
  { sampleChainStep0 with
    now := 12
    intervalStart := 10
    events := [mkT2Sample 501 10 210, mkT2Sample 502 11 185]
    priorUniqueCount := 0
    minRequiredSamples := 9
    pPrev := 0
    powerW := 0
    slewUp := 4
    slewDown := 2
    decisionKind := DecisionKind.Hold
    lifecyclePhase := LifecyclePhase.PreEngage
    powerAW := 0
    powerBW := 0
    claimedStop := StoppingStatus.Continue
    menuCert := some sampleZeroMenuCert }

abbrev sampleNominalStep1Active : StepCertificate :=
  { sampleChainStep0 with
    now := 15
    intervalStart := 12
    events := [mkT2Sample 503 13 160, mkT2Sample 504 14 135]
    priorUniqueCount := 2
    minRequiredSamples := 9
    pPrev := 0
    powerW := 3
    slewUp := 4
    slewDown := 2
    decisionKind := DecisionKind.Replan
    lifecyclePhase := LifecyclePhase.ActiveContinuousHeating
    powerAW := 2
    powerBW := 1
    claimedStop := StoppingStatus.Continue
    menuCert := some samplePower3MenuCert }

abbrev sampleNominalStep2RampDown : StepCertificate :=
  { sampleChainStep0 with
    now := 18
    intervalStart := 15
    events := [mkT2Sample 505 16 110, mkT2Sample 506 17 85]
    priorUniqueCount := 4
    minRequiredSamples := 9
    pPrev := 3
    powerW := mkRat 3 2
    slewUp := 4
    slewDown := 2
    decisionKind := DecisionKind.TerminalRamp
    lifecyclePhase := LifecyclePhase.TerminalRampDown
    powerAW := 1
    powerBW := mkRat 1 2
    claimedStop := StoppingStatus.Continue
    menuCert := some samplePower3HalfMenuCert }

abbrev sampleNominalStep3ZeroSettle : StepCertificate :=
  { sampleChainStep0 with
    now := 22
    intervalStart := 18
    events := [mkT2Sample 507 20 60, mkT2Sample 508 21 35]
    priorUniqueCount := 6
    minRequiredSamples := 9
    pPrev := mkRat 3 2
    powerW := 0
    slewUp := 4
    slewDown := 2
    decisionKind := DecisionKind.ZeroLoadSettle
    lifecyclePhase := LifecyclePhase.ZeroLoadCooldownSettle
    powerAW := 0
    powerBW := 0
    branchAOffConfirmed := true
    branchBOffConfirmed := true
    claimedStop := StoppingStatus.Continue
    menuCert := some sampleZeroMenuCert }

abbrev sampleNominalStep4BaseSettled : StepCertificate :=
  { sampleChainStep0 with
    now := 30
    intervalStart := 22
    events := [mkT2Sample 509 28 15]
    priorUniqueCount := 8
    minRequiredSamples := 10
    pPrev := 0
    powerW := 0
    slewUp := 4
    slewDown := 2
    decisionKind := DecisionKind.ZeroLoadSettle
    lifecyclePhase := LifecyclePhase.BaseSettled
    powerAW := 0
    powerBW := 0
    branchAOffConfirmed := true
    branchBOffConfirmed := true
    settlementVerified := true
    claimedStop := StoppingStatus.Continue
    menuCert := some sampleZeroMenuCert }

abbrev sampleNominalStep5RunComplete : StepCertificate :=
  { sampleChainStep1 with
    now := 35
    intervalStart := 30
    events := [mkT2Sample 510 34 15]
    priorUniqueCount := 9
    minRequiredSamples := 10
    pPrev := 0
    powerW := 0
    slewUp := 4
    slewDown := 2
    decisionKind := DecisionKind.ZeroLoadSettle
    lifecyclePhase := LifecyclePhase.RunComplete
    powerAW := 0
    powerBW := 0
    branchAOffConfirmed := true
    branchBOffConfirmed := true
    settlementVerified := true
    frozenBeforePostHeat := true
    claimedStop := StoppingStatus.TargetReached
    menuCert := some sampleZeroMenuCert }

abbrev sampleNominal6PhaseChain : List StepCertificate :=
  [ sampleNominalStep0PreEngage,
    sampleNominalStep1Active,
    sampleNominalStep2RampDown,
    sampleNominalStep3ZeroSettle,
    sampleNominalStep4BaseSettled,
    sampleNominalStep5RunComplete ]

/-- Valid 6-phase nominal descent passes `checkNominalDescent` in the Lean kernel. -/
theorem sampleValidNominal6PhaseDescent_passes :
    checkNominalDescent sampleNominal6PhaseChain = true := by
  decide +kernel

/-- Valid 6-phase nominal terminal release passes `checkTerminalRelease` in the Lean kernel. -/
theorem sampleValidNominal6PhaseRelease_passes :
    checkTerminalRelease sampleNominal6PhaseChain 20 200 30 true true 1 = true := by
  decide +kernel

/-- Astra `release04.py` & `review-06` counterexample 1: final `TRACK` step at `powerW = 5 W`
    is strictly REJECTED by `checkTerminalRelease` (even with `requireNominalDescent = false`). -/
theorem sampleBadFinalTrack5W_rejected :
    checkTerminalRelease [sampleReleaseStep0, sampleReleaseStep1] 20 200 30 true false 1 = false ∧
    checkTerminalRelease [sampleReleaseStep0, sampleReleaseStep1] 20 200 30 true true 1 = false := by
  decide +kernel

/-- Astra `release04.py` counterexample 2: final `TRIP` step at `powerW = 0 W` is strictly
    REJECTED by `checkTerminalRelease` (even with `requireNominalDescent = false`). -/
theorem sampleBadFinalTrip0W_rejected :
    checkTerminalRelease
      [ sampleReleaseStep0,
        { sampleReleaseStep1 with
          actuatorMode := ActuatorMode.Trip, powerW := 0,
          windowCert := none, menuCert := none } ]
      20 200 30 true false 1 = false ∧
    checkTerminalRelease
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        { sampleNominalStep5RunComplete with
          actuatorMode := ActuatorMode.Trip, powerW := 0,
          windowCert := none, menuCert := none } ]
      20 200 30 true true 1 = false := by
  decide +kernel

/-- Stage 2C negative 3: suppressed branch-B OFF confirmation (`branchBOffConfirmed = false`)
    on `ZeroLoadCooldownSettle` is strictly REJECTED. -/
theorem sampleBadSuppressedBranchBOff_rejected :
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        { sampleNominalStep3ZeroSettle with branchBOffConfirmed := false },
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ] = false ∧
    checkTerminalRelease
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        { sampleNominalStep3ZeroSettle with branchBOffConfirmed := false },
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ]
      20 200 30 true true 1 = false := by
  decide +kernel

/-- Stage 2C negative 4: premature zero power during `ActiveContinuousHeating` followed by resume
    is strictly REJECTED. -/
theorem sampleBadPrematureZeroActive_rejected :
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        { sampleNominalStep1Active with powerW := 0, powerAW := 0, powerBW := 0, menuCert := some sampleZeroMenuCert },
        { sampleNominalStep1Active with now := 16, events := [], priorUniqueCount := 4, pPrev := 0, powerW := 3, powerAW := 2, powerBW := 1 },
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ] = false := by
  decide +kernel

/-- Fabricated 50/50 split (`powerAW = 3/2, powerBW = 3/2` at `powerW = 3`) in an otherwise valid
    6-phase nominal chain is strictly REJECTED by both `checkNominalDescent` and `checkTerminalRelease`. -/
theorem sampleBadABSplitNominalChain_rejected :
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        { sampleNominalStep1Active with powerAW := mkRat 3 2, powerBW := mkRat 3 2 },
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ] = false ∧
    checkTerminalRelease
      [ sampleNominalStep0PreEngage,
        { sampleNominalStep1Active with powerAW := mkRat 3 2, powerBW := mkRat 3 2 },
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ]
      20 200 30 true true 1 = false := by
  decide +kernel

/-- Stage 2C negative 5: skipping phases (`ActiveContinuousHeating → BaseSettled` or
    `TerminalRampDown → BaseSettled` without `ZeroLoadCooldownSettle` dwell) is strictly REJECTED. -/
theorem sampleBadPhaseSkipActiveToSettled_rejected :
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        { sampleNominalStep4BaseSettled with pPrev := 3 },
        sampleNominalStep5RunComplete ] = false ∧
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        { sampleNominalStep4BaseSettled with pPrev := mkRat 3 2 },
        sampleNominalStep5RunComplete ] = false := by
  decide +kernel

/-- Stage 2C negative 6: reactivation after `TerminalRampDown` (`TerminalRampDown →
    ActiveContinuousHeating` OR power increase inside `TerminalRampDown`) is strictly REJECTED. -/
theorem sampleBadReactivationAfterRampDown_rejected :
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        { sampleNominalStep1Active with
          now := 20, events := [], priorUniqueCount := 6,
          pPrev := mkRat 3 2, powerW := 3, powerAW := 2, powerBW := 1 },
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ] = false ∧
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        { sampleNominalStep2RampDown with
          now := 20, events := [], priorUniqueCount := 6,
          pPrev := mkRat 3 2, powerW := 3, powerAW := 2, powerBW := 1,
          menuCert := some samplePower3MenuCert },
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ] = false := by
  decide +kernel

/-- Stage 2C negative 7: post-freeze heat violation (`frozenBeforePostHeat = false` on
    `RunComplete`) is strictly REJECTED. -/
theorem sampleBadPostFreezeHeat_rejected :
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        { sampleNominalStep5RunComplete with frozenBeforePostHeat := false } ] = false ∧
    checkTerminalRelease
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        { sampleNominalStep5RunComplete with frozenBeforePostHeat := false } ]
      20 200 30 true true 1 = false := by
  decide +kernel

/-- `review-06/TerminalScope.lean` counterexample 2: warming trajectory `[4, 30, 60, ..., 300]`
    is strictly REJECTED by `hasCoolingDirection` and `checkTerminalRelease` (even when
    `requireNominalDescent = false`). -/
theorem sampleWarmingTrajectory_rejected :
    let coldStart : StepCertificate :=
      { sampleNominalStep0PreEngage with
        now := 12
        events :=
          [ mkT2Sample 601 1 4,
            mkT2Sample 602 2 30,
            mkT2Sample 603 3 60,
            mkT2Sample 604 4 90,
            mkT2Sample 605 5 120,
            mkT2Sample 606 6 150 ]
        priorUniqueCount := 0
        minRequiredSamples := 11
        claimedStop := StoppingStatus.Continue }
    let hotEnd : StepCertificate :=
      { sampleNominalStep5RunComplete with
        now := 20
        events :=
          [ mkT2Sample 607 13 180,
            mkT2Sample 608 14 210,
            mkT2Sample 609 15 240,
            mkT2Sample 610 16 270,
            mkT2Sample 611 17 300 ]
        priorUniqueCount := 6
        minRequiredSamples := 11
        claimedStop := StoppingStatus.TargetReached }
    hasCoolingDirection [coldStart, hotEnd] (mkRat 9 2) 280 1 = false ∧
    checkTerminalRelease [coldStart, hotEnd] (mkRat 9 2) 280 30 true false 1 = false := by
  decide +kernel

/-- Astra counterexample 3a: prefix ending with `claimedStop = Continue` fails `checkTerminalRelease`. -/
theorem sampleBadContinueTerminalRelease_rejected :
    checkTerminalRelease [sampleReleaseStep0] 20 200 30 true true 1 = false := by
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
          claimedStop := StoppingStatus.TargetReached }] 20 200 30 true true 1 = false := by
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
      (mkRat 9 2) 280 30 true true 1 = false := by
  decide +kernel

/-- Red-Team Attack `6a`/`6b`: good `"P_a"` event reading `99 W` disagrees with `powerAW = 2 W`,
    and good `"P_a"` event reading `5 W` contradicts `branchAOffConfirmed = true` -> REJECTED! -/
theorem sampleBadPowerEventContradictsOffConfirm_rejected :
    let evPa99 : InputEvent ℚ :=
      { id := ⟨"P_a", 701⟩, sampleTime := 13, availableTime := mkRat 66 5,
        aperture := mkRat 1 50, value := 99, isGood := true }
    let evPa5 : InputEvent ℚ :=
      { id := ⟨"P_a", 702⟩, sampleTime := 20, availableTime := mkRat 101 5,
        aperture := mkRat 1 50, value := 5, isGood := true }
    checkStepCertificate
      { sampleNominalStep1Active with events := sampleNominalStep1Active.events ++ [evPa99] } = false ∧
    checkStepCertificate
      { sampleNominalStep3ZeroSettle with events := sampleNominalStep3ZeroSettle.events ++ [evPa5] } = false ∧
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        { sampleNominalStep3ZeroSettle with events := sampleNominalStep3ZeroSettle.events ++ [evPa5] },
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ] = false := by
  decide +kernel

/-- Red-Team Attack `7c`: bad/NaN `"P_a"` event routed into `badEvents` during
    `ActiveContinuousHeating` (or bad `"T2"` on `BaseSettled`/`RunComplete`) is REJECTED. -/
theorem sampleBadNanPowerEventInActive_rejected :
    let badPa : InputEvent ℚ :=
      { id := ⟨"P_a", 703⟩, sampleTime := 13, availableTime := mkRat 66 5,
        aperture := mkRat 1 50, value := 0, isGood := false }
    let badT2 : InputEvent ℚ :=
      { id := ⟨"T2", 704⟩, sampleTime := 28, availableTime := mkRat 141 5,
        aperture := mkRat 1 10, value := 0, isGood := false }
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        { sampleNominalStep1Active with badEvents := [badPa] },
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        sampleNominalStep4BaseSettled,
        sampleNominalStep5RunComplete ] = false ∧
    checkNominalDescent
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        sampleNominalStep3ZeroSettle,
        { sampleNominalStep4BaseSettled with badEvents := [badT2] },
        sampleNominalStep5RunComplete ] = false := by
  decide +kernel

/-- Red-Team Attack `5b`: `deadlineMissed = true` with a blatantly dominated `menuCert` attached
    is NEVER silently skipped and is strictly REJECTED by `checkStepCertificate`. -/
theorem sampleBadFallbackWithDominatedMenu_rejected :
    let domMenu : MenuCertificate :=
      { options :=
          [ { modeId := "hold_pace", powerW := 4, costLo := mkRat 1 2, costHi := mkRat 3 5, admissible := true },
            { modeId := "bad_dom", powerW := 4, costLo := 9, costHi := 10, admissible := true } ]
        chosenModeId := "bad_dom"
        chosenPowerW := 4
        chosenCostLo := 9
        chosenCostHi := 10 }
    checkStepCertificate
      { sampleValidCert with
        deadlineMissed := true, decisionKind := DecisionKind.Fallback,
        powerW := 4, powerAW := mkRat 8 3, powerBW := mkRat 4 3,
        menuCert := some domMenu } = false := by
  decide +kernel

/-! ### Astra Consultation #5 Kernel-Checked Settlement Evidence Theorems (`7d2` & 588 s gap) -/

/-- Valid 6-phase chain with genuine two-block zero-load `T2` settlement (`t_off = 100`,
    `t_end = 220`, `L = 60`, Block 1 = `[100, 160)`, Block 2 = `[160, 220]`, bounded gaps ≤ 20 s,
    fresh latest `T2` at `215 s`, block-mean drift `1 mK ≤ 5 mK`) passes BOTH
    `checkSettlementEvidence` and `checkTerminalRelease (... requireSettlementEvidence := true)`. -/
theorem sampleValidSettledChain_passes :
    let s3 : StepCertificate :=
      { sampleNominalStep3ZeroSettle with
        now := 100
        intervalStart := 18
        events :=
          [ mkT2Sample 801 40 60,
            mkT2Sample 802 80 35 ]
        priorUniqueCount := 6
        minRequiredSamples := 16 }
    let s4 : StepCertificate :=
      { sampleNominalStep4BaseSettled with
        now := 210
        intervalStart := 100
        events :=
          [ mkT2Sample 803 110 15,
            mkT2Sample 804 125 (mkRat 15001 1000),
            mkT2Sample 805 140 (mkRat 14999 1000),
            mkT2Sample 806 155 15,
            mkT2Sample 807 170 15,
            mkT2Sample 808 185 (mkRat 14998 1000),
            mkT2Sample 809 200 15 ]
        priorUniqueCount := 8
        minRequiredSamples := 16 }
    let s5 : StepCertificate :=
      { sampleNominalStep5RunComplete with
        now := 220
        intervalStart := 210
        events := [mkT2Sample 810 215 (mkRat 14998 1000)]
        priorUniqueCount := 15
        minRequiredSamples := 16 }
    let settledChain : List StepCertificate :=
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        s3, s4, s5 ]
    checkSettlementEvidence settledChain 4 20 (mkRat 1 200) = true ∧
    checkTerminalRelease settledChain 20 200 30 true true 1 true 4 20 (mkRat 1 200) = true := by
  decide +kernel

/-- Red-Team Attack `7d2`: stale 500 s zero-load settlement dwell (`t_off = 100 → t_end = 605`)
    with ZERO `T2` events during the settle interval passes legacy release (`requireSettlementEvidence = false`)
    yet is strictly REJECTED by BOTH `checkSettlementEvidence` and
    `checkTerminalRelease (... requireSettlementEvidence := true)`. -/
theorem sampleStale500sT2Settlement_rejected :
    let s3 : StepCertificate :=
      { sampleNominalStep3ZeroSettle with
        now := 100
        intervalStart := 18
        events :=
          [ mkT2Sample 821 40 60,
            mkT2Sample 822 80 35,
            mkT2Sample 823 95 15 ]
        priorUniqueCount := 6
        minRequiredSamples := 10 }
    let s4 : StepCertificate :=
      { sampleNominalStep4BaseSettled with
        now := 600
        intervalStart := 100
        events := []
        priorUniqueCount := 9
        minRequiredSamples := 10 }
    let s5 : StepCertificate :=
      { sampleNominalStep5RunComplete with
        now := 605
        intervalStart := 600
        events := []
        priorUniqueCount := 9
        minRequiredSamples := 9 }
    let staleChain : List StepCertificate :=
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        s3, s4, s5 ]
    checkTerminalRelease staleChain 20 200 30 true true 1 false = true ∧
    checkSettlementEvidence staleChain 2 5 (mkRat 1 200) = false ∧
    checkTerminalRelease staleChain 20 200 30 true true 1 true 2 5 (mkRat 1 200) = false := by
  decide +kernel

/-- Astra Consultation #5 counterexample: two dense `T2` clusters (`101..106 s` and `694..699 s`)
    separated by a 588 s telemetry gap inside `[100, 700]` (`L = 300`, `n1 = 6`, `n2 = 6`,
    zero block-mean drift `0 mK`, fresh latest `T2` at `699 s`) passes legacy release yet is
    strictly REJECTED by BOTH `checkSettlementEvidence` and
    `checkTerminalRelease (... requireSettlementEvidence := true)` via bounded interior/endpoint gaps. -/
theorem sampleGap588sSettlement_rejected :
    let s3 : StepCertificate :=
      { sampleNominalStep3ZeroSettle with
        now := 100
        intervalStart := 18
        events :=
          [ mkT2Sample 841 40 60,
            mkT2Sample 842 80 35 ]
        priorUniqueCount := 6
        minRequiredSamples := 20 }
    let s4 : StepCertificate :=
      { sampleNominalStep4BaseSettled with
        now := 699
        intervalStart := 100
        events :=
          [ mkT2Sample 843 101 15,
            mkT2Sample 844 102 15,
            mkT2Sample 845 103 15,
            mkT2Sample 846 104 15,
            mkT2Sample 847 105 15,
            mkT2Sample 848 106 15,
            mkT2Sample 849 694 15,
            mkT2Sample 850 695 15,
            mkT2Sample 851 696 15,
            mkT2Sample 852 697 15,
            mkT2Sample 853 698 15 ]
        priorUniqueCount := 8
        minRequiredSamples := 20 }
    let s5 : StepCertificate :=
      { sampleNominalStep5RunComplete with
        now := 700
        intervalStart := 699
        events := [mkT2Sample 854 699 15]
        priorUniqueCount := 19
        minRequiredSamples := 20 }
    let gap588Chain : List StepCertificate :=
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        s3, s4, s5 ]
    checkTerminalRelease gap588Chain 20 200 30 true true 1 false = true ∧
    checkSettlementEvidence gap588Chain 2 5 (mkRat 1 200) = false ∧
    checkSettlementEvidence gap588Chain 2 60 (mkRat 1 200) = false ∧
    checkTerminalRelease gap588Chain 20 200 30 true true 1 true 2 5 (mkRat 1 200) = false := by
  decide +kernel

/-- Block-mean drift exceeding `5 mK` (`10 mK` between Block 1 and Block 2) passes legacy release
    yet is strictly REJECTED by `checkSettlementEvidence` and `checkTerminalRelease`. -/
theorem sampleDriftingSettlement_rejected :
    let s3 : StepCertificate :=
      { sampleNominalStep3ZeroSettle with
        now := 100
        intervalStart := 18
        events := [mkT2Sample 861 40 60, mkT2Sample 862 80 35]
        priorUniqueCount := 6
        minRequiredSamples := 16 }
    let s4 : StepCertificate :=
      { sampleNominalStep4BaseSettled with
        now := 210
        intervalStart := 100
        events :=
          [ mkT2Sample 863 110 (mkRat 15010 1000),
            mkT2Sample 864 125 (mkRat 15010 1000),
            mkT2Sample 865 140 (mkRat 15010 1000),
            mkT2Sample 866 155 (mkRat 15010 1000),
            mkT2Sample 867 170 15,
            mkT2Sample 868 185 15,
            mkT2Sample 869 200 15 ]
        priorUniqueCount := 8
        minRequiredSamples := 16 }
    let s5 : StepCertificate :=
      { sampleNominalStep5RunComplete with
        now := 220
        intervalStart := 210
        events := [mkT2Sample 870 215 15]
        priorUniqueCount := 15
        minRequiredSamples := 16 }
    let driftChain : List StepCertificate :=
      [ sampleNominalStep0PreEngage,
        sampleNominalStep1Active,
        sampleNominalStep2RampDown,
        s3, s4, s5 ]
    checkTerminalRelease driftChain 20 200 30 true true 1 false = true ∧
    checkSettlementEvidence driftChain 4 20 (mkRat 1 200) = false ∧
    checkTerminalRelease driftChain 20 200 30 true true 1 true 4 20 (mkRat 1 200) = false := by
  decide +kernel

end CVTL.AdaptiveOED.ClosedLoop
