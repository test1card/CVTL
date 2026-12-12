import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Admissible Finite-Menu Control Policy & Verified Safe Fallback (OED2 M5)

Formalizes a finite candidate action menu filtered by physical admissibility constraints:
- actuator envelope: `0 ≤ P ≤ P_env`;
- slew-rate bounds: `P_prev - slew_dn ≤ P ≤ P_prev + slew_up`;
- no-reversal bound: `P ≤ P_no_rev`.

Key proved properties:
1. `argminOption` over any nonempty list achieves exact optimality (`cost chosen ≤ cost a`
   for every `a` in the list) and membership (`chosen ∈ l`);
2. Verified safe fallback `safeFallbackAction` (`P = max 0 (P_prev - slew_dn)`, which
   reduces to `P = 0` whenever `P_prev ≤ slew_dn`) satisfies every physical admissibility
   constraint whenever the feasible power corridor is nonempty;
3. `selectAction` always returns a physically admissible action — whether selecting the
   exact `argmin` over admissible menu candidates or falling back safely on empty menu
   or control-tick deadline miss (`selectAction_admissible`, `selectAction_optimal`,
   `selectAction_deadline_fallback`).
-/

namespace CVTL.AdaptiveOED.ControlPolicy

noncomputable section

/-- Candidate control action with heater power command `powerW` and label `modeId`. -/
structure Action where
  modeId : String
  powerW : ℝ

/-- Physical admissibility limits for a single control tick. -/
structure AdmissibilityLimits where
  pEnv : ℝ
  pPrev : ℝ
  slewUp : ℝ
  slewDown : ℝ
  pNoRev : ℝ

/-- Upper bound of the admissible power corridor: `min P_env (min (P_prev + slew_up) P_no_rev)`. -/
def AdmissibilityLimits.upperBound (lim : AdmissibilityLimits) : ℝ :=
  min lim.pEnv (min (lim.pPrev + lim.slewUp) lim.pNoRev)

/-- Lower bound of the admissible power corridor: `max 0 (P_prev - slew_dn)`. -/
def AdmissibilityLimits.lowerBound (lim : AdmissibilityLimits) : ℝ :=
  max 0 (lim.pPrev - lim.slewDown)

/-- Predicate that a power command satisfies all physical admissibility constraints:
    `0 ≤ P ≤ P_env`, `P_prev - slew_dn ≤ P ≤ P_prev + slew_up`, and `P ≤ P_no_rev`. -/
def IsAdmissiblePower (lim : AdmissibilityLimits) (p : ℝ) : Prop :=
  0 ≤ p ∧
  p ≤ lim.pEnv ∧
  lim.pPrev - lim.slewDown ≤ p ∧
  p ≤ lim.pPrev + lim.slewUp ∧
  p ≤ lim.pNoRev

/-- Action admissibility predicate. -/
def IsAdmissible (lim : AdmissibilityLimits) (a : Action) : Prop :=
  IsAdmissiblePower lim a.powerW

/-- Corridor nonemptiness condition: the admissible power interval `[lowerBound, upperBound]`
    is nonempty. -/
def AdmissibilityLimits.CorridorNonempty (lim : AdmissibilityLimits) : Prop :=
  lim.lowerBound ≤ lim.upperBound

/-- Equivalence between `IsAdmissiblePower` and membership in `[lowerBound, upperBound]`. -/
theorem isAdmissiblePower_iff_corridor (lim : AdmissibilityLimits) (p : ℝ) :
    IsAdmissiblePower lim p ↔ lim.lowerBound ≤ p ∧ p ≤ lim.upperBound := by
  unfold IsAdmissiblePower AdmissibilityLimits.lowerBound AdmissibilityLimits.upperBound
  simp only [max_le_iff, le_min_iff]
  constructor
  · rintro ⟨h0, hEnv, hDn, hUp, hNoRev⟩
    exact ⟨⟨h0, hDn⟩, ⟨hEnv, hUp, hNoRev⟩⟩
  · rintro ⟨⟨h0, hDn⟩, ⟨hEnv, hUp, hNoRev⟩⟩
    exact ⟨h0, hEnv, hDn, hUp, hNoRev⟩

/-- Verified safe fallback power: maximum safe ramp-down `max 0 (P_prev - slew_dn)`
    (equals `0` whenever `P_prev ≤ slew_dn`). -/
def safeFallbackPower (lim : AdmissibilityLimits) : ℝ :=
  lim.lowerBound

/-- Verified safe fallback action used on empty admissible menu or deadline miss. -/
def safeFallbackAction (lim : AdmissibilityLimits) : Action :=
  { modeId := "safe_fallback", powerW := safeFallbackPower lim }

/-- When `P_prev ≤ slew_dn`, the verified safe fallback commands exactly `P = 0`. -/
theorem safeFallbackPower_eq_zero_of_slew {lim : AdmissibilityLimits}
    (h : lim.pPrev ≤ lim.slewDown) :
    safeFallbackPower lim = 0 := by
  unfold safeFallbackPower AdmissibilityLimits.lowerBound
  exact max_eq_left (by linarith)

/-- Emergency hard-cutoff `P = 0` always satisfies the actuator envelope and no-reversal
    bounds whenever `0 ≤ P_env` and `0 ≤ P_no_rev`. -/
theorem zero_power_envelope_and_noRev {lim : AdmissibilityLimits}
    (hEnv : 0 ≤ lim.pEnv) (hNoRev : 0 ≤ lim.pNoRev) :
    0 ≤ (0 : ℝ) ∧ (0 : ℝ) ≤ lim.pEnv ∧ (0 : ℝ) ≤ lim.pNoRev :=
  ⟨le_rfl, hEnv, hNoRev⟩

/-- The verified safe fallback action satisfies every physical admissibility constraint
    whenever the admissible corridor is nonempty. -/
theorem safeFallback_admissible {lim : AdmissibilityLimits}
    (hcorr : lim.CorridorNonempty) :
    IsAdmissible lim (safeFallbackAction lim) := by
  unfold IsAdmissible safeFallbackAction safeFallbackPower
  exact (isAdmissiblePower_iff_corridor lim lim.lowerBound).mpr ⟨le_rfl, hcorr⟩

/-! ### Exact `argmin` over finite lists -/

/-- Exact minimum-cost element of a finite list (returns `none` iff list is empty). -/
def argminOption {α : Type*} (cost : α → ℝ) : List α → Option α
  | [] => none
  | a :: rest =>
    match argminOption cost rest with
    | none => some a
    | some b =>
      if Classical.propDecidable (cost a ≤ cost b) |>.decide then some a else some b

theorem argminOption_mem {α : Type*} (cost : α → ℝ) :
    ∀ {l : List α} {a : α}, argminOption cost l = some a → a ∈ l
  | [], _, h => by simp [argminOption] at h
  | x :: rest, a, h => by
      simp only [argminOption] at h
      cases hrest : argminOption cost rest with
      | none =>
          rw [hrest] at h
          injection h with hxa
          subst hxa
          exact List.mem_cons_self
      | some b =>
          rw [hrest] at h
          dsimp only at h
          split_ifs at h with hle
          · injection h with hxa
            subst hxa
            exact List.mem_cons_self
          · injection h with hba
            subst hba
            exact List.mem_cons_of_mem x (argminOption_mem cost hrest)

/-- Exact optimality of `argminOption`: the chosen element achieves `cost chosen ≤ cost b`
    for every element `b ∈ l`. -/
theorem argminOption_le {α : Type*} (cost : α → ℝ) :
    ∀ {l : List α} {a : α}, argminOption cost l = some a → ∀ b ∈ l, cost a ≤ cost b
  | [], _, h, _, hb => by simp at hb
  | x :: rest, a, h, b, hb => by
      simp only [argminOption] at h
      cases hrest : argminOption cost rest with
      | none =>
          rw [hrest] at h
          injection h with hxa
          subst hxa
          have hrestNil : rest = [] := by
            cases rest with
            | nil => rfl
            | cons y ys =>
                cases hy : argminOption cost ys <;> simp [argminOption, hy] at hrest
                split_ifs at hrest
          subst hrestNil
          simp only [List.mem_singleton] at hb
          subst hb
          exact le_rfl
      | some m =>
          rw [hrest] at h
          dsimp only at h
          have hmle : ∀ c ∈ rest, cost m ≤ cost c := argminOption_le cost hrest
          split_ifs at h with hle
          · injection h with hxa
            subst hxa
            have hxm : cost x ≤ cost m := of_decide_eq_true hle
            rcases List.mem_cons.mp hb with rfl | hbrest
            · exact le_rfl
            · exact le_trans hxm (hmle b hbrest)
          · injection h with hma
            subst hma
            have hmx : cost m ≤ cost x := le_of_not_ge (mt decide_eq_true hle)
            rcases List.mem_cons.mp hb with rfl | hbrest
            · exact hmx
            · exact hmle b hbrest

theorem argminOption_eq_none_iff {α : Type*} (cost : α → ℝ) :
    ∀ {l : List α}, argminOption cost l = none ↔ l = []
  | [] => ⟨fun _ => rfl, fun _ => rfl⟩
  | x :: rest => by
      constructor
      · intro h
        simp only [argminOption] at h
        cases hrest : argminOption cost rest with
        | none => rw [hrest] at h; cases h
        | some b =>
            rw [hrest] at h
            dsimp only at h
            split_ifs at h
      · intro h; cases h

/-! ### Admissible filtering and closed-loop action selector -/

/-- Filter a finite menu to only physically admissible actions. -/
def filterAdmissible (lim : AdmissibilityLimits) (menu : List Action) : List Action :=
  menu.filter (fun a => (Classical.propDecidable (IsAdmissible lim a)).decide)

theorem mem_filterAdmissible_iff (lim : AdmissibilityLimits) (menu : List Action) (a : Action) :
    a ∈ filterAdmissible lim menu ↔ a ∈ menu ∧ IsAdmissible lim a := by
  unfold filterAdmissible
  simp only [List.mem_filter, decide_eq_true_eq]

/-- Select the minimum-cost admissible action from `menu`, or return the verified safe
    fallback if the control-tick deadline was missed or no menu candidate is admissible. -/
def selectAction (lim : AdmissibilityLimits) (cost : Action → ℝ)
    (menu : List Action) (deadlineMissed : Bool) : Action :=
  if deadlineMissed then
    safeFallbackAction lim
  else
    match argminOption cost (filterAdmissible lim menu) with
    | some a => a
    | none => safeFallbackAction lim

/-- On a control-tick deadline miss, `selectAction` always returns the verified safe fallback. -/
theorem selectAction_deadline_fallback (lim : AdmissibilityLimits) (cost : Action → ℝ)
    (menu : List Action) :
    selectAction lim cost menu true = safeFallbackAction lim := by
  simp [selectAction]

/-- Safety invariance: every action returned by `selectAction` (whether optimal menu choice
    or fallback) satisfies ALL physical admissibility constraints whenever the corridor is
    nonempty. -/
theorem selectAction_admissible (lim : AdmissibilityLimits) (cost : Action → ℝ)
    (menu : List Action) (deadlineMissed : Bool) (hcorr : lim.CorridorNonempty) :
    IsAdmissible lim (selectAction lim cost menu deadlineMissed) := by
  unfold selectAction
  split_ifs with hmiss
  · exact safeFallback_admissible hcorr
  · cases hmin : argminOption cost (filterAdmissible lim menu) with
    | none => exact safeFallback_admissible hcorr
    | some a =>
        have hmem := argminOption_mem cost hmin
        exact ((mem_filterAdmissible_iff lim menu a).mp hmem).2

/-- Optimality over any nonempty admissible menu when the deadline is not missed:
    `cost (selectAction ...) ≤ cost a` for every admissible candidate `a ∈ menu`. -/
theorem selectAction_optimal (lim : AdmissibilityLimits) (cost : Action → ℝ)
    (menu : List Action) (a : Action) (haMem : a ∈ menu) (haAdm : IsAdmissible lim a) :
    cost (selectAction lim cost menu false) ≤ cost a := by
  unfold selectAction
  simp only [Bool.false_eq_true, ↓reduceIte]
  have haFilt : a ∈ filterAdmissible lim menu :=
    (mem_filterAdmissible_iff lim menu a).mpr ⟨haMem, haAdm⟩
  cases hmin : argminOption cost (filterAdmissible lim menu) with
  | none =>
      have hnil := (argminOption_eq_none_iff cost).mp hmin
      rw [hnil] at haFilt
      cases haFilt
  | some chosen =>
      exact argminOption_le cost hmin a haFilt

end

end CVTL.AdaptiveOED.ControlPolicy
