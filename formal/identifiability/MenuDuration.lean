import Mathlib.Data.List.MinMax
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Data.Rat.Floor
import Lean

namespace CVTL.Identifiability.MenuDuration

structure FailureEvent where
  id : String
  bound : ℚ
  deriving DecidableEq

/-- All durations in the same time unit. Setup is charged once; cycle includes
the full pair and the per-pair reset. Positive h is recorded for the row budget. -/
structure Row where
  id : Nat
  h : ℚ
  setup : ℚ
  cycle : ℚ
  allowed : Bool
  qcBound : ℚ
  netBound : ℚ
  refBound : ℚ
  temperatureSpan : ℚ
  failureEvents : List FailureEvent
  lowerBounds : List Nat
  deriving DecidableEq

structure Targets where
  qc : ℚ
  net : ℚ
  reference : ℚ
  temperatureSpan : ℚ
  jointFailure : ℚ

def jointFailureBound (r : Row) : ℚ := (r.failureEvents.map (·.bound)).sum

def eligible (u : Targets) (r : Row) : Bool := decide
  (r.allowed = true ∧ 0 < r.h ∧ 0 ≤ r.setup ∧ 0 ≤ r.cycle ∧
   0 ≤ r.qcBound ∧ r.qcBound ≤ u.qc ∧ 0 ≤ r.netBound ∧ r.netBound ≤ u.net ∧
   0 ≤ r.refBound ∧ r.refBound ≤ u.reference ∧
   0 ≤ r.temperatureSpan ∧ r.temperatureSpan ≤ u.temperatureSpan ∧
   (r.failureEvents.map (·.id)).Nodup ∧
   (∀ event ∈ r.failureEvents, 0 ≤ event.bound ∧ event.bound ≤ 1) ∧
   jointFailureBound r ≤ u.jointFailure ∧ u.jointFailure ≤ 1)

def repeatFloor (bounds : List Nat) := bounds.foldr max 1

theorem floor_iff (bounds : List Nat) (n : Nat) :
    repeatFloor bounds ≤ n ↔ 1 ≤ n ∧ ∀ k ∈ bounds, k ≤ n := by
  induction bounds with
  | nil => simp [repeatFloor]
  | cons k ks ih =>
    change max k (repeatFloor ks) ≤ n ↔ _
    rw [max_le_iff,ih]
    simp only [List.mem_cons,forall_eq_or_imp]
    tauto

/-- Positive repeat count for the reducible variance and remaining variance
room after paying the common covariance contribution. -/
def varianceFloor (variance room : ℚ) : Option Nat :=
  if 0 < room then some (max 1 ⌈variance/room⌉₊)
  else if variance = 0 ∧ room = 0 then some 1 else none

theorem varianceFloor_iff {variance room : ℚ} (hv : 0 ≤ variance) (n : Nat) :
    (∃ k, varianceFloor variance room = some k ∧ k ≤ n) ↔
      1 ≤ n ∧ variance ≤ (n:ℚ)*room := by
  by_cases positive : 0 < room
  · simp [varianceFloor, positive, Nat.ceil_le, div_le_iff₀ positive]
  by_cases flat : variance = 0 ∧ room = 0
  · simp [varianceFloor, flat]
  simp only [varianceFloor, ite_eq_right positive, ite_eq_right flat, reduceCtorEq, false_and, exists_false,
    false_iff, not_and]
  intro hn h
  have npos : 0 < (n:ℚ) := by exact_mod_cast (show 0 < n from hn)
  have roomNonneg : 0 ≤ room := nonneg_of_mul_nonneg_right (hv.trans h) npos
  have hr : room = 0 := le_antisymm (le_of_not_gt positive) roomNonneg
  have ev : variance ≤ 0 := by simpa [hr] using h
  exact flat ⟨le_antisymm ev hv, hr⟩

/-- Certifies the integer threshold for the Chebyshev bound with a common
variance, in the same units as variance divided by squared margin. -/
theorem riskFloor_iff {variance common margin alpha : ℚ} (hv : 0 ≤ variance)
    (hm : 0 < margin) (n : Nat) :
    (∃ k, varianceFloor variance (alpha*margin^2-common) = some k ∧ k ≤ n) ↔
      1 ≤ n ∧ (common+variance/n)/margin^2 ≤ alpha := by
  rw [varianceFloor_iff hv]
  apply and_congr_right
  intro hn
  have npos : 0 < (n:ℚ) := by exact_mod_cast (show 0 < n from hn)
  rw [mul_comm (n:ℚ), ← div_le_iff₀ npos, div_le_iff₀ (sq_pos_of_pos hm)]
  constructor <;> intro h <;> linarith only [h]

def cost (r : Row) (n : Nat) : ℚ := r.setup + n*r.cycle

def selectRow (menu : List Row) (u : Targets) : Option Row :=
  (menu.filter (eligible u)).argmin (fun r => cost r (repeatFloor r.lowerBounds))

def feasible (menu : List Row) (u : Targets) (r : Row) (n : Nat) : Prop :=
  r ∈ menu ∧ eligible u r = true ∧ 1 ≤ n ∧ ∀ k ∈ r.lowerBounds, k ≤ n

theorem shortest {menu : List Row} {u : Targets} {winner : Row} (won : selectRow menu u = some winner) :
    feasible menu u winner (repeatFloor winner.lowerBounds) ∧
    ∀ r n, feasible menu u r n → cost winner (repeatFloor winner.lowerBounds) ≤ cost r n := by
  have membership := List.mem_filter.mp (List.argmin_mem (f := fun r : Row => cost r (repeatFloor r.lowerBounds)) won)
  refine ⟨⟨membership.1,membership.2,(floor_iff _ _).mp le_rfl⟩,?_⟩
  rintro r n ⟨mem,ok,one,bounds⟩
  have best := List.le_of_mem_argmin (f := fun row : Row => cost row (repeatFloor row.lowerBounds))
    (List.mem_filter.mpr ⟨mem,ok⟩) won
  have nfloor := (floor_iff _ _).mpr ⟨one,bounds⟩
  have cycle := (of_decide_eq_true ok : r.allowed = true ∧ _).2.2.2.1
  exact best.trans (add_le_add_right (mul_le_mul_of_nonneg_right (by exact_mod_cast nfloor) cycle) _)

theorem no_plan {menu : List Row} {u : Targets} :
    selectRow menu u = none ↔ ¬ ∃ r n, feasible menu u r n := by
  rw [selectRow,List.argmin_eq_none,List.filter_eq_nil_iff]
  constructor
  · intro empty ⟨r,n,mem,ok,_⟩
    exact empty r mem ok
  · intro h r mem ok
    exact h ⟨r,repeatFloor r.lowerBounds,mem,ok,(floor_iff _ _).mp le_rfl⟩

/-- A separately established risk certificate for one threshold on each row.
No independence, concentration inequality or monotonicity of the true risk
is supplied by the duration optimizer. -/
theorem selectedRisk {β : Type*} [Preorder β] {menu : List Row} {u : Targets} {winner : Row} {α : β}
    (risk : Row → Nat → β) (threshold : Row → Nat)
    (cert : ∀ r ∈ menu, eligible u r = true →
      threshold r ∈ r.lowerBounds ∧ ∀ n, threshold r ≤ n → risk r n ≤ α)
    (won : selectRow menu u = some winner) :
    risk winner (repeatFloor winner.lowerBounds) ≤ α := by
  obtain ⟨mem,ok,_,bounds⟩ := (shortest won).1
  obtain ⟨present,valid⟩ := cert winner mem ok
  exact valid _ (bounds _ present)

end CVTL.Identifiability.MenuDuration

namespace CVTL.Identifiability.MenuDuration
open Lean

private instance : FromJson ℚ where
  fromJson? input := do
    let number ← input.getNum?
    return (number.mantissa : ℚ) / (10:ℚ)^number.exponent

deriving instance FromJson for FailureEvent, Row, Targets

private structure ScoreRisk where
  margin : ℚ
  bias : ℚ
  reducibleVariance : ℚ
  commonVariance : ℚ
  alpha : ℚ
  deriving FromJson

private structure Variant where
  row : Row
  scoreRisk : Option ScoreRisk
  deriving FromJson

private structure MenuInput where
  targets : Targets
  variants : List Variant
  deriving FromJson

private def Variant.withRisk (v : Variant) : Except String (Option Row) := do
  let some r := v.scoreRisk | return some v.row
  unless 0 ≤ r.bias ∧ 0 ≤ r.margin ∧ 0 ≤ r.alpha ∧ r.alpha ≤ 1 ∧
      0 ≤ r.reducibleVariance ∧ 0 ≤ r.commonVariance do
    throw s!"invalid score risk budget in row {v.row.id}"
  if r.margin ≤ r.bias then
    return none
  let room := r.alpha*(r.margin-r.bias)^2-r.commonVariance
  return (varianceFloor r.reducibleVariance room).map fun n =>
    {v.row with lowerBounds := n :: v.row.lowerBounds}

private def rowResult (r : Row) : Json :=
  let n := repeatFloor r.lowerBounds
  Json.mkObj [("id", toJson r.id), ("pairs", toJson n),
    ("h_s", toJson (toString r.h)), ("elapsed_s", toJson (toString (cost r n))),
    ("joint_failure_bound", toJson (toString (jointFailureBound r)))]

private def runMenu (input : MenuInput) : Except String Json := do
  unless (input.variants.map (·.row.id)).Nodup do
    throw "duplicate menu row ID"
  let mut menu : Array Row := #[]
  let mut impossible : Array Nat := #[]
  for v in input.variants do
    match ← v.withRisk with
    | none => impossible := impossible.push v.row.id
    | some row => menu := menu.push row
  let selected := (selectRow menu.toList input.targets).map rowResult
  return Json.mkObj [("selected", selected.getD Json.null),
    ("eligible", toJson ((menu.filter (eligible input.targets)).map rowResult)),
    ("unattainable_risk_certificates", toJson impossible)]

def runFile (path : System.FilePath) : IO Unit := do
  let raw ← IO.FS.readFile path
  match Json.parse raw >>= fromJson? >>= runMenu with
  | .error message => throw (IO.userError message)
  | .ok output => IO.println output.pretty

end CVTL.Identifiability.MenuDuration

def main : List String → IO Unit
  | [path] => CVTL.Identifiability.MenuDuration.runFile ⟨path⟩
  | _ => throw (IO.userError "usage: lean --run MenuDuration.lean <menu.json>")
