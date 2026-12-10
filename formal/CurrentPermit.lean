import Lean

/-!
Single-use current setpoints, projected from `crates/cvtl-safety/src/supervisor.rs`
(git blob 3ecacb77f89f55bb37ab1d018bca905f963ffc4c).

One supervisor, serialized calls and normal returns. A tick is the exact integer
nanosecond representation of a Rust Duration. Only its equality is used. Branch
setpoints are opaque. The observable is ControlDecision.currents at return,
including every pair with a nonzero branch. For the Rust interpretation, map the
stored AuthorizedTick to its timestamp, Running to the entry state, the two
handoff flags to their actual Result discriminants and the Drive pair unchanged.
Monitor results, controller outputs and numeric guards enter as observed branch
outcomes. The Lean proofs are about this projection. They do not establish a
refinement of compiled Rust, numeric bounds or delivered current.

An accepted journal handoff means that SafetyJournal::record returned Ok(())
for the corresponding record (lines 73–75, 310–326, 367–377). In the store
implementation, Journal::record delegates to Session::accept, which returns a
queue receipt (cvtl-store/src/session.rs:407–431,675–693). The writer persists
records separately. Disk durability is outside this interface.
-/
namespace CVTL.CurrentPermit

abbrev Tick := Nat
abbrev Permit := Option Tick

/-- Every observation replaces any older authorization (lines 189–215).
    The monitor fault list must be empty and the observation handoff accepted. -/
def observe (t : Tick) (running monitorClear observationAccepted : Bool) : Permit :=
  if running && monitorClear && observationAccepted then some t else none

/-- Outcomes after the exact permit timestamp matches. Precheck failure covers
    rejection of the floating-point clock comparison or a controller error
    (283–290). commit_control takes the permit and repeats the Running and time
    checks (300–309). Under the serialized call from regulate there is no intervening
    supervisor mutation. A rejected recheck also projects to precheckFailure.

    On accepted Control handoff, eligible contains the Drive pair iff output.fault
    is absent, bounds exist, command_violation is absent, and the limited-power
    comparison passes. Non-Drive actions produce none regardless of their result.
    On rejected handoff, eligible is ignored. The model omits the fault-reason
    priority and the order of skipped checks (310–352). -/
inductive Path (α : Type) where
  | precheckFailure
  | commit (recordAccepted : Bool) (eligible : Option (α × α))

structure Attempt (α : Type) where
  tick : Tick
  running : Bool
  path : Path α

structure Decision (α : Type) where
  remaining : Permit
  currents : Option (α × α)

/-- The early non-Running return (274–278) preserves authorization. A running
    attempt consumes it on every outcome via take() or control_failure().
    Both trip and control_failure clear authorization (380–391). -/
def regulate (permit : Permit) (call : Attempt α) : Decision α :=
  if call.running then
    if permit = some call.tick then
      match call.path with
      | .precheckFailure => ⟨none, none⟩
      | .commit true eligible => ⟨none, eligible⟩
      | .commit false _ => ⟨none, none⟩
    else ⟨none, none⟩
  else ⟨permit, none⟩

theorem issuedIff (permit : Permit) (call : Attempt α) (pair : α × α) :
    (regulate permit call).currents = some pair ↔
      call.running = true ∧ permit = some call.tick ∧ call.path = .commit true (some pair) := by
  obtain ⟨t, running, path⟩ := call
  cases running <;> cases path with
  | precheckFailure => simp [regulate]
  | commit accepted eligible => cases accepted <;> by_cases h : permit = some t <;> simp [regulate, h]

theorem rejectedRecord {t : Tick} {running : Bool} (permit : Permit) (eligible : Option (α × α)) :
    (regulate permit ⟨t, running, .commit false eligible⟩).currents = none := by
  cases running <;> simp [regulate]

theorem runningSpends (permit : Permit) (t : Tick) (path : Path α) :
    (regulate permit ⟨t, true, path⟩).remaining = none := by
  cases path with
  | precheckFailure => simp [regulate]
  | commit accepted eligible => cases accepted <;> by_cases matched : permit = some t <;> simp [regulate, matched]

/-- In Running, a different Duration discards the old permit before consulting
    the separate floating-point tick clock or the controller (280–289). -/
theorem wrongTimestamp {issued now : Tick} (different : issued ≠ now) (path : Path α) :
    regulate (some issued) ⟨now, true, path⟩ = ⟨none, none⟩ := by
  simp [regulate, different]

/-- List the returned pairs for consecutive regulate calls on one supervisor.
    No other method occurs inside this interval. In particular journal_failed is
    separate: it calls trip, clears the slot, and starts an empty-permit suffix
    (185–187,380–383). Attempt order and Running may vary arbitrarily here. -/
def releases (permit : Permit) : List (Attempt α) → List (α × α)
  | [] => []
  | call :: rest =>
    let d := regulate permit call
    d.currents.toList ++ releases d.remaining rest

theorem emptyPermit (calls : List (Attempt α)) : releases none calls = [] := by
  induction calls with
  | nil => rfl
  | cons call rest ih =>
    obtain ⟨t, running, path⟩ := call
    cases running <;> simp [releases, regulate, ih]

/-- Reaching a Control handoff implies Running with a matching permit. Its
    rejection suppresses this pair and every later pair until another observe. -/
theorem rejectedControlTrace (t : Tick) (eligible : Option (α × α)) (rest : List (Attempt α)) :
    releases (some t) (⟨t, true, .commit false eligible⟩ :: rest) = [] := by
  simp [releases, regulate, emptyPermit]

theorem atMostOnce (permit : Permit) (calls : List (Attempt α)) :
    (releases permit calls).length ≤ 1 := by
  induction calls generalizing permit with
  | nil => simp [releases]
  | cons call rest ih =>
    obtain ⟨t, running, path⟩ := call
    cases running with
    | false => simpa [releases, regulate] using (ih permit)
    | true =>
      simp only [releases, runningSpends, emptyPermit, List.append_nil]
      cases (regulate permit ⟨t, true, path⟩).currents <;> simp

/-- Each interval starts at an observe return, whose projected permit replaces
    the preceding slot, then contains only regulate calls. Intervals can
    have arbitrary lengths. The bound counts grants, without a uniqueness
    assumption on the list of timestamp values. A concrete monitor separately
    checks the progression of time (cvtl-safety/src/monitor.rs:238–250). -/
theorem countAcrossObservations (intervals : List (Permit × List (Attempt α))) :
    (intervals.flatMap (fun interval => releases interval.1 interval.2)).length ≤
      intervals.countP (fun interval => interval.1.isSome) := by
  induction intervals with
  | nil => simp
  | cons interval rest ih =>
    obtain ⟨permit, calls⟩ := interval
    cases permit with
    | none => simpa [List.countP_cons, emptyPermit] using ih
    | some t =>
      have one := atMostOnce (some t) calls
      simp only [List.flatMap_cons, List.length_append, List.countP_cons]
      simp only [Option.isSome_some, ↓reduceIte]
      omega

/-- After a rejected observation handoff, the previous permit is already gone. -/
theorem rejectedObservation (t : Tick) (running monitorClear : Bool) (calls : List (Attempt α)) :
    releases (observe t running monitorClear false) calls = [] := by
  simp [observe, emptyPermit]

/-- Non-vacuity: the current, accepted observation and accepted eligible control
    can return any candidate pair, including a nonzero candidate. -/
theorem eligibleWitness (t : Tick) (pair : α × α) :
    (regulate (observe t true true true) ⟨t, true, .commit true (some pair)⟩).currents =
      some pair := by simp [observe, regulate]

end CVTL.CurrentPermit
