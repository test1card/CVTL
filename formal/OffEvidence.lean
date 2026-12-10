import Lean

/-!
S1 models the OFF-evidence projection of `crates/cvtl-safety/src/machine.rs`
(git blob 2b4bdb43a953fbed68e5d6c131ed16a8b345723d, lines 97–116, 170–202).
Each token pairs its session with its request generation. Each trace starts just
after a fresh OFF request and ends before invalidation, disconnection or a new
request. Confirmation calls are serialized. An unsuccessful call leaves the
projected state unchanged. A completed pair clears the pending request.
The caller supplies branch identity and validates the evidence (lines 24–29).
This model has no sensor, clock, actuator or physical OFF assumption.
-/
namespace CVTL.OffEvidence

abbrev Token := UInt64 × UInt64

inductive Branch where | a | b
  deriving DecidableEq

inductive Action where | off | on
  deriving DecidableEq

inductive State where
  | idle
  | pending (token : Token) (action : Action) (seenA seenB : Bool)
  | offVerified
  deriving DecidableEq

def fresh (token : Token) : State := .pending token .off false false

def fromMarks (token : Token) (a b : Bool) : State :=
  if a && b then .offVerified else .pending token .off a b

/-- Project the state after confirm_off, including unchanged states on StaleRequest. -/
def confirm (connected : Bool) (token : Token) (branch : Branch) (state : State) : State :=
  match state with
  | .pending current .off a b =>
    if connected ∧ token = current then
      match branch with
      | .a => fromMarks current true b
      | .b => fromMarks current a true
    else state
  | _ => state

theorem disconnected (token : Token) (branch : Branch) (state : State) :
    confirm false token branch state = state := by
  cases state with
  | pending current action a b => cases action <;> simp [confirm]
  | _ => rfl

theorem staleToken {token current : Token} (stale : token ≠ current)
    (branch : Branch) (a b : Bool) :
    confirm true token branch (.pending current .off a b) = .pending current .off a b := by
  simp [confirm, stale]

theorem onRequest (connected : Bool) (token current : Token) (branch : Branch) (a b : Bool) :
    confirm connected token branch (.pending current .on a b) = .pending current .on a b := rfl

theorem noPending (connected : Bool) (token : Token) (branch : Branch) :
    confirm connected token branch .idle = .idle ∧
      confirm connected token branch .offVerified = .offVerified := ⟨rfl, rfl⟩

abbrev Ack := Token × Branch

/-- Chronological calls within one connected OFF request, including stale tokens. -/
def run (state : State) (calls : List Ack) : State :=
  calls.foldl (fun s event => confirm true event.1 event.2 s) state

private theorem runFromMarks (token : Token) (calls : List Ack) (a b : Bool) :
    run (fromMarks token a b) calls =
      fromMarks token (a || decide ((token, .a) ∈ calls)) (b || decide ((token, .b) ∈ calls)) := by
  induction calls generalizing a b with
  | nil => simp [run]
  | cons event rest ih =>
    obtain ⟨other, branch⟩ := event
    change run (confirm true other branch (fromMarks token a b)) rest = _
    have step : confirm true other branch (fromMarks token a b) =
        fromMarks token (a || decide ((token, Branch.a) = (other, branch)))
          (b || decide ((token, Branch.b) = (other, branch))) := by
      by_cases same : other = token
      · subst other
        cases branch <;> cases a <;> cases b <;> simp [confirm, fromMarks]
      · have diff := Ne.symm same
        cases branch <;> cases a <;> cases b <;> simp [confirm, fromMarks, same, diff]
    rw [step, ih]
    simp [Bool.or_assoc]

/-- Full iff for any number and order of calls, including duplicates and stale tokens. -/
theorem verifiedIffBoth (token : Token) (calls : List Ack) :
    run (fresh token) calls = .offVerified ↔
      (token, .a) ∈ calls ∧ (token, .b) ∈ calls := by
  change run (fromMarks token false false) calls = .offVerified ↔ _
  rw [runFromMarks]
  by_cases a : (token, Branch.a) ∈ calls <;> by_cases b : (token, Branch.b) ∈ calls <;>
    simp [fromMarks, a, b]

theorem eitherOrder (token : Token) :
    run (fresh token) [(token, .a), (token, .b)] = .offVerified ∧
    run (fresh token) [(token, .b), (token, .a)] = .offVerified := by
  simp [verifiedIffBoth]

theorem duplicateAlone (token : Token) (branch : Branch) :
    run (fresh token) [(token, branch), (token, branch)] ≠ .offVerified := by
  cases branch <;> simp [verifiedIffBoth]

end CVTL.OffEvidence
