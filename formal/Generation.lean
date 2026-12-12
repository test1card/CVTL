import Lean

/-!
Request generation as a checked 64-bit successor. "none" is the overflow
reported by checked_add, before Rust's expect converts it into a panic.
The trace counts calls to invalidate from a successfully created machine
(generation zero). It models only the sequence of generation values.
-/
namespace CVTL.Generation

abbrev Word := BitVec 64
abbrev maximum : Word := BitVec.allOnes 64

def checkedNext (g : Word) : Option Word :=
  if g.uaddOverflow 1 then none else some (g + 1)

theorem exhausted (g : Word) : checkedNext g = none ↔ g = maximum := by
  simp only [checkedNext, BitVec.uaddOverflow, decide_eq_true_eq]
  have bound := g.isLt
  have maxNat : maximum.toNat = 2^64 - 1 := rfl
  rw [← BitVec.toNat_inj, maxNat]
  change (if 2^64 ≤ g.toNat + 1 then none else some (g + 1)) = none ↔ _
  split <;> simp_all <;> omega

/-- A normal return represents the ordinary natural successor, without wrap. -/
theorem normal (g next : Word) :
    checkedNext g = some next ↔ next.toNat = g.toNat + 1 := by
  have nb := next.isLt
  by_cases overflow : g.uaddOverflow 1
  · have large : 2^64 ≤ g.toNat + 1 := of_decide_eq_true overflow
    have no := (show checkedNext g = none by unfold checkedNext; rw [ite_eq_left overflow])
    rw [no]
    constructor
    · intro impossible; cases impossible
    · intro successor; omega
  · have add : (g + 1).toNat = g.toNat + 1 :=
      BitVec.toNat_add_of_not_uaddOverflow overflow
    simp only [checkedNext, ite_eq_right overflow, Option.some.injEq]
    rw [← add, eq_comm, BitVec.toNat_inj]

theorem strictlyIncreases {g next : Word} (ok : checkedNext g = some next) : g < next := by
  have successor := (normal g next).mp ok
  change g.toNat < next.toNat
  omega

/-- Every length below 2^64 has a normal trace; exactly the next invalidation
    after 2^64−1 successful ones exhausts the counter. -/
def after : Nat → Option Word
  | 0 => some 0
  | n + 1 => (after n).bind checkedNext

theorem reach (n : Nat) (bound : n < 2^64) : after n = some (BitVec.ofNat 64 n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [after, ih (by omega)]
    apply (normal _ _).mpr
    simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound, Nat.mod_eq_of_lt (by omega : n < 2^64)]

theorem finalNormal : after (2^64 - 1) = some maximum :=
  reach (2^64 - 1) (by decide)

theorem firstOverflow : after (2^64) = none := by
  have unfoldLast (n : Nat) : after (n + 1) = (after n).bind checkedNext := rfl
  rw [show 2^64 = (2^64 - 1) + 1 by decide, unfoldLast, finalNormal]
  exact (exhausted maximum).mpr rfl

end CVTL.Generation
