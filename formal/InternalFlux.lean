import Lean

namespace CVTL.InternalFlux

open Lean.Grind

variable {F : Type} [AddCommGroup F] {n : Nat}

/-- A signed internal transfer in watts, counted out of its source and into its sink. -/
structure Link (n : Nat) (F : Type) where
  source : Fin n
  sink : Fin n
  flow : F

/-- Add one signed contribution to a single node's enthalpy rate. -/
def addAt (rates : Fin n → F) (node : Fin n) (flow : F) (i : Fin n) : F :=
  if i = node then rates i + flow else rates i

private theorem sum_addAt (rates : Fin n → F) (node : Fin n) (flow : F) :
    (List.ofFn (addAt rates node flow)).sum = (List.ofFn rates).sum + flow := by
  induction n with
  | zero => exact Fin.elim0 node
  | succ n ih =>
    refine Fin.cases ?_ (fun j => ?_) node
    · simp [List.ofFn_succ, addAt, Fin.succ_ne_zero, AddCommMonoid.add_assoc, AddCommMonoid.add_comm]
    · simp only [List.ofFn_succ, List.sum_cons]
      have tail := ih (fun i => rates i.succ) j
      unfold addAt at tail
      simpa only [addAt, Fin.succ_inj, ite_eq_right (Fin.succ_ne_zero j).symm,
        AddCommMonoid.add_assoc] using congrArg (rates 0 + ·) tail

/-- Apply the paired source/sink update used by Model.vector_field in thermal.py. -/
def transfer (rates : Fin n → F) (edge : Link n F) : Fin n → F :=
  addAt (addAt rates edge.source (-edge.flow)) edge.sink edge.flow

/-- Any finite sequence of internal transfers preserves the sum of external nodal rates. -/
theorem networkConservation (rates : Fin n → F) (edges : List (Link n F)) :
    (List.ofFn (edges.foldl transfer rates)).sum = (List.ofFn rates).sum := by
  induction edges generalizing rates with
  | nil => rfl
  | cons edge edges ih =>
    rw [List.foldl_cons, ih]
    unfold transfer
    rw [sum_addAt, sum_addAt, AddCommMonoid.add_assoc, AddCommGroup.neg_add_cancel,
      AddCommMonoid.add_zero]

end CVTL.InternalFlux
