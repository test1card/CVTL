import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Algebra.Field.Defs
import Mathlib.Algebra.BigOperators.Module
import Mathlib.Tactic.Abel

namespace CVTL.TableauDifference
open scoped BigOperators
variable {K E : Type*} [Field K] [AddCommGroup E] [Module K E]

/-- Computed minus reference, with residual defined as stage minus tableau RHS.
The predecessor set is explicit so the same identity applies to an explicit first stage. -/
theorem stage {S : Type*} (p : Finset S) (i : S) (a : S → K)
    (M : S → E →ₗ[K] E) (f : S → E → E) (y z : S → E)
    (u v r s : E)
    (hy : y i = u + ∑ j ∈ p, a j • f j (y j) + a i • f i (y i) + r)
    (hz : z i = v + ∑ j ∈ p, a j • f j (z j) + a i • f i (z i) + s)
    (sec : ∀ j, f j (y j) - f j (z j) = M j (y j - z j)) :
    (y i - z i) - a i • M i (y i - z i) =
      (u - v) + ∑ j ∈ p, a j • M j (y j - z j) + (r - s) := by
  simp_rw [← sec, smul_sub, Finset.sum_sub_distrib]
  nth_rw 1 [hy]
  nth_rw 1 [hz]
  abel

theorem stiffOutput (y z u v r s : E) (hy : u = y + r) (hz : v = z + s) :
    u - v = (y - z) + (r - s) := by rw [hy, hz]; abel

/-- Left inverse needed only at the actual stage error. -/
theorem resolve (M R : E →ₗ[K] E) (a : K) (x b r : E)
    (eqn : x - a • M x = b + r) (inv : R (x - a • M x) = x) :
    x = R b + R r := by rw [← R.map_add, ← eqn, inv]

/-- A causal resolved tableau propagates any finite family of input channels
independently. The seed includes the resolved initial and local-stage injections. -/
theorem superpose {C : Type*} (channels : Finset C)
    (T : ℕ → ℕ → E →ₗ[K] E) (seed part : ℕ → C → E) (x : ℕ → E)
    (total : ∀ i, x i = (∑ c ∈ channels, seed i c) +
      ∑ j ∈ Finset.range i, T i j (x j))
    (each : ∀ i c, part i c = seed i c +
      ∑ j ∈ Finset.range i, T i j (part j c)) :
    ∀ i, x i = ∑ c ∈ channels, part i c := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [total]
    conv_rhs => enter [2, c]; rw [each i c]
    rw [Finset.sum_add_distrib, Finset.sum_comm (s := channels)]
    congr 1
    apply Finset.sum_congr rfl
    intro j hj
    rw [ih j (Finset.mem_range.mp hj), map_sum]

end CVTL.TableauDifference
