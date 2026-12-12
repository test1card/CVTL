import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A finite two-run reference for OED2. Weights may be unnormalised.
    K can depend on the frozen history of run 1. The second state must
    contain every shared latent variable needed by the second likelihood.
    The provenance guard addresses IDs, not physical independence. -/
noncomputable section
namespace CVTL.RepeatPass

variable {A B : Type} [Fintype A] [Fintype B]

def mass (w : A → ℝ) : ℝ := ∑ a, w a
def normW (w : A → ℝ) (a : A) : ℝ := w a / mass w
def weigh (w likelihood : A → ℝ) (a : A) : ℝ := w a * likelihood a
def transfer (K : A → B → ℝ) (w : A → ℝ) (b : B) : ℝ := ∑ a, w a * K a b

theorem transfer_mass (K : A → B → ℝ) (w : A → ℝ)
    (rows : ∀ a, ∑ b, K a b = 1) : mass (transfer K w) = mass w := by
  unfold mass transfer
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum, rows, mul_one]

omit [Fintype B] in
theorem transfer_nonnegative (K : A → B → ℝ) (w : A → ℝ)
    (hk : ∀ a b, 0 ≤ K a b) (hw : ∀ a, 0 ≤ w a) (b : B) :
    0 ≤ transfer K w b :=
  Finset.sum_nonneg fun a _ => mul_nonneg (hw a) (hk a b)

theorem normalized_mass (w : A → ℝ) (hw : 0 < mass w) : mass (normW w) = 1 := by
  change (∑ a, w a / mass w) = 1
  rw [← Finset.sum_div]
  exact div_self hw.ne'

/-- Joint evaluation marginalises the old state and uses each factor once. -/
def joint (p l₁ : A → ℝ) (K : A → B → ℝ) (l₂ : B → ℝ) (b : B) : ℝ :=
  ∑ a, p a * l₁ a * K a b * l₂ b

def second (p l₁ : A → ℝ) (K : A → B → ℝ) (l₂ : B → ℝ) : B → ℝ :=
  weigh (transfer K (normW (weigh p l₁))) l₂

omit [Fintype B] in
theorem second_scale (p l₁ : A → ℝ) (K : A → B → ℝ) (l₂ : B → ℝ) (b : B) :
    second p l₁ K l₂ b = joint p l₁ K l₂ b / mass (weigh p l₁) := by
  unfold second transfer normW joint weigh
  rw [Finset.sum_mul, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro a _
  ring

/-- Equality of the entire two-pass posterior, not just its covariance.
    Positive evidence is a precondition. Do not report a zero-mass update. -/
theorem sequential_eq_joint (p l₁ : A → ℝ) (K : A → B → ℝ) (l₂ : B → ℝ)
    (h₁ : 0 < mass (weigh p l₁)) (h₁₂ : 0 < mass (joint p l₁ K l₂)) :
    0 < mass (second p l₁ K l₂) ∧
    normW (second p l₁ K l₂) = normW (joint p l₁ K l₂) := by
  have hm : mass (second p l₁ K l₂) = mass (joint p l₁ K l₂) / mass (weigh p l₁) := by
    change (∑ b, second p l₁ K l₂ b) = (∑ b, joint p l₁ K l₂ b) / mass (weigh p l₁)
    simp_rw [second_scale, Finset.sum_div]
  refine ⟨hm ▸ ?_, ?_⟩
  · exact div_pos h₁₂ h₁
  · funext b
    unfold normW
    rw [hm, second_scale]
    field_simp [h₁.ne', h₁₂.ne']

/-- Keep s (e.g. copper parameters), sum out a (old contact), and
    draw a fresh contact b conditionally on s. -/
def remount {S : Type} [Fintype S] (w : S × A → ℝ) (fresh : S → B → ℝ)
    (s : S) (b : B) : ℝ := (∑ a, w (s,a)) * fresh s b

omit [Fintype B] in
theorem remount_eq_transfer {S : Type} [Fintype S] [DecidableEq S]
    (w : S × A → ℝ) (fresh : S → B → ℝ) (s : S) (b : B) :
    transfer (fun (x : S × A) (y : S × B) =>
      if x.1 = y.1 then fresh y.1 y.2 else 0) w (s,b) = remount w fresh s b := by
  rw [transfer, Fintype.sum_prod_type, remount]
  simp [← Finset.sum_mul]

theorem remount_preserves_shared {S : Type} [Fintype S]
    (w : S × A → ℝ) (fresh : S → B → ℝ) (s : S)
    (rows : ∀ t, ∑ b, fresh t b = 1) :
    (∑ b, remount w fresh s b) = ∑ a, w (s,a) := by
  unfold remount
  rw [← Finset.mul_sum, rows, mul_one]

/-- At fixed observed history, equal likelihoods cannot distinguish
    two hypotheses. The equality is in cross products to allow zero weights. -/
theorem equal_likelihood (w l : A → ℝ) (i j : A) (he : l i = l j) :
    normW (weigh w l) i * w j = normW (weigh w l) j * w i := by
  unfold normW weigh
  rw [he]
  ring

abbrev EventId := Nat × Nat × Nat  -- physical capture, channel, conversion

def accept (used holdout : Finset EventId) (incoming : List EventId) : Bool :=
  decide (incoming ≠ [] ∧ incoming.Nodup ∧ ∀ e ∈ incoming, e ∉ used ∧ e ∉ holdout)

theorem accept_sound {used holdout : Finset EventId} {incoming : List EventId}
    (h : accept used holdout incoming = true) :
    incoming ≠ [] ∧ incoming.Nodup ∧ ∀ e ∈ incoming, e ∉ used ∧ e ∉ holdout :=
  of_decide_eq_true h

theorem accepted_blocks_disjoint {used holdout : Finset EventId} {first next : List EventId}
    (h : accept (used ∪ first.toFinset) holdout next = true) :
    ∀ e ∈ first, e ∉ next := by
  intro e he hn
  exact ((accept_sound h).2.2 e hn).1 (Finset.mem_union.mpr (Or.inr (List.mem_toFinset.mpr he)))

example : accept {} {} [] = false := by decide +kernel
example : accept {(1,2,3)} {} [(2,2,3)] = true := by decide +kernel
example : accept {(1,2,3)} {} [(1,2,3)] = false := by decide +kernel
example : accept {} {(2,2,3)} [(2,2,3)] = false := by decide +kernel
example : accept {} {} [(2,2,3),(2,2,3)] = false := by decide +kernel

/-- Prior odds 1:1, evidence ratio 3:1. Copying that evidence changes 3/4 to 9/10. -/
example : (3 / (3+1) : ℚ) = 3/4 ∧ (3*3 / (3*3+1) : ℚ) = 9/10 := by decide +kernel
end CVTL.RepeatPass
end
