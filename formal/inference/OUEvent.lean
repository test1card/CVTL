import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
import Mathlib.Tactic.NoncommRing

/-! Masked real-arithmetic event update in sciml/observation.py.
The observation selector is rectangular, with one row per retained channel.
The covariance S is the predicted latent covariance plus the event white covariance.
Each theorem concerns a single event after grouping in the observation schedule. -/
namespace CVTL.Inference.OUEvent
noncomputable section
open Matrix
variable {C : Type*} [Fintype C] [DecidableEq C] (p : C → Prop) [DecidablePred p]

def H : Matrix (Subtype p) C ℝ := fun i j => if i.val = j then 1 else 0
def D : Matrix C C ℝ := Matrix.diagonal (fun i => if p i then 1 else 0)
def kept (S : Matrix C C ℝ) := S.submatrix (fun i : Subtype p => i.val) (fun j : Subtype p => j.val)
def pad (S : Matrix C C ℝ) := D p * S * D p + (1 - D p)

omit [DecidablePred p] in
theorem selector_mul (S : Matrix C C ℝ) (i : Subtype p) (j : C) :
    (H p * S) i j = S i j := by classical simp [H, Matrix.mul_apply]

omit [DecidablePred p] in
theorem selector_cov (S : Matrix C C ℝ) : H p * S * (H p).transpose = kept p S := by
  classical
  ext i j
  simp [Matrix.mul_apply, H, Matrix.transpose_apply, kept]

omit [DecidablePred p] in
theorem selector_orthogonal : H p * (H p).transpose = 1 := by
  classical
  ext i j
  simp [Matrix.mul_apply, H, Matrix.transpose_apply, Matrix.one_apply, Subtype.ext_iff]

theorem selector_projection : (H p).transpose * H p = D p := by
  classical
  ext i j
  by_cases hi : p i
  · let k : Subtype p := ⟨i,hi⟩
    change (∑ l : Subtype p, (if l.val = i then (1:ℝ) else 0) * (if l.val = j then 1 else 0)) = _
    rw [Finset.sum_eq_single k]
    · simp [k, D, Matrix.diagonal_apply, hi]
    · intro l _ hl
      have h : l.val ≠ i := fun e => hl (Subtype.ext e)
      simp [h]
    · simp
  · simp [H, Matrix.mul_apply, D, Matrix.diagonal_apply, Matrix.transpose_apply,
      fun l : Subtype p => show l.val ≠ i from fun e => hi (e ▸ l.property), hi]

theorem mask_entry (S : Matrix C C ℝ) (i j : C) :
    pad p S i j = (if p i ∧ p j then S i j else 0) +
      (if i = j ∧ ¬p i then 1 else 0) := by
  classical
  by_cases hi : p i <;> by_cases hj : p j <;> by_cases e : i = j <;>
    simp_all [pad, D, Matrix.mul_diagonal, Matrix.diagonal_mul]

theorem pad_blocks (S : Matrix C C ℝ) :
    (pad p S).submatrix (Equiv.sumCompl p) (Equiv.sumCompl p) =
      Matrix.fromBlocks (kept p S) 0 0 (1 : Matrix {i // ¬p i} {i // ¬p i} ℝ) := by
  classical
  ext i j
  rcases i with i|i <;> rcases j with j|j
  · simp [Matrix.submatrix_apply, mask_entry, kept, i.property, j.property]
  · simp [Matrix.submatrix_apply, mask_entry, i.property, j.property]
  · have ne : i.val ≠ j.val := fun e => i.property (e ▸ j.property)
    simp [Matrix.submatrix_apply, mask_entry, i.property, ne]
  · simp [Matrix.submatrix_apply, mask_entry, i.property, Matrix.one_apply, Subtype.ext_iff]

theorem pad_det (S : Matrix C C ℝ) : (pad p S).det = (kept p S).det := by
  classical
  rw [← Matrix.det_submatrix_equiv_self (Equiv.sumCompl p) (pad p S), pad_blocks,
    Matrix.det_fromBlocks_zero₂₁, Matrix.det_one, mul_one]

theorem projection_inclusion : D p * (H p).transpose = (H p).transpose := by
  rw [← selector_projection, Matrix.mul_assoc, selector_orthogonal, Matrix.mul_one]

theorem pad_inclusion (S : Matrix C C ℝ) :
    pad p S * (H p).transpose = (H p).transpose * kept p S := by
  rw [pad, Matrix.add_mul, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc (D p * S),
    projection_inclusion, sub_self, add_zero, ← selector_projection, ← selector_cov]
  simp only [Matrix.mul_assoc]

theorem inverse_inclusion (S : Matrix C C ℝ) (unit : IsUnit (kept p S).det) :
    (pad p S)⁻¹ * (H p).transpose = (H p).transpose * (kept p S)⁻¹ := by
  have full : IsUnit (pad p S).det := (pad_det p S) ▸ unit
  calc
    _ = (pad p S)⁻¹ * ((H p).transpose * (kept p S * (kept p S)⁻¹)) := by
      rw [Matrix.mul_nonsing_inv _ unit, Matrix.mul_one]
    _ = (pad p S)⁻¹ * (pad p S * (H p).transpose) * (kept p S)⁻¹ := by
      rw [pad_inclusion]; simp only [Matrix.mul_assoc]
    _ = _ := by rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ full, Matrix.one_mul]

theorem padded_residual (y : C → ℝ) :
    (D p).mulVec y = (H p).transpose.mulVec ((H p).mulVec y) := by
  rw [← selector_projection, Matrix.mulVec_mulVec]

theorem quadratic (S : Matrix C C ℝ) (unit : IsUnit (kept p S).det) (y : C → ℝ) :
    (D p).mulVec y ⬝ᵥ (pad p S)⁻¹.mulVec ((D p).mulVec y) =
      (H p).mulVec y ⬝ᵥ (kept p S)⁻¹.mulVec ((H p).mulVec y) := by
  let z := (H p).mulVec y
  have act : (pad p S)⁻¹.mulVec ((H p).transpose.mulVec z) =
      (H p).transpose.mulVec ((kept p S)⁻¹.mulVec z) := by
    rw [Matrix.mulVec_mulVec, inverse_inclusion p S unit, ← Matrix.mulVec_mulVec]
  rw [padded_residual]
  change (H p).transpose.mulVec z ⬝ᵥ (pad p S)⁻¹.mulVec ((H p).transpose.mulVec z) = _
  rw [act, Matrix.mulVec_transpose (H p) z, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec,
    selector_orthogonal, Matrix.one_mulVec]

theorem log_det (S : Matrix C C ℝ) :
    Real.log (pad p S).det = Real.log (kept p S).det := congrArg Real.log (pad_det p S)

/-- The padded gain, restricted to retained innovations, equals the rectangular gain. -/
theorem gain_restrict (P S : Matrix C C ℝ) (unit : IsUnit (kept p S).det) :
    (P * D p * (pad p S)⁻¹) * (H p).transpose = P * (H p).transpose * (kept p S)⁻¹ := by
  rw [Matrix.mul_assoc, inverse_inclusion p S unit, ← Matrix.mul_assoc,
    Matrix.mul_assoc P, projection_inclusion]

theorem mean_update (P S : Matrix C C ℝ) (unit : IsUnit (kept p S).det) (m y : C → ℝ) :
    m + (P * D p * (pad p S)⁻¹).mulVec ((D p).mulVec y) =
    m + (P * (H p).transpose * (kept p S)⁻¹).mulVec ((H p).mulVec y) := by
  rw [padded_residual, Matrix.mulVec_mulVec, gain_restrict p P S unit]

theorem covariance_update (P S : Matrix C C ℝ) (unit : IsUnit (kept p S).det) :
    P - (P * D p * (pad p S)⁻¹) * (P * D p).transpose =
    P - (P * (H p).transpose * (kept p S)⁻¹) * (P * (H p).transpose).transpose := by
  have split : (P * D p).transpose = (H p).transpose * (P * (H p).transpose).transpose := by
    rw [← selector_projection, ← Matrix.mul_assoc, Matrix.transpose_mul]
  rw [split, ← Matrix.mul_assoc, gain_restrict p P S unit]

end

noncomputable section
open Matrix
variable {C : Type*} [Fintype C] [DecidableEq C]

def equicorr (ρ : ℝ) : Matrix C C ℝ :=
  (1-ρ) • 1 + ρ • Matrix.of (fun _ _ => 1)

/-- The implemented equicorrelation quadratic form, including its diagonal. -/
theorem equicorr_quadratic (ρ : ℝ) (x : C → ℝ) :
    x ⬝ᵥ (equicorr ρ).mulVec x = (1-ρ) * (∑ i, x i ^ 2) + ρ * (∑ i, x i)^2 := by
  simp only [equicorr, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
    dotProduct_add, dotProduct_smul, smul_eq_mul]
  have h : (Matrix.of (fun _ _ : C => (1:ℝ))).mulVec x = fun _ => ∑ i, x i := by
    funext j
    simp [Matrix.mulVec, dotProduct]
  rw [h]
  simp [dotProduct, pow_two, Finset.sum_mul]

theorem equicorr_positive {ρ : ℝ} (hρ : 0 ≤ ρ) (upper : ρ < 1) (x : C → ℝ) (hx : x ≠ 0) :
    0 < x ⬝ᵥ (equicorr ρ).mulVec x := by
  rw [equicorr_quadratic]
  have witness : ∃ i, x i ≠ 0 := by
    by_contra! h
    exact hx (funext h)
  obtain ⟨i,hi⟩ := witness
  exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr upper)
    (Finset.sum_pos' (fun j _ => sq_nonneg _) ⟨i, Finset.mem_univ _, sq_pos_of_ne_zero hi⟩))
    (mul_nonneg hρ (sq_nonneg _))

/-- Any strictly positive real quadratic form has a nonsingular matrix. -/
theorem unit_of_positive (A : Matrix C C ℝ) (pos : ∀ x ≠ 0, 0 < x ⬝ᵥ A.mulVec x) :
    IsUnit A.det := by
  apply isUnit_iff_ne_zero.mpr
  intro zero
  obtain ⟨x,hx,hAx⟩ := (Matrix.exists_mulVec_eq_zero_iff (M := A)).2 zero
  simpa [hAx] using pos x hx

variable (p : C → Prop) [DecidablePred p]

theorem kept_quadratic (A : Matrix C C ℝ) (x : Subtype p → ℝ) :
    x ⬝ᵥ (kept p A).mulVec x =
      (H p).transpose.mulVec x ⬝ᵥ A.mulVec ((H p).transpose.mulVec x) := by
  rw [← selector_cov, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]

theorem inclusion_ne_zero (x : Subtype p → ℝ) (hx : x ≠ 0) :
    (H p).transpose.mulVec x ≠ 0 := by
  intro h
  have eq := congrArg (H p).mulVec h
  rw [Matrix.mulVec_mulVec, selector_orthogonal, Matrix.one_mulVec, Matrix.mulVec_zero] at eq
  exact hx eq

/-- Sufficient nonsingularity for every event mask, including the empty mask.
P is the predicted latent covariance and w the strictly positive white variance. -/
theorem white_innovation_unit (P : Matrix C C ℝ) (hP : ∀ x, 0 ≤ x ⬝ᵥ P.mulVec x)
    {ρ w : ℝ} (hρ : 0 ≤ ρ) (upper : ρ < 1) (hw : 0 < w) :
    IsUnit (kept p (P + w • equicorr ρ)).det := by
  apply unit_of_positive
  intro x hx
  rw [kept_quadratic, Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
  exact add_pos_of_nonneg_of_pos (hP _)
    (mul_pos hw (equicorr_positive hρ upper _ (inclusion_ne_zero p x hx)))

/-- The actual lower-triangular solve and log-diagonal accumulation give exactly
the retained inverse quadratic form and log determinant, for a Cholesky factor. -/
theorem cholesky_outputs [LinearOrder C] (S L : Matrix C C ℝ) (y z : C → ℝ)
    (fact : pad p S = L * L.transpose) (tri : L.IsLowerTriangular) (diag : ∀ i, 0 < L i i)
    (sol : L.mulVec z = (D p).mulVec y) :
    z ⬝ᵥ z = (H p).mulVec y ⬝ᵥ (kept p S)⁻¹.mulVec ((H p).mulVec y) ∧
    2 * (∑ i, Real.log (L i i)) = Real.log (kept p S).det := by
  have detL := Matrix.det_of_isLowerTriangular L tri
  have uL : IsUnit L.det := isUnit_iff_ne_zero.mpr (detL ▸
    Finset.prod_ne_zero_iff.mpr (fun i _ => (diag i).ne'))
  have full : IsUnit (pad p S).det := by rw [fact, Matrix.det_mul, Matrix.det_transpose]; exact uL.mul uL
  have small : IsUnit (kept p S).det := (pad_det p S) ▸ full
  constructor
  · rw [← quadratic p S small, ← sol]
    let u := (pad p S)⁻¹.mulVec (L.mulVec z)
    have hu : (pad p S).mulVec u = L.mulVec z := by
      rw [show (pad p S).mulVec u = (pad p S * (pad p S)⁻¹).mulVec (L.mulVec z) from
        Matrix.mulVec_mulVec .., Matrix.mul_nonsing_inv _ full, Matrix.one_mulVec]
    rw [fact, ← Matrix.mulVec_mulVec] at hu
    have hu' := Matrix.mulVec_injective_of_isUnit ((Matrix.isUnit_iff_isUnit_det L).2 uL) hu
    change z ⬝ᵥ z = L.mulVec z ⬝ᵥ u
    rw [← Matrix.vecMul_transpose L z, ← Matrix.dotProduct_mulVec, hu']
  · rw [← pad_det p S, fact, Matrix.det_mul, Matrix.det_transpose,
      Real.log_mul uL.ne_zero uL.ne_zero, detL, Real.log_prod (fun i _ => (diag i).ne')]
    ring

/-- Two exact triangular solves used to form the transpose of the padded gain. -/
theorem gain_of_solves (P S L Z U : Matrix C C ℝ) (fact : pad p S = L * L.transpose)
    (unit : IsUnit (kept p S).det)
    (first : L * Z = (P * D p).transpose) (second : L.transpose * U = Z) :
    U.transpose = P * D p * (pad p S)⁻¹ := by
  have full : IsUnit (pad p S).det := (pad_det p S) ▸ unit
  have h : pad p S * U = (P * D p).transpose := by rw [fact, Matrix.mul_assoc, second, first]
  have sym : (pad p S).transpose = pad p S := by rw [fact, Matrix.transpose_mul, Matrix.transpose_transpose]
  have solved : U = (pad p S)⁻¹ * (P * D p).transpose := by
    rw [← h, ← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ full, Matrix.one_mul]
  rw [solved, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_nonsing_inv, sym]

/-- The subtracted matrix is B S⁻¹ Bᵀ. A symmetric prior and symmetric event
innovation make the explicit averaging with the transpose an exact identity. -/
theorem covariance_symmetric (P S : Matrix C C ℝ) (hp : P.transpose = P)
    (hs : (pad p S).transpose = pad p S) :
    let U := P - (P * D p * (pad p S)⁻¹) * (P * D p).transpose
    U.transpose = U ∧ (2:ℝ)⁻¹ • (U + U.transpose) = U := by
  dsimp only
  have h : (P - P * D p * (pad p S)⁻¹ * (P * D p).transpose).transpose =
      P - P * D p * (pad p S)⁻¹ * (P * D p).transpose := by
    rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.transpose_mul, Matrix.transpose_nonsing_inv, hs, hp, Matrix.mul_assoc (P * D p)]
  refine ⟨h, ?_⟩
  rw [h, ← two_smul ℝ, smul_smul, inv_mul_cancel₀ (by norm_num : (2:ℝ) ≠ 0), one_smul]

end

noncomputable section
open Matrix
variable {C : Type*} [Fintype C]

def NonnegForm (A : Matrix C C ℝ) : Prop := ∀ x, 0 ≤ x ⬝ᵥ A.mulVec x

theorem form_add {A B : Matrix C C ℝ} (a : NonnegForm A) (b : NonnegForm B) :
    NonnegForm (A+B) := by
  intro x
  rw [Matrix.add_mulVec, dotProduct_add]
  exact add_nonneg (a x) (b x)

theorem form_scale {A : Matrix C C ℝ} (a : NonnegForm A) {r : ℝ} (hr : 0 ≤ r) :
    NonnegForm (r • A) := by
  intro x
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
  exact mul_nonneg hr (a x)

theorem form_conjugate {A : Matrix C C ℝ} (a : NonnegForm A) (B : Matrix C C ℝ) :
    NonnegForm (B * A * B.transpose) := by
  intro x
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    ← Matrix.mulVec_transpose]
  exact a _

variable [DecidableEq C]

theorem equicorr_nonneg {ρ : ℝ} (hρ : 0 ≤ ρ) (upper : ρ < 1) :
    NonnegForm (equicorr ρ : Matrix C C ℝ) := by
  intro x
  by_cases hx : x = 0
  · simp [hx]
  · exact (equicorr_positive hρ upper x hx).le

variable (p : C → Prop) [DecidablePred p]

theorem missing_nonnegative : NonnegForm (1 - D p) := by
  intro x
  have entry (i : C) :
      ((1-D p).mulVec x) i = if p i then 0 else x i := by
    by_cases h : p i <;> simp [Matrix.sub_mulVec, D, Matrix.mulVec_diagonal, h]
  apply Finset.sum_nonneg
  intro i _
  rw [entry]
  by_cases h : p i <;> simp [h, mul_self_nonneg]

theorem pad_nonnegative {R : Matrix C C ℝ} (hr : NonnegForm R) :
    NonnegForm (pad p R) := by
  apply form_add _ (missing_nonnegative p)
  simpa only [D, Matrix.diagonal_transpose] using form_conjugate hr (D p)

theorem pad_symmetric {S : Matrix C C ℝ} (hs : S.transpose = S) :
    (pad p S).transpose = pad p S := by
  simp [pad, Matrix.transpose_mul, hs, D, Matrix.mul_assoc]

/-- Joseph form proves positivity of the implemented subtractive update.
The factor P D is the cross-covariance, and pad R includes the dummy unit variances. -/
theorem posterior_nonnegative (P R : Matrix C C ℝ) (hP : NonnegForm P) (hR : NonnegForm R)
    (ps : P.transpose = P) (unit : IsUnit (kept p (P+R)).det) :
    NonnegForm (P - P * D p * (pad p (P+R))⁻¹ * (P * D p).transpose) := by
  let M := pad p (P+R)
  let K := P * D p * M⁻¹
  let J := 1 - K * D p
  have dSym : (D p).transpose = D p := Matrix.diagonal_transpose _
  have full : IsUnit M.det := (pad_det p (P+R)) ▸ unit
  have km : K * M = P * D p := by
    dsimp [K]
    rw [Matrix.mul_assoc, Matrix.nonsing_inv_mul _ full, Matrix.mul_one]
  have noise : pad p R = M - D p * P * D p := by
    dsimp [M,pad]
    rw [Matrix.mul_add, Matrix.add_mul]
    abel
  have joseph : J * P * J.transpose + K * (pad p R) * K.transpose =
      P - K * (P * D p).transpose := by
    rw [noise]
    dsimp only [J]
    rw [Matrix.transpose_sub, Matrix.transpose_one, Matrix.transpose_mul K (D p), dSym, Matrix.transpose_mul P (D p), ps, dSym]
    calc
      _ = P - K * D p * P - P * D p * K.transpose + K * M * K.transpose := by noncomm_ring
      _ = _ := by rw [km]; noncomm_ring
  rw [show P - P * D p * (pad p (P+R))⁻¹ * (P * D p).transpose =
      J * P * J.transpose + K * pad p R * K.transpose from joseph.symm]
  exact form_add (form_conjugate hP J) (form_conjugate (pad_nonnegative p hR) K)

omit [DecidableEq C] in
/-- OU propagation is a nonnegative weighted sum of the posterior and stationary covariance. -/
theorem predict_nonnegative (P Q : Matrix C C ℝ) (hp : NonnegForm P) (hq : NonnegForm Q)
    {φ : ℝ} (hφ : 0 ≤ φ) (le : φ ≤ 1) : NonnegForm (φ^2 • P + (1-φ^2) • Q) :=
  form_add (form_scale hp (sq_nonneg _)) (form_scale hq (by nlinarith [mul_nonneg hφ (sub_nonneg.mpr le)]))

end
end CVTL.Inference.OUEvent
