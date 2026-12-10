import OUEvent
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

namespace CVTL.Inference.OUBlock
open Matrix
noncomputable section
variable {I J : Type*} [Fintype I] [Fintype J] [DecidableEq I] [DecidableEq J]

def density {A : Type*} [Fintype A] [DecidableEq A] (K : Matrix A A ℝ) (x : A → ℝ) : ℝ :=
  -(x ⬝ᵥ K⁻¹.mulVec x + Real.log K.det + Fintype.card A * Real.log (2*Real.pi)) / 2

def assembled (A : Matrix I I ℝ) (B : Matrix J I ℝ) (S : Matrix J J ℝ) :=
  Matrix.fromBlocks A (A*B.transpose) (B*A) (S+B*A*B.transpose)

/-- One lower-unit block factor for the regression of the entire future on a current innovation. -/
theorem factor (A : Matrix I I ℝ) (B : Matrix J I ℝ) (S : Matrix J J ℝ) :
    let L := Matrix.fromBlocks (1 : Matrix I I ℝ) 0 B (1 : Matrix J J ℝ)
    assembled A B S = L * Matrix.fromBlocks A 0 0 S * L.transpose := by
  dsimp only
  simp [assembled, Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply, add_comm]

theorem determinant (A : Matrix I I ℝ) (B : Matrix J I ℝ) (S : Matrix J J ℝ) :
    (assembled A B S).det = A.det*S.det := by
  rw [factor, Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose,
    Matrix.det_fromBlocks_zero₁₂, Matrix.det_fromBlocks_zero₂₁]
  simp

/-- The normalized joint log density factors into the density of a current
event and the conditional density of the remaining observations. -/
theorem density_split (A : Matrix I I ℝ) (B : Matrix J I ℝ) (S : Matrix J J ℝ)
    (ua : IsUnit A.det) (us : IsUnit S.det) (x : I → ℝ) (y : J → ℝ) :
    density (assembled A B S) (Sum.elim x y) =
      density A x + density S (y - B.mulVec x) := by
  let z := y - B.mulVec x
  let v := S⁻¹.mulVec z
  let u := A⁻¹.mulVec x - B.transpose.mulVec v
  have au : A.mulVec (A⁻¹.mulVec x) = x := by rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ ua, Matrix.one_mulVec]
  have sv : S.mulVec v = z := by dsimp [v]; rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ us, Matrix.one_mulVec]
  have first : A.mulVec u + (A * B.transpose).mulVec v = x := by
    dsimp only [u]
    rw [Matrix.mulVec_sub, au, ← Matrix.mulVec_mulVec, sub_add_cancel]
  have second : (B*A).mulVec u + (S + B*A*B.transpose).mulVec v = y := by
    rw [Matrix.add_mulVec, ← Matrix.mulVec_mulVec u B A, sv]
    have aux := congrArg B.mulVec first
    rw [Matrix.mulVec_add, Matrix.mulVec_mulVec v B (A * B.transpose), ← Matrix.mul_assoc] at aux
    dsimp only [z]
    abel_nf at aux ⊢
    grind
  have total : (assembled A B S).mulVec (Sum.elim u v) = Sum.elim x y := by
    rw [assembled, Matrix.fromBlocks_mulVec]
    exact congrArg₂ Sum.elim first second
  have unit : IsUnit (assembled A B S).det := by rw [determinant]; exact ua.mul us
  have inv : (assembled A B S)⁻¹.mulVec (Sum.elim x y) = Sum.elim u v := by
    rw [← total, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ unit, Matrix.one_mulVec]
  have quad : Sum.elim x y ⬝ᵥ (assembled A B S)⁻¹.mulVec (Sum.elim x y) =
      x ⬝ᵥ A⁻¹.mulVec x + z ⬝ᵥ S⁻¹.mulVec z := by
    rw [inv, sumElim_dotProduct_sumElim]
    dsimp only [u,z,v]
    rw [dotProduct_sub, sub_dotProduct, Matrix.dotProduct_transpose_mulVec, dotProduct_comm (B.mulVec x)]
    ring
  unfold density
  rw [quad, determinant, Real.log_mul ua.ne_zero us.ne_zero, Fintype.card_sum, Nat.cast_add]
  dsimp only [z]
  ring

omit [Fintype J] [DecidableEq J] in
/-- Real event-to-future covariance reduction. F maps the current latent state
to the means of future observations; Z is their independent process/white
covariance. Replacing P with the Kalman posterior yields the exact Schur complement. -/
theorem event_factor {C : Type*} [Fintype C] [DecidableEq C] (P : Matrix C C ℝ)
    (H : Matrix I C ℝ) (F : Matrix J C ℝ) (Z : Matrix J J ℝ) (A : Matrix I I ℝ)
    (ps : P.transpose = P) (hs : A.transpose = A) (ua : IsUnit A.det) :
    let K := P*H.transpose*A⁻¹
    let P' := P-K*(P*H.transpose).transpose
    Matrix.fromBlocks A (H*P*F.transpose) (F*P*H.transpose) (F*P*F.transpose+Z) =
      assembled A (F*K) (F*P'*F.transpose+Z) := by
  let K := P*H.transpose*A⁻¹
  have ka : K*A = P*H.transpose := by
    dsimp [K]
    rw [Matrix.mul_assoc, Matrix.nonsing_inv_mul _ ua, Matrix.mul_one]
  have ak : A*K.transpose = H*P := by
    have := congrArg Matrix.transpose ka
    simpa only [Matrix.transpose_mul, hs, ps, Matrix.transpose_transpose] using this
  change _ = assembled A (F*K) _
  unfold assembled
  congr 1
  · rw [Matrix.transpose_mul, ← Matrix.mul_assoc, ak]
  · simp only [Matrix.mul_assoc, ka]
  · change F*P*F.transpose+Z =
      F*(P-K*(P*H.transpose).transpose)*F.transpose + Z + F*K*A*(F*K).transpose
    rw [Matrix.transpose_mul F K, Matrix.transpose_mul P H.transpose, Matrix.transpose_transpose, ps,
      Matrix.mul_sub, Matrix.sub_mul]
    have cancel : F * (K * (H*P)) * F.transpose = F*K*A*(K.transpose*F.transpose) := by
      simp only [Matrix.mul_assoc, ← ak]
    rw [cancel]
    abel

end
end CVTL.Inference.OUBlock
