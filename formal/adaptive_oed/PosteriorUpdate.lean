import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.Symmetric
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Linear-Gaussian Precision & Information Updates (OED2 M5)

Formalizes sequential linear-Gaussian precision/information updates
`Λ_new = Λ_prior + Hᵀ * R⁻¹ * H` in both scalar and finite-dimensional matrix form
(`Matrix (Fin n) (Fin n) ℝ`) for causal observation policies depending only on prior history.

Key proved properties:
1. Symmetry and positive-(semi)definiteness preservation (`IsPSD` / `IsPD`) under both
   rank-1 (`w • vecMulVec h h`) and block (`Hᵀ * Rinv * H`) observation updates;
2. Sequential-batch equivalence (`seq_update_eq_batch`, `seqFold_eq_batchSum`): updating
   sequentially yields the exact same precision matrix as a single batch update;
3. Monotonicity of precision in the Loewner order (`Λ_old ≤_L Λ_new`) for linear-Gaussian
   updates, and scalar variance non-increase (`(λ_prior + info)⁻¹ ≤ λ_prior⁻¹`).

IMPORTANT SCOPE BOUNDARY (PLAN.md §6 & §8):
Precision Loewner-monotonicity and deterministic posterior variance non-increase are
properties of the **linear-Gaussian** (known-Jacobian, homoskedastic) update proved here.
They are NOT claimed for arbitrary nonlinear or heteroskedastic realizations, where a single
realized observation can increase conditional posterior variance even while expected
posterior variance decreases (proved explicitly in `PredictiveRisk.pointwise_increase_possible`).
-/

namespace CVTL.AdaptiveOED.PosteriorUpdate

open Matrix
noncomputable section

/-! ### Scalar linear-Gaussian precision update -/

/-- Scalar observation information `h² / σ²` for sensitivity `h` and noise std `σ`. -/
def scalarObsInfo (h σ : ℝ) : ℝ :=
  h ^ 2 / σ ^ 2

/-- Scalar precision update `λ_new = λ_prior + info`. -/
def scalarPrecisionUpdate (lamPrior info : ℝ) : ℝ :=
  lamPrior + info

theorem scalarObsInfo_nonneg (h σ : ℝ) : 0 ≤ scalarObsInfo h σ := by
  unfold scalarObsInfo
  positivity

theorem scalarPrecisionUpdate_pos {lamPrior info : ℝ}
    (hPrior : 0 < lamPrior) (hInfo : 0 ≤ info) :
    0 < scalarPrecisionUpdate lamPrior info := by
  unfold scalarPrecisionUpdate
  linarith

theorem scalar_seq_update_eq_batch (lamPrior info₁ info₂ : ℝ) :
    scalarPrecisionUpdate (scalarPrecisionUpdate lamPrior info₁) info₂ =
      scalarPrecisionUpdate lamPrior (info₁ + info₂) := by
  unfold scalarPrecisionUpdate
  ring

/-- In the scalar linear-Gaussian case, adding nonnegative information never increases
    posterior variance `λ⁻¹`. -/
theorem scalar_variance_nonincreasing {lamPrior info : ℝ}
    (hPrior : 0 < lamPrior) (hInfo : 0 ≤ info) :
    (scalarPrecisionUpdate lamPrior info)⁻¹ ≤ lamPrior⁻¹ := by
  have hle : lamPrior ≤ scalarPrecisionUpdate lamPrior info := by
    unfold scalarPrecisionUpdate
    linarith
  exact inv_anti₀ hPrior hle

/-! ### Finite-dimensional linear-Gaussian precision update -/

/-- Real symmetric positive semidefiniteness via quadratic forms. -/
def IsPSD {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  M.IsSymm ∧ ∀ x : Fin n → ℝ, 0 ≤ x ⬝ᵥ (M *ᵥ x)

/-- Real symmetric strict positive definiteness via quadratic forms. -/
def IsPD {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  M.IsSymm ∧ ∀ x : Fin n → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (M *ᵥ x)

/-- Every strictly positive-definite matrix is positive semidefinite. -/
theorem IsPD.toPSD {n : ℕ} {M : Matrix (Fin n) (Fin n) ℝ} (h : IsPD M) : IsPSD M := by
  refine ⟨h.1, fun x => ?_⟩
  by_cases hx : x = 0
  · subst hx
    simp
  · exact (h.2 x hx).le

/-- Block observation information matrix `I = Hᵀ * Rinv * H` for Jacobian `H` and
    inverse noise covariance `Rinv`. -/
def blockObsInfo {m n : ℕ} (H : Matrix (Fin m) (Fin n) ℝ)
    (Rinv : Matrix (Fin m) (Fin m) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Hᵀ * Rinv * H

/-- Rank-1 observation information matrix `I = w • (h ⊗ h)` for sensitivity vector `h`
    and inverse variance weight `w ≥ 0`. -/
def rank1ObsInfo {n : ℕ} (h : Fin n → ℝ) (w : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  w • vecMulVec h h

/-- Precision matrix update `Λ_new = Λ_prior + I`. -/
def precisionUpdate {n : ℕ} (Λ_prior I : Matrix (Fin n) (Fin n) ℝ) :
    Matrix (Fin n) (Fin n) ℝ :=
  Λ_prior + I

/-- Loewner partial order on real symmetric matrices: `A ≤_L B` iff `B - A` is PSD. -/
def LoewnerLE {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  IsPSD (B - A)

/-- Quadratic form identity for congruence `Hᵀ * Rinv * H`:
    `xᵀ (Hᵀ Rinv H) x = (H x)ᵀ Rinv (H x)`. -/
lemma quadForm_blockObsInfo {m n : ℕ} (H : Matrix (Fin m) (Fin n) ℝ)
    (Rinv : Matrix (Fin m) (Fin m) ℝ) (x : Fin n → ℝ) :
    x ⬝ᵥ ((blockObsInfo H Rinv) *ᵥ x) = (H *ᵥ x) ⬝ᵥ (Rinv *ᵥ (H *ᵥ x)) := by
  unfold blockObsInfo
  rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
      Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- Block observation information `Hᵀ * Rinv * H` is symmetric (`IsSymm`) whenever
    `Rinv` is symmetric. -/
theorem blockObsInfo_isSymm {m n : ℕ} (H : Matrix (Fin m) (Fin n) ℝ)
    {Rinv : Matrix (Fin m) (Fin m) ℝ} (hSymm : Rinv.IsSymm) :
    (blockObsInfo H Rinv).IsSymm := by
  unfold blockObsInfo Matrix.IsSymm at *
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hSymm,
      Matrix.mul_assoc]

/-- Block observation information `Hᵀ * Rinv * H` is positive semidefinite (and symmetric)
    whenever `Rinv` is positive semidefinite. -/
theorem blockObsInfo_psd {m n : ℕ} (H : Matrix (Fin m) (Fin n) ℝ)
    {Rinv : Matrix (Fin m) (Fin m) ℝ} (hR : IsPSD Rinv) :
    IsPSD (blockObsInfo H Rinv) := by
  refine ⟨blockObsInfo_isSymm H hR.1, fun x => ?_⟩
  rw [quadForm_blockObsInfo]
  exact hR.2 (H *ᵥ x)

/-- Quadratic form identity for rank-1 observation `w • (h ⊗ h)`:
    `xᵀ (w • h hᵀ) x = w * (h · x)²`. -/
lemma quadForm_rank1ObsInfo {n : ℕ} (h : Fin n → ℝ) (w : ℝ) (x : Fin n → ℝ) :
    x ⬝ᵥ ((rank1ObsInfo h w) *ᵥ x) = w * (h ⬝ᵥ x) ^ 2 := by
  unfold rank1ObsInfo
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
  congr 1
  simp only [dotProduct, Matrix.mulVec, Matrix.vecMulVec_apply]
  have hinner : ∀ i : Fin n, (∑ j : Fin n, h i * h j * x j) = h i * ∑ j : Fin n, h j * x j := by
    intro i
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  simp_rw [hinner]
  have hcomm : (∑ i : Fin n, x i * h i) = ∑ i : Fin n, h i * x i := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hmul : (∑ i : Fin n, x i * (h i * ∑ j : Fin n, h j * x j)) =
      (∑ i : Fin n, x i * h i) * ∑ j : Fin n, h j * x j := by
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hmul, hcomm, sq]

/-- Rank-1 observation information `w • (h ⊗ h)` is positive semidefinite when `w ≥ 0`. -/
theorem rank1ObsInfo_psd {n : ℕ} (h : Fin n → ℝ) {w : ℝ} (hw : 0 ≤ w) :
    IsPSD (rank1ObsInfo h w) := by
  refine ⟨?_, fun x => ?_⟩
  · unfold rank1ObsInfo Matrix.IsSymm
    ext i j
    simp [Matrix.vecMulVec_apply, mul_comm]
  · rw [quadForm_rank1ObsInfo]
    exact mul_nonneg hw (sq_nonneg _)

/-- Updating a positive-semidefinite precision matrix with any PSD information block
    preserves symmetry and positive semidefiniteness. -/
theorem posterior_psd {n : ℕ} {Λ_prior I : Matrix (Fin n) (Fin n) ℝ}
    (hPrior : IsPSD Λ_prior) (hI : IsPSD I) :
    IsPSD (precisionUpdate Λ_prior I) := by
  refine ⟨?_, fun x => ?_⟩
  · unfold precisionUpdate Matrix.IsSymm
    rw [Matrix.transpose_add, hPrior.1, hI.1]
  · unfold precisionUpdate
    rw [Matrix.add_mulVec, dotProduct_add]
    exact add_nonneg (hPrior.2 x) (hI.2 x)

/-- Updating a strictly positive-definite prior precision matrix with any PSD information
    block preserves symmetry and strict positive definiteness. -/
theorem posterior_pd {n : ℕ} {Λ_prior I : Matrix (Fin n) (Fin n) ℝ}
    (hPrior : IsPD Λ_prior) (hI : IsPSD I) :
    IsPD (precisionUpdate Λ_prior I) := by
  refine ⟨?_, fun x hx => ?_⟩
  · unfold precisionUpdate Matrix.IsSymm
    rw [Matrix.transpose_add, hPrior.1, hI.1]
  · unfold precisionUpdate
    rw [Matrix.add_mulVec, dotProduct_add]
    exact add_pos_of_pos_of_nonneg (hPrior.2 x hx) (hI.2 x)

/-- Block-update specialization: `Λ_prior + Hᵀ * Rinv * H` is strictly positive definite
    and symmetric whenever `Λ_prior` is `IsPD` and `Rinv` is `IsPSD`. -/
theorem block_posterior_pd {m n : ℕ} {Λ_prior : Matrix (Fin n) (Fin n) ℝ}
    (H : Matrix (Fin m) (Fin n) ℝ) {Rinv : Matrix (Fin m) (Fin m) ℝ}
    (hPrior : IsPD Λ_prior) (hR : IsPSD Rinv) :
    IsPD (precisionUpdate Λ_prior (blockObsInfo H Rinv)) :=
  posterior_pd hPrior (blockObsInfo_psd H hR)

/-- Rank-1 update specialization: `Λ_prior + w • (h ⊗ h)` is `IsPD` when `w ≥ 0`. -/
theorem rank1_posterior_pd {n : ℕ} {Λ_prior : Matrix (Fin n) (Fin n) ℝ}
    (h : Fin n → ℝ) {w : ℝ} (hPrior : IsPD Λ_prior) (hw : 0 ≤ w) :
    IsPD (precisionUpdate Λ_prior (rank1ObsInfo h w)) :=
  posterior_pd hPrior (rank1ObsInfo_psd h hw)

/-- Sequential-batch equivalence: updating sequentially with `I₁` then `I₂` yields the
    exact same precision matrix as a single batch update with `I₁ + I₂`. -/
theorem seq_update_eq_batch {n : ℕ} (Λ_prior I₁ I₂ : Matrix (Fin n) (Fin n) ℝ) :
    precisionUpdate (precisionUpdate Λ_prior I₁) I₂ =
      precisionUpdate Λ_prior (I₁ + I₂) := by
  unfold precisionUpdate
  exact add_assoc Λ_prior I₁ I₂

/-- Sequential fold over an arbitrary list of causal observation information matrices
    equals a single batch update with their sum. -/
theorem seqFold_eq_batchSum {n : ℕ} (Λ_prior : Matrix (Fin n) (Fin n) ℝ)
    (infos : List (Matrix (Fin n) (Fin n) ℝ)) :
    infos.foldl precisionUpdate Λ_prior = precisionUpdate Λ_prior infos.sum := by
  induction infos generalizing Λ_prior with
  | nil =>
      simp [precisionUpdate]
  | cons I rest ih =>
      simp only [List.foldl_cons, List.sum_cons]
      rw [ih (precisionUpdate Λ_prior I), seq_update_eq_batch]

/-- Sequential fold preserves `IsPD` whenever every individual information block is `IsPSD`. -/
theorem seqFold_pd {n : ℕ} {Λ_prior : Matrix (Fin n) (Fin n) ℝ}
    {infos : List (Matrix (Fin n) (Fin n) ℝ)}
    (hPrior : IsPD Λ_prior) (hAll : ∀ I ∈ infos, IsPSD I) :
    IsPD (infos.foldl precisionUpdate Λ_prior) := by
  induction infos generalizing Λ_prior with
  | nil =>
      simpa using hPrior
  | cons I rest ih =>
      simp only [List.foldl_cons]
      apply ih (posterior_pd hPrior (hAll I List.mem_cons_self))
      intro J hJ
      exact hAll J (List.mem_cons_of_mem I hJ)

/-- Loewner monotonicity of precision for linear-Gaussian updates:
    `Λ_old ≤_L Λ_old + I` whenever `I` is `IsPSD`. -/
theorem precision_loewner_mono {n : ℕ} (Λ_old I : Matrix (Fin n) (Fin n) ℝ)
    (hI : IsPSD I) :
    LoewnerLE Λ_old (precisionUpdate Λ_old I) := by
  unfold LoewnerLE precisionUpdate
  simpa using hI

/-- Quadratic-form consequence of Loewner monotonicity: for every direction `x`,
    precision along `x` is nondecreasing under linear-Gaussian updates. -/
theorem precision_quadForm_mono {n : ℕ} (Λ_old I : Matrix (Fin n) (Fin n) ℝ)
    (hI : IsPSD I) (x : Fin n → ℝ) :
    x ⬝ᵥ (Λ_old *ᵥ x) ≤ x ⬝ᵥ ((precisionUpdate Λ_old I) *ᵥ x) := by
  unfold precisionUpdate
  rw [Matrix.add_mulVec, dotProduct_add]
  linarith [hI.2 x]

/-- Block specialization of Loewner precision monotonicity. -/
theorem block_precision_loewner_mono {m n : ℕ} (Λ_old : Matrix (Fin n) (Fin n) ℝ)
    (H : Matrix (Fin m) (Fin n) ℝ) {Rinv : Matrix (Fin m) (Fin m) ℝ}
    (hR : IsPSD Rinv) :
    LoewnerLE Λ_old (precisionUpdate Λ_old (blockObsInfo H Rinv)) :=
  precision_loewner_mono Λ_old (blockObsInfo H Rinv) (blockObsInfo_psd H hR)

/-! ### Schur conditional variance reduction bounds (Joint Assembly Addendum M3 & M5) -/

/-- 2×2 joint linear-Gaussian covariance matrix `[[Σ_QQ, Σ_Qg], [Σ_Qg, Σ_gg]]`. -/
def jointCov2x2 (varQ covQg varG : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.of fun i j =>
    if i = 0 then (if j = 0 then varQ else covQg)
    else (if j = 0 then covQg else varG)

/-- Scalar Schur variance reduction `D_g = Σ_Qg² / Σ_gg` from knowing nuisance parameter `g`. -/
def schurVarReduction (covQg varG : ℝ) : ℝ :=
  covQg ^ 2 / varG

/-- Scalar Schur conditional variance `Var(Q | g) = Σ_QQ - Σ_Qg² / Σ_gg`. -/
def schurCondVar (varQ covQg varG : ℝ) : ℝ :=
  varQ - schurVarReduction covQg varG

/-- PSD of the 2×2 joint covariance matrix implies Cauchy–Schwarz: `Σ_Qg² ≤ Σ_QQ * Σ_gg`. -/
theorem jointCov2x2_psd_implies_cauchy_schwarz {varQ covQg varG : ℝ}
    (hPSD : IsPSD (jointCov2x2 varQ covQg varG)) (hVarG : 0 < varG) :
    covQg ^ 2 ≤ varQ * varG := by
  let x : Fin 2 → ℝ := fun i => if i = 0 then varG else -covQg
  have hq : 0 ≤ x ⬝ᵥ (jointCov2x2 varQ covQg varG *ᵥ x) := hPSD.2 x
  have hexp :
      x ⬝ᵥ (jointCov2x2 varQ covQg varG *ᵥ x) = varG * (varQ * varG - covQg ^ 2) := by
    simp [jointCov2x2, x, dotProduct, mulVec, Fin.sum_univ_two]
    ring
  rw [hexp] at hq
  nlinarith

/-- Scalar Schur conditional variance reduction bounds for a 2×2 PSD linear-Gaussian joint
    covariance: `0 ≤ D_g ≤ Σ_QQ` (equivalently `0 ≤ Var(Q | g) ≤ Σ_QQ`). -/
theorem schur_var_reduction_bounds {varQ covQg varG : ℝ}
    (hPSD : IsPSD (jointCov2x2 varQ covQg varG)) (hVarG : 0 < varG) :
    (0 ≤ schurVarReduction covQg varG ∧ schurVarReduction covQg varG ≤ varQ) ∧
      (0 ≤ schurCondVar varQ covQg varG ∧ schurCondVar varQ covQg varG ≤ varQ) := by
  have hcs : covQg ^ 2 ≤ varQ * varG := jointCov2x2_psd_implies_cauchy_schwarz hPSD hVarG
  have hD_nonneg : 0 ≤ schurVarReduction covQg varG := by
    unfold schurVarReduction
    exact div_nonneg (sq_nonneg covQg) hVarG.le
  have hD_le : schurVarReduction covQg varG ≤ varQ := by
    unfold schurVarReduction
    exact (div_le_iff₀ hVarG).mpr hcs
  refine ⟨⟨hD_nonneg, hD_le⟩, ?_, ?_⟩
  · unfold schurCondVar
    linarith
  · unfold schurCondVar
    linarith

/-- Noisy direct measurement bound (`Σ_gg + R_g` with `R_g ≥ 0`): noisy knowledge of `g`
    yields nonnegative variance reduction bounded above by exact knowledge `D_g ≤ Σ_QQ`. -/
theorem schur_noisy_measurement_bounds {varQ covQg varG noiseVarR : ℝ}
    (hPSD : IsPSD (jointCov2x2 varQ covQg varG)) (hVarG : 0 < varG) (hR : 0 ≤ noiseVarR) :
    0 ≤ schurVarReduction covQg (varG + noiseVarR) ∧
      schurVarReduction covQg (varG + noiseVarR) ≤ schurVarReduction covQg varG ∧
      schurVarReduction covQg (varG + noiseVarR) ≤ varQ := by
  have hDenPos : 0 < varG + noiseVarR := by linarith
  have hNonneg : 0 ≤ schurVarReduction covQg (varG + noiseVarR) := by
    unfold schurVarReduction
    exact div_nonneg (sq_nonneg covQg) hDenPos.le
  have hLeExact : schurVarReduction covQg (varG + noiseVarR) ≤ schurVarReduction covQg varG := by
    unfold schurVarReduction
    exact div_le_div_of_nonneg_left (sq_nonneg covQg) hVarG (by linarith)
  have hExactLe : schurVarReduction covQg varG ≤ varQ :=
    (schur_var_reduction_bounds hPSD hVarG).1.2
  exact ⟨hNonneg, hLeExact, le_trans hLeExact hExactLe⟩

/-- General `m`-dimensional block Schur conditional variance reduction
    `D_g = Σ_Qg ⋅ (Σ_gg⁻¹ *ᵥ Σ_gQ)` satisfies `0 ≤ D_g ≤ Σ_QQ` whenever the joint
    `(1 + m)`-block covariance quadratic form is PSD and `Σ_gg⁻¹` is PSD with
    `Σ_gg * Σ_gg⁻¹ = 1`. -/
theorem block_schur_var_reduction_bounds {m : ℕ}
    (varQ : ℝ) (covQg : Fin m → ℝ)
    (SigmaGG SigmaGGInv : Matrix (Fin m) (Fin m) ℝ)
    (hInvPSD : IsPSD SigmaGGInv)
    (hMulInv : SigmaGG * SigmaGGInv = 1)
    (hJointPSD : ∀ (α : ℝ) (y : Fin m → ℝ),
      0 ≤ α ^ 2 * varQ + 2 * α * (covQg ⬝ᵥ y) + y ⬝ᵥ (SigmaGG *ᵥ y)) :
    0 ≤ covQg ⬝ᵥ (SigmaGGInv *ᵥ covQg) ∧
      covQg ⬝ᵥ (SigmaGGInv *ᵥ covQg) ≤ varQ := by
  constructor
  · exact hInvPSD.2 covQg
  · let z : Fin m → ℝ := SigmaGGInv *ᵥ covQg
    have hq := hJointPSD 1 (-z)
    have hSz : SigmaGG *ᵥ z = covQg := by
      dsimp only [z]
      rw [Matrix.mulVec_mulVec, hMulInv, Matrix.one_mulVec]
    have hDot1 : covQg ⬝ᵥ (-z) = -(covQg ⬝ᵥ z) := dotProduct_neg covQg z
    have hDot2 : (-z) ⬝ᵥ (SigmaGG *ᵥ (-z)) = covQg ⬝ᵥ z := by
      rw [Matrix.mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg, hSz, dotProduct_comm]
    rw [hDot1, hDot2] at hq
    dsimp only [z] at hq
    linarith

end

end CVTL.AdaptiveOED.PosteriorUpdate
