import OUOrder
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

namespace CVTL.Inference.OUEquivalence
open CVTL.Inference.OUOrder Matrix
open scoped BigOperators Matrix

noncomputable section

/-- Scalar predicted variance at each retained row of the column. -/
def prior (v w : ℝ) (φ : ℕ → ℝ) : ℕ → ℝ
  | 0 => v
  | n+1 =>
    let p := prior v w φ n
    predictVariance v (φ n) ((1-p/(p+w))*p)

def innovation (P : ℕ → ℝ) (w : ℝ) (n : ℕ) := P n+w

def gain (P : ℕ → ℝ) (w : ℝ) (n : ℕ) := P n/(P n+w)

/-- Predicted mean coefficients in past (unnormalized) innovations.
The new observation is its prediction plus its own innovation. -/
def predictor (φ g : ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0, _ => 0
  | n+1, k => φ n * (predictor φ g n k + if k=n then g n else 0)

def observation (m : ℕ → ℕ → ℝ) (n k : ℕ) : ℝ := m n k + if k=n then 1 else 0

theorem predictor_future (φ g : ℕ → ℝ) {k n : ℕ} (h : n ≤ k) :
    predictor φ g n k = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [predictor, ih (by omega), show k ≠ n by omega]

/-- Covariance from independent innovations of variances sₖ, through row n−1. -/
def gram (s f g : ℕ → ℝ) (n : ℕ) : ℝ := ∑ k ∈ Finset.range n, s k*f k*g k

theorem gram_succ (s f g : ℕ → ℝ) (n : ℕ) :
    gram s f g (n+1) = gram s f g n + s n*f n*g n := Finset.sum_range_succ ..

theorem cov_predicted (v w : ℝ) (φ : ℕ → ℝ) (n : ℕ)
    (positive : ∀ i < n, 0 < innovation (prior v w φ) w i) :
    let P := prior v w φ
    let S := innovation P w
    let m := predictor φ (gain P w)
    gram S (m n) (m n) n = v-P n := by
  dsimp only
  induction n with
  | zero => simp [gram, prior]
  | succ n ih =>
    let P := prior v w φ
    let S := innovation P w
    let g := gain P w
    let m := predictor φ g
    change gram S (m (n+1)) (m (n+1)) (n+1) = _
    have prev := ih (fun i hi => positive i (by omega))
    change gram S (m n) (m n) n = v-P n at prev
    have d : 0 < P n+w := positive n (by omega)
    have earlier : gram S (m (n+1)) (m (n+1)) n = φ n^2 * gram S (m n) (m n) n := by
      unfold gram
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k hk
      have h : k ≠ n := (Finset.mem_range.mp hk).ne
      simp only [m, predictor, h, ite_false, add_zero]
      ring
    rw [gram_succ, earlier, prev]
    rw [show m (n+1) n = φ n*(m n n + g n) by simp [m, predictor]]
    rw [show m n n = 0 from predictor_future _ _ le_rfl]
    change _ = v - predictVariance v (φ n) ((1-P n/(P n+w))*P n)
    simp only [S, g, gain, innovation, predictVariance, zero_add]
    field_simp [d.ne']
    ring

section
variable (v w : ℝ) (φ : ℕ → ℝ)
local notation "P" => prior v w φ
local notation "S" => innovation P w
local notation "g" => gain P w
local notation "m" => predictor φ g
local notation "L" => observation m

private theorem past_row (i k : ℕ) (h : k < i) : L i k = m i k := by
  simp [observation, h.ne]

private theorem at_row (i : ℕ) : L i i = 1 := by
  simp [observation, predictor_future _ _ le_rfl]

theorem gram_diagonal (i : ℕ) (pos : ∀ k < i, 0 < S k) :
    gram S (L i) (L i) (i+1) = v+w := by
  have earlier : gram S (L i) (L i) i = gram S (m i) (m i) i := by
    apply Finset.sum_congr rfl
    intro k hk
    rw [past_row v w φ i k (Finset.mem_range.mp hk)]
  rw [gram_succ, earlier, at_row, cov_predicted _ _ _ _ pos]
  unfold innovation
  ring

private theorem gram_adjacent (i : ℕ) (pos : ∀ k ≤ i, 0 < S k) :
    gram S (L i) (m (i+1)) (i+1) = v*φ i := by
  have earlier : gram S (L i) (m (i+1)) i = φ i*gram S (m i) (m i) i := by
    unfold gram
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k hk
    have h := Finset.mem_range.mp hk
    rw [past_row v w φ i k h]
    simp only [predictor, ite_eq_right h.ne, add_zero]
    ring
  rw [gram_succ, earlier, (cov_predicted _ _ _ _ (fun k hk => pos k hk.le)), at_row]
  have atNext : m (i+1) i = φ i*g i := by simp [predictor, predictor_future _ _ le_rfl]
  rw [atNext]
  have nz : P i + w ≠ 0 := (pos i le_rfl).ne'
  simp only [innovation, gain]
  field_simp [nz]
  ring

/-- All off-diagonal entries are the stationary OU variance times the
product of transition factors, using any kernel with this composition law. -/
theorem gram_cross (corr : ℕ → ℕ → ℝ) (diag : ∀ i, corr i i = 1)
    (step : ∀ i j, i ≤ j → corr i (j+1) = corr i j * φ j) (i j : ℕ) (ij : i < j)
    (pos : ∀ k ≤ i, 0 < S k) : gram S (L i) (L j) (i+1) = v*corr i j := by
  have pred : ∀ j, i+1 ≤ j → gram S (L i) (m j) (i+1) = v*corr i j := by
    intro j h
    induction j, h using Nat.le_induction with
    | base => rw [gram_adjacent _ _ _ _ pos, step i i le_rfl, diag, one_mul]
    | succ j hj ih =>
      have advance : gram S (L i) (m (j+1)) (i+1) = φ j * gram S (L i) (m j) (i+1) := by
        unfold gram
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro k hk
        have h : k < j := lt_of_lt_of_le (Finset.mem_range.mp hk) hj
        simp only [predictor, ite_eq_right h.ne, add_zero]
        ring
      rw [advance, ih, step i j (by omega)]
      ring
  rw [← pred j ij]
  apply Finset.sum_congr rfl
  intro k hk
  rw [past_row v w φ j k (lt_of_lt_of_le (Finset.mem_range.mp hk) ij)]

private theorem gram_padding (i j n : ℕ) (hi : i < n) :
    gram S (L i) (L j) n = gram S (L i) (L j) (i+1) := by
  induction n, hi using Nat.le_induction with
  | base => rfl
  | succ n hn ih =>
    rw [gram_succ, ih]
    simp only [observation, predictor_future _ _ (by omega : i ≤ n), ite_eq_right (by omega : n ≠ i),
      add_zero, mul_zero, zero_mul]

end

/-- Observation equals its causal predicted mean plus an innovation. -/
def lower (v w : ℝ) (φ : ℕ → ℝ) (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => observation (predictor φ (gain (prior v w φ) w)) i.val j.val

theorem lower_det (v w : ℝ) (φ : ℕ → ℝ) (n : ℕ) : (lower v w φ n).det = 1 := by
  rw [Matrix.det_of_isLowerTriangular]
  · simp [lower, at_row]
  · intro i j hij
    change i < j at hij
    have h : i.val < j.val := hij
    simp [lower, observation, predictor_future _ _ h.le, h.ne']

def dense (v w τ : ℝ) (times : ℕ → ℝ) (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => v*stationaryDecay τ (times i.val) (times j.val) + if i=j then w else 0

def stepDecay (τ : ℝ) (times : ℕ → ℝ) (i : ℕ) := rowDecay τ (times i) (times (i+1))

theorem dense_factor (v w τ : ℝ) (times : ℕ → ℝ) (n : ℕ) (hτ : 0 < τ)
    (sorted : Monotone times)
    (pos : ∀ i < n, 0 < innovation (prior v w (stepDecay τ times)) w i) :
    let φ := stepDecay τ times
    let B := lower v w φ n
    let S := innovation (prior v w φ) w
    dense v w τ times n = B * Matrix.diagonal (fun i : Fin n => S i.val) * B.transpose := by
  let φ := stepDecay τ times
  let B := lower v w φ n
  let S := innovation (prior v w φ) w
  let m := predictor φ (gain (prior v w φ) w)
  let L := observation m
  let corr i j := stationaryDecay τ (times i) (times j)
  have diagonal (i) : corr i i = 1 := by simp [corr, stationaryDecay]
  have next (i j) (h : i ≤ j) : corr i (j+1) = corr i j * φ j := by
    change stationaryDecay .. = stationaryDecay .. * rowDecay ..
    rw [← (rowDecay_eq_iff hτ).2 (sorted h), ← (rowDecay_eq_iff hτ).2 (sorted (by omega : i ≤ j+1))]
    exact (ordered_compose (sorted h) (sorted (Nat.le_succ j))).symm
  have symmetry (i j : ℕ) : corr j i = corr i j := by simp only [corr, stationaryDecay, abs_sub_comm (times i) (times j)]
  have entries (i j : Fin n) :
      (B * Matrix.diagonal (fun k : Fin n => S k.val) * B.transpose) i j =
      gram S (L i.val) (L j.val) n := by
    rw [Matrix.mul_apply, gram, ← Fin.sum_univ_eq_sum_range]
    apply Finset.sum_congr rfl
    intro k _
    rw [Matrix.mul_diagonal, Matrix.transpose_apply]
    change (L i.val k.val * S k.val) * L j.val k.val = _
    ring
  have ltentry (i j : Fin n) (h : i < j) : gram S (L i.val) (L j.val) n = v*corr i.val j.val := by
    rw [gram_padding _ _ _ i.val j.val n i.isLt]
    exact gram_cross _ _ _ corr diagonal next _ _ h (fun k hki => pos k (by omega))
  change dense v w τ times n = B * _ * B.transpose
  ext i j
  rw [entries]
  change v*corr i.val j.val + (if i=j then w else 0) = _
  rcases lt_trichotomy i j with h|h|h
  · rw [ite_eq_right h.ne, add_zero, ltentry i j h]
  · subst j
    rw [ite_eq_left rfl, diagonal, mul_one, gram_padding _ _ _ i.val i.val n i.isLt,
      gram_diagonal _ _ _ _ (fun k hk => pos k (lt_trans hk i.isLt))]
  · have comm : gram S (L i.val) (L j.val) n = gram S (L j.val) (L i.val) n := by
      apply Finset.sum_congr rfl
      intro k _
      ring
    rw [ite_eq_right h.ne', add_zero, comm, ltentry j i h, symmetry i.val j.val]

theorem dense_det (v w τ : ℝ) (times : ℕ → ℝ) (n : ℕ) (hτ : 0 < τ)
    (sorted : Monotone times)
    (pos : ∀ i < n, 0 < innovation (prior v w (stepDecay τ times)) w i) :
    (dense v w τ times n).det =
      ∏ i : Fin n, innovation (prior v w (stepDecay τ times)) w i.val := by
  rw [dense_factor v w τ times n hτ sorted pos]
  simp [Matrix.det_mul, Matrix.det_diagonal, Matrix.det_transpose, lower_det]

/-- The scan's conditional mean just before each retained observation. -/
def scanMean (φ g y : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 =>
    let m := scanMean φ g y n
    φ n*(m+g n*(y n-m))

def residual (φ g y : ℕ → ℝ) (i : ℕ) := y i - scanMean φ g y i

theorem scanMean_expansion (φ g y : ℕ → ℝ) (n : ℕ) :
    scanMean φ g y n = ∑ k ∈ Finset.range n, predictor φ g n k * residual φ g y k := by
  induction n with
  | zero => simp [scanMean]
  | succ n ih =>
    rw [Finset.sum_range_succ]
    have earlier :
        (∑ k ∈ Finset.range n, predictor φ g (n+1) k * residual φ g y k) =
        φ n * scanMean φ g y n := by
      rw [ih, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k hk
      simp only [predictor, ite_eq_right (Finset.mem_range.mp hk).ne, add_zero]
      ring
    rw [earlier]
    simp only [scanMean, predictor, predictor_future _ _ le_rfl, ite_true, zero_add, residual]
    ring

theorem innovations_reconstruct (φ g y : ℕ → ℝ) (i n : ℕ) (hin : i < n) :
    (∑ k ∈ Finset.range n, observation (predictor φ g) i k * residual φ g y k) = y i := by
  induction n, hin using Nat.le_induction with
  | base =>
    rw [Finset.sum_range_succ]
    have earlier : (∑ k ∈ Finset.range i, observation (predictor φ g) i k * residual φ g y k)
        = scanMean φ g y i := by
      rw [scanMean_expansion]
      apply Finset.sum_congr rfl
      intro k hk
      simp [observation, (Finset.mem_range.mp hk).ne]
    rw [earlier]
    simp [observation, predictor_future _ _ le_rfl, residual]
  | succ n hin ih =>
    rw [Finset.sum_range_succ, ih]
    simp only [observation, predictor_future _ _ (by omega : i ≤ n), ite_eq_right (by omega : n ≠ i), add_zero, zero_mul]

theorem observation_vector (v w : ℝ) (φ y : ℕ → ℝ) (n : ℕ) :
    (lower v w φ n).mulVec (fun i => residual φ (gain (prior v w φ) w) y i.val) =
      fun i : Fin n => y i.val := by
  funext i
  simp only [Matrix.mulVec, dotProduct, lower]
  have h := innovations_reconstruct φ (gain (prior v w φ) w) y i.val n i.isLt
  rw [← Fin.sum_univ_eq_sum_range] at h
  exact h

/-- The dense inverse quadratic form of an LDLᵀ factorization. -/
theorem quadratic_of_factor {n : ℕ} (K B : Matrix (Fin n) (Fin n) ℝ)
    (s ε y : Fin n → ℝ) (factor : K = B * Matrix.diagonal s * B.transpose)
    (bd : B.det = 1) (pos : ∀ i, 0 < s i) (obs : B.mulVec ε = y) :
    y ⬝ᵥ K⁻¹.mulVec y = ∑ i, (ε i)^2 / s i := by
  let d : Fin n → ℝ := fun i => ε i / s i
  let u := B.transpose⁻¹.mulVec d
  have unitT : IsUnit B.transpose.det := by simp [Matrix.det_transpose, bd]
  have unitK : IsUnit K.det := by
    rw [factor, Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, bd, Matrix.det_diagonal]
    exact isUnit_iff_ne_zero.mpr (by simpa using Finset.prod_ne_zero_iff.mpr (fun i _ => (pos i).ne'))
  have tu : B.transpose.mulVec u = d := by
    rw [show B.transpose.mulVec u = (B.transpose * B.transpose⁻¹).mulVec d from Matrix.mulVec_mulVec ..,
      Matrix.mul_nonsing_inv _ unitT, Matrix.one_mulVec]
  have dd : (Matrix.diagonal s).mulVec d = ε := by
    funext i
    rw [Matrix.mulVec_diagonal, mul_comm, div_mul_cancel₀ _ (pos i).ne']
  have ku : K.mulVec u = y := by
    rw [factor, ← Matrix.mulVec_mulVec, tu, ← Matrix.mulVec_mulVec, dd, obs]
  have solved : K⁻¹.mulVec y = u := by
    rw [← ku, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ unitK, Matrix.one_mulVec]
  rw [solved, ← obs, ← Matrix.vecMul_transpose B ε, ← Matrix.dotProduct_mulVec, tu]
  apply Finset.sum_congr rfl
  intro i _
  dsimp [d]
  ring

/-- Both terms in the dense Gaussian log density are exactly the scalar
innovation terms for a retained sequence. The OU variance is v; w is the
white variance. Times outside the n retained rows can be extended constantly. -/
theorem likelihood (v w τ : ℝ) (times y : ℕ → ℝ) (n : ℕ) (hτ : 0 < τ)
    (sorted : Monotone times)
    (pos : ∀ i < n, 0 < innovation (prior v w (stepDecay τ times)) w i) :
    let φ := stepDecay τ times
    let P := prior v w φ
    let S := innovation P w
    let ε := residual φ (gain P w) y
    let K := dense v w τ times n
    let Y : Fin n → ℝ := fun i => y i.val
    (-(Y ⬝ᵥ K⁻¹.mulVec Y + Real.log K.det + n * Real.log (2*Real.pi))/2) =
    (-((∑ i : Fin n, ((ε i.val / Real.sqrt (S i.val))^2 + Real.log (S i.val))) +
      n * Real.log (2*Real.pi))/2) := by
  dsimp only
  let φ := stepDecay τ times
  let S := innovation (prior v w φ) w
  let ε := residual φ (gain (prior v w φ) w) y
  let K := dense v w τ times n
  let Y : Fin n → ℝ := fun i => y i.val
  have q := quadratic_of_factor K (lower v w φ n) (fun i => S i.val) (fun i => ε i.val) Y
    (dense_factor v w τ times n hτ sorted pos) (lower_det ..) (fun i => pos i.val i.isLt)
    (observation_vector ..)
  have logs : Real.log K.det = ∑ i : Fin n, Real.log (S i.val) := by
    rw [show K.det = ∏ i : Fin n, S i.val from dense_det v w τ times n hτ sorted pos]
    exact Real.log_prod (fun i _ => (pos i.val i.isLt).ne')
  change -(Y ⬝ᵥ K⁻¹.mulVec Y + Real.log K.det + _) / 2 = -((∑ i : Fin n, _) + _) / 2
  rw [q, logs, Finset.sum_add_distrib]
  congr 4
  apply Finset.sum_congr rfl
  intro i _
  rw [div_pow, Real.sq_sqrt (pos i.val i.isLt).le]

/-- Real arithmetic makes the posterior clamp inactive on every nonsingular row. -/
theorem posterior_nonneg {p w : ℝ} (hp : 0 ≤ p) (hw : 0 ≤ w) :
    0 ≤ (1-p/(p+w))*p := by
  by_cases zero : p+w = 0
  · simp [zero, hp]
  · have hs : 0 < p+w := lt_of_le_of_ne (add_nonneg hp hw) (Ne.symm zero)
    exact mul_nonneg (sub_nonneg.mpr ((div_le_one hs).mpr (le_add_of_nonneg_right hw))) hp

theorem posterior_clamp {p w : ℝ} (hp : 0 ≤ p) (hw : 0 ≤ w) :
    max ((1-p/(p+w))*p) 0 = (1-p/(p+w))*p := max_eq_left (posterior_nonneg hp hw)

theorem prior_nonneg {v w : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w) (φ : ℕ → ℝ)
    (decay : ∀ i, φ i ∈ Set.Icc (0 : ℝ) 1) (n : ℕ) : 0 ≤ prior v w φ n := by
  induction n with
  | zero => exact hv
  | succ n ih =>
    obtain ⟨hl, hh⟩ := decay n
    exact add_nonneg (mul_nonneg (sq_nonneg _) (posterior_nonneg ih hw))
      (mul_nonneg hv (by nlinarith only [mul_nonneg (sub_nonneg.mpr hh) (add_nonneg zero_le_one hl)]))

theorem step_range {τ : ℝ} (hτ : 0 < τ) (times : ℕ → ℝ) (i : ℕ) :
    stepDecay τ times i ∈ Set.Ioc (0 : ℝ) 1 := by
  refine ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr ?_⟩
  exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (le_max_right ..)) hτ.le

/-- Positive white variance allows coincident retained timestamps. -/
theorem positive_white {v w τ : ℝ} (hv : 0 ≤ v) (hw : 0 < w) (hτ : 0 < τ)
    (times : ℕ → ℝ) (i : ℕ) :
    0 < innovation (prior v w (stepDecay τ times)) w i :=
  add_pos_of_nonneg_of_pos (prior_nonneg hv hw.le _ (fun j => ⟨(step_range hτ times j).1.le,
    (step_range hτ times j).2⟩) i) hw

/-- With no white noise, positive OU variance and a positive time gap at
each retained transition give positive innovations. -/
theorem positive_pureOU {v τ : ℝ} (hv : 0 < v) (hτ : 0 < τ)
    (times : ℕ → ℝ) (sorted : StrictMono times) (i : ℕ) :
    0 < innovation (prior v 0 (stepDecay τ times)) 0 i := by
  cases i with
  | zero => simpa [innovation, prior] using hv
  | succ i =>
    have gap := sub_pos.mpr (sorted (Nat.lt_succ_self i))
    have lt : stepDecay τ times i < 1 := by
      unfold stepDecay rowDecay
      rw [max_eq_left gap.le, Real.exp_lt_one_iff]
      exact div_neg_of_neg_of_pos (neg_lt_zero.mpr gap) hτ
    have pos := (step_range hτ times i).1
    have past := prior_nonneg hv.le (by norm_num : (0 : ℝ) ≤ 0) _ (fun j =>
      ⟨(step_range hτ times j).1.le, (step_range hτ times j).2⟩) i
    have noise : 0 < 1-stepDecay τ times i ^ 2 := by
      nlinarith only [mul_pos (sub_pos.mpr lt) (add_pos zero_lt_one pos)]
    exact add_pos_of_pos_of_nonneg (add_pos_of_nonneg_of_pos
      (mul_nonneg (sq_nonneg _) (posterior_nonneg past le_rfl)) (mul_pos hv noise)) le_rfl

/-- A retained row immediately following an observation at the same time
has zero innovation variance when the independent white noise vanishes. -/
theorem tied_pureOU (v τ : ℝ) (times : ℕ → ℝ) (i : ℕ)
    (same : times (i+1) = times i) :
    innovation (prior v 0 (stepDecay τ times)) 0 (i+1) = 0 := by
  have φ : stepDecay τ times i = 1 := by simp [stepDecay, rowDecay, same]
  have posterior (p : ℝ) : (1 - p / p) * p = 0 := by
    by_cases zero : p = 0 <;> simp [zero]
  simp only [innovation, prior, add_zero, posterior, φ, predictVariance, one_pow,
    mul_zero, sub_self]

/-- Last retained time, posterior mean and posterior variance, followed by
the accumulated squared standardized innovations and log variances. -/
structure Scan where
  last : Option (ℝ × ℝ × ℝ)
  cost : ℝ
  count : ℕ

def getPrediction (v τ t : ℝ) (s : Scan) : ℝ × ℝ :=
  match s.last with
  | none => (0, v)
  | some (a,m,p) =>
    let φ := rowDecay τ a t
    (φ*m, predictVariance v φ p)

def update (v w τ : ℝ) (s : Scan) (row : ℝ × ℝ) : Scan :=
  let (t,y) := row
  let (m,p) := getPrediction v τ t s
  let S := p+w
  let ε := y-m
  let g := p/S
  ⟨some (t, m+g*ε, max ((1-g)*p) 0), s.cost+(ε/Real.sqrt S)^2+Real.log S, s.count+1⟩

def masked (v w τ : ℝ) (s : Scan) : Option (ℝ × ℝ) → Scan
  | none => s
  | some row => update v w τ s row

/-- Missing observations leave the state, time, cost and retained count fixed. -/
theorem mask_eq_filter (v w τ : ℝ) (rows : List (Option (ℝ × ℝ))) (s : Scan) :
    rows.foldl (masked v w τ) s = (rows.filterMap id).foldl (update v w τ) s := by
  induction rows generalizing s with
  | nil => rfl
  | cons row rest ih =>
    cases row <;> simp [masked, ih]

def runRows (v w τ : ℝ) (times y : ℕ → ℝ) (n : ℕ) : Scan :=
  (List.range n).foldl (fun s i => update v w τ s (times i,y i)) ⟨none,0,0⟩

theorem runRows_succ (v w τ : ℝ) (times y : ℕ → ℝ) (n : ℕ) :
    runRows v w τ times y (n+1) = update v w τ (runRows v w τ times y n) (times n,y n) := by
  simp [runRows, List.range_succ, List.foldl_append]

theorem scan_invariants {v w τ : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w) (hτ : 0 < τ)
    (times y : ℕ → ℝ) (n : ℕ) :
    let φ := stepDecay τ times
    let P := prior v w φ
    let S := innovation P w
    let g := gain P w
    let ε := residual φ g y
    let s := runRows v w τ times y n
    getPrediction v τ (times n) s = (scanMean φ g y n, P n) ∧ s.count = n ∧
      s.cost = ∑ i ∈ Finset.range n, ((ε i/Real.sqrt (S i))^2 + Real.log (S i)) := by
  induction n with
  | zero => simp [runRows, getPrediction, scanMean, prior]
  | succ n ih =>
    dsimp only at ih ⊢
    obtain ⟨pred, count, cost⟩ := ih
    rw [runRows_succ]
    have prior_nn := prior_nonneg hv hw (stepDecay τ times)
      (fun j => ⟨(step_range hτ times j).1.le,(step_range hτ times j).2⟩) n
    simp only [update, pred, posterior_clamp prior_nn hw]
    simp only [getPrediction, count, cost, scanMean, prior, gain, innovation, residual,
      stepDecay, Finset.sum_range_succ]
    exact ⟨trivial, trivial, by ring⟩

/-- The scan likelihood for an arbitrary mask equals the dense stationary
Gaussian likelihood on exactly the retained rows, at identical physical times.
The assumption on S handles the singular pure-OU/tied-time case explicitly. -/
theorem masked_likelihood {v w τ : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w) (hτ : 0 < τ)
    (rows : List (Option (ℝ × ℝ))) (times y : ℕ → ℝ) (n : ℕ)
    (retained : rows.filterMap id = (List.range n).map (fun i => (times i,y i)))
    (sorted : Monotone times)
    (pos : ∀ i < n, 0 < innovation (prior v w (stepDecay τ times)) w i) :
    let s := rows.foldl (masked v w τ) ⟨none,0,0⟩
    let K := dense v w τ times n
    let Y : Fin n → ℝ := fun i => y i.val
    (-(s.cost+s.count*Real.log (2*Real.pi))/2) =
      -(Y ⬝ᵥ K⁻¹.mulVec Y + Real.log K.det + n*Real.log (2*Real.pi))/2 := by
  dsimp only
  rw [mask_eq_filter, retained, List.foldl_map]
  obtain ⟨_, count,cost⟩ := scan_invariants hv hw hτ times y n
  change (-((runRows v w τ times y n).cost + (runRows v w τ times y n).count * _) / 2) = _
  rw [count,cost,← Fin.sum_univ_eq_sum_range]
  exact (likelihood v w τ times y n hτ sorted pos).symm

end
end CVTL.Inference.OUEquivalence
