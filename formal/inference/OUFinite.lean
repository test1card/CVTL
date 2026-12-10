import OUBlock

namespace CVTL.Inference.OUFinite
noncomputable section
open Matrix
open CVTL.Inference.OUEvent
open CVTL.Inference.OUBlock
variable {C : Type} [Fintype C] [DecidableEq C]

/-- Retained channels at one event, and decay from this event to the next. -/
abbrev Event (C : Type) := Finset C × ℝ

def Slots : List (Event C) → Type
  | [] => Empty
  | (s,_) :: es => s ⊕ Slots es

instance slotFin : (es : List (Event C)) → Fintype (Slots es)
  | [] => inferInstanceAs (Fintype Empty)
  | (s,_) :: es => letI := slotFin es; inferInstanceAs (Fintype (s ⊕ Slots es))

instance slotDec : (es : List (Event C)) → DecidableEq (Slots es)
  | [] => inferInstanceAs (DecidableEq Empty)
  | (s,_) :: es => letI := slotDec es; inferInstanceAs (DecidableEq (s ⊕ Slots es))

/-- Linear response of all event observations to the initial latent mean. -/
def response : (es : List (Event C)) → Matrix (Slots es) C ℝ
  | [] => 0
  | (s,φ)::es => Matrix.of (Sum.elim (H (· ∈ s)) (φ • response es))

def forecastCov (Q P : Matrix C C ℝ) (φ : ℝ) := φ^2 • P + (1-φ^2) • Q

/-- Covariance from independent future process increments and same-event white noise
when the initial latent state is fixed. -/
def independent (Q R : Matrix C C ℝ) : (es : List (Event C)) → Matrix (Slots es) (Slots es) ℝ
  | [] => 0
  | (s,φ)::es =>
    Matrix.fromBlocks (kept (· ∈ s) R) 0 0
      (response es * ((1-φ^2) • Q) * (response es).transpose + independent Q R es)

def covariance (Q R P : Matrix C C ℝ) (es : List (Event C)) : Matrix (Slots es) (Slots es) ℝ :=
  response es * P * (response es).transpose + independent Q R es

theorem future_cov (Q R P : Matrix C C ℝ) (φ : ℝ) (es : List (Event C)) :
    let F := φ • response es
    let Z := response es * ((1-φ^2) • Q) * (response es).transpose + independent Q R es
    F*P*F.transpose + Z = covariance Q R (forecastCov Q P φ) es := by
  dsimp only
  simp only [covariance, forecastCov, Matrix.transpose_smul, Matrix.mul_add, Matrix.add_mul,
    Matrix.smul_mul, Matrix.mul_smul, smul_smul, pow_two, add_assoc]

omit [DecidableEq C] in
private theorem stacked {I J : Type} (A : Matrix I C ℝ) (B : Matrix J C ℝ) (P : Matrix C C ℝ) :
    let T := Matrix.of (Sum.elim A B)
    T * P * T.transpose = Matrix.fromBlocks (A*P*A.transpose) (A*P*B.transpose)
      (B*P*A.transpose) (B*P*B.transpose) := by
  ext i j
  rcases i with i|i <;> rcases j with j|j <;> rfl

theorem event_cov (Q R P : Matrix C C ℝ) (s : Finset C) (φ : ℝ) (es : List (Event C)) :
    let Hs := H (· ∈ s)
    let F := φ • response es
    let A := kept (· ∈ s) (P+R)
    covariance Q R P ((s,φ)::es) = Matrix.fromBlocks A (Hs*P*F.transpose)
      (F*P*Hs.transpose) (covariance Q R (forecastCov Q P φ) es) := by
  dsimp only
  conv_lhs => unfold covariance
  have add : kept (· ∈ s) (P+R) = kept (· ∈ s) P + kept (· ∈ s) R := rfl
  erw [response, independent, stacked (H (· ∈ s)) (φ • response es) P, Matrix.fromBlocks_add, selector_cov, add, future_cov]
  simp only [add_zero]
  rfl

def small (s : Finset C) (P R : Matrix C C ℝ) := kept (· ∈ s) (P+R)
def gain (s : Finset C) (P R : Matrix C C ℝ) :=
  P*(H (· ∈ s)).transpose*(small s P R)⁻¹
def post (s : Finset C) (P R : Matrix C C ℝ) :=
  P-gain s P R*(P*(H (· ∈ s)).transpose).transpose

theorem conditional_cov (Q R P : Matrix C C ℝ) (s : Finset C) (φ : ℝ) (es : List (Event C))
    (ps : P.transpose = P) (hs : (small s P R).transpose = small s P R) (u : IsUnit (small s P R).det) :
    covariance Q R P ((s,φ)::es) = assembled (small s P R) ((φ • response es) * gain s P R)
      (covariance Q R (forecastCov Q (post s P R) φ) es) := by
  rw [event_cov]
  erw [← future_cov]
  erw [event_factor P (H (· ∈ s)) (φ • response es) _ (small s P R) ps hs u, future_cov]
  rfl

def admissible (Q R : Matrix C C ℝ) : (es : List (Event C)) → Matrix C C ℝ → Prop
  | [], _ => True
  | (s,φ)::es, P => P.transpose = P ∧ (small s P R).transpose = small s P R ∧
    IsUnit (small s P R).det ∧ admissible Q R es (forecastCov Q (post s P R) φ)

/-- Rectangular, observed-channel Kalman filter. y is the vector of all physical
observations with the deterministic forward-model mean already subtracted. -/
def scan (Q R : Matrix C C ℝ) : (es : List (Event C)) → Matrix C C ℝ → (C → ℝ) → (Slots es → ℝ) → ℝ
  | [], _, _, _ => 0
  | (s,φ)::es, P, m, y =>
    let e := (fun i => y (Sum.inl i)) - (H (· ∈ s)).mulVec m
    density (small s P R) e +
      scan Q R es (forecastCov Q (post s P R) φ) (φ • (m+(gain s P R).mulVec e)) (fun i => y (Sum.inr i))

private theorem centered (s : Finset C) (φ : ℝ) (es : List (Event C)) (m : C → ℝ)
    (y : Slots ((s,φ)::es) → ℝ) :
    y - (response ((s,φ)::es)).mulVec m = Sum.elim
      ((fun i => y (Sum.inl i)) - (H (· ∈ s)).mulVec m)
      ((fun i => y (Sum.inr i)) - (φ • response es).mulVec m) := by
  funext i
  cases i <;> rfl

theorem finite_likelihood (Q R : Matrix C C ℝ) (es : List (Event C)) (P : Matrix C C ℝ)
    (m : C → ℝ) (y : Slots es → ℝ) (ok : admissible Q R es P) :
    IsUnit (covariance Q R P es).det ∧
      density (covariance Q R P es) (y - (response es).mulVec m) = scan Q R es P m y := by
  induction es generalizing P m with
  | nil =>
    have hd : (covariance Q R P []).det = 1 := Matrix.det_isEmpty (n := Empty)
    constructor
    · rw [hd]; exact isUnit_one
    · unfold density
      rw [hd, Real.log_one]
      change -((∑ i : Empty, _) + 0 + (Fintype.card Empty : ℝ) * _) / 2 = 0
      simp
  | cons ev es ih =>
    obtain ⟨s,φ⟩ := ev
    obtain ⟨ps,hs,u,rest⟩ := ok
    let A := small s P R
    let K := gain s P R
    let e := (fun i => y (Sum.inl i)) - (H (· ∈ s)).mulVec m
    let m' := φ • (m+K.mulVec e)
    obtain ⟨ut,ht⟩ := ih (forecastCov Q (post s P R) φ) m' (fun i => y (Sum.inr i)) rest
    have f := conditional_cov Q R P s φ es ps hs u
    constructor
    · rw [f]
      erw [determinant]
      exact u.mul ut
    · rw [f, centered]
      erw [density_split _ _ _ u ut]
      change density A e + density _ (((fun i => y (Sum.inr i)) - (φ • response es).mulVec m) -
        ((φ • response es) * K).mulVec e) = density A e + _
      have means : ((fun i => y (Sum.inr i)) - (φ • response es).mulVec m) -
          ((φ • response es) * K).mulVec e = (fun i => y (Sum.inr i)) - (response es).mulVec m' := by
        dsimp only [m']
        rw [← Matrix.mulVec_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec, Matrix.mulVec_smul,
          Matrix.mulVec_add, smul_add, sub_sub]
      rw [means, ht]

omit [Fintype C] in
theorem equicorr_symmetric (ρ : ℝ) :
    (equicorr ρ : Matrix C C ℝ).transpose = equicorr ρ := by
  ext i j
  simp [equicorr, Matrix.one_apply, Matrix.transpose_apply, eq_comm]

theorem white_admissible {q w ρ : ℝ} (hq : 0 ≤ q) (hw : 0 < w) (hρ : 0 ≤ ρ) (upper : ρ < 1)
    (es : List (Event C)) (range : ∀ ev ∈ es, 0 ≤ ev.2 ∧ ev.2 ≤ 1) (P : Matrix C C ℝ)
    (ps : P.transpose = P) (pn : NonnegForm P) :
    admissible (q • equicorr ρ) (w • equicorr ρ) es P := by
  let Q : Matrix C C ℝ := q • equicorr ρ
  let R : Matrix C C ℝ := w • equicorr ρ
  have qs : Q.transpose = Q := by simp [Q, Matrix.transpose_smul, equicorr_symmetric]
  have rs : R.transpose = R := by simp [R, Matrix.transpose_smul, equicorr_symmetric]
  have qn : NonnegForm Q := form_scale (equicorr_nonneg hρ upper) hq
  have rn : NonnegForm R := form_scale (equicorr_nonneg hρ upper) hw.le
  change admissible Q R es P
  induction es generalizing P with
  | nil => trivial
  | cons ev es ih =>
    obtain ⟨s,φ⟩ := ev
    have rr := range (s,φ) (by simp)
    let p : C → Prop := (· ∈ s)
    let : DecidablePred p := fun x => inferInstanceAs (Decidable (x ∈ s))
    have eqInst : Subtype.fintype p = Finset.Subtype.fintype s := Subsingleton.elim _ _
    have u0 := white_innovation_unit p P pn (ρ := ρ) (w := w) hρ upper hw
    have unit : IsUnit (small s P R).det := by
      rw [eqInst] at u0
      exact u0
    have aSym : (small s P R).transpose = small s P R := by
      change ((P+R).submatrix _ _).transpose = _
      rw [Matrix.transpose_submatrix, Matrix.transpose_add, ps,rs]
      rfl
    have subEq : P - (P * D p * (pad p (P+R))⁻¹) * (P * D p).transpose = post s P R := by
      have eq := covariance_update p P (P+R) u0
      rw [eqInst] at eq
      exact eq
    have postNon : NonnegForm (post s P R) :=
      subEq ▸ posterior_nonnegative p P R pn rn ps u0
    have postSym : (post s P R).transpose = post s P R := by
      rw [← subEq]
      exact (covariance_symmetric p P (P+R) ps (pad_symmetric p (by rw [Matrix.transpose_add, ps,rs]))).1
    refine ⟨ps, aSym, unit, ih (fun k h => range k (List.mem_cons_of_mem _ h)) _ ?_ ?_⟩
    · simp [forecastCov, Matrix.transpose_add, Matrix.transpose_smul, qs, postSym]
    · exact predict_nonnegative _ _ postNon qn rr.1 rr.2

end
end CVTL.Inference.OUFinite
