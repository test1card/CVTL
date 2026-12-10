import ContactFiniteAperture

/-! Repeated whole paired-program scores. Entries within any one pair may be correlated. -/
namespace CVTL.Identifiability.ContactRepeats
noncomputable section
open MeasureTheory ContactFinite

variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}

def average (v : Fin n → ℝ) : ℝ := (∑ i, v i)/n

def centered (P : Measure Ω) (X : Fin n → Ω → ℝ) (i : Fin n) (ω : Ω) : ℝ :=
  X i ω - ∫ x, X i x ∂P

theorem mean_average (P : Measure Ω) [IsProbabilityMeasure P] (X : Fin n → Ω → ℝ)
    (hX : ∀ i, MemLp (X i) 2 P) :
    (∫ ω, average (fun i => X i ω) ∂P) = average (fun i => ∫ ω, X i ω ∂P) := by
  unfold average
  rw [integral_div,integral_finsetSum _ (fun i _ => (hX i).integrable (by norm_num))]

/-- Every off-diagonal term is the covariance of two *whole* scores. Each
integral exists by Hölder for the two L² scores, without separate product assumptions. -/
theorem covariance_identity (P : Measure Ω) [IsProbabilityMeasure P] (X : Fin n → Ω → ℝ)
    (hX : ∀ i, MemLp (X i) 2 P) :
    let Y ω := average (fun i => X i ω)
    let Z := centered P X
    Integrable (fun ω => (Y ω-(∫ x, Y x ∂P))^2) P ∧
    (∫ ω, (Y ω-(∫ x, Y x ∂P))^2 ∂P) =
      (∑ i, ∑ j, ∫ ω, Z i ω*Z j ω ∂P)/(n:ℝ)^2 := by
  dsimp only
  let Z := centered P X
  have product i j : Integrable (fun ω => Z i ω*Z j ω) P := by
    have cz k : MemLp (Z k) 2 P := (hX k).sub (memLp_const _)
    exact (cz i).integrable_mul (cz j)
  have row i := integrable_finsetSum Finset.univ (fun j _ => product i j)
  have point ω : (average (fun i => X i ω)-(∫ x, average (fun i => X i x) ∂P))^2 =
      (∑ i, ∑ j, Z i ω*Z j ω)/(n:ℝ)^2 := by
    rw [mean_average P X hX]
    have sub : average (fun i => X i ω)-average (fun i => ∫ x, X i x ∂P)=
        (∑ i, Z i ω)/n := by simp [average,Z,centered,Finset.sum_sub_distrib,sub_div]
    rw [sub,div_pow,sq (∑ i, Z i ω),Finset.sum_mul]
    simp_rw [Finset.mul_sum]
  simp_rw [point]
  refine ⟨(integrable_finsetSum Finset.univ (fun i _ => row i)).div_const _,?_⟩
  rw [integral_div,integral_finsetSum _ (fun i _ => row i)]
  simp_rw [integral_finsetSum _ (fun j _ => product _ j)]
  rfl

/-- Diagonal variance bounded by V and pairwise zero centered cross moments
give the V/n bound even for nonidentically distributed paired records. -/
theorem variance_bound (P : Measure Ω) [IsProbabilityMeasure P] (X : Fin n → Ω → ℝ)
    (hn : 0 < n) (hX : ∀ i, MemLp (X i) 2 P) {V : ℝ}
    (diag : ∀ i, (∫ ω, (centered P X i ω)^2 ∂P) ≤ V)
    (unc : ∀ i j, i ≠ j → (∫ ω, centered P X i ω*centered P X j ω ∂P)=0) :
    let Y ω := average (fun i => X i ω)
    Integrable (fun ω => (Y ω-(∫ x, Y x ∂P))^2) P ∧
      (∫ ω, (Y ω-(∫ x, Y x ∂P))^2 ∂P) ≤ V/n := by
  obtain ⟨integrable,exactSum⟩ := covariance_identity P X hX
  refine ⟨integrable,exactSum.trans_le ?_⟩
  have pos : 0 < (n:ℝ) := by exact_mod_cast hn
  have row i : (∑ j, ∫ ω, centered P X i ω*centered P X j ω ∂P) ≤ V := by
    rw [Finset.sum_eq_single i (fun j _ hji => unc i j hji.symm) (by simp)]
    simpa [sq] using diag i
  have total := Finset.sum_le_sum (s := Finset.univ) (fun i _ => row i)
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at total
  apply (div_le_iff₀ (sq_pos_of_pos pos)).mpr
  rwa [show V/(n:ℝ)*(n:ℝ)^2=(n:ℝ)*V by field_simp]

/-- Even when the per-repeat systematic bias is shared, b itself bounds the
bias of the average. No b/n reduction occurs. -/
theorem average_bias (hn : 0 < n) {m : Fin n → ℝ} {ideal b : ℝ}
    (bias : ∀ i, |m i-ideal| ≤ b) : |average m-ideal| ≤ b := by
  have pos : 0 < (n:ℝ) := by exact_mod_cast hn
  have eq : average m-ideal=(∑ i, (m i-ideal))/n := by
    simp [average, Finset.sum_sub_distrib,sub_div,mul_comm, pos.ne']
  rw [eq,abs_div,abs_of_pos pos]
  apply (div_le_iff₀ pos).mpr
  apply (Finset.abs_sum_le_sum_abs ..).trans
  simpa [mul_comm] using Finset.sum_le_sum (s := Finset.univ) (fun i _ => bias i)

/-- The same preassigned midpoint and tie rule as ContactFinite.wrong, applied
to the average of n entire paired scores Xᵢ. Here b is the per-world aperture
allowance of ContactFiniteAperture.supported_pair, or another valid mean bias.
The lower bound on count is the sufficient real-valued threshold; n is an integer. -/
theorem repeated_test (a long : Bool) (P : Measure Ω) [IsProbabilityMeasure P]
    (X : Fin n → Ω → ℝ) (hn : 0 < n) (hX : ∀ i, MemLp (X i) 2 P)
    {ideal b V α : ℝ} (radius_ok : |ideal-nominal a long| ≤ radius long)
    (bias : ∀ i, |(∫ ω, X i ω ∂P)-ideal| ≤ b) (room : b < margin long)
    (diag : ∀ i, (∫ ω, (centered P X i ω)^2 ∂P) ≤ V)
    (unc : ∀ i j, i ≠ j → (∫ ω, centered P X i ω*centered P X j ω ∂P)=0)
    (level : 0 < α) (count : V/(α*(margin long-b)^2) ≤ n) :
    let Y ω := average (fun i => X i ω)
    let E := if a then {ω | Y ω ≤ midpoint long} else {ω | midpoint long < Y ω}
    P.real E ≤ (V/n)/(margin long-b)^2 ∧ P.real E ≤ α := by
  dsimp only
  let Y ω := average (fun i => X i ω)
  let E : Set Ω := if a then {ω | Y ω ≤ midpoint long} else {ω | midpoint long < Y ω}
  have close : |(∫ ω, Y ω ∂P)-ideal| ≤ b := by
    rw [show (∫ ω, Y ω ∂P)=average (fun i => ∫ ω, X i ω ∂P) from mean_average P X hX]
    exact average_bias hn bias
  obtain ⟨intg,var⟩ := variance_bound P X hn hX diag unc
  have risk : P.real E ≤ (V/n)/(margin long-b)^2 := by
    apply error_of_margin P Y E (sub_pos.mpr room) _ intg var
    intro ω hω
    have δ := nominal_margins long
    have i := abs_le.mp radius_ok
    have m := abs_le.mp close
    cases a
    · change midpoint long < Y ω at hω
      exact le_trans (by linarith only [δ.2.1,hω,i.2,m.2]) (le_abs_self _)
    · change Y ω ≤ midpoint long at hω
      exact le_trans (by linarith only [δ.2.2,hω,i.1,m.1]) (neg_le_abs _)
  have dn := sq_pos_of_pos (sub_pos.mpr room)
  have pos : 0 < (n:ℝ) := by exact_mod_cast hn
  refine ⟨risk,risk.trans ((div_le_iff₀ dn).mpr ((div_le_iff₀ pos).mpr ?_))⟩
  simpa only [mul_comm (n:ℝ)] using (div_le_iff₀ (mul_pos level dn)).mp count

omit [MeasurableSpace Ω] in
/-- A random calibration term shared by all repeats is retained exactly,
as is a constant offset. In particular, identical random scores with positive
variance have unchanged variance for every positive repeat count. -/
theorem shared_component (hn : 0 < n) (X : Fin n → Ω → ℝ) (D : Ω → ℝ) (ω : Ω) :
    average (fun i => X i ω+D ω)=average (fun i => X i ω)+D ω := by
  have nz : (n:ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp [average, Finset.sum_add_distrib, add_div, mul_comm, nz]

/-- If every covariance entry includes the common random component's variance C
and the remaining covariance is diagonal, the variance floor C survives averaging. -/
theorem common_variance (P : Measure Ω) [IsProbabilityMeasure P] (X : Fin n → Ω → ℝ)
    (hn : 0 < n) (hX : ∀ i, MemLp (X i) 2 P) (C : ℝ) (v : Fin n → ℝ)
    (cov : ∀ i j, (∫ ω, centered P X i ω*centered P X j ω ∂P)=
      C+(if i=j then v i else 0)) :
    let Y ω := average (fun i => X i ω)
    (∫ ω, (Y ω-(∫ x, Y x ∂P))^2 ∂P) = C+(∑ i, v i)/(n:ℝ)^2 := by
  dsimp only
  rw [(covariance_identity P X hX).2]
  simp_rw [cov,Finset.sum_add_distrib]
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
    Finset.sum_ite_eq,Finset.mem_univ,ite_true]
  have nz : (n:ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp

/-- Exact feasibility of the Chebyshev budget with a common variance floor
and strictly positive repeat-specific cap V. It characterizes this sufficient
certificate. Individual laws may admit smaller true error probabilities. -/
theorem enough_with_common {C V α d : ℝ} (hn : 0 < n) (hv : 0 < V) :
    C+V/n ≤ α*d^2 ↔ 0 < α*d^2-C ∧ V/(α*d^2-C) ≤ n := by
  have pos : 0 < (n:ℝ) := by exact_mod_cast hn
  have basic : C+V/n ≤ α*d^2 ↔ V ≤ (n:ℝ)*(α*d^2-C) := by
    rw [mul_comm (n:ℝ),← div_le_iff₀ pos]
    constructor <;> intro h <;> linarith only [h]
  rw [basic]
  constructor
  · intro h
    have room := pos_of_mul_pos_right (hv.trans_le h) pos.le
    exact ⟨room,(div_le_iff₀ room).mpr h⟩
  · rintro ⟨room,count⟩
    exact (div_le_iff₀ room).mp count

/-- Illustrative design budget. For score SD bounded by 1 µK,
α=5% and the supported one-microsecond timing budget, 15 or 4 respectively
is the first positive integer satisfying the sufficient count inequality. -/
theorem one_microsecond_counts (long : Bool) :
    let b := (121/256:ℝ)/1000000
    let N : ℕ := if long then 4 else 15
    b < margin long ∧ ((1/1000000:ℝ)^2/((1/20)*(margin long-b)^2)) ∈
      Set.Ioc ((N:ℝ)-1) (N:ℝ) := by
  refine ⟨(ContactFiniteAperture.one_microsecond long).1,?_⟩
  cases long <;> norm_num [margin,Set.mem_Ioc]

end
end CVTL.Identifiability.ContactRepeats
