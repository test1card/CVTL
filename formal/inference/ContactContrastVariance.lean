import OUEquivalence
import ContactFinite
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability

/-! Variance of the stage-temperature increment on program B minus that on
program A, linked to the exact scalar stationary OU + white dense covariance. -/
namespace CVTL.Inference.ContactContrastVariance
noncomputable section
open MeasureTheory
open scoped BigOperators

abbrev Idx := Bool × Bool -- (program B?, late?)
def weight (i : Idx) : ℝ := if i.1 = i.2 then 1 else -1
def mixed (v : Idx → ℝ) : ℝ := ∑ i, weight i*v i

theorem mixed_signs (v : Idx → ℝ) :
    mixed v = (v (true,true)-v (true,false))-(v (false,true)-v (false,false)) := by
  simp [mixed, Fintype.sum_prod_type, weight]
  ring

/-- Full four-by-four quadratic form; no independence or stationarity. -/
def quadratic (K : Matrix Idx Idx ℝ) : ℝ := ∑ i, ∑ j, (weight i*weight j)*K i j

/-- Actual centered second moment, given integrable observations and pairwise
products of their centered coordinates (both follow from finite second moments). -/
theorem variance_quadratic {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (X : Idx → Ω → ℝ) (integrable : ∀ i, Integrable (X i) μ)
    (products : ∀ i j, Integrable (fun ω => (X i ω-(∫ u, X i u ∂μ))*
       (X j ω-(∫ u, X j u ∂μ))) μ) :
    let obs ω := mixed (fun i => X i ω)
    let K : Matrix Idx Idx ℝ := fun i j => ∫ ω,
      (X i ω-(∫ u, X i u ∂μ))*(X j ω-(∫ u, X j u ∂μ)) ∂μ
    (∫ ω, (obs ω-(∫ u, obs u ∂μ))^2 ∂μ)=quadratic K := by
  dsimp only
  let centered i ω := X i ω-(∫ u, X i u ∂μ)
  have offset (ω : Ω) : mixed (fun i => X i ω)-(∫ u, mixed (fun i => X i u) ∂μ)=
      ∑ i, weight i*centered i ω := by
    unfold mixed
    rw [integral_finsetSum _ (fun i _ => (integrable i).const_mul _),← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [integral_const_mul]
    dsimp [centered]
    ring
  let entry i j ω := (weight i*weight j)*(centered i ω*centered j ω)
  have expansion (ω : Ω) : (∑ i, weight i*centered i ω)^2=∑ i, ∑ j, entry i j ω := by
    rw [pow_two, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    dsimp [entry]
    ring
  have intEntry i j : Integrable (entry i j) μ := (products i j).const_mul _
  simp_rw [offset,expansion]
  rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => intEntry i j))]
  unfold quadratic
  apply Finset.sum_congr rfl
  intro i _
  rw [integral_finsetSum _ (fun j _ => intEntry i j)]
  apply Finset.sum_congr rfl
  intro j _
  exact integral_const_mul _ _

/-- Covariance of two increments, retaining all four cross-time entries. -/
def incCov (K : Matrix Idx Idx ℝ) (a b : Bool) :=
  K (a,true) (b,true)-K (a,true) (b,false)-K (a,false) (b,true)+K (a,false) (b,false)

theorem full_blocks (K : Matrix Idx Idx ℝ) :
    quadratic K = incCov K false false+incCov K true true-incCov K false true-incCov K true false := by
  simp [quadratic, Fintype.sum_prod_type,weight,incCov]
  ring

private def ix (b : Bool) : Fin 2 := if b then 1 else 0
/-- Each marginal program block uses the project's exact dense scalar covariance
at the two observation times. Distinct indices carry distinct white draws. -/
def withinOU (v w τ h : ℝ) (a b : Bool) :=
  OUEquivalence.dense v w τ (fun n => if n=0 then 0 else h) 2 (ix a) (ix b)

private theorem within_increment {v w τ h : ℝ} (hh : 0 ≤ h) :
    withinOU v w τ h true true-withinOU v w τ h true false-
    withinOU v w τ h false true+withinOU v w τ h false false =
      2*w+2*v*(1-Real.exp (-h/τ)) := by
  simp [withinOU,OUEquivalence.dense,ix,OUOrder.stationaryDecay,abs_of_nonneg hh]
  ring

/-- White and OU parameters are variances. Include cross-program increment
covariance separately: the marginal OU model does not determine it. -/
theorem stationary_blocks (K : Matrix Idx Idx ℝ) {v w τ h : ℝ} (hh : 0 ≤ h)
    (diagonal : ∀ p a b, K (p,a) (p,b)=withinOU v w τ h a b) :
    quadratic K = 4*w+4*v*(1-Real.exp (-h/τ))-incCov K false true-incCov K true false := by
  have inc p : incCov K p p = 2*w+2*v*(1-Real.exp (-h/τ)) := by
    simpa only [incCov,diagonal] using (within_increment (v:=v) (w:=w) (τ:=τ) hh)
  rw [full_blocks,inc,inc]
  ring

/-- Zero cross-program covariance of the increments suffices. Independent
program noise vectors with finite second moments satisfy the stronger condition
that all cross-program covariance entries vanish. -/
theorem separate_programs (K : Matrix Idx Idx ℝ) {σw σOU τ h : ℝ} (hh : 0 ≤ h)
    (within : ∀ p a b, K (p,a) (p,b)=withinOU (σOU^2) (σw^2) τ h a b)
    (ab : incCov K false true=0) (ba : incCov K true false=0) :
    quadratic K = 4*σw^2+4*σOU^2*(1-Real.exp (-h/τ)) := by
  rw [stationary_blocks K hh within,ab,ba,sub_zero,sub_zero]

/-- Optional synchronized two-program model with specified cross-covariance
amplitudes vCross and wCross. Marginal correlation within a program alone
does not impose either of these cross-program assumptions. -/
theorem shared_sources (K : Matrix Idx Idx ℝ) {v w vCross wCross τ h : ℝ} (hh : 0 ≤ h)
    (within : ∀ p a b, K (p,a) (p,b)=withinOU v w τ h a b)
    (cross : ∀ p a b, K (p,a) (!p,b)=withinOU vCross wCross τ h a b) :
    quadratic K = 4*(w-wCross)+4*(v-vCross)*(1-Real.exp (-h/τ)) := by
  have inc p : incCov K p (!p) = 2*wCross+2*vCross*(1-Real.exp (-h/τ)) := by
    simpa only [incCov,cross] using (within_increment (v:=vCross) (w:=wCross) (τ:=τ) hh)
  have ab := inc false
  have ba := inc true
  simp only [Bool.not_false,Bool.not_true] at ab ba
  rw [stationary_blocks K hh within,ab,ba]
  ring

open CVTL.Identifiability ContactFinite
/-- Rewrite for exactly the classifier's scalar score and four-coordinate law. -/
noncomputable def observedCov (P : Measure (Idx → ℝ)) : Matrix Idx Idx ℝ := fun i j =>
  ∫ y, (y i-(∫ x, x i ∂P))*(y j-(∫ x, x j ∂P)) ∂P

theorem score_eq_mixed : score = mixed := by
  funext y
  exact (mixed_signs y).symm

theorem score_variance (P : Measure (Idx → ℝ)) [IsProbabilityMeasure P]
    (square : ∀ i, MemLp (fun y : Idx → ℝ => y i) 2 P) :
    Integrable (fun y => (score y-(∫ x, score x ∂P))^2) P ∧
    (∫ y, (score y-(∫ x, score x ∂P))^2 ∂P)=quadratic (observedCov P) := by
  have intg i := (square i).integrable (by norm_num)
  have cen i := (square i).sub (memLp_const (∫ y, y i ∂P))
  have scoreLp : MemLp score 2 P :=
    ((square (true,true)).sub (square (true,false))).sub
      ((square (false,true)).sub (square (false,false)))
  have diff := scoreLp.sub (memLp_const (∫ x, score x ∂P))
  constructor
  · rw [show (fun y => (score y-(∫ x, score x ∂P))^2) = (score-(fun _ => ∫ x, score x ∂P))*(score-(fun _ => ∫ x, score x ∂P)) from funext (fun _ => pow_two _)]
    exact diff.integrable_mul diff
  · rw [score_eq_mixed]
    exact variance_quadratic P (fun i y => y i) intg (fun i j => (cen i).integrable_mul (cen j))

/-- The covariance matrix supplies the exact second-moment cap in finite_pair. -/
theorem finite_pair_covariance (a long : Bool) (O S z : Bool → ℝ → ℝ) {φ invTau α center : ℝ}
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (lg : |α| ≤ 1/2)
    (run : ∀ j, ContactUnique.PositiveSolution j a φ invTau α center (ContactCPU.init j) (O j) (S j) (z j))
    (P : Measure (Idx → ℝ)) [IsProbabilityMeasure P] (offset : Bool → ℝ)
    (square : ∀ i, MemLp (fun y : Idx → ℝ => y i) 2 P)
    (link : ∀ j k, ContactMeanDiameter.means P j k=ContactMeanDiameter.endpoints S (ContactCPU.horizon long) j k+offset j) :
    P.real (wrong a long) ≤ quadratic (observedCov P)/(margin long)^2 := by
  have cap := score_variance P square
  exact finite_pair a long O S z ph tau lg run P offset
    (fun i => (square i).integrable (by norm_num)) link cap.1 cap.2.le

/-- Doubling the spacing at most doubles the contrast variance under the
same separate-program stationary OU-plus-white covariance. -/
theorem stationary_double_le {v w h τ : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w) :
    4*w+4*v*(1-Real.exp (-(2*h)/τ)) ≤ 2*(4*w+4*v*(1-Real.exp (-h/τ))) := by
  have expDouble : Real.exp (-(2*h)/τ) = (Real.exp (-h/τ))^2 := by
    rw [pow_two, ← Real.exp_add]
    congr 1
    ring
  rw [expDouble]
  nlinarith only [hw, mul_nonneg hv (sq_nonneg (Real.exp (-h/τ)-1))]

/-- Comparison of the two certified upper bounds when the common design
change from 1/512 to 1/256 s at most doubles the variance. -/
theorem doubled_risk_bound {Vshort Vlong : ℝ} (nonneg : 0 ≤ Vshort)
    (growth : Vlong ≤ 2*Vshort) :
    Vlong/(margin true)^2 ≤ (17/25)*(Vshort/(margin false)^2) := by
  norm_num [margin]
  linarith only [nonneg,growth]

theorem stationary_window_comparison {v w τ : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w)
    (htau : 0 < τ) :
    let V h := 4*w+4*v*(1-Real.exp (-h/τ))
    V (ContactCPU.horizon true)/(margin true)^2 ≤
      (17/25)*(V (ContactCPU.horizon false)/(margin false)^2) := by
  dsimp only
  have short : 0 ≤ ContactCPU.horizon false := by norm_num [ContactCPU.horizon]
  have decay := Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr short) htau.le)
  have twice : ContactCPU.horizon true = 2*ContactCPU.horizon false := by
    norm_num [ContactCPU.horizon]
  apply doubled_risk_bound (add_nonneg (by positivity)
    (mul_nonneg (by positivity) (sub_nonneg.mpr decay)))
  rw [twice]
  exact stationary_double_le hv hw

end
end CVTL.Inference.ContactContrastVariance
