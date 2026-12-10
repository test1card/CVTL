import ContactMeanDiameter
import ContactCPU

/-! Four retained means separate the source-defined synthetic worlds, at either
prescribed short horizon. The proof uses initial slopes and the drift theorem,
without evaluating any floating-point candidate output. -/
namespace CVTL.Identifiability.ContactFixtureLaws
noncomputable section
open Set MeasureTheory ContactMeanDiameter ContactCPU ContactUnique ContactSlope

abbrev Hist := Bool → Bool → ℝ → ℝ
abbrev Laws := Bool → Measure ((Bool × Bool) → ℝ)

/-- The within-world static cooling offset cancels between programs, and both
worlds use precisely the same two binary64 initial object temperatures. -/
private theorem exactBalance :
    (8:ℝ)*((stage0 true (feature true)-stage0 false (feature true))/8)-
    8*((stage0 true (feature false)-stage0 false (feature false))/8)=
    (gain true-gain false)*(feature true-feature false) := by
  unfold stage0
  ring

/-- Unweighted mixed temperature contrast in kelvins: late minus early within
each program, then high-feature program minus low-feature program. -/
def temperatureContrast (m : Bool → Bool → ℝ) : ℝ :=
  (m true true-m true false)-(m false true-m false false)

def signalFloor (long : Bool) : ℝ :=
  horizon long/8*(|(gain true-gain false)*(feature true-feature false)|-horizon long)

/-- The two source gains predict different initial values of the contact power.
The displayed bounds are in milliwatts. -/
theorem initialContactGap_mW (j : Bool) :
    let gap := 1000 * |gain true * contactFeature (init j) 8 -
      gain false * contactFeature (init j) 8|
    gap ∈ Icc (if j then (62499:ℝ)/1000 else 46874/1000)
      (if j then (62501:ℝ)/1000 else 46876/1000) := by
  cases j <;> norm_num [gain, init, contactFeature]

/-- Uniform floor from the source slope/curvature bounds. Decimal lower
bounds here are exact rational microkelvins; neither uses CPU endpoint values. -/
theorem signalFloor_microkelvin (long : Bool) :
    (if long then (572:ℝ)/100 else 333/100) ≤ 1000000*signalFloor long := by
  cases long <;> norm_num [signalFloor, horizon, gain, feature]

/-- Uniform in the admitted lag coefficients; stage and object initial conditions,
mass, gain, forcing, and static cooling come from ContactCPU and ContactSlope. -/
theorem meanSignalLower (long : Bool) (O S z : Hist) (φ invTau α center : Bool → ℝ)
    (ph : ∀ a, |φ a| ≤ 1) (tau : ∀ a, |invTau a| ≤ 1) (log : ∀ a, |α a| ≤ 1/2)
    (run : ∀ a j, PositiveSolution j a (φ a) (invTau a) (α a) (center a) (init j)
      (O a j) (S a j) (z a j))
    (law : Laws) (offset : Bool → Bool → ℝ)
    (link : ∀ a j k, means (law a) j k =
      endpoints (S a) (horizon long) j k + offset a j) :
    signalFloor long ≤ |temperatureContrast (means (law true))-temperatureContrast (means (law false))| := by
  let h := horizon long
  have hh : 0 < h := by cases long <;> norm_num [h,horizon]
  have short : h ≤ H := by cases long <;> norm_num [h,horizon,H]
  let u j t := S true j t-S false j t
  let d a j t := rawStage j a (φ a) t (O a j t) (S a j t)
    (z a j t-equilibrium (α a) (center a) (S a j t))/S a j t
  let s j := (stage0 true (feature j)-stage0 false (feature j))/8
  have localRate a j t (ht : t ∈ Ioo (0:ℝ) h) :
      |d a j t-stage0 a (feature j)/8| ≤ curvature j*t := by
    have exactF : feature j=((init j)^2-64)/16 := by cases j <;> norm_num [feature,init]
    have close : |feature j-target j| ≤ 1/1024 := by cases j <;> norm_num [feature,target]
    have p := run a j
    have rates := program_curvature j a close exactF (ph a) (tau a) (log a) (H := H) le_rfl
      (O a j) (S a j) (z a j) p.object_start p.stage_start p.lag_start p.object_pos p.stage_pos
      p.object_cont p.stage_cont p.lag_cont p.object_ode p.stage_ode p.lag_ode
    exact (rates t ⟨ht.1.le,ht.2.le.trans short⟩).2.2
  have dNe : feature true-feature false ≠ 0 := by norm_num [feature]
  have drift j t (ht : t ∈ Ioo (0:ℝ) h) :
      |(d true j t-d false j t)-s j| ≤ (curvature j+curvature j)*t := by
    simpa only [s,sub_div] using differenceDrift (localRate true j t ht) (localRate false j t ht)
  have observable := meanContrastUnbiased (fun _ => 8) u (law true) (law false)
    (fun j => offset true j-offset false j) h (by
      intro j k
      simp only [link,endpoints,u,h]
      ring)
  let mix := temperatureContrast (means (law true))-temperatureContrast (means (law false))
  have mixed : contrast (fun _ => 8) (endpoints u h)=8*mix := by
    rw [observable]
    unfold mix temperatureContrast contrast
    ring
  have bound := gainDiameter u (fun j t => d true j t-d false j t) (fun _ => 8) s
    (fun j => curvature j+curvature j) (G₁:=gain true) (G₂:=gain false)
    hh dNe (fun _ => by norm_num)
    (fun j => ((run true j).stage_cont.sub (run false j).stage_cont).mono (Icc_subset_Icc_right short))
    (fun j t ht => ((run true j).stage_ode t ⟨ht.1,ht.2.trans_le short⟩).sub
      ((run false j).stage_ode t ⟨ht.1,ht.2.trans_le short⟩))
    drift (R:=0) (by rw [show
      8*s true-8*s false=(gain true-gain false)*(feature true-feature false) from exactBalance]; simp)
    (le_rfl : |8*mix| ≤ |8*mix|) (B:=0) (by rw [mixed,sub_self,abs_zero])
  change signalFloor long ≤ |mix|
  cases long <;> norm_num [signalFloor,h,horizon,gain,feature,curvature,abs_mul] at bound ⊢ <;>
    linarith only [bound]

/-- Distinct means follow from the positive population signal. -/
theorem means_ne (long : Bool) (O S z : Hist) (φ invTau α center : Bool → ℝ)
    (ph : ∀ a, |φ a| ≤ 1) (tau : ∀ a, |invTau a| ≤ 1) (log : ∀ a, |α a| ≤ 1/2)
    (run : ∀ a j, PositiveSolution j a (φ a) (invTau a) (α a) (center a) (init j)
      (O a j) (S a j) (z a j))
    (law : Laws) (offset : Bool → Bool → ℝ)
    (link : ∀ a j k, means (law a) j k =
      endpoints (S a) (horizon long) j k + offset a j) :
    means (law true) ≠ means (law false) := by
  have lower := meanSignalLower long O S z φ invTau α center ph tau log run law offset link
  intro same
  rw [same,sub_self,abs_zero] at lower
  have numeric := signalFloor_microkelvin long
  cases long <;> norm_num at numeric <;> linarith only [lower,numeric]

/-- Instantiation with actual first moments. The two noise fields and scales can
differ, and each can be correlated across retained coordinates. -/
theorem centeredLaws_ne {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (long : Bool) (O S z : Hist) (φ invTau α center : Bool → ℝ)
    (ph : ∀ a, |φ a| ≤ 1) (tau : ∀ a, |invTau a| ≤ 1) (log : ∀ a, |α a| ≤ 1/2)
    (run : ∀ a j, PositiveSolution j a (φ a) (invTau a) (α a) (center a) (init j)
      (O a j) (S a j) (z a j))
    (noise : Bool → (Bool × Bool) → Ω → ℝ) (scale : Bool → ℝ) (offset : Bool → Bool → ℝ)
    (meas : ∀ a i, Measurable (noise a i)) (intg : ∀ a i, Integrable (noise a i) μ)
    (zero : ∀ a i, (∫ ω, noise a i ω ∂μ)=0) :
    let loc a (i : Bool × Bool) := endpoints (S a) (horizon long) i.1 i.2+offset a i.1
    let law a := NoiseMoments.jointLaw μ (noise a) (loc a) (scale a)
    means (law true) ≠ means (law false) ∧ law true ≠ law false := by
  dsimp only
  let loc a (i : Bool × Bool) := endpoints (S a) (horizon long) i.1 i.2+offset a i.1
  let law a := NoiseMoments.jointLaw μ (noise a) (loc a) (scale a)
  have link a j k := congrFun (congrFun
    (meansOfNoise μ (meas a) (intg a) (zero a) (loc a) (scale a)) j) k
  have different := means_ne long O S z φ invTau α center ph tau log run law offset link
  exact ⟨different, fun same => different (congrArg means same)⟩

/-- Nonvacuous on the exact frozen initial data. For each admitted pair of
calibrations the source IVP has unique positive histories on I for both
programs, and both prescribed horizons distinguish their four mean vectors. -/
theorem exists_unique_separating (φ invTau α center : Bool → ℝ)
    (ph : ∀ a, |φ a| ≤ 1) (tau : ∀ a, |invTau a| ≤ 1) (log : ∀ a, |α a| ≤ 1/2) :
    ∃ O S z : Hist,
      (∀ a j, PositiveSolution j a (φ a) (invTau a) (α a) (center a) (init j)
        (O a j) (S a j) (z a j)) ∧
      (∀ a j O' S' z', PositiveSolution j a (φ a) (invTau a) (α a) (center a) (init j) O' S' z' →
        ∀ t ∈ I, O a j t=O' t ∧ S a j t=S' t ∧ z a j t=z' t) ∧
      (∀ long (law : Laws) (offset : Bool → Bool → ℝ),
        (∀ a j k, means (law a) j k = endpoints (S a) (horizon long) j k + offset a j) →
        means (law true) ≠ means (law false)) := by
  choose O S z pack using fun a j => ContactCPU.exists_certified (center := center a)
    a j (ph a) (tau a) (log a)
  have run a j := (pack a j).1
  exact ⟨O,S,z,run,fun a j => (pack a j).2.2.2,
    fun long law offset link => means_ne long O S z φ invTau α center ph tau log run law offset link⟩

end
end CVTL.Identifiability.ContactFixtureLaws
