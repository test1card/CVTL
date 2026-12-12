import ContactUnique

namespace CVTL.Identifiability.ContactCPU
noncomputable section
open Set CVTL.Identifiability.ContactSlope CVTL.Identifiability.ContactUnique

/-- Certificate features and candidate temperatures as exact dyadic data.
    `a` selects the parameter world, `j` the feature, and `long` selects 1/256 s. -/
def feature (j : Bool) : ℝ := if j then
  2535301200456457456240415619345/1267650600228229401496703205376 else
  7605903601369378507746471354609/5070602400912917605986812821504

def horizon (long : Bool) : ℝ := if long then 1/256 else 1/512

def candidate : Bool → Bool → Bool → ℝ
  | false, false, false => 4503685520092535/562949953421312
  | false, true,  false => 4503754223446551/562949953421312
  | false, false, true  => 562971424946371/70368744177664
  | false, true,  true  => 2251954387024307/281474976710656
  | true,  false, false => 4503674783073435/562949953421312
  | true,  true,  false => 4503745632166351/562949953421312
  | true,  false, true  => 1125937481582809/140737488355328
  | true,  true,  true  => 2251945794399635/281474976710656

def envelope (a j long : Bool) : ℝ :=
  |candidate a j long - (8 + stage0 a (feature j)/8 * horizon long)| +
    curvature j*(horizon long)^2/2

/-- Exact maxima over the four frozen readings for each horizon. -/
def maximum (long : Bool) : ℝ := if long then
  308776286799254649046272231413/415383748682786210282439706337607680 else
  154396068858640045973152122869/830767497365572420564879412675215360

theorem finite_certificate (a j long : Bool) :
    envelope a j long ≤ maximum long ∧ envelope true true long = maximum long ∧
    maximum long < 1 / (2:ℝ)^20 := by
  cases a <;> cases j <;> cases long <;>
    norm_num [envelope, maximum, candidate, feature, horizon, curvature, stage0, gain, scale, abs_of_nonneg, abs_of_nonpos]

/-- Every solution satisfying the certified stage-slope variation obeys the gate. -/
theorem cpu_error (a j long : Bool) (T d : ℝ → ℝ) (start : T 0 = 8)
    (cont : ContinuousOn T (Icc 0 (horizon long)))
    (der : ∀ t ∈ Ioo 0 (horizon long), HasDerivAt T (d t) t)
    (var : ∀ t ∈ Ioo 0 (horizon long), |d t-stage0 a (feature j)/8| ≤ curvature j*t) :
    |candidate a j long-T (horizon long)| ≤ maximum long ∧
    |candidate a j long-T (horizon long)| < 1 / (2:ℝ)^20 := by
  have hh : 0 ≤ horizon long := by cases long <;> norm_num [horizon]
  have bound := (ContactTube.candidate_error T d (y := candidate a j long) hh start cont der var).trans
    (finite_certificate a j long).1
  exact ⟨bound,bound.trans_lt (finite_certificate a j long).2.2⟩

def init (j : Bool) : ℝ := if j then 2757880273211543/281474976710656 else
  5280938667038375/562949953421312

/-- Both recorded temperatures belong to the same exact-real solution within
the certified error. The solution is unique on the full design horizon. -/
theorem exists_certified (a j : Bool) {φ invTau α center : ℝ}
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2) :
    ∃ O S z : ℝ → ℝ, PositiveSolution j a φ invTau α center (init j) O S z ∧
      (∀ t ∈ I, O t ∈ Icc (4:ℝ) 16 ∧ S t ∈ Icc (4:ℝ) 16) ∧
      (∀ long, |candidate a j long-S (horizon long)| ≤ maximum long ∧
        |candidate a j long-S (horizon long)| < 1 / (2:ℝ)^20) ∧
      (∀ O' S' z', PositiveSolution j a φ invTau α center (init j) O' S' z' →
        ∀ t ∈ I, O t = O' t ∧ S t = S' t ∧ z t = z' t) := by
  have pos : 0 ≤ init j := by cases j <;> norm_num [init]
  have cEq : feature j = ((init j)^2-64)/16 := by cases j <;> norm_num [init,feature]
  have cl : |feature j-target j| ≤ 1/1024 := by cases j <;> norm_num [feature,target]
  obtain ⟨O,S,z,run,unique⟩ := exists_unique_history (center := center) j a pos
    (cEq ▸ cl) ph tau log
  have variation := program_curvature j a cl cEq ph tau log (H := 1/8) le_rfl O S z
    run.object_start run.stage_start run.lag_start run.object_pos run.stage_pos
    run.object_cont run.stage_cont run.lag_cont run.object_ode run.stage_ode run.lag_ode
  refine ⟨O,S,z,run,fun t ht => ⟨(variation t ht).1,(variation t ht).2.1⟩,?_,unique⟩
  intro long
  have small : horizon long ≤ 1/8 := by cases long <;> norm_num [horizon]
  exact cpu_error a j long S _ run.stage_start (run.stage_cont.mono (Icc_subset_Icc_right small))
    (fun t ht => run.stage_ode t ⟨ht.1,ht.2.trans_le small⟩)
    (fun t ht => (variation t ⟨ht.1.le,ht.2.le.trans small⟩).2.2)

end
end CVTL.Identifiability.ContactCPU
