import ContactAperture
import ContactFinite

/-! Finite-pair risk with supported apertures and errors in the measurement clocks. -/
namespace CVTL.Identifiability.ContactFiniteAperture
noncomputable section
open Set MeasureTheory ContactFinite ContactAperture ContactFixtureLaws ContactMeanDiameter
open ContactSlope ContactCPU ContactUnique

/-- An additional b kelvins of mean-score bias consumes b of the original
midpoint margin. The variance refers to the score about its own actual mean. -/
theorem finite_bias (a long : Bool) (P : Measure ((Bool × Bool) → ℝ)) [IsProbabilityMeasure P]
    {ideal b V : ℝ} (ideal_bound : |ideal-nominal a long| ≤ radius long)
    (bias : |(∫ y, score y ∂P)-ideal| ≤ b) (room : b < margin long)
    (second : Integrable (fun y => (score y-(∫ x, score x ∂P))^2) P)
    (cap : (∫ y, (score y-(∫ x, score x ∂P))^2 ∂P) ≤ V) :
    P.real (wrong a long) ≤ V/(margin long-b)^2 := by
  obtain ⟨_,low,high⟩ := nominal_margins long
  obtain ⟨il,iu⟩ := abs_le.mp ideal_bound
  obtain ⟨bl,bu⟩ := abs_le.mp bias
  apply error_of_margin P score _ (sub_pos.mpr room) _ second cap
  intro y hy
  cases a
  · change midpoint long < score y at hy
    exact le_trans (by linarith only [hy,iu,bu,low]) (le_abs_self _)
  · change score y ≤ midpoint long at hy
    exact le_trans (by linarith only [hy,il,bl,high]) (neg_le_abs _)

/-- Applicability requires that *each* aperture has zero measure outside [0,1/8] s,
also for the nominal initial reading. A mean time budget alone cannot supply this. -/
theorem supported_pair (a long : Bool) (O S z : Bool → ℝ → ℝ) {φ invTau α center ε V : ℝ}
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (lg : |α| ≤ 1/2)
    (run : ∀ j, PositiveSolution j a φ invTau α center (init j) (O j) (S j) (z j))
    (P : Measure ((Bool × Bool) → ℝ)) [IsProbabilityMeasure P] (offset : Bool → ℝ)
    (A : Bool → (k : Bool) → Aperture 0 H (if k then horizon long else 0))
    (cal : ∀ j k, (A j k).meanOffset+(A j k).clockError ≤ ε)
    (intg : ∀ i, Integrable (fun y => y i) P)
    (link : ∀ j k, means P j k=(∫ t, S j t ∂(A j k).weight)+offset j)
    (room : (121/256)*ε < margin long)
    (second : Integrable (fun y => (score y-(∫ x, score x ∂P))^2) P)
    (cap : (∫ y, (score y-(∫ x, score x ∂P))^2 ∂P) ≤ V) :
    P.real (wrong a long) ≤ V/(margin long-(121/256)*ε)^2 := by
  let ideal := endpoints S (horizon long)
  apply finite_bias a long P (ideal := temperatureContrast ideal) _ _ room second cap
  · exact robust_mean a long O S z ph tau lg run ideal (fun _ => 0) (by simp [ideal])
  rw [score_mean P intg]
  let d j t := rawStage j a φ t (O j t) (S j t) (z j t-equilibrium α center (S j t))/S j t
  have speed j t (ht : t ∈ Ioo (0:ℝ) H) : |d j t| ≤ fixtureRate j := by
    have eq : feature j=((init j)^2-64)/16 := by cases j <;> norm_num [feature,init]
    have close : |feature j-target j| ≤ 1/1024 := by cases j <;> norm_num [feature,target]
    have p := run j
    have bounds := program_curvature j a close eq ph tau lg (H := H) le_rfl
      (O j) (S j) (z j) p.object_start p.stage_start p.lag_start p.object_pos p.stage_pos
      p.object_cont p.stage_cont p.lag_cont p.object_ode p.stage_ode p.lag_ode
    exact fixture_speed j a close (fun s hs => (bounds s ⟨hs.1.le,hs.2.le⟩).2.2) ht
  have nonneg j : 0 ≤ fixtureRate j := by cases j <;> norm_num [fixtureRate,initialBound,curvature]
  have bias := mixed_mean (T := S) (d := d) (fun _ => 1) (fun _ => 0) (fun _ => H)
    fixtureRate (fun k => if k then horizon long else 0) A (means P) offset
    (fun _ => zero_le_one) nonneg (fun j => (run j).stage_cont) (fun j => (run j).stage_ode)
    speed link
  simpa only [contrast,one_mul,temperatureContrast,ideal,endpoints] using
    bias.trans (fixture_uniform ε _ cal)

/-- All four endpoint timing budgets are one microsecond. The remaining
short and long horizon margins are exactly 1.19234375 / 2.38734375 µK. -/
theorem one_microsecond (long : Bool) :
    (121/256:ℝ)/1000000 < margin long ∧
    1000000*(margin long-(121/256:ℝ)/1000000)=
      (if long then (76395:ℝ) else 38155)/32000 := by
  cases long <;> norm_num [margin]

/-- At that timing budget, score SD at most 0.266 µK (1/512 s) or 0.533 µK
(1/256 s) suffices for at most 5% error under each of the two source worlds. -/
theorem five_percent (long : Bool) {risk V : ℝ}
    (bound : risk ≤ V/(margin long-(121/256:ℝ)/1000000)^2)
    (variance : V ≤ ((if long then (533:ℝ) else 266)/1000000000)^2) : risk ≤ 1/20 := by
  apply bound.trans
  cases long <;> norm_num [margin] at variance ⊢ <;> linarith

end
end CVTL.Identifiability.ContactFiniteAperture
