import WindowTiming

namespace CVTL.Identifiability.WindowTiming
open Set
noncomputable section

/-- Elapsed time in the high-power interval [a,b] as a function of its upper
integration limit. -/
def elapsed (a b t : ℝ) : ℝ := max 0 (min b t-a)

private theorem elapsedStep {a b s t : ℝ} (st : s ≤ t) :
    0 ≤ elapsed a b t - elapsed a b s ∧ elapsed a b t-elapsed a b s ≤ t-s := by
  unfold elapsed
  have mono := min_le_min_left b st
  have tm := min_le_right b t
  have incr : min b t-min b s ≤ t-s := by
    rcases min_choice b s with h|h <;> rw [h] <;> linarith [min_le_left b t]
  constructor
  · exact sub_nonneg.mpr (max_le_max_left 0 (sub_le_sub_right mono a))
  · rcases max_choice 0 (min b t-a) with h|h <;> rw [h] <;>
      linarith [le_max_left 0 (min b s-a),le_max_right 0 (min b s-a)]

private theorem commonTime {a b c d : ℝ} (cd : c ≤ d) :
    elapsed a b d - elapsed a b c = max 0 (min b d-max a c) := by
  unfold elapsed
  by_cases ca : c ≤ a
  · rw [max_eq_left ca,max_eq_left (show min b c-a ≤ 0 by linarith [min_le_right b c]),sub_zero]
  · have ac := le_of_not_ge ca
    rw [max_eq_right ac]
    by_cases bc : b ≤ c
    · rw [min_eq_left bc,min_eq_left (bc.trans cd),sub_self,max_eq_left (by linarith)]
    · have cb := le_of_not_ge bc
      have reach : c ≤ min b d := le_min cb cd
      rw [min_eq_right cb,max_eq_right (by linarith : 0 ≤ c-a),
        max_eq_right (by linarith : 0 ≤ min b d-a),max_eq_right (by linarith : 0 ≤ min b d-c)]
      ring

def extremal (a b lo hi t : ℝ) := lo*t+(hi-lo)*elapsed a b t

theorem sharp {a b c d lo hi : ℝ} (ab : a < b) (long : b-a ≤ d-c) (levels : lo ≤ hi) :
    RateBand (extremal a b lo hi) univ lo hi ∧
    |(extremal a b lo hi b-extremal a b lo hi a)/(b-a)-
      (extremal a b lo hi d-extremal a b lo hi c)/(d-c)| =
      (hi-lo)*(1-max 0 (min b d-max a c)/max (b-a) (d-c)) := by
  constructor
  · intro s _ t _ st
    obtain ⟨hl,hu⟩ := elapsedStep (a := a) (b := b) st
    have low := mul_nonneg (sub_nonneg.mpr levels) hl
    have high := mul_le_mul_of_nonneg_left hu (sub_nonneg.mpr levels)
    unfold extremal
    constructor <;> linarith
  · have pos : 0 < d-c := (sub_pos.mpr ab).trans_le long
    have cd : c ≤ d := by linarith
    have full : elapsed a b b-elapsed a b a=b-a := by
      simp [elapsed,min_eq_right ab.le,max_eq_right (sub_nonneg.mpr ab.le)]
    have shared := commonTime (a := a) (b := b) cd
    have cap := (elapsedStep (a := a) (b := b) cd).2
    rw [shared] at cap
    rw [max_eq_right long]
    have eqn : (extremal a b lo hi b-extremal a b lo hi a)/(b-a)-
      (extremal a b lo hi d-extremal a b lo hi c)/(d-c) =
      (hi-lo)*(1-max 0 (min b d-max a c)/(d-c)) := by
      unfold extremal
      rw [← shared]
      field_simp [sub_ne_zero.mpr ab.ne']
      linear_combination (hi-lo)*(d-c)*full
    rw [eqn,abs_of_nonneg (mul_nonneg (sub_nonneg.mpr levels)
      (sub_nonneg.mpr ((div_le_one pos).2 cap)))]

end
end CVTL.Identifiability.WindowTiming
