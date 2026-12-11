import ContactAperture
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith

namespace CVTL.Holdout.ThermometerSupport

open Set MeasureTheory CVTL.Identifiability.ContactAperture
open scoped NNReal
noncomputable section

variable {ι : Type*} (rows : Finset ι) (present : rows.Nonempty)
    (s lo hi : ι → ℝ) (L : ℝ≥0)

/-- Finite lower and upper cones around the sample times s. On real times
    dist t (s i) equals |t − s i|. -/
def lower (t : ℝ) : ℝ := rows.sup' present (fun i => lo i - L * dist t (s i))

def upper (t : ℝ) : ℝ := rows.inf' present (fun i => hi i + L * dist t (s i))

def Compatible : Prop :=
  ∀ i ∈ rows, ∀ j ∈ rows, lo i ≤ hi j + L * dist (s i) (s j)

def Fits (T : ℝ → ℝ) : Prop :=
  LipschitzWith L T ∧ ∀ i ∈ rows, T (s i) ∈ Icc (lo i) (hi i)

/-- Both extremal trajectories have the specified temperature slope bound. -/
theorem envelopeLipschitz :
    LipschitzWith L (lower rows present s lo L) ∧
    LipschitzWith L (upper rows present s hi L) := by
  constructor
  · apply LipschitzWith.of_le_add_mul L
    intro x y
    apply Finset.sup'_le
    intro i hi'
    have one : lo i - L * dist y (s i) ≤ lower rows present s lo L y := by
      unfold lower
      exact Finset.le_sup' (fun j => lo j - L * dist y (s j)) hi'
    have triangle := mul_le_mul_of_nonneg_left (dist_triangle_left y (s i) x) L.coe_nonneg
    linarith only [one, triangle, dist_comm x y]
  · apply LipschitzWith.of_le_add_mul L
    intro x y
    obtain ⟨i, hi', atY⟩ := rows.exists_mem_eq_inf' present (fun i => hi i + L * dist y (s i))
    have one : upper rows present s hi L x ≤ hi i + L * dist x (s i) := by
      unfold upper
      exact Finset.inf'_le (fun j => hi j + L * dist x (s j)) hi'
    change _ ≤ rows.inf' present _ + _
    rw [atY]
    linarith only [one, mul_le_mul_of_nonneg_left (dist_triangle x y (s i)) L.coe_nonneg]

/-- Every admissible trajectory is bracketed at every real time, including
    unsampled times between thermometer readings. -/
theorem bounds {T : ℝ → ℝ} (fits : Fits rows s lo hi L T) (t : ℝ) :
    T t ∈ Icc (lower rows present s lo L t) (upper rows present s hi L t) := by
  constructor
  · apply Finset.sup'_le
    intro i h
    have slope := fits.1.le_add_mul (s i) t
    rw [dist_comm (s i) t] at slope
    linarith only [(fits.2 i h).1, slope]
  · apply Finset.le_inf'
    intro i h
    exact (fits.1.le_add_mul t (s i)).trans (add_le_add (fits.2 i h).2 le_rfl)

/-- The measured physical curve only needs its slope bound on a domain
    containing the sample times and the queried time. The real-valued
    Lipschitz extension agrees with it throughout that domain. -/
theorem boundsOn {T : ℝ → ℝ} {domain : Set ℝ}
    (rate : LipschitzOnWith L T domain) (samples : ∀ i ∈ rows, s i ∈ domain)
    (bands : ∀ i ∈ rows, T (s i) ∈ Icc (lo i) (hi i)) {t : ℝ} (ht : t ∈ domain) :
    T t ∈ Icc (lower rows present s lo L t) (upper rows present s hi L t) := by
  obtain ⟨ext, lip, agrees⟩ := rate.extend_real
  rw [agrees ht]
  apply bounds rows present s lo hi L (T := ext) _ t
  exact ⟨lip, fun i h => agrees (samples i h) ▸ bands i h⟩

/-- At the sample times, pairwise compatibility suffices for both envelopes
    to lie inside every observed band. Each extremum is itself a global path. -/
theorem envelopesFit (pair : Compatible rows s lo hi L) :
    Fits rows s lo hi L (lower rows present s lo L) ∧
    Fits rows s lo hi L (upper rows present s hi L) := by
  obtain ⟨lowerLip, upperLip⟩ := envelopeLipschitz rows present s lo hi L
  constructor
  · refine ⟨lowerLip, fun i h => ⟨?_, ?_⟩⟩
    · unfold lower
      simpa only [dist_self, mul_zero, sub_zero] using
        (Finset.le_sup' (fun j => lo j - L * dist (s i) (s j)) h)
    · apply Finset.sup'_le
      intro j hj
      have step := pair j hj i h
      rw [dist_comm (s j) (s i)] at step
      linarith only [step]
  · refine ⟨upperLip, fun i h => ⟨?_, ?_⟩⟩
    · exact Finset.le_inf' _ _ (fun j hj => pair i h j hj)
    · unfold upper
      simpa only [dist_self, mul_zero, add_zero] using
        (Finset.inf'_le (fun j => hi j + L * dist (s i) (s j)) h)

include present in
/-- The finite pairwise criterion is necessary as well as sufficient. -/
theorem consistent_iff :
    (∃ T, Fits rows s lo hi L T) ↔ Compatible rows s lo hi L := by
  constructor
  · rintro ⟨T, fit⟩ i hi' j hj
    exact (fit.2 i hi').1.trans ((fit.1.le_add_mul (s i) (s j)).trans
      (add_le_add (fit.2 j hj).2 le_rfl))
  · intro pair
    exact ⟨_, (envelopesFit rows present s lo hi L pair).1⟩

/-- All values between the two pointwise limits can occur. The extremal
    curves remain simultaneous envelopes over the full time domain. -/
theorem attainableAt (pair : Compatible rows s lo hi L) (t value : ℝ) :
    (∃ T, Fits rows s lo hi L T ∧ T t = value) ↔
      value ∈ Icc (lower rows present s lo L t) (upper rows present s hi L t) := by
  constructor
  · rintro ⟨T, fit, rfl⟩
    exact bounds rows present s lo hi L fit t
  · intro atT
    let low := lower rows present s lo L
    let high := upper rows present s hi L
    obtain ⟨hl, hh⟩ := envelopesFit rows present s lo hi L pair
    refine ⟨fun u => min (max (low u) value) (high u), ⟨?_, ?_⟩, ?_⟩
    · simpa only [max_self] using (hl.1.max_const value).min hh.1
    · intro i h
      exact ⟨le_min ((hl.2 i h).1.trans (le_max_left ..)) (hh.2 i h).1,
        (min_le_right ..).trans (hh.2 i h).2⟩
    · dsimp only [low, high]
      rw [max_eq_right atT.1, min_eq_left atT.2]

/-- A temperature band holds throughout the requested window for all
    compatible paths precisely when it contains both extremal envelopes there. -/
theorem windowSupport (pair : Compatible rows s lo hi L) (window : Set ℝ)
    (floor ceiling : ℝ) :
    (∀ T, Fits rows s lo hi L T → ∀ t ∈ window, T t ∈ Icc floor ceiling) ↔
      ∀ t ∈ window, floor ≤ lower rows present s lo L t ∧
        upper rows present s hi L t ≤ ceiling := by
  constructor
  · intro all t ht
    obtain ⟨hl, hh⟩ := envelopesFit rows present s lo hi L pair
    exact ⟨(all _ hl t ht).1, (all _ hh t ht).2⟩
  · intro tube T fit t ht
    have bracket := bounds rows present s lo hi L fit t
    exact ⟨(tube t ht).1.trans bracket.1, bracket.2.trans (tube t ht).2⟩

/-- Inflate the calibrated band on the physical aperture mean using only a
    local slope bound on the aperture's support. -/
theorem measuredApertureBand {T : ℝ → ℝ} {left right t measuredLo measuredHi : ℝ}
    (A : Aperture left right t) {r : ℝ≥0} (rate : LipschitzOnWith r T (Icc left right))
    (measured : (∫ x, T x ∂A.weight) ∈ Icc measuredLo measuredHi) :
    let extra := r*(A.meanOffset+A.clockError)
    T t ∈ Icc (measuredLo-extra) (measuredHi+extra) := by
  obtain ⟨below, above⟩ := abs_le.mp (readingLipschitz A rate)
  exact ⟨by linarith only [measured.1, above], by linarith only [measured.2, below]⟩

/-- Within one closed window, every pair of temperatures is constrained by
    the elapsed time and by the width of the certified temperature support. -/
theorem windowSpan {T : ℝ → ℝ} {a b x y supportLo supportHi : ℝ} {r : ℝ≥0}
    (rate : LipschitzOnWith r T (Icc a b))
    (support : ∀ t ∈ Icc a b, T t ∈ Icc supportLo supportHi)
    (hx : x ∈ Icc a b) (hy : y ∈ Icc a b) :
    |T x-T y| ≤ min (r*(b-a)) (supportHi-supportLo) := by
  have diameter {v w l u : ℝ} (hv : v ∈ Icc l u) (hw : w ∈ Icc l u) : |v-w| ≤ u-l :=
    abs_le.mpr ⟨by linarith only [hv.1, hw.2], sub_le_sub hv.2 hw.1⟩
  have step := rate.dist_le_mul x hx y hy
  rw [Real.dist_eq, Real.dist_eq] at step
  exact le_min (step.trans (mul_le_mul_of_nonneg_left (diameter hx hy) r.coe_nonneg))
    (diameter (support x hx) (support y hy))

end
end CVTL.Holdout.ThermometerSupport
