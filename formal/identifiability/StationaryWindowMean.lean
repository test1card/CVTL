import StationaryRepeat
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

namespace CVTL.Identifiability.StationaryRepeat
open Set MeasureTheory
open scoped NNReal
noncomputable section

/-- Uniform elapsed-time mean of an integrable signal on a positive-duration window. -/
def windowMean (g : ℝ → ℝ) (a b : ℝ) := (∫ t in a..b, g t) / (b-a)

/-- A continuous curve takes its mean watt value at some temperature in the
full support band. The witness need not be the mean temperature of the trace. -/
theorem meanInCurveImage {a b : ℝ} {S : Band} {f T : ℝ → ℝ}
    (duration : a < b) (support : MapsTo T (Icc a b) (closed S))
    (cont : ContinuousOn f (closed S)) (integrable : IntervalIntegrable (f ∘ T) volume a b) :
    windowMean (f ∘ T) a b ∈ f '' closed S := by
  have present : (closed S).Nonempty := ⟨_, support (left_mem_Icc.mpr duration.le)⟩
  obtain ⟨x, hx, low⟩ : ∃ x ∈ closed S, ∀ z ∈ closed S, f x ≤ f z :=
    isCompact_Icc.exists_isMinOn present cont
  obtain ⟨y, hy, high⟩ : ∃ y ∈ closed S, ∀ z ∈ closed S, f z ≤ f y :=
    isCompact_Icc.exists_isMaxOn present cont
  apply isPreconnected_Icc.intermediate_value hx hy cont
  constructor
  · apply (le_div_iff₀ (sub_pos.mpr duration)).2
    simpa only [intervalIntegral.integral_const, smul_eq_mul, mul_comm (f x)] using
      intervalIntegral.integral_mono_on duration.le intervalIntegrable_const integrable
        (fun t ht => low (T t) (support ht))
  · apply (div_le_iff₀ (sub_pos.mpr duration)).2
    simpa only [intervalIntegral.integral_const, smul_eq_mul, mul_comm (f y)] using
      intervalIntegral.integral_mono_on duration.le integrable intervalIntegrable_const
        (fun t ht => high (T t) (support ht))

/-- Each plateau mean uses its own full duration and temperature support.
A shared curve needs a calibrated slope only on the union of the two bands. -/
theorem windowMeanDistance {a₀ b₀ a₁ b₁ : ℝ} {S₀ S₁ : Band} {f T₀ T₁ : ℝ → ℝ} {K : ℝ≥0}
    (duration₀ : a₀ < b₀) (duration₁ : a₁ < b₁)
    (support₀ : MapsTo T₀ (Icc a₀ b₀) (closed S₀))
    (support₁ : MapsTo T₁ (Icc a₁ b₁) (closed S₁))
    (rate : LipschitzOnWith K f (closed S₀ ∪ closed S₁))
    (i₀ : IntervalIntegrable (f ∘ T₀) volume a₀ b₀) (i₁ : IntervalIntegrable (f ∘ T₁) volume a₁ b₁) :
    |windowMean (f ∘ T₀) a₀ b₀ - windowMean (f ∘ T₁) a₁ b₁| ≤ K * maxDistance S₀ S₁ := by
  obtain ⟨x, hx, eqx⟩ := meanInCurveImage duration₀ support₀ (rate.continuousOn.mono subset_union_left) i₀
  obtain ⟨y, hy, eqy⟩ := meanInCurveImage duration₁ support₁ (rate.continuousOn.mono subset_union_right) i₁
  rw [← eqx, ← eqy]
  exact (rate.dist_le_mul x (Or.inl hx) y (Or.inr hy)).trans
    (mul_le_mul_of_nonneg_left (ReferenceWindow.bandDistance hx hy) K.coe_nonneg)

/-- Apply `meanInCurveImage` separately to the two candidate-curve means.
The qualified watt bands enclose the two true plateau means. -/
theorem qualifiedMeanMisfit {S₀ S₁ W₀ W₁ : Band} {m₀ m₁ q₀ q₁ : ℝ} {K : ℝ≥0} {f : ℝ → ℝ}
    (m₀mem : m₀ ∈ f '' closed S₀) (m₁mem : m₁ ∈ f '' closed S₁)
    (rate : LipschitzOnWith K f (closed S₀ ∪ closed S₁))
    (qualified₀ : q₀ ∈ closed W₀) (qualified₁ : q₁ ∈ closed W₁) :
    max 0 (separation W₀ W₁ - K * maxDistance S₀ S₁) ≤ |q₀-m₀|+|q₁-m₁| := by
  obtain ⟨x, hx, rfl⟩ := m₀mem
  obtain ⟨y, hy, rfl⟩ := m₁mem
  exact curveMisfit hx hy qualified₀ qualified₁ f (rate.dist_le_mul x (Or.inl hx) y (Or.inr hy))

/-- Classify a nonempty signed repeat-shift enclosure against the inclusive
tolerance. An endpoint equal to the tolerance cannot certify a departure. -/
theorem shiftDecision {l u ε : ℝ} (ordered : l ≤ u) (tol : 0 ≤ ε) :
    ((∀ d ∈ Icc l u, |d| ≤ ε) ↔ -ε ≤ l ∧ u ≤ ε) ∧
    ((∀ d ∈ Icc l u, ε < |d|) ↔ u < -ε ∨ ε < l) := by
  constructor
  · exact ⟨fun h => ⟨(abs_le.mp (h l ⟨le_rfl, ordered⟩)).1, (abs_le.mp (h u ⟨ordered, le_rfl⟩)).2⟩,
      fun h _ hd => abs_le.mpr ⟨h.1.trans hd.1, hd.2.trans h.2⟩⟩
  · constructor
    · intro h
      by_contra! htouch
      have inside : max l (-ε) ∈ Icc l u := ⟨le_max_left .., max_le ordered htouch.1⟩
      exact (not_lt_of_ge (abs_le.mpr ⟨le_max_right .., max_le htouch.2 (by linarith)⟩))
        (h _ inside)
    · rintro (left|right) d hd
      · exact lt_of_lt_of_le (by linarith only [left, hd.2] : ε < -d) (neg_le_abs _)
      · exact (right.trans_le hd.1).trans_le (le_abs_self _)

end
end CVTL.Identifiability.StationaryRepeat
