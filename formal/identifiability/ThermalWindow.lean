import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Linarith

namespace CVTL.Identifiability.ThermalWindow
open Set

/-- Two interval observations give pointwise upper and lower cones. -/
theorem cones {T : ℝ → ℝ} {a b t r l₀ u₀ l₁ u₁ : ℝ} (ht : t ∈ Icc a b)
    (rate : ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, |T x-T y| ≤ r*|x-y|)
    (start : T a ∈ Icc l₀ u₀) (finish : T b ∈ Icc l₁ u₁) :
    max (l₀-r*(t-a)) (l₁-r*(b-t)) ≤ T t ∧
      T t ≤ min (u₀+r*(t-a)) (u₁+r*(b-t)) := by
  have ab := ht.1.trans ht.2
  have left := rate t ht a ⟨le_rfl,ab⟩
  have right := rate b ⟨ab,le_rfl⟩ t ht
  rw [abs_of_nonneg (sub_nonneg.mpr ht.1)] at left
  rw [abs_of_nonneg (sub_nonneg.mpr ht.2)] at right
  obtain ⟨ll,lu⟩ := abs_le.mp left
  obtain ⟨rl,ru⟩ := abs_le.mp right
  exact ⟨max_le (by linarith [start.1]) (by linarith [finish.1]),
    le_min (by linarith [start.2]) (by linarith [finish.2])⟩

noncomputable def lowerCap (l₀ l₁ change : ℝ) :=
  max ((l₀+l₁-change)/2) (max l₀ l₁-change)

noncomputable def upperCap (u₀ u₁ change : ℝ) :=
  min ((u₀+u₁+change)/2) (min u₀ u₁+change)

/-- Range of the continuous trajectory, including both endpoints. Endpoint
errors can be asymmetric and need no independence assumption. -/
theorem range {T : ℝ → ℝ} {a b t r l₀ u₀ l₁ u₁ : ℝ} (ht : t ∈ Icc a b)
    (hr : 0 ≤ r) (rate : ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, |T x-T y| ≤ r*|x-y|)
    (start : T a ∈ Icc l₀ u₀) (finish : T b ∈ Icc l₁ u₁) :
    T t ∈ Icc (lowerCap l₀ l₁ (r*(b-a))) (upperCap u₀ u₁ (r*(b-a))) := by
  obtain ⟨lo,hi⟩ := cones ht rate start finish
  obtain ⟨la,lb⟩ := max_le_iff.mp lo
  obtain ⟨ua,ub⟩ := le_min_iff.mp hi
  have ldist := mul_nonneg hr (sub_nonneg.mpr ht.1)
  have rdist := mul_nonneg hr (sub_nonneg.mpr ht.2)
  have split : r*(t-a)+r*(b-t)=r*(b-a) := by ring
  constructor
  · apply max_le
    · linarith only [la,lb,split]
    · rw [← max_sub_sub_right]
      exact max_le (by linarith only [la,split,rdist]) (by linarith only [lb,split,ldist])
  · apply le_min
    · linarith only [ua,ub,split]
    · rw [← min_add_add_right]
      exact le_min (by linarith only [ua,split,rdist]) (by linarith only [ub,split,ldist])

/-- Supply the Lipschitz premise from a derivative bound on the open
interval. The endpoints require only continuity, so separate segments may
meet at an input jump. -/
theorem rate_of_derivative {T d : ℝ → ℝ} {a b r : ℝ}
    (continuous : ContinuousOn T (Icc a b))
    (derivative : ∀ t ∈ Ioo a b, HasDerivAt T (d t) t)
    (bound : ∀ t ∈ Ioo a b, |d t| ≤ r) :
    ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, |T x-T y| ≤ r*|x-y| := by
  have forward (x y : ℝ) (hx : x ∈ Icc a b) (hy : y ∈ Icc a b) (lt : x < y) :
      |T y-T x| ≤ r*|y-x| := by
    have incl : Icc x y ⊆ Icc a b := fun t ht => ⟨hx.1.trans ht.1,ht.2.trans hy.2⟩
    have inner : Ioo x y ⊆ Ioo a b := fun t ht => ⟨hx.1.trans_lt ht.1,ht.2.trans_le hy.2⟩
    obtain ⟨t, ht, eq⟩ := exists_hasDerivAt_eq_slope T d lt (continuous.mono incl)
      (fun z hz => derivative z (inner hz))
    have cap := bound t (inner ht)
    rw [eq, abs_div] at cap
    exact (div_le_iff₀ (abs_pos.mpr (sub_ne_zero.mpr lt.ne'))).mp cap
  intro x hx y hy
  rcases lt_trichotomy x y with h|h|h
  · rw [abs_sub_comm (T x), abs_sub_comm x]
    exact forward x y hx hy h
  · simp [h]
  · exact forward y x hy hx h

/-- Bound the change anywhere in a window using the initial slope and a
linear bound on slope drift. -/
theorem width_of_initial_drift {T d : ℝ → ℝ} {a b s L x y : ℝ}
    (hL : 0 ≤ L) (continuous : ContinuousOn T (Icc a b))
    (derivative : ∀ t ∈ Ioo a b, HasDerivAt T (d t) t)
    (drift : ∀ t ∈ Ioo a b, |d t - s| ≤ L * (t - a))
    (hx : x ∈ Icc a b) (hy : y ∈ Icc a b) :
    |T x - T y| ≤ (|s| + L * (b - a)) * |x - y| := by
  apply rate_of_derivative continuous derivative ?_ x hx y hy
  intro t ht
  have sum := abs_add_le (d t - s) s
  rw [sub_add_cancel] at sum
  have growth := mul_le_mul_of_nonneg_left (sub_le_sub_right ht.2.le a) hL
  linarith only [sum, drift t ht, growth]

/-- A common enclosing temperature band for any family of certified time
segments bounds every within-window pair, including pairs in different segments. -/
theorem covered_width {ι : Type*} (T : ℝ → ℝ) (W : Set ℝ)
    (segment : ι → Set ℝ) {hmin hmax : ℝ}
    (cover : ∀ t ∈ W, ∃ i, t ∈ segment i)
    (encloses : ∀ i t, t ∈ segment i → T t ∈ Icc hmin hmax)
    {t u : ℝ} (ht : t ∈ W) (hu : u ∈ W) :
    |T t-T u| ≤ hmax-hmin := by
  obtain ⟨i,hi⟩ := cover t ht
  obtain ⟨j,hj⟩ := cover u hu
  obtain ⟨ti,ts⟩ := encloses i t hi
  obtain ⟨ui,us⟩ := encloses j u hj
  exact abs_le.mpr ⟨by linarith, by linarith⟩

end CVTL.Identifiability.ThermalWindow
