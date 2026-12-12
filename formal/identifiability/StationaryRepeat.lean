import ReferenceWindow

/-! A stationary repeat compares two qualified point boxes at the same declared
reference regime. Temperature differences are in K, Q₂ differences in W. -/
namespace CVTL.Identifiability.StationaryRepeat

open Set
open scoped NNReal
noncomputable section

abbrev Band := ℝ × ℝ

def closed (a : Band) := Icc a.fst a.snd

def separation (a b : Band) := max 0 (max (a.fst-b.snd) (b.fst-a.snd))
def maxDistance (a b : Band) := max (a.snd-b.fst) (b.snd-a.fst)

theorem separation_le {a b : Band} {x y : ℝ} (hx : x ∈ closed a) (hy : y ∈ closed b) :
    separation a b ≤ |x-y| := by
  apply max_le (abs_nonneg _) (max_le ?_ ?_)
  · linarith only [hx.1, hy.2, le_abs_self (x-y)]
  · linarith only [hy.1, hx.2, neg_le_abs (x-y)]

/-- The extra watt discrepancy left after allowing for the full temperature
separation bounds the total mismatch to any proposed common cooling curve.
Only the curve's rate between the two true temperatures is required. -/
theorem curveMisfit {T₀ T₁ W₀ W₁ : Band} {t₀ t₁ q₀ q₁ : ℝ} {K : ℝ≥0}
    (ht₀ : t₀ ∈ closed T₀) (ht₁ : t₁ ∈ closed T₁) (hq₀ : q₀ ∈ closed W₀) (hq₁ : q₁ ∈ closed W₁)
    (f : ℝ → ℝ) (rate : |f t₀ - f t₁| ≤ K * |t₀-t₁|) :
    max 0 (separation W₀ W₁ - K * maxDistance T₀ T₁) ≤ |q₀-f t₀|+|q₁-f t₁| := by
  have ht : |t₀-t₁| ≤ maxDistance T₀ T₁ := ReferenceWindow.bandDistance ht₀ ht₁
  have h := (separation_le hq₀ hq₁).trans (abs_sub_le q₀ (f t₀) q₁)
  have last := abs_sub_le (f t₀) (f t₁) q₁
  rw [abs_sub_comm (f t₁) q₁] at last
  exact max_le (add_nonneg (abs_nonneg _) (abs_nonneg _))
    (by linarith only [h, last, rate, mul_le_mul_of_nonneg_left ht K.coe_nonneg])

private theorem nearest (a b : Band) (ha : a.fst ≤ a.snd) (hb : b.fst ≤ b.snd) :
    ∃ x ∈ closed a, ∃ y ∈ closed b, |x-y| = separation a b := by
  by_cases left : a.snd < b.fst
  · refine ⟨a.snd, ⟨ha, le_rfl⟩, b.fst, ⟨le_rfl, hb⟩, ?_⟩
    rw [separation, abs_of_nonpos (by linarith), max_eq_right (by linarith : a.fst-b.snd ≤ b.fst-a.snd),
      max_eq_right (by linarith)]
    ring
  by_cases right : b.snd < a.fst
  · refine ⟨a.fst, ⟨le_rfl, ha⟩, b.snd, ⟨hb, le_rfl⟩, ?_⟩
    rw [separation, abs_of_nonneg (by linarith), max_eq_left (by linarith : b.fst-a.snd ≤ a.fst-b.snd),
      max_eq_right (by linarith)]
  · have x₀ : max a.fst b.fst ∈ closed a := ⟨le_max_left .., max_le ha (le_of_not_gt left)⟩
    have x₁ : max a.fst b.fst ∈ closed b := ⟨le_max_right .., max_le (le_of_not_gt right) hb⟩
    refine ⟨_, x₀, _, x₁, ?_⟩
    rw [sub_self, abs_zero, separation, max_eq_left (max_le (by linarith) (by linarith))]

private theorem farthest (a b : Band) (ha : a.fst ≤ a.snd) (hb : b.fst ≤ b.snd) :
    ∃ x ∈ closed a, ∃ y ∈ closed b, |x-y| = maxDistance a b := by
  rcases le_total (a.snd-b.fst) (b.snd-a.fst) with h|h
  · refine ⟨a.fst, ⟨le_rfl, ha⟩, b.snd, ⟨hb, le_rfl⟩, ?_⟩
    rw [maxDistance, max_eq_right h, abs_of_nonpos (by linarith)]
    ring
  · refine ⟨a.snd, ⟨ha, le_rfl⟩, b.fst, ⟨le_rfl, hb⟩, ?_⟩
    rw [maxDistance, max_eq_left h, abs_of_nonneg (by linarith)]

private theorem interpolate {a b x y : ℝ} {K : ℝ≥0} (close : |x-y| ≤ K * |a-b|) :
    ∃ f : ℝ → ℝ, LipschitzWith K f ∧ f a = x ∧ f b = y := by
  let cone (p v t : ℝ) := v - K * dist t p
  have lip (p v : ℝ) : LipschitzWith K (cone p v) := by
    apply LipschitzWith.of_le_add_mul K
    intro u w
    have h := mul_le_mul_of_nonneg_left (dist_triangle w u p) K.coe_nonneg
    rw [dist_comm w u] at h
    dsimp only [cone]
    linarith only [h]
  refine ⟨fun t => max (cone a x t) (cone b y t), ?_, ?_, ?_⟩
  · simpa only [max_self] using (lip a x).max (lip b y)
  · have h : y-K*dist a b ≤ x := by rw [Real.dist_eq]; linarith only [(abs_le.mp close).1]
    simp only [cone, dist_self, mul_zero, sub_zero, max_eq_left h]
  · have h : x-K*dist b a ≤ y := by rw [dist_comm, Real.dist_eq]; linarith only [(abs_le.mp close).2]
    simp only [cone, dist_self, mul_zero, sub_zero, max_eq_right h]

/-- Sharp for two independent rectangular point boxes. The two temperatures
and the two watt values may be selected independently within their bands. -/
theorem sharedCurvePossible {T₀ T₁ W₀ W₁ : Band} (K : ℝ≥0)
    (t₀ord : T₀.fst ≤ T₀.snd) (t₁ord : T₁.fst ≤ T₁.snd)
    (w₀ord : W₀.fst ≤ W₀.snd) (w₁ord : W₁.fst ≤ W₁.snd) :
    (∃ (f : ℝ → ℝ), LipschitzWith K f ∧ ∃ t₀ ∈ closed T₀, ∃ t₁ ∈ closed T₁, f t₀ ∈ closed W₀ ∧ f t₁ ∈ closed W₁) ↔
      separation W₀ W₁ ≤ K * maxDistance T₀ T₁ := by
  constructor
  · rintro ⟨f, lip, t₀, ht₀, t₁, ht₁, hw₀, hw₁⟩
    exact (separation_le hw₀ hw₁).trans ((lip.dist_le_mul t₀ t₁).trans
      (mul_le_mul_of_nonneg_left (ReferenceWindow.bandDistance ht₀ ht₁) K.coe_nonneg))
  · intro h
    obtain ⟨t₀, ht₀, t₁, ht₁, hd⟩ := farthest T₀ T₁ t₀ord t₁ord
    obtain ⟨q₀, hq₀, q₁, hq₁, hg⟩ := nearest W₀ W₁ w₀ord w₁ord
    rw [← hd, ← hg] at h
    obtain ⟨f, lip, h₀, h₁⟩ := interpolate h
    exact ⟨f, lip, t₀, ht₀, t₁, ht₁, h₀.symm ▸ hq₀, h₁.symm ▸ hq₁⟩

/-- All applied powers in the reported bands match to the protocol tolerance.
The associated signed temperature shift is second reading minus first. -/
theorem matchedAppliedPower {P₀ P₁ T₀ T₁ : Band} {p₀ p₁ t₀ t₁ ε : ℝ}
    (hp₀ : p₀ ∈ closed P₀) (hp₁ : p₁ ∈ closed P₁) (matched : maxDistance P₁ P₀ ≤ ε)
    (ht₀ : t₀ ∈ closed T₀) (ht₁ : t₁ ∈ closed T₁) :
    |p₁-p₀| ≤ ε ∧ t₁-t₀ ∈ Icc (T₁.fst-T₀.snd) (T₁.snd-T₀.fst) :=
  ⟨(ReferenceWindow.bandDistance hp₁ hp₀).trans matched,
    sub_le_sub ht₁.1 ht₀.2, sub_le_sub ht₁.2 ht₀.1⟩

end
end CVTL.Identifiability.StationaryRepeat
