import CoupledContactContrast
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Order.Floor.Semiring

/-! Duration of a deterministic two-experiment secant certificate on calibrated
short-time support. The independent variable h is each experiment's observation span. -/
namespace CVTL.Identifiability.ContactDuration
noncomputable section

def cost (E L h : ℝ) := E/h + L*h
def margin (C Dhat Gmax eD U : ℝ) := (U*|Dhat| - Gmax*eD)/C
def certified (E L M H h : ℝ) := 0 < h ∧ h ≤ H ∧ cost E L h ≤ M

/-- Ea and Eb sum the two endpoint temperature errors within each run. La,Lb
bound the change of right slope. Each slope premise follows from secant_error.
The calibration C is common and the contact-feature difference Dhat is nonzero. -/
theorem gain_certificate {C G D Dhat Gmax eD U h Ea Eb La Lb sA sB a b : ℝ}
    (hc : 0 < C) (nz : Dhat ≠ 0) (ideal : C*(sA-sB) = G*D)
    (bounds : |G| ≤ Gmax) (hd : |D-Dhat| ≤ eD)
    (ha : |a-sA| ≤ cost Ea La h) (hb : |b-sB| ≤ cost Eb Lb h)
    (budget : cost (Ea+Eb) (La+Lb) h ≤ margin C Dhat Gmax eD U) :
    |C*(a-b)/Dhat-G| ≤ U := by
  apply (CoupledContactContrast.gain_error hc.le nz ideal ha hb hd).trans
  rw [div_le_iff₀ (abs_pos.mpr nz)]
  have scale := (le_div_iff₀ hc).mp budget
  have eg := mul_le_mul_of_nonneg_right bounds ((abs_nonneg _).trans hd)
  have both : cost Ea La h + cost Eb Lb h = cost (Ea+Eb) (La+Lb) h := by unfold cost; ring
  rw [both]
  linarith

/-- The budget criterion is an equivalence for this particular error upper bound. -/
theorem budget_iff {C Dhat Gmax eD U E L h : ℝ} (hc : 0 < C) (nz : Dhat ≠ 0) :
    (C*cost E L h + Gmax*eD)/|Dhat| ≤ U ↔ cost E L h ≤ margin C Dhat Gmax eD U := by
  rw [div_le_iff₀ (abs_pos.mpr nz), margin, le_div_iff₀ hc]
  constructor <;> intro cond <;> linarith

def disc (E L M : ℝ) := M^2 - 4*L*E
def lower (E L M : ℝ) := 2*E/(M + Real.sqrt (disc E L M))
def upper (E L M : ℝ) := (M + Real.sqrt (disc E L M))/(2*L)

/-- The nonnegative discriminant and positive margin are equivalent to the
usual square-root threshold when the endpoint and slope-change budgets are positive. -/
theorem threshold {E L M : ℝ} (hE : 0 < E) (hL : 0 < L) :
    0 < M ∧ 0 ≤ disc E L M ↔ 2*Real.sqrt (L*E) ≤ M := by
  have pos : 0 < 2*Real.sqrt (L*E) := mul_pos (by norm_num) (Real.sqrt_pos.mpr (mul_pos hL hE))
  have square : (2*Real.sqrt (L*E))^2 = 4*L*E := by
    nlinarith only [Real.sq_sqrt (mul_pos hL hE).le]
  change 0 < M ∧ 0 ≤ M^2 - 4*L*E ↔ _
  constructor
  · rintro ⟨hm,d⟩
    rw [← sq_le_sq₀ pos.le hm.le,square]
    linarith
  · intro hm
    have posM := pos.trans_le hm
    have q := (sq_le_sq₀ pos.le posM.le).mpr hm
    rw [square] at q
    exact ⟨posM, by linarith⟩

private theorem quadratic_iff {E L M h : ℝ} (hh : 0 < h) :
    cost E L h ≤ M ↔ E ≤ (M-L*h)*h := by
  rw [cost, ← le_sub_iff_add_le, div_le_iff₀ hh]

private theorem square_iff {E L M h : ℝ} (hh : 0 < h) (hL : 0 < L) :
    cost E L h ≤ M ↔ (2*L*h-M)^2 ≤ disc E L M := by
  rw [quadratic_iff hh]
  have pos : 0 < 4*L := by positivity
  rw [← mul_le_mul_iff_of_pos_left pos]
  unfold disc
  constructor <;> intro h <;> linarith

/-- Stable positive root; this expression avoids subtracting two close positive numbers. -/
theorem stable_root {E L M : ℝ} (hL : 0 < L) (hM : 0 < M) (d : 0 ≤ disc E L M) :
    lower E L M = (M-Real.sqrt (disc E L M))/(2*L) := by
  have plus : 0 < M+Real.sqrt (disc E L M) := add_pos_of_pos_of_nonneg hM (Real.sqrt_nonneg _)
  have twice : 0 < 2*L := by positivity
  rw [lower,div_eq_div_iff plus.ne' twice.ne']
  have sq := Real.sq_sqrt d
  dsimp only [disc] at sq ⊢
  nlinarith only [sq]

theorem interval_iff {E L M h : ℝ} (hh : 0 < h) (hL : 0 < L)
    (hM : 0 < M) (d : 0 ≤ disc E L M) :
    cost E L h ≤ M ↔ lower E L M ≤ h ∧ h ≤ upper E L M := by
  rw [square_iff hh hL, ← Real.sq_sqrt d, ← sq_abs (2*L*h-M),
    sq_le_sq₀ (abs_nonneg _) (Real.sqrt_nonneg _), abs_le,
    stable_root hL hM d, upper, div_le_iff₀ (show 0 < 2*L by positivity),
    le_div_iff₀ (show 0 < 2*L by positivity)]
  constructor <;> intro h <;> constructor <;> linarith [h.1,h.2]

private theorem root_order {E L M : ℝ} (hL : 0 < L) (hM : 0 < M) (d : 0 ≤ disc E L M) :
    lower E L M ≤ upper E L M := by
  rw [stable_root hL hM d, upper]
  exact div_le_div_of_nonneg_right (by linarith [Real.sqrt_nonneg (disc E L M)]) (by positivity)

private theorem root_positive {E L M : ℝ} (hE : 0 < E) (hM : 0 < M) :
    0 < lower E L M :=
  div_pos (by positivity) (add_pos_of_pos_of_nonneg hM (Real.sqrt_nonneg _))

/-- The supported horizon H must reach the lower feasible root. A repeated
root gives one admissible continuous duration. -/
theorem feasible_iff {E L M H : ℝ} (hE : 0 < E) (hL : 0 < L) :
    (∃ h, certified E L M H h) ↔ 0 < M ∧ 0 ≤ disc E L M ∧ lower E L M ≤ H := by
  constructor
  · rintro ⟨h,hh,short,ok⟩
    have hM : 0 < M := lt_of_lt_of_le (add_pos (div_pos hE hh) (mul_pos hL hh)) ok
    have d := (sq_nonneg _).trans ((square_iff hh hL).mp ok)
    exact ⟨hM,d,((interval_iff hh hL hM d).mp ok).1.trans short⟩
  · rintro ⟨hM,d,Hmin⟩
    have hp := root_positive (L := L) hE hM
    exact ⟨_,hp,Hmin,(interval_iff hp hL hM d).mpr ⟨le_rfl,root_order hL hM d⟩⟩

theorem least_duration {E L M H : ℝ} (hE : 0 < E) (hL : 0 < L)
    (feasible : ∃ h, certified E L M H h) :
    IsLeast {h | certified E L M H h} (lower E L M) := by
  obtain ⟨hM,d,within⟩ := (feasible_iff hE hL).mp feasible
  have hp := root_positive (L := L) hE hM
  exact ⟨⟨hp,within,(interval_iff hp hL hM d).mpr ⟨le_rfl, root_order hL hM d⟩⟩,
    fun _ h => ((interval_iff h.1 hL hM d).mp h.2.2).1⟩

/-- The first grid tick after which the cost no longer decreases can be
located by an exact rational comparison when E,L,Δ are rational. -/
theorem step_nondecreasing {E L Δ : ℝ} (hΔ : 0 < Δ) {k : ℕ} (hk : 0 < k) :
    cost E L (k*Δ) ≤ cost E L ((k+1:ℕ)*Δ) ↔ E ≤ L*Δ^2*k*(k+1) := by
  have pos : 0 < (k : ℝ) := by exact_mod_cast hk
  have denom : 0 < (k : ℝ)*(k+1)*Δ := by positivity
  have diff : (cost E L ((k+1:ℕ)*Δ) - cost E L (k*Δ)) * ((k:ℝ)*(k+1)*Δ) =
      L*Δ^2*k*(k+1) - E := by
    unfold cost
    push_cast
    field_simp [pos.ne',(show (k:ℝ)+1 ≠ 0 by positivity),hΔ.ne']
    ring
  rw [← sub_nonneg, ← sub_nonneg (b := E), ← diff, mul_nonneg_iff_of_pos_right denom]

/-- Smallest positive tick satisfying a lower duration bound on a grid with step Δ. -/
def firstTick (lo Δ : ℝ) : ℕ := max 1 ⌈lo/Δ⌉₊

theorem tick_iff {lo Δ : ℝ} (hΔ : 0 < Δ) (n : ℕ) :
    firstTick lo Δ ≤ n ↔ 0 < n ∧ lo ≤ n*Δ := by
  rw [firstTick, max_le_iff, Nat.ceil_le, div_le_iff₀ hΔ]
  exact Iff.rfl

/-- Ceiling the lower root can exceed the upper root even when the continuous
interval is nonempty. The grid also has to fit inside the certified support H. -/
theorem grid_feasible {E L M H Δ : ℝ} (hE : 0 < E) (hL : 0 < L) (hΔ : 0 < Δ) :
    (∃ n : ℕ, certified E L M H (n*Δ)) ↔ 0 < M ∧ 0 ≤ disc E L M ∧
      (firstTick (lower E L M) Δ : ℝ)*Δ ≤ min H (upper E L M) := by
  let k := firstTick (lower E L M) Δ
  have candidate : 0 < k ∧ lower E L M ≤ k*Δ := (tick_iff hΔ k).mp le_rfl
  constructor
  · rintro ⟨n,hh,within,ok⟩
    have hn : 0 < n := by by_contra! h; have := Nat.le_zero.mp h; simp [this] at hh
    obtain ⟨hM,d,_⟩ := (feasible_iff hE hL).mp ⟨_,hh,within,ok⟩
    obtain ⟨lo,hi⟩ := (interval_iff hh hL hM d).mp ok
    have nk : k ≤ n := (tick_iff hΔ n).mpr ⟨hn,lo⟩
    have nt : (k : ℝ)*Δ ≤ n*Δ := mul_le_mul_of_nonneg_right (by exact_mod_cast nk) hΔ.le
    exact ⟨hM,d,nt.trans (le_min within hi)⟩
  · rintro ⟨hM,d,cap⟩
    have positive : 0 < (k : ℝ)*Δ := mul_pos (by exact_mod_cast candidate.1) hΔ
    exact ⟨k,positive,cap.trans (min_le_left ..),
      (interval_iff positive hL hM d).mpr ⟨candidate.2,cap.trans (min_le_right ..)⟩⟩

theorem least_tick {E L M H Δ : ℝ} (hE : 0 < E) (hL : 0 < L) (hΔ : 0 < Δ)
    (existsTick : ∃ n : ℕ, certified E L M H (n*Δ)) :
    IsLeast {n : ℕ | certified E L M H (n*Δ)} (firstTick (lower E L M) Δ) := by
  obtain ⟨hM,d,within⟩ := (grid_feasible hE hL hΔ).mp existsTick
  let k := firstTick (lower E L M) Δ
  have kGood := (tick_iff (lo := lower E L M) hΔ k).mp le_rfl
  have hp : 0 < (k : ℝ)*Δ := mul_pos (by exact_mod_cast kGood.1) hΔ
  refine ⟨⟨hp,within.trans (min_le_left ..),
    (interval_iff hp hL hM d).mpr ⟨kGood.2,within.trans (min_le_right ..)⟩⟩, ?_⟩
  intro n hn
  obtain ⟨hh,_,ok⟩ := hn
  have pos : 0 < n := by by_contra! h; have := Nat.le_zero.mp h; simp [this] at hh
  exact (tick_iff hΔ n).mpr ⟨pos,((interval_iff hh hL hM d).mp ok).1⟩

/-- A constant initial slope removes the curvature upper root. -/
theorem zero_curvature {E M H h : ℝ} (hE : 0 < E) :
    certified E 0 M H h ↔ 0 < M ∧ E/M ≤ h ∧ h ≤ H := by
  simp only [certified, cost, zero_mul, add_zero]
  constructor
  · rintro ⟨hh,short,ok⟩
    have hM := (div_pos hE hh).trans_le ok
    exact ⟨hM,(div_le_iff₀ hM).mpr (by simpa [mul_comm] using (div_le_iff₀ hh).mp ok),short⟩
  · rintro ⟨hM,lo,short⟩
    have hh := (div_pos hE hM).trans_le lo
    exact ⟨hh,short,(div_le_iff₀ hh).mpr (by simpa [mul_comm] using (div_le_iff₀ hM).mp lo)⟩

/-- With zero endpoint error, a positive curvature cap only imposes an upper duration. -/
theorem zero_endpoint {L M H h : ℝ} (hL : 0 < L) :
    certified 0 L M H h ↔ 0 < h ∧ h ≤ min H (M/L) := by
  simp only [certified, cost, zero_div, zero_add, le_min_iff, le_div_iff₀ hL, mul_comm L h]

theorem zero_both {M H h : ℝ} :
    certified 0 0 M H h ↔ 0 < h ∧ h ≤ H ∧ 0 ≤ M := by simp [certified,cost]

/-- Every certified positive continuous duration can be halved if E=0, so no
least positive duration exists in this case; the finite grid still starts at Δ. -/
theorem half_duration {L M H h : ℝ} (hL : 0 ≤ L) (ok : certified 0 L M H h) :
    certified 0 L M H (h/2) ∧ h/2 < h := by
  obtain ⟨hh,within,bd⟩ := ok
  have smaller : h/2 < h := by linarith
  simp only [cost, zero_div, zero_add] at bd
  refine ⟨⟨by positivity,smaller.le.trans within,?_⟩,smaller⟩
  simpa [cost] using (mul_le_mul_of_nonneg_left smaller.le hL).trans bd

/-- A support-limited grid with zero curvature and positive endpoint errors. -/
theorem zero_curvature_grid {E M H Δ : ℝ} (hE : 0 < E) (hΔ : 0 < Δ) :
    (∃ n : ℕ, certified E 0 M H (n*Δ)) ↔ 0 < M ∧ (firstTick (E/M) Δ : ℝ)*Δ ≤ H := by
  constructor
  · rintro ⟨n,ok⟩
    obtain ⟨hM,lo,hi⟩ := (zero_curvature hE).mp ok
    have hn : 0 < n := by by_contra! h; have := Nat.le_zero.mp h; simp [this] at lo; linarith [div_pos hE hM]
    have nk := (tick_iff hΔ n).mpr ⟨hn,lo⟩
    exact ⟨hM,(mul_le_mul_of_nonneg_right (by exact_mod_cast nk) hΔ.le).trans hi⟩
  · rintro ⟨hM,hi⟩
    have lb := ((tick_iff (lo := E/M) hΔ _).mp le_rfl).2
    exact ⟨_,(zero_curvature hE).mpr ⟨hM,lb,hi⟩⟩

/-- If E=0 and L≥0, the first positive grid tick is feasible whenever any tick is. -/
theorem zero_endpoint_grid {L M H Δ : ℝ} (hL : 0 ≤ L) (hΔ : 0 < Δ) :
    (∃ n : ℕ, certified 0 L M H (n*Δ)) ↔ Δ ≤ H ∧ L*Δ ≤ M := by
  constructor
  · rintro ⟨n,hh,short,ok⟩
    have hn : 0 < n := by by_contra! h; have := Nat.le_zero.mp h; simp [this] at hh
    have grid : Δ ≤ n*Δ := by
      nth_rw 1 [← one_mul Δ]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast hn) hΔ.le
    exact ⟨grid.trans short, (mul_le_mul_of_nonneg_left grid hL).trans (by simpa [cost] using ok)⟩
  · rintro ⟨short,ok⟩
    exact ⟨1,by simpa [certified,cost] using And.intro hΔ (And.intro short ok)⟩

/-- Composition with both underlying temperature records. Bounds L and endpoint
errors may differ by program. Continuity and slope bounds are needed only on the
chosen observation support [0,h], where s encodes the true initial right slope. -/
theorem sampled_gain (T d : Bool → ℝ → ℝ) (s y0 yh eps0 epsh L : Bool → ℝ)
    {h C G D Dhat Gmax eD U : ℝ} (hh : 0 < h) (hc : 0 < C) (nz : Dhat ≠ 0)
    (cont : ∀ i, ContinuousOn (T i) (Set.Icc 0 h))
    (der : ∀ i t, t ∈ Set.Ioo 0 h → HasDerivAt (T i) (d i t) t)
    (variation : ∀ i t, t ∈ Set.Ioo 0 h → |d i t-s i| ≤ L i*t)
    (start : ∀ i, |y0 i-T i 0| ≤ eps0 i) (finish : ∀ i, |yh i-T i h| ≤ epsh i)
    (ideal : C*(s true-s false)=G*D) (bound : |G| ≤ Gmax) (hd : |D-Dhat| ≤ eD)
    (budget : cost ((epsh true+eps0 true)+(epsh false+eps0 false)) (L true/2+L false/2) h ≤
      margin C Dhat Gmax eD U) :
    |C*((yh true-y0 true)/h-(yh false-y0 false)/h)/Dhat-G| ≤ U := by
  have sec (i : Bool) : |(yh i-y0 i)/h-s i| ≤ cost (epsh i+eps0 i) (L i/2) h := by
    simpa only [cost, div_mul_eq_mul_div] using
      (CoupledContactContrast.secant_error_half (T i) (d i) hh
        (cont i) (der i) (variation i) (start i) (finish i))
  exact gain_certificate hc nz ideal bound hd (sec true) (sec false) budget

/-- Propagate the same gain to a specified target whose contact feature F may be
an instantaneous value or a certified window average under the same calibration. -/
theorem contact_transfer {G Ghat F Fhat Gmax eF U : ℝ} (hg : |Ghat-G| ≤ U)
    (bound : |G| ≤ Gmax) (hf : |Fhat-F| ≤ eF) :
    |Ghat*Fhat-G*F| ≤ U*|Fhat| + Gmax*eF := by
  rw [show Ghat*Fhat-G*F = (Ghat-G)*Fhat+G*(Fhat-F) by ring]
  apply (abs_add_le ..).trans
  rw [abs_mul,abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_right hg (abs_nonneg _))
    (mul_le_mul bound hf (abs_nonneg _) ((abs_nonneg _).trans bound))

end
end CVTL.Identifiability.ContactDuration
