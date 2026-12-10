import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Order.Interval.Set.Basic

namespace CVTL.Identifiability.WindowTiming
open Set

/-- On the certified support, the cumulative energy E has every incremental
mean between lo and hi. This formulation allows jumps of power. -/
def RateBand (E : ℝ → ℝ) (s : Set ℝ) (lo hi : ℝ) : Prop :=
  ∀ a ∈ s, ∀ b ∈ s, a ≤ b →
    lo*(b-a) ≤ E b-E a ∧ E b-E a ≤ hi*(b-a)

private theorem centered {E : ℝ → ℝ} {a b lo hi : ℝ} {s : Set ℝ}
    (rate : RateBand E s lo hi) (ha : a ∈ s) (hb : b ∈ s) (ab : a ≤ b) :
    0 ≤ (E b-lo*b)-(E a-lo*a) ∧ (E b-lo*b)-(E a-lo*a) ≤ (hi-lo)*(b-a) := by
  obtain ⟨hl,hu⟩ := rate _ ha _ hb ab
  constructor <;> linarith

/-- For non-disjoint intervals, choose their full intersection [u,v] for
the strongest estimate. The first interval is the shorter (swap if needed).
Each increment assumption is restricted to its own recorded interval. -/
theorem overlapBound (E : ℝ → ℝ) {a b c d u v lo hi : ℝ}
    (small : 0 < b-a) (ordered : b-a ≤ d-c)
    (au : a ≤ u) (cu : c ≤ u) (uv : u ≤ v) (vb : v ≤ b) (vd : v ≤ d)
    (left : RateBand E (Icc a b) lo hi) (right : RateBand E (Icc c d) lo hi) :
    |(E b-E a)/(b-a)-(E d-E c)/(d-c)| ≤ (hi-lo)*((d-c)-(v-u))/(d-c) := by
  let F := fun t => E t-lo*t
  have fab := centered left (a:=a) (b:=b) ⟨le_rfl,by linarith⟩ ⟨by linarith,le_rfl⟩ (by linarith)
  have fau := centered left (a:=a) (b:=u) ⟨le_rfl,by linarith⟩ ⟨au,by linarith⟩ au
  have fvb := centered left (a:=v) (b:=b) ⟨by linarith,vb⟩ ⟨by linarith,le_rfl⟩ vb
  have fcu := centered right (a:=c) (b:=u) ⟨le_rfl,by linarith⟩ ⟨cu,by linarith⟩ cu
  have fvd := centered right (a:=v) (b:=d) ⟨by linarith,vd⟩ ⟨by linarith,le_rfl⟩ vd
  have fac : 0 ≤ ((d-c)-(b-a))/(b-a) := div_nonneg (by linarith) small.le
  let k := ((d-c)-(b-a))/(b-a)
  have mult := mul_le_mul_of_nonneg_right fab.2 fac
  have calcK : (hi-lo)*(b-a)*k = (hi-lo)*((d-c)-(b-a)) := by
    dsimp [k]; field_simp
  change _ ≤ (hi-lo)*(b-a)*k at mult
  rw [calcK] at mult
  have kpos : 0 ≤ (F b-F a)*k := mul_nonneg fab.1 fac
  have wide : 0 < d-c := lt_of_lt_of_le small ordered
  have ident : ((E b-E a)/(b-a)-(E d-E c)/(d-c))*(d-c) =
    (F b-F a)*k + (F u-F a)+(F b-F v)-((F u-F c)+(F d-F v)) := by
    dsimp [F,k]; field_simp; ring
  apply (le_div_iff₀ wide).2
  have factor (p : ℝ) : |p| * (d-c) = |p * (d-c)| := by rw [abs_mul,abs_of_pos wide]
  rw [factor,ident]
  change _ * k ≤ _ at mult
  dsimp only [F] at kpos ⊢
  apply abs_le.mpr
  constructor <;> linarith [fau.1,fau.2,fvb.1,fvb.2,fcu.1,fcu.2,fvd.1,fvd.2]

/-- Exact common length, including disjoint windows; no rate assumption across
a gap between the two supplied records. -/
theorem timing (E : ℝ → ℝ) {a b c d lo hi : ℝ} (ab : a < b) (cd : c < d)
    (left : RateBand E (Icc a b) lo hi) (right : RateBand E (Icc c d) lo hi) :
    |(E b-E a)/(b-a)-(E d-E c)/(d-c)| ≤
      (hi-lo)*(1-max 0 (min b d-max a c)/max (b-a) (d-c)) := by
  have sm : 0 < b-a := sub_pos.mpr ab
  have lg : 0 < d-c := sub_pos.mpr cd
  by_cases intersect : max a c ≤ min b d
  · rw [max_eq_right (sub_nonneg.mpr intersect)]
    rcases le_total (b-a) (d-c) with short|short
    · rw [max_eq_right short]
      refine (overlapBound E sm short (le_max_left ..) (le_max_right ..) intersect
        (min_le_left ..) (min_le_right ..) left right).trans_eq ?_
      field_simp
    · rw [max_eq_left short,abs_sub_comm]
      refine (overlapBound E lg short (le_max_right ..) (le_max_left ..) intersect
        (min_le_right ..) (min_le_left ..) right left).trans_eq ?_
      field_simp
  · rw [max_eq_left (sub_nonpos.mpr (le_of_not_ge intersect)),zero_div,sub_zero,mul_one]
    obtain ⟨hl,hu⟩ := left a ⟨le_rfl,ab.le⟩ b ⟨ab.le,le_rfl⟩ ab.le
    obtain ⟨gl,gu⟩ := right c ⟨le_rfl,cd.le⟩ d ⟨cd.le,le_rfl⟩ cd.le
    exact abs_le.mpr ⟨by linarith [(le_div_iff₀ sm).2 hl,(div_le_iff₀ lg).2 gu],
      by linarith [(le_div_iff₀ lg).2 gl,(div_le_iff₀ sm).2 hu]⟩

/-- Geometry for measured endpoint error budgets. Lmax can be bounded below
by the known nominal length even when the actual duration is unknown. -/
theorem endpointGeometry {a b c d : ℝ} (ab : a < b) :
    1-max 0 (min b d-max a c)/max (b-a) (d-c) ≤
      (|a-c|+|b-d|)/max (b-a) (d-c) := by
  have pos : 0 < max (b-a) (d-c) := lt_of_lt_of_le (sub_pos.mpr ab) (le_max_left ..)
  apply (le_div_iff₀ pos).2
  rw [sub_mul,one_mul,div_mul_cancel₀ _ pos.ne']
  have sub : min b d-max a c ≤ max 0 (min b d-max a c) := le_max_right ..
  have diffA := le_abs_self (a-c)
  have diffB := le_abs_self (b-d)
  have negA := neg_le_abs (a-c)
  have negB := neg_le_abs (b-d)
  refine (sub_le_sub_left sub _).trans ?_
  apply sub_le_iff_le_add.mpr
  apply max_le <;>
    rcases min_choice b d with h|h <;> rcases max_choice a c with g|g <;>
    rw [h,g] <;> linarith [abs_nonneg (a-c),abs_nonneg (b-d)]


theorem timestampBudget (E : ℝ → ℝ) {a b c d lo hi ea eb Lmin : ℝ}
    (ab : a < b) (cd : c < d) (order : lo ≤ hi)
    (left : RateBand E (Icc a b) lo hi) (right : RateBand E (Icc c d) lo hi)
    (start : |a-c| ≤ ea) (finish : |b-d| ≤ eb)
    (floorPos : 0 < Lmin) (floorLe : Lmin ≤ max (b-a) (d-c)) :
    |(E b-E a)/(b-a)-(E d-E c)/(d-c)| ≤ (hi-lo)*((ea+eb)/Lmin) := by
  refine (timing E ab cd left right).trans (mul_le_mul_of_nonneg_left ?_ (sub_nonneg.mpr order))
  refine (endpointGeometry ab).trans ?_
  have nonneg : 0 ≤ ea+eb := add_nonneg ((abs_nonneg _).trans start) ((abs_nonneg _).trans finish)
  exact (div_le_div_of_nonneg_right (add_le_add start finish) ((floorPos.trans_le floorLe).le)).trans
    (div_le_div_of_nonneg_left nonneg floorPos floorLe)

end CVTL.Identifiability.WindowTiming
