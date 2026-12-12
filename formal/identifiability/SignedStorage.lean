import ThermalWindow
import TargetBudget
import Mathlib.Tactic.NormNum

/-! Signed energy storage in joules and window-average powers in watts.
The heat capacity is the derivative of the whole body's enthalpy in J/K.
The two endpoint temperatures belong to one calibrated material range. -/

namespace CVTL.Identifiability.SignedStorage
open Set TargetBudget

private theorem scaleInterval {x l u : ℝ} (hx : x ∈ Icc l u) (d : ℝ) :
    x*d ∈ Icc (min (l*d) (u*d)) (max (l*d) (u*d)) := by
  rcases le_total 0 d with hd|hd
  · exact ⟨(min_le_left ..).trans (mul_le_mul_of_nonneg_right hx.1 hd),
      (mul_le_mul_of_nonneg_right hx.2 hd).trans (le_max_right ..)⟩
  · exact ⟨(min_le_right ..).trans (mul_le_mul_of_nonpos_right hx.2 hd),
      (mul_le_mul_of_nonpos_right hx.1 hd).trans (le_max_left ..)⟩

/-- All four corner products bound a signed increment times a nonnegative capacity. -/
theorem capacityTimesChange {c cMin cMax d dLo dHi : ℝ}
    (nonneg : 0 ≤ cMin) (capacity : c ∈ Icc cMin cMax) (change : d ∈ Icc dLo dHi) :
    c*d ∈ Icc (min (min (cMin*dLo) (cMax*dLo)) (min (cMin*dHi) (cMax*dHi)))
      (max (max (cMin*dLo) (cMax*dLo)) (max (cMin*dHi) (cMax*dHi))) := by
  have hc := nonneg.trans capacity.1
  exact ⟨((min_le_left ..).trans (scaleInterval capacity dLo).1).trans
      (mul_le_mul_of_nonneg_left change.1 hc),
    ((mul_le_mul_of_nonneg_left change.2 hc).trans (scaleInterval capacity dHi).2).trans
      (le_max_right ..)⟩

/-- The signed endpoint enthalpy increment uses a capacity inside the calibrated
interval even for cooling, coincident endpoints, or a changing heat capacity. -/
theorem signedStorage {H C : ℝ → ℝ} {a b t₀ t₁ cMin cMax dLo dHi : ℝ}
    (continuous : ContinuousOn H (Icc a b))
    (derivative : ∀ t ∈ Ioo a b, HasDerivAt H (C t) t)
    (nonneg : 0 ≤ cMin) (ordered : cMin ≤ cMax)
    (capacity : ∀ t ∈ Ioo a b, C t ∈ Icc cMin cMax)
    (start : t₀ ∈ Icc a b) (finish : t₁ ∈ Icc a b) (change : t₁-t₀ ∈ Icc dLo dHi) :
    H t₁-H t₀ ∈ Icc (min (min (cMin*dLo) (cMax*dLo)) (min (cMin*dHi) (cMax*dHi)))
      (max (max (cMin*dLo) (cMax*dLo)) (max (cMin*dHi) (cMax*dHi))) := by
  have forward {x y : ℝ} (hx : x ∈ Icc a b) (hy : y ∈ Icc a b) (hxy : x < y) :
      ∃ c ∈ Icc cMin cMax, H y-H x = c*(y-x) := by
    have inner : Ioo x y ⊆ Ioo a b := fun _ hz => ⟨hx.1.trans_lt hz.1, hz.2.trans_le hy.2⟩
    obtain ⟨z, hz, slope⟩ := exists_hasDerivAt_eq_slope H C hxy
      (continuous.mono (Icc_subset_Icc hx.1 hy.2)) (fun s hs => derivative s (inner hs))
    exact ⟨C z, capacity z (inner hz), ((eq_div_iff (sub_ne_zero.mpr hxy.ne')).mp slope).symm⟩
  have factor : ∃ c ∈ Icc cMin cMax, H t₁-H t₀ = c*(t₁-t₀) := by
    rcases lt_trichotomy t₀ t₁ with h|h|h
    · exact forward start finish h
    · exact ⟨cMin, ⟨le_rfl, ordered⟩, by simp [h]⟩
    · obtain ⟨c, hc, heq⟩ := forward finish start h
      exact ⟨c, hc, by linear_combination -heq⟩
  obtain ⟨c, hc, heq⟩ := factor
  rw [heq]
  exact capacityTimesChange nonneg hc change

/-- Add the signed joule intervals for a finite inventory of distinct storage nodes. -/
theorem sumStorage {ι : Type*} (nodes : Finset ι) (energy lo hi : ι → ℝ)
    (bounds : ∀ i ∈ nodes, energy i ∈ Icc (lo i) (hi i)) :
    ∑ i ∈ nodes, energy i ∈ Icc (∑ i ∈ nodes, lo i) (∑ i ∈ nodes, hi i) :=
  ⟨Finset.sum_le_sum (fun i hi => (bounds i hi).1),
    Finset.sum_le_sum (fun i hi => (bounds i hi).2)⟩

private theorem difference {x xl xu y yl yu : ℝ}
    (hx : x ∈ Icc xl xu) (hy : y ∈ Icc yl yu) : x-y ∈ Icc (xl-yu) (xu-yl) :=
  ⟨sub_le_sub hx.1 hy.2, sub_le_sub hx.2 hy.1⟩

private theorem sum {x xl xu y yl yu : ℝ}
    (hx : x ∈ Icc xl xu) (hy : y ∈ Icc yl yu) : x+y ∈ Icc (xl+yl) (xu+yu) :=
  ⟨add_le_add hx.1 hy.1, add_le_add hx.2 hy.2⟩

private theorem power {energy lo hi duration : ℝ} (positive : 0 < duration)
    (h : energy ∈ Icc lo hi) : energy/duration ∈ Icc (lo/duration) (hi/duration) :=
  ⟨div_le_div_of_nonneg_right h.1 positive.le, div_le_div_of_nonneg_right h.2 positive.le⟩

/-- Object contact flow q_c uses the object background energy on this window. -/
theorem contactPower (e : Energies) {duration hL hU oL oU bL bU : ℝ}
    (positive : 0 < duration) (heater : e.heater ∈ Icc hL hU)
    (objectStore : e.objectStore ∈ Icc oL oU) (objectBackground : e.objectBackground ∈ Icc bL bU) :
    e.contact/duration ∈ Icc ((hL-oU+bL)/duration) ((hU-oL+bU)/duration) :=
  power positive (sum (difference heater objectStore) objectBackground)

/-- Combined net flow N subtracts both signed storage energies. -/
theorem netPower (e : Energies) {duration hL hU oL oU sL sU : ℝ}
    (positive : 0 < duration) (heater : e.heater ∈ Icc hL hU)
    (objectStore : e.objectStore ∈ Icc oL oU) (stageStore : e.stageStore ∈ Icc sL sU) :
    e.combinedNet/duration ∈ Icc ((hL-oU-sU)/duration) ((hU-oL-sL)/duration) :=
  power positive (difference (difference heater objectStore) stageStore)

/-- Q₂ uses the jointly bounded sum of the two background energies under the
agreed reference convention. The net energy and correction share one window. -/
theorem referencePower (e : Energies) {duration hL hU oL oU sL sU rL rU : ℝ}
    (positive : 0 < duration) (heater : e.heater ∈ Icc hL hU)
    (objectStore : e.objectStore ∈ Icc oL oU) (stageStore : e.stageStore ∈ Icc sL sU)
    (referenceCorrection : e.objectBackground+e.stageBackground ∈ Icc rL rU) :
    e.reference/duration ∈ Icc ((hL-oU-sU+rL)/duration) ((hU-oL-sL+rU)/duration) := by
  have net := difference (difference heater objectStore) stageStore
  simpa only [Energies.reference, Energies.combinedNet, Energies.objectNet, add_assoc] using
    power positive (sum net referenceCorrection)


example {c d : ℝ} (capacity : c ∈ Icc 2 3) (cooling : d ∈ Icc (-4) (-2)) :
    c*d ∈ Icc (-12) (-4) := by
  convert capacityTimesChange (by norm_num) capacity cooling using 1
  norm_num

example {c d : ℝ} (capacity : c ∈ Icc 2 3) (change : d ∈ Icc (-1) 3) :
    c*d ∈ Icc (-3) 9 := by
  convert capacityTimesChange (by norm_num) capacity change using 1
  norm_num

end CVTL.Identifiability.SignedStorage
