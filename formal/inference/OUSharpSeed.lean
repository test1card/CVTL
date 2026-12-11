import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import OUPrefix
import OUReadoutTransport
namespace CVTL.OUDecoder
open Set
theorem sharpFourSteps (e : ℕ → ℝ) (nonneg : ∀ i, 0 ≤ e i)
    (start : e 0 ≤ 0.034)
    (step : ∀ i < 4, e (i+1) ≤
      (0.195555/(2*0.383397))*(e i)^2 + 0.0000000000000000342/0.383397) :
    e 4 ≤ 0.00000000000000008921 := by
  let f (z : ℝ) := (0.195555/(2*0.383397))*z^2 + 0.0000000000000000342/0.383397
  have grow (i : ℕ) (hi : i < 4) (q : ℝ) (h : e i ≤ q) : e (i+1) ≤ f q :=
    (step i hi).trans (add_le_add_left
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (nonneg i) h 2) (by norm_num : (0:ℝ) ≤ 0.195555/(2*0.383397))) _)
  have last := grow 3 (by decide) _ (grow 2 (by decide) _ (grow 1 (by decide) _
    (grow 0 (by decide) _ start)))
  exact last.trans (by norm_num [f])

theorem sharpFourWithBias (x : ℕ → ℝ) {y z : ℝ}
    (bias : |y-z| ≤ 0.000000000000000011)
    (start : |x 0-y| ≤ 0.034)
    (step : ∀ i < 4, |x (i+1)-y| ≤
      (0.195555/(2*0.383397))*|x i-y|^2 + 0.0000000000000000342/0.383397) :
    |x 4-z| ≤ 0.0000000000000001003 := by
  have last := sharpFourSteps (fun i => |x i-y|) (fun _ => abs_nonneg _) start step
  calc
    _ ≤ |x 4-y| + |y-z| := abs_sub_le _ _ _
    _ ≤ _ := by linarith
theorem sharpProjectedFour {F c Q : ℝ → ℝ} {a b target y z : ℝ} (x : ℕ → ℝ)
    (ab : a ≤ b) (width : b-a ≤ 0.644741) (x0 : x 0 ∈ Icc a b)
    (start : |x 0-y| ≤ 0.034) (hy : y ∈ Icc a b) (root : F y = target)
    (bias : |y-z| ≤ 0.000000000000000011)
    (derivative : ∀ t ∈ Icc a b, HasDerivAt F (c t) t)
    (lip : ∀ t ∈ Icc a b, ∀ u ∈ Icc a b, |c t-c u| ≤ 0.195555*|t-u|)
    (floor : ∀ t ∈ Icc a b, 0.383397 ≤ c t)
    (quad : ∀ t ∈ Icc a b, |Q t-F t| ≤ (t-a)*0.00000000000000005288)
    (update : ∀ i < 4, x (i+1) =
      (projIcc a b ab (x i - (Q (x i)-target)/c (x i)) : ℝ)) :
    |x 4-z| ≤ 0.0000000000000001003 := by
  have inside (i : ℕ) (hi : i ≤ 4) : x i ∈ Icc a b := by
    cases i with
    | zero => exact x0
    | succ i =>
      rw [update i (by omega)]
      exact Subtype.property _
  apply sharpFourWithBias x bias start
  · intro i hi
    have hx := inside i hi.le
    have h := clippedStep hx hy derivative (fun t ht => lip t ht (x i) hx)
      (floor _ hx) (by norm_num)
      (decoderResidual root hx.2 width (quad _ hx))
    rw [update i hi, sq_abs]
    convert h using 1
    ring

theorem geometricSeedChord {a b t : ℝ} (ha : 7.763 ≤ a) (ab : a ≤ b) (hb : b ≤ 8.409)
    (width : b-a ≤ 0.644741) (ht : t ∈ Icc 0 1) :
    |a*(b/a)^t - ((1-t)*a+t*b)| ≤ 0.007251 := by
  have ap : 0 < a := by linarith
  have bp : 0 < b := ap.trans_le ab
  have lab := Real.log_le_log ap ab
  have slope := (convex_Icc (Real.log a) (Real.log b)).image_sub_le_mul_sub_of_deriv_le
    Real.continuous_exp.continuousOn Real.differentiable_exp.differentiableOn
    (C := b) (fun u hu => by
      rw [Real.deriv_exp]
      exact (Real.exp_le_exp.mpr (interior_subset hu).2).trans_eq (Real.exp_log bp))
  have ch := CVTL.OUReadoutTransport.affineChordError lab bp.le ht Real.continuous_exp.continuousOn
    (fun x _ => Real.hasDerivAt_exp x) (fun x hx y hy => by
      rcases le_total x y with h|h
      · rw [abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_exp.mpr h)), abs_of_nonpos (sub_nonpos.mpr h)]
        linarith [slope x (Ioo_subset_Icc_self hx) y (Ioo_subset_Icc_self hy) h]
      · rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr h)), abs_of_nonneg (sub_nonneg.mpr h)]
        exact slope y (Ioo_subset_Icc_self hy) x (Ioo_subset_Icc_self hx) h)
  rw [Real.exp_log ap, Real.exp_log bp] at ch
  have diff : Real.log b - Real.log a ≤ 0.644741 / 7.763 := by
    rw [← Real.log_div bp.ne' ap.ne']
    apply (Real.log_le_sub_one_of_pos (div_pos bp ap)).trans
    rw [div_sub_one ap.ne']
    exact div_le_div₀ (by norm_num) width (by norm_num) ha
  have sq := pow_le_pow_left₀ (sub_nonneg.mpr lab) diff 2
  rw [Real.rpow_def_of_pos (div_pos bp ap), Real.log_div bp.ne' ap.ne',
    ← Real.exp_log ap, ← Real.exp_add, Real.log_exp]
  convert ch.trans ((div_le_div_of_nonneg_right
    (mul_le_mul hb sq (sq_nonneg _) (by norm_num)) (by norm_num : (0:ℝ) ≤ 8)).trans
      (by norm_num : (8.409:ℝ)*(0.644741/7.763)^2/8 ≤ 0.007251)) using 1
  rw [Real.exp_log ap]
  ring_nf

theorem sharpSeed {F c : ℝ → ℝ} {a b t cell y : ℝ}
    (ha : 7.763 ≤ a) (ab : a ≤ b) (hb : b ≤ 8.409)
    (width : b-a ≤ 0.644741) (ht : t ∈ Icc 0 1) (hy : y ∈ Icc a b)
    (target : F y = t*cell) (origin : F a = 0)
    (cellErr : |F b-cell| ≤ 0.00000000000000003274)
    (derivative : ∀ u ∈ Icc a b, HasDerivAt F (c u) u)
    (lip : ∀ u ∈ Icc a b, ∀ v ∈ Icc a b, |c u-c v| ≤ 0.195555*|u-v|)
    (floor : ∀ u ∈ Icc a b, 0.383397 ≤ c u) :
    |a*(b/a)^t - y| ≤ 0.034 := by
  let s := (1-t)*a+t*b
  have hs : s ∈ Icc a b := ⟨by dsimp [s]; nlinarith [mul_nonneg ht.1 (sub_nonneg.mpr ab)],
    by dsimp [s]; nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr ab)]⟩
  have cont : ContinuousOn F (Icc a b) := fun u hu =>
    (derivative u hu).continuousAt.continuousWithinAt
  have chord := CVTL.OUReadoutTransport.affineArchiveError ab (by norm_num : (0:ℝ) ≤ 0.195555)
    ht cont (fun u hu => derivative u (Ioo_subset_Icc_self hu))
    (fun u hu v hv => lip u (Ioo_subset_Icc_self hu) v (Ioo_subset_Icc_self hv))
    (u := 0) (by rw [origin]; norm_num) cellErr
  rw [mul_zero, zero_add, ← target] at chord
  have slope := (convex_Icc a b).mul_sub_le_image_sub_of_le_deriv cont
    (fun u hu => (derivative u (interior_subset hu)).differentiableAt.differentiableWithinAt)
    (fun u hu => (derivative u (interior_subset hu)).deriv.symm ▸ floor u (interior_subset hu))
  have sq := pow_le_pow_left₀ (sub_nonneg.mpr ab) width 2
  have precise : |F s-F y| ≤ 0.010162 := by dsimp [s]; linarith
  have inv : |s-y| ≤ 0.0266 := by
    obtain ⟨lo,hi⟩ := abs_le.mp precise
    rcases le_total s y with h|h
    · rw [abs_of_nonpos (sub_nonpos.mpr h)]
      linarith [slope s hs y hy h]
    · rw [abs_of_nonneg (sub_nonneg.mpr h)]
      linarith [slope y hy s hs h]
  exact (abs_sub_le _ s _).trans ((add_le_add (geometricSeedChord ha ab hb width ht) inv).trans
    (by norm_num))

/-- Guarded source cell, clipped geometric interpolation and four projected real updates. -/
theorem sharpGuardedDecoder {F c Q : ℝ → ℝ} {a b d q cell p : ℝ} (x : ℕ → ℝ)
    (ha : 7.763 ≤ a) (ha' : a ≤ 7.764) (hb' : 8.408 ≤ b) (hb : b ≤ 8.409)
    (width : b-a ≤ 0.644741)
    (derivative : ∀ u ∈ Icc a b, HasDerivAt F (c u) u)
    (lip : ∀ u ∈ Icc a b, ∀ v ∈ Icc a b, |c u-c v| ≤ 0.195555*|u-v|)
    (floor : ∀ u ∈ Icc a b, 0.383397 ≤ c u) (origin : F a = 0)
    (initErr : |q-F 8| ≤ 0.0000000000000000041)
    (cellErr : |F b-cell| ≤ 0.00000000000000003274)
    (dlo : -0.03 ≤ d) (dhi : d ≤ 0.12)
    (quad : ∀ u ∈ Icc a b, |Q u-F u| ≤ (u-a)*0.00000000000000005288)
    (seed : x 0 = a*(b/a)^((projIcc 0 1 (by norm_num) ((q+d)/cell) : ℝ)))
    (update : ∀ i < 4, x (i+1) =
      (projIcc a b (by linarith) (x i - (Q (x i)-(q+d))/c (x i)) : ℝ)) :
    p < p+q+d ∧ p+q+d < p+cell ∧
      ∃ z ∈ Icc a b, F z = F 8+d ∧ |x 4-z| ≤ 0.0000000000000001003 := by
  obtain ⟨hl,hr,y,hy,z,hz,ey,ez,bias⟩ := guardedRoots (p := p) (cell := cell) ha' hb'
    derivative floor origin initErr (by linarith [(abs_le.mp cellErr).2]) dlo dhi
  have ab : a ≤ b := by linarith
  have cp : 0 < cell := by linarith
  have ht : (q+d)/cell ∈ Icc 0 1 :=
    ⟨div_nonneg (by linarith) cp.le, (div_le_one cp).2 (by linarith)⟩
  have start := sharpSeed (cell := cell) ha ab hb width ht hy (by rw [ey]; field_simp) origin
    cellErr derivative lip floor
  refine ⟨hl,hr,z,hz,ez,sharpProjectedFour x ab width ?_ ?_ hy ey bias derivative lip floor quad update⟩
  · rw [seed]
    exact interpolationInCell _ (by linarith) ab
  · simpa only [seed, projIcc_of_mem _ ht] using start

end CVTL.OUDecoder
