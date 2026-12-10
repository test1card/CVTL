import BenchAODE

namespace CVTL.BenchAWindow

open Set MeasureTheory CVTL.BenchAODE

/-- Each duration is clipped to the interval under consideration. -/
structure Segment where
  duration : ℝ
  heater : ℝ
  nonneg : 0 ≤ duration

structure Budget where
  finalTemperature : ℝ
  heater : ℝ
  background : ℝ
  contact : ℝ

variable (bath capacity conductance background : ℝ)

/-- Accumulate analytic contact energies while carrying the boundary temperature
from each interval into the next. -/
noncomputable def evaluate (initial : ℝ) : List Segment → Budget
  | [] => ⟨initial, 0, 0, 0⟩
  | s :: rest =>
    let supply := s.heater + background
    let finish := temperature bath capacity conductance supply initial s.duration
    let contact := contactEnergy bath capacity conductance supply initial s.duration
    let tail := evaluate finish rest
    ⟨tail.finalTemperature, s.heater*s.duration + tail.heater,
      background*s.duration + tail.background, contact + tail.contact⟩

noncomputable def endTime (start : ℝ) : List Segment → ℝ
  | [] => start
  | s :: rest => endTime (start + s.duration) rest

/-- Ordinary interval continuity and the differential equation on open segments.
Continuity at the shared endpoints identifies the terminal and initial values. -/
def Follows (f : ℝ → ℝ) (start : ℝ) : List Segment → Prop
  | [] => True
  | s :: rest =>
    ContinuousOn f (Icc start (start+s.duration)) ∧
    (∀ t ∈ Ioo start (start+s.duration), HasDerivAt f
      ((s.heater + background - conductance*(f t - bath))/capacity) t) ∧
    Follows f (start+s.duration) rest

variable {bath capacity conductance background}

private theorem segmentValue (hc : 0 < capacity) (hg : 0 < conductance)
    {f : ℝ → ℝ} {a t : ℝ} {s : Segment}
    (cont : ContinuousOn f (Icc a (a+s.duration)))
    (law : ∀ u ∈ Ioo a (a+s.duration), HasDerivAt f
      ((s.heater + background - conductance*(f u - bath))/capacity) u)
    (ht : t ∈ Icc 0 s.duration) :
    f (a+t) = temperature bath capacity conductance (s.heater+background) (f a) t := by
  apply segmentUnique hc hg ht.1 (fun z => f (a+z)) (by simp)
  · apply cont.comp (by fun_prop : ContinuousOn (fun z : ℝ => a+z) (Icc 0 t))
    intro z hz
    exact ⟨by linarith [hz.1], by linarith [hz.2, ht.2]⟩
  · intro z hz
    have mem : a+z ∈ Ioo a (a+s.duration) := ⟨by linarith [hz.1], by linarith [hz.2, ht.2]⟩
    simpa [Function.comp_def] using (law (a+z) mem).comp z ((hasDerivAt_id z).const_add a)

/-- Closed analytic budgets telescope for any finite list, including an empty window. -/
theorem balance (initial : ℝ) (segments : List Segment) :
    let b := evaluate bath capacity conductance background initial segments
    b.heater + b.background - capacity*(b.finalTemperature-initial) - b.contact = 0 := by
  induction segments generalizing initial with
  | nil => simp [evaluate]
  | cons s rest ih =>
    let finish := temperature bath capacity conductance (s.heater+background) initial s.duration
    have one : contactEnergy bath capacity conductance (s.heater+background) initial s.duration =
        (s.heater+background)*s.duration - capacity*(finish-initial) := by
      unfold contactEnergy finish temperature
      ring
    have tail := ih finish
    dsimp only [evaluate] at *
    change _ + _ - capacity*((evaluate bath capacity conductance background finish rest).finalTemperature-initial) - _ = 0
    rw [one]
    linear_combination tail

/-- The stitched terminal temperature equals a solution of the piecewise ODE,
and the sum of contact energies equals its single contact-flow integral. -/
theorem evaluateSolution (hc : 0 < capacity) (hg : 0 < conductance)
    (f : ℝ → ℝ) (a : ℝ) (segments : List Segment)
    (follows : Follows bath capacity conductance background f a segments) :
    let b := evaluate bath capacity conductance background (f a) segments
    let stop := endTime a segments
    b.finalTemperature = f stop ∧
      IntervalIntegrable (fun t => conductance*(f t-bath)) volume a stop ∧
      b.contact = ∫ t in a..stop, conductance*(f t-bath) := by
  induction segments generalizing a with
  | nil => simp [evaluate, endTime]
  | cons s rest ih =>
    obtain ⟨cont, ode, tailLaw⟩ := follows
    have val {t : ℝ} (ht : t ∈ Icc 0 s.duration) := segmentValue hc hg cont ode ht
    have join := val (t := s.duration) ⟨s.nonneg, le_rfl⟩
    have firstInt : IntervalIntegrable (fun t => conductance*(f t-bath)) volume a (a+s.duration) := by
      apply ContinuousOn.intervalIntegrable
      rw [uIcc_of_le (by linarith [s.nonneg])]
      exact continuousOn_const.mul (cont.sub continuousOn_const)
    have firstEq : (∫ t in a..a+s.duration, conductance*(f t-bath)) =
        contactEnergy bath capacity conductance (s.heater+background) (f a) s.duration := by
      rw [← contactIntegral hc hg]
      have shift := intervalIntegral.integral_comp_add_left (a := 0) (b := s.duration)
          (fun t => conductance*(f t-bath)) a
      rw [add_zero] at shift
      rw [← shift]
      apply intervalIntegral.integral_congr
      intro t ht
      rw [uIcc_of_le s.nonneg] at ht
      exact congrArg (fun θ => conductance*(θ-bath)) (val ht)
    obtain ⟨tempEnd, tailInt, tailEq⟩ := ih (a+s.duration) tailLaw
    simp only [evaluate, endTime, ← join]
    refine ⟨tempEnd, firstInt.trans tailInt, ?_⟩
    rw [← firstEq, tailEq, intervalIntegral.integral_add_adjacent_intervals firstInt tailInt]

/-- The checker subtracts two cumulative budgets obtained from the same origin.
For two partitions followed by the same trajectory, the contact difference is
the contact integral on the requested window and its exact balance vanishes. -/
theorem windowFromPrefixes (hc : 0 < capacity) (hg : 0 < conductance)
    (f : ℝ → ℝ) (start : ℝ) (toLeft toRight : List Segment)
    (leftLaw : Follows bath capacity conductance background f start toLeft)
    (rightLaw : Follows bath capacity conductance background f start toRight) :
    let a := endTime start toLeft
    let b := endTime start toRight
    let left := evaluate bath capacity conductance background (f start) toLeft
    let right := evaluate bath capacity conductance background (f start) toRight
    right.contact-left.contact = (∫ t in a..b, conductance*(f t-bath)) ∧
      (right.heater-left.heater) + (right.background-left.background)
        - capacity*(f b-f a) - (right.contact-left.contact) = 0 := by
  obtain ⟨hl, il, el⟩ := evaluateSolution hc hg f start toLeft leftLaw
  obtain ⟨hr, ir, er⟩ := evaluateSolution hc hg f start toRight rightLaw
  constructor
  · rw [el, er]
    have adjacent := intervalIntegral.integral_add_adjacent_intervals il (il.symm.trans ir)
    linarith
  · have left := balance (bath := bath) (capacity := capacity) (conductance := conductance)
      (background := background) (f start) toLeft
    have right := balance (bath := bath) (capacity := capacity) (conductance := conductance)
      (background := background) (f start) toRight
    dsimp only at *
    rw [hl] at left
    rw [hr] at right
    linear_combination right-left

private theorem truncateLast {f : ℝ → ℝ} {a : ℝ} {seg : Segment} {rest : List Segment}
    (law : Follows bath capacity conductance background f a (seg :: rest))
    {d : ℝ} (lo : 0 ≤ d) (hi : d ≤ seg.duration) :
    Follows bath capacity conductance background f a [⟨d, seg.heater, lo⟩] := by
  obtain ⟨cont, ode, _⟩ := law
  refine ⟨cont.mono ?_, ?_, trivial⟩
  · intro t h
    exact ⟨h.1, by linarith [h.2]⟩
  · intro t h
    exact ode t ⟨h.1, by linarith [h.2]⟩

/-- The frozen Bench A heater profile on [0,48] s. -/
noncomputable def benchProfile : List Segment :=
  [⟨11,0,by norm_num⟩, ⟨18,2,by norm_num⟩, ⟨19,0,by norm_num⟩]

/-- Analytic profile clipped at a time in the frozen Bench A trajectory. -/
noncomputable def prefixAt (t : ℝ) (ht : 0 ≤ t) : List Segment :=
  if first : t ≤ 11 then [⟨t,0,ht⟩]
  else if second : t ≤ 29 then [⟨11,0,by norm_num⟩, ⟨t-11,2,by linarith⟩]
  else [⟨11,0,by norm_num⟩, ⟨18,2,by norm_num⟩, ⟨t-29,0,by linarith⟩]

private noncomputable def heaterTo (t : ℝ) : ℝ :=
  if t ≤ 11 then 0 else if t ≤ 29 then 2*(t-11) else 36

private theorem prefixFacts {f : ℝ → ℝ} {a : ℝ} (ha : 0 ≤ a) (stop : a ≤ 48)
    (profile : Follows 15 10 conductance background f 0 benchProfile) :
    let segments := prefixAt a ha
    let b := evaluate 15 10 conductance background (f 0) segments
    Follows 15 10 conductance background f 0 segments ∧
      endTime 0 segments = a ∧ b.heater = heaterTo a ∧ b.background = background*a := by
  dsimp only
  unfold prefixAt heaterTo
  by_cases first : a ≤ 11
  · simp only [first, ↓reduceDIte, ↓reduceIte]
    refine ⟨truncateLast profile ha first, ?_⟩
    simp [evaluate, endTime, mul_comm]
  · by_cases second : a ≤ 29
    · simp only [first, second, ↓reduceDIte, ↓reduceIte]
      refine ⟨⟨profile.1, profile.2.1, truncateLast profile.2.2 (by linarith) (by change a-11 ≤ 18; linarith)⟩, ?_⟩
      norm_num [evaluate, endTime]
      ring
    · simp only [first, second, ↓reduceDIte, ↓reduceIte]
      refine ⟨⟨profile.1, profile.2.1, profile.2.2.1, profile.2.2.2.1,
        truncateLast profile.2.2.2.2 (by linarith) (by change a-29 ≤ 19; linarith)⟩, ?_⟩
      norm_num [evaluate, endTime]
      ring

private theorem heaterOverlap {a b : ℝ} (hab : a ≤ b) :
    heaterTo b - heaterTo a = 2 * max 0 (min b 29 - max a 11) := by
  simp only [heaterTo, min_def, max_def]
  split_ifs <;> linarith

/-- Every saved time in Bench A has the analytic temperature of the clipped profile. -/
theorem benchA_temperatureAt {conductance background : ℝ} (hg : 0 < conductance)
    {f : ℝ → ℝ} (profile : Follows 15 10 conductance background f 0 benchProfile)
    {t : ℝ} (start : 0 ≤ t) (stop : t ≤ 48) :
    (evaluate 15 10 conductance background (f 0) (prefixAt t start)).finalTemperature = f t := by
  obtain ⟨law, ending, _, _⟩ := prefixFacts start stop profile
  have evaluated := evaluateSolution (by norm_num) hg f 0 (prefixAt t start) law
  simpa only [ending] using evaluated.1

/-- Every window inside the single complete profile, including truncated segments
at either end. The heater contribution is its exact overlap with the on interval. -/
theorem benchA_anyWindow {conductance background : ℝ} (hg : 0 < conductance)
    (f : ℝ → ℝ) (profile : Follows 15 10 conductance background f 0 benchProfile)
    {a b : ℝ} (start : 0 ≤ a) (ordered : a ≤ b) (stop : b ≤ 48) :
    2 * max 0 (min b 29 - max a 11) + background*(b-a) - 10*(f b - f a)
      - (∫ t in a..b, conductance*(f t-15)) = 0 := by
  obtain ⟨leftLaw, leftEnd, leftHeat, leftBg⟩ := prefixFacts start (ordered.trans stop) profile
  obtain ⟨rightLaw, rightEnd, rightHeat, rightBg⟩ := prefixFacts (start.trans ordered) stop profile
  obtain ⟨contact, eq⟩ := windowFromPrefixes (by norm_num) hg f 0 _ _ leftLaw rightLaw
  rw [contact, leftEnd, rightEnd, leftHeat, rightHeat, leftBg, rightBg, heaterOverlap ordered] at eq
  linear_combination eq

/-- The [26,32] s window crosses the 29 s heater-off front. -/
theorem benchA_heaterOffWindow {conductance background : ℝ} (hg : 0 < conductance)
    (f : ℝ → ℝ) (profile : Follows 15 10 conductance background f 0 benchProfile) :
    6 + 6*background - 10*(f 32 - f 26) - (∫ t in (26:ℝ)..32, conductance*(f t-15)) = 0 := by
  have eq := benchA_anyWindow hg f profile (a := 26) (b := 32) (by norm_num) (by norm_num) (by norm_num)
  norm_num at eq ⊢
  linarith

end CVTL.BenchAWindow
