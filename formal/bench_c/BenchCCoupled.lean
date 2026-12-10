import BenchBResidual
import WindowBalance

namespace CVTL.BenchCCoupled

open Set MeasureTheory

/-- Exact binary64 heater levels stored by the public Bench C fixture. -/
noncomputable def low : ℝ := 3602879701896397 / 18014398509481984
noncomputable def high : ℝ := 6980579422424269 / 1125899906842624

noncomputable def heater (t : ℝ) :=
  BenchBResidual.pulse 0 12 low t + BenchBResidual.pulse 12 30 high t

noncomputable def heldEnergy (a b : ℝ) :=
  low * BenchBResidual.overlap a b 0 12 + high * BenchBResidual.overlap a b 12 30

/-- On the experiment [0,54], including windows crossing either heater jump. -/
theorem heldIntegral {a b : ℝ} (hab : a ≤ b) :
    (∫ t in a..b, heater t) = heldEnergy a b := by
  have int (l r p : ℝ) : IntervalIntegrable (BenchBResidual.pulse l r p) volume a b := by
    apply Integrable.intervalIntegrable
    exact (integrable_indicator_iff measurableSet_Ico).mpr (integrableOn_const (by simp))
  unfold heater heldEnergy
  rw [intervalIntegral.integral_add (int _ _ _) (int _ _ _),
    BenchBResidual.pulseIntegral hab, BenchBResidual.pulseIntegral hab]

structure Saved extends BenchBResidual.Saved where
  stageH : ℝ
  stageBackground : ℝ
  referenceCooling : ℝ

noncomputable def deltaObject (left right : Saved) :=
  (right.h₀ - left.h₀) + (right.h₁ - left.h₁) + (right.h₂ - left.h₂)

structure Readout where
  qc : ℝ
  qcMinusBackground : ℝ
  net : ℝ
  q2 : ℝ
  objectResidual : ℝ
  totalResidual : ℝ

/-- Real evaluation on raw endpoint energies; lengths are in s and outputs in W. -/
noncomputable def readout (a b : ℝ) (left right : Saved) : Readout :=
  let length := b - a
  let heat := heldEnergy a b
  let bg := right.background - left.background
  let contact := right.contact - left.contact
  let obj := deltaObject left right
  let cold := right.stageH - left.stageH
  let bg2 := right.stageBackground - left.stageBackground
  let cooling := right.referenceCooling - left.referenceCooling
  ⟨contact / length, contact / length - bg / length, (heat - obj - cold) / length,
    cooling / length, (heat + bg - obj - contact) / length,
    (heat + bg + bg2 - cooling - obj - cold) / length⟩

/-- Integrated per-node equations include the object's split background, internal
link energies and contact. Summing the object cancels both internal links. -/
theorem nodalBalances {a b d₀ d₁ d₂ cold link₀₁ link₁₂ bg₀ bg₁ bg₂ contact bgStage cooling : ℝ}
    (ordered : a ≤ b)
    (first : d₀ = (∫ t in a..b, heater t) + bg₀ - link₀₁)
    (middle : d₁ = link₀₁ + bg₁ - link₁₂)
    (last : d₂ = link₁₂ + bg₂ - contact)
    (stage : cold = contact + bgStage - cooling) :
    WindowBalance.ObjectBalance (heldEnergy a b) (bg₀ + bg₁ + bg₂) contact (d₀ + d₁ + d₂) ∧
    WindowBalance.StageBalance contact bgStage cooling cold := by
  constructor
  · unfold WindowBalance.ObjectBalance
    rw [first, middle, last, heldIntegral ordered]
    ring
  · exact stage

/-- Under the two balances, the energy-ledger readout returns the four physical
averages and both residuals vanish. Combined energy cancels the contact. -/
theorem exactReadouts {a b : ℝ} (left right : Saved)
    (object : WindowBalance.ObjectBalance (heldEnergy a b) (right.background - left.background)
      (right.contact - left.contact) (deltaObject left right))
    (stage : WindowBalance.StageBalance (right.contact - left.contact)
      (right.stageBackground - left.stageBackground) (right.referenceCooling - left.referenceCooling)
      (right.stageH - left.stageH)) :
    readout a b left right =
      ⟨(right.contact - left.contact) / (b-a),
        ((right.contact - left.contact) - (right.background - left.background)) / (b-a),
        ((right.referenceCooling - left.referenceCooling) - (right.background - left.background) -
          (right.stageBackground - left.stageBackground)) / (b-a),
        (right.referenceCooling - left.referenceCooling) / (b-a), 0, 0⟩ := by
  have combined := WindowBalance.combinedEnergy object stage
  unfold WindowBalance.ObjectBalance at object
  unfold readout
  dsimp only
  congr 1
  · ring
  · rw [combined]
  · have zero : heldEnergy a b + (right.background - left.background) - deltaObject left right -
        (right.contact - left.contact) = 0 := by linarith
    rw [zero, zero_div]
  · have zero : heldEnergy a b + (right.background - left.background) +
        (right.stageBackground - left.stageBackground) - (right.referenceCooling - left.referenceCooling) -
        deltaObject left right - (right.stageH - left.stageH) = 0 := by linarith
    rw [zero, zero_div]

/-- For *arbitrary* stored energies the discrepancy in the background formula
is exactly the signed total residual. On balanced data Q₂−N is the sum of backgrounds per second. -/
theorem q2_sub_net (a b : ℝ) (left right : Saved) :
    (readout a b left right).q2 - (readout a b left right).net =
      ((right.background - left.background) + (right.stageBackground - left.stageBackground)) /
        (b-a) - (readout a b left right).totalResidual := by
  unfold readout
  dsimp only
  ring

/-- Exact conversion of a specific-enthalpy residual for the linear stage law. -/
theorem constantCapacityReadout {shown specific cp : ℝ} (positive : 0 < cp) :
    |shown - specific / cp| = |cp * shown - specific| / cp := by
  calc
    _ = |(cp * shown - specific) / cp| := by
      congr 1
      field_simp [positive.ne']
    _ = _ := by rw [abs_div, abs_of_pos positive]

end CVTL.BenchCCoupled
