import Lean

namespace CVTL.WindowBalance

open Lean.Grind

variable {F : Type} [Field F]

/-- Поток через стык за окно, Дж. Положительное направление — от объекта к ступени 2. -/
def ObjectBalance (heater objectBackground contact deltaObject : F) : Prop :=
  deltaObject = heater + objectBackground - contact

/-- Баланс ступени 2. `stageCorrection` — отличие притока от референса, Дж. -/
def StageBalance (contact stageCorrection referenceCooling deltaStage : F) : Prop :=
  deltaStage = contact + stageCorrection - referenceCooling

/-- Оконный средний поток q̄_c в ваттах при заданном фоне объекта. -/
theorem contactMean {duration heater objectBackground contact deltaObject : F}
    (_nonzeroDuration : duration ≠ 0)
    (balance : ObjectBalance heater objectBackground contact deltaObject) :
    contact / duration = (heater + objectBackground - deltaObject) / duration := by
  have energy : contact = heater + objectBackground - deltaObject := by
    unfold ObjectBalance at balance
    grind
  rw [← energy]

/-- При неизвестном фоне объекта наблюдения определяют комбинацию q̄_c − E_B/L. -/
theorem contactMinusBackground {duration heater objectBackground contact deltaObject : F}
    (_nonzeroDuration : duration ≠ 0)
    (balance : ObjectBalance heater objectBackground contact deltaObject) :
    (contact - objectBackground) / duration = (heater - deltaObject) / duration := by
  have energy : contact - objectBackground = heater - deltaObject := by
    unfold ObjectBalance at balance
    grind
  rw [energy]

/-- Сложение балансов сокращает контактную энергию. Результат в джоулях. -/
theorem combinedEnergy {heater objectBackground contact deltaObject stageCorrection
    referenceCooling deltaStage : F}
    (object : ObjectBalance heater objectBackground contact deltaObject)
    (stage : StageBalance contact stageCorrection referenceCooling deltaStage) :
    referenceCooling - objectBackground - stageCorrection = heater - deltaObject - deltaStage := by
  unfold ObjectBalance at object
  unfold StageBalance at stage
  grind

/-- При ненулевой длительности единственный средний чистый отвод N следует из энергий. -/
theorem netMeanIff {duration heater objectBackground contact deltaObject stageCorrection
    referenceCooling deltaStage netMean : F}
    (nonzeroDuration : duration ≠ 0)
    (object : ObjectBalance heater objectBackground contact deltaObject)
    (stage : StageBalance contact stageCorrection referenceCooling deltaStage) :
    (netMean * duration = referenceCooling - objectBackground - stageCorrection) ↔
      netMean = (heater - deltaObject - deltaStage) / duration := by
  rw [combinedEnergy object stage]
  constructor
  · intro h
    rw [← h, Field.div_eq_mul_inv, Semiring.mul_assoc,
      Field.mul_inv_cancel nonzeroDuration, Semiring.mul_one]
  · intro h
    rw [h, Field.div_mul_cancel nonzeroDuration]

/-- Сдвиг поправки к притоку и Q₂ на одну энергию сохраняет баланс ступени. -/
theorem stageBalanceShift {contact stageCorrection referenceCooling deltaStage : F}
    (shift : F) (stage : StageBalance contact stageCorrection referenceCooling deltaStage) :
    StageBalance contact (stageCorrection + shift) (referenceCooling + shift) deltaStage := by
  unfold StageBalance at stage ⊢
  grind

end CVTL.WindowBalance
