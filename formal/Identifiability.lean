import WindowBalance

namespace CVTL.Identifiability

open Lean.Grind CVTL.WindowBalance

variable {F : Type} [Field F]

/-- For fixed heater energy and enthalpy changes on one window, two arbitrary
background shifts generate every solution of the object and stage balances.
All quantities are energies in joules. -/
theorem solutionsIffShifts
    {heater deltaObject deltaStage objectBackground contact stageCorrection referenceCooling : F}
    (object : ObjectBalance heater objectBackground contact deltaObject)
    (stage : StageBalance contact stageCorrection referenceCooling deltaStage)
    (objectBackground' contact' stageCorrection' referenceCooling' : F) :
    (ObjectBalance heater objectBackground' contact' deltaObject ∧
      StageBalance contact' stageCorrection' referenceCooling' deltaStage) ↔
    ∃ u v : F, objectBackground' = objectBackground + u ∧ contact' = contact + u ∧
      stageCorrection' = stageCorrection + v ∧ referenceCooling' = referenceCooling + u + v := by
  unfold ObjectBalance StageBalance at *
  constructor
  · intro ⟨obj', stage'⟩
    exact ⟨objectBackground' - objectBackground, stageCorrection' - stageCorrection, by grind⟩
  · intro ⟨u, v, objShift, contactShift, stageShift, coolingShift⟩
    grind

/-- The two background energy differences uniquely recover the shifts. -/
theorem recoverShifts {objectBackground objectBackground' stageCorrection stageCorrection' u v : F}
    (object : objectBackground' = objectBackground + u)
    (stage : stageCorrection' = stageCorrection + v) :
    u = objectBackground' - objectBackground ∧ v = stageCorrection' - stageCorrection := by
  grind

end CVTL.Identifiability
