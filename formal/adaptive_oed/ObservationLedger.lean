import Mathlib.Data.List.Nodup
import Mathlib.Basic.Real.Basic

/-!
# Causal Deduplicated Observation Ledger (OED2 M5)

Formalizes the M0 `InputEvent` identity contract (`channel × conversionId`), causal ordering
(`sampleTime ≤ availableTime ≤ now`), and append-only deduplicated `Ledger`.

Key proved properties:
1. `ingestOne` and `ingestBatch` preserve `NoDup` on `EventId` (zero duplicate accounting);
2. `ingestOne` and `ingestBatch` preserve causality (`availableTime ≤ now`, zero future leakage);
3. Re-polling an already-seen `EventId` leaves the ledger — and therefore any estimator or
   Fisher information functional evaluated on it — strictly unchanged (`ingestOne_dup_eq`);
4. Attempting to ingest a future event (`now < availableTime`) leaves the ledger strictly
   unchanged (`ingestOne_future_eq`);
5. Monotonicity of accepted unique event count under causal history extension.
-/

namespace CVTL.AdaptiveOED.ObservationLedger

/-- Unique hardware conversion identity `(channel, conversionId)`. -/
structure EventId where
  channel : String
  conversionId : Nat
  deriving DecidableEq, Repr

/-- Causal measurement event parameterized by timestamp domain `τ` (e.g. `ℝ` or `ℚ`). -/
structure InputEvent (τ : Type*) where
  id : EventId
  sampleTime : τ
  availableTime : τ
  aperture : τ
  value : τ
  isGood : Bool
  deriving Repr

/-- Predicate that a single event is internally causal (`sampleTime ≤ availableTime`). -/
def InputEvent.isLocallyCausal {τ : Type*} [LinearOrder τ] (e : InputEvent τ) : Prop :=
  e.sampleTime ≤ e.availableTime

/-- Predicate that an event is causal and already available by time `now`. -/
def InputEvent.isAvailableBy {τ : Type*} [LinearOrder τ] (now : τ) (e : InputEvent τ) : Prop :=
  e.sampleTime ≤ e.availableTime ∧ e.availableTime ≤ now

/-- Predicate that a list of events has unique `EventId`s. -/
def HasUniqueIds {τ : Type*} (events : List (InputEvent τ)) : Prop :=
  (events.map (·.id)).Nodup

/-- Predicate that every event in a list is locally causal and available by `now`. -/
def IsCausalAt {τ : Type*} [LinearOrder τ] (now : τ) (events : List (InputEvent τ)) : Prop :=
  ∀ e ∈ events, e.isAvailableBy now

/-- Verified causal, deduplicated ledger at observation horizon `now`. -/
structure Ledger (τ : Type*) [LinearOrder τ] (now : τ) where
  events : List (InputEvent τ)
  nodup : HasUniqueIds events
  causal : IsCausalAt now events

/-- Advance a verified ledger's observation horizon forward in time (`now₁ ≤ now₂`). -/
def Ledger.advanceHorizon {τ : Type*} [LinearOrder τ] {now₁ now₂ : τ}
    (L : Ledger τ now₁) (h : now₁ ≤ now₂) : Ledger τ now₂ where
  events := L.events
  nodup := L.nodup
  causal := fun e he =>
    let hc := L.causal e he
    ⟨hc.1, le_trans hc.2 h⟩

section Ingest

variable {τ : Type*} [LinearOrder τ]

/-- Decidable single-event ingestion into an event list at horizon `now`.
    Accepts `ev` iff it is good, locally causal, available by `now`, and its `EventId` has
    not been seen before. -/
def ingestOne [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (ev : InputEvent τ) : List (InputEvent τ) :=
  if ev.isGood && decide (ev.sampleTime ≤ ev.availableTime) &&
     decide (ev.availableTime ≤ now) && !(events.map (·.id)).contains ev.id then
    events ++ [ev]
  else
    events

/-- Batch ingestion preserving order via left fold of `ingestOne`. -/
def ingestBatch [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (incoming : List (InputEvent τ)) : List (InputEvent τ) :=
  incoming.foldl (ingestOne now) events

/-- Helper relating `List.contains` and membership for `DecidableEq`. -/
private lemma contains_eq_true_iff_mem {α : Type*} [DecidableEq α] (l : List α) (a : α) :
    l.contains a = true ↔ a ∈ l := by
  simp

/-- Re-polling an already-seen `EventId` leaves the ledger strictly unchanged. -/
theorem ingestOne_dup_eq [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (ev : InputEvent τ) (hdup : ev.id ∈ events.map (·.id)) :
    ingestOne now events ev = events := by
  unfold ingestOne
  have hc : (events.map (·.id)).contains ev.id = true :=
    (contains_eq_true_iff_mem _ _).mpr hdup
  rw [hc]
  simp

/-- Attempting to ingest a future event (`now < ev.availableTime`) leaves the ledger
    strictly unchanged (zero future leakage). -/
theorem ingestOne_future_eq [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (ev : InputEvent τ) (hfut : now < ev.availableTime) :
    ingestOne now events ev = events := by
  unfold ingestOne
  have hnot : ¬ (ev.availableTime ≤ now) := not_le.mpr hfut
  simp [hnot]

/-- Attempting to ingest an acausal event (`ev.availableTime < ev.sampleTime`) leaves
    the ledger strictly unchanged. -/
theorem ingestOne_acausal_eq [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (ev : InputEvent τ) (hac : ev.availableTime < ev.sampleTime) :
    ingestOne now events ev = events := by
  unfold ingestOne
  have hnot : ¬ (ev.sampleTime ≤ ev.availableTime) := not_le.mpr hac
  simp [hnot]

/-- Any downstream estimator or Fisher information functional `F` evaluated on the ledger
    is strictly invariant under re-polling a duplicate `EventId`. -/
theorem info_unchanged_on_dup [DecidableLE τ] {α : Type*} (F : List (InputEvent τ) → α)
    (now : τ) (events : List (InputEvent τ)) (ev : InputEvent τ)
    (hdup : ev.id ∈ events.map (·.id)) :
    F (ingestOne now events ev) = F events := by
  rw [ingestOne_dup_eq now events ev hdup]

/-- `ingestOne` preserves uniqueness of `EventId`s (`NoDup`). -/
theorem ingestOne_nodup [DecidableLE τ] (now : τ) {events : List (InputEvent τ)}
    (hnodup : HasUniqueIds events) (ev : InputEvent τ) :
    HasUniqueIds (ingestOne now events ev) := by
  unfold ingestOne HasUniqueIds at *
  split
  · rename_i hcond
    have hnotc : (events.map (·.id)).contains ev.id = false := by
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hcond
      exact hcond.2
    have hnotmem : ev.id ∉ events.map (·.id) := by
      intro hm
      have ht := (contains_eq_true_iff_mem _ _).mpr hm
      rw [ht] at hnotc
      exact Bool.noConfusion hnotc
    rw [List.map_append, List.map_singleton, List.nodup_append]
    refine ⟨hnodup, List.nodup_singleton _, ?_⟩
    intro a ha b hb hab
    rw [List.mem_singleton] at hb
    subst hb
    subst hab
    exact hnotmem ha
  · exact hnodup

/-- `ingestBatch` preserves uniqueness of `EventId`s (`NoDup`). -/
theorem ingestBatch_nodup [DecidableLE τ] (now : τ) {events : List (InputEvent τ)}
    (hnodup : HasUniqueIds events) (incoming : List (InputEvent τ)) :
    HasUniqueIds (ingestBatch now events incoming) := by
  unfold ingestBatch
  induction incoming generalizing events with
  | nil => exact hnodup
  | cons ev rest ih =>
      exact ih (ingestOne_nodup now hnodup ev)

/-- `ingestOne` preserves causality (`sampleTime ≤ availableTime ≤ now`) for every event. -/
theorem ingestOne_causal [DecidableLE τ] (now : τ) {events : List (InputEvent τ)}
    (hcausal : IsCausalAt now events) (ev : InputEvent τ) :
    IsCausalAt now (ingestOne now events ev) := by
  unfold ingestOne IsCausalAt at *
  split
  · rename_i hcond
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
    intro e he
    rw [List.mem_append, List.mem_singleton] at he
    rcases he with he | rfl
    · exact hcausal e he
    · exact ⟨hcond.1.1.2, hcond.1.2⟩
  · exact hcausal

/-- `ingestBatch` preserves causality (`availableTime ≤ now`, zero future leakage). -/
theorem ingestBatch_causal [DecidableLE τ] (now : τ) {events : List (InputEvent τ)}
    (hcausal : IsCausalAt now events) (incoming : List (InputEvent τ)) :
    IsCausalAt now (ingestBatch now events incoming) := by
  unfold ingestBatch
  induction incoming generalizing events with
  | nil => exact hcausal
  | cons ev rest ih =>
      exact ih (ingestOne_causal now hcausal ev)

/-- Every previously accepted event remains in the ledger after `ingestOne`. -/
theorem ingestOne_subset [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (ev : InputEvent τ) :
    ∀ e ∈ events, e ∈ ingestOne now events ev := by
  unfold ingestOne
  split
  · intro e he
    exact List.mem_append_left _ he
  · intro e he
    exact he

/-- Monotonicity of accepted unique event count under single-event ingestion. -/
theorem ingestOne_length_mono [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (ev : InputEvent τ) :
    events.length ≤ (ingestOne now events ev).length := by
  unfold ingestOne
  split
  · simp
  · exact le_rfl

/-- Monotonicity of accepted unique event count under batch causal history extension. -/
theorem ingestBatch_length_mono [DecidableLE τ] (now : τ) (events : List (InputEvent τ))
    (incoming : List (InputEvent τ)) :
    events.length ≤ (ingestBatch now events incoming).length := by
  unfold ingestBatch
  induction incoming generalizing events with
  | nil => exact le_rfl
  | cons ev rest ih =>
      exact le_trans (ingestOne_length_mono now events ev) (ih (ingestOne now events ev))

/-- Verified ledger-level ingestion combining horizon advance, `NoDup`, and causality. -/
def Ledger.ingest [DecidableLE τ] {now₁ now₂ : τ} (L : Ledger τ now₁) (h : now₁ ≤ now₂)
    (incoming : List (InputEvent τ)) : Ledger τ now₂ :=
  let L' := L.advanceHorizon h
  { events := ingestBatch now₂ L'.events incoming
    nodup := ingestBatch_nodup now₂ L'.nodup incoming
    causal := ingestBatch_causal now₂ L'.causal incoming }

/-- Monotonicity of unique event count on verified `Ledger` under causal extension. -/
theorem Ledger.ingest_count_mono [DecidableLE τ] {now₁ now₂ : τ} (L : Ledger τ now₁)
    (h : now₁ ≤ now₂) (incoming : List (InputEvent τ)) :
    L.events.length ≤ (L.ingest h incoming).events.length :=
  ingestBatch_length_mono now₂ L.events incoming

/-- Re-polling a single already-seen event into a verified `Ledger` leaves its events
    strictly unchanged. -/
theorem Ledger.ingest_dup_eq [DecidableLE τ] {now₁ now₂ : τ} (L : Ledger τ now₁)
    (h : now₁ ≤ now₂) (ev : InputEvent τ) (hdup : ev.id ∈ L.events.map (·.id)) :
    (L.ingest h [ev]).events = L.events := by
  simp [Ledger.ingest, Ledger.advanceHorizon, ingestBatch, ingestOne_dup_eq now₂ L.events ev hdup]

end Ingest

end CVTL.AdaptiveOED.ObservationLedger
