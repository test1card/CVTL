import Lean

/-!
Project validated journal rows for a fixed set of passport/model channel names.
Payload contains the measured timestamp and value; the per-channel validity check
in contracts.py requires strictly increasing timestamps, so keeping their relative
order also keeps the sorted series. Journal provenance/hashes are separate.
-/
namespace CVTL.ChannelProjection

structure Row (α : Type) where
  channel : String
  good : Bool
  payload : α

def series (channel : String) : List (Row α) → List α
  | [] => []
  | row :: rest =>
    if row.channel = channel ∧ row.good = true then row.payload :: series channel rest
    else series channel rest

/-- Every retained row is copied unchanged. Any number of rows for unused
    channels may be inserted, removed or replaced at arbitrary positions. -/
inductive Edit (readChannels : List String) : List (Row α) → List (Row α) → Prop
  | nil : Edit readChannels [] []
  | keep (r : Row α) : Edit readChannels xs ys → Edit readChannels (r :: xs) (r :: ys)
  | drop (r : Row α) : r.channel ∉ readChannels → Edit readChannels xs ys →
      Edit readChannels (r :: xs) ys
  | insert (r : Row α) : r.channel ∉ readChannels → Edit readChannels xs ys →
      Edit readChannels xs (r :: ys)

theorem seriesInvariant {channels : List String} {xs ys : List (Row α)}
    (edited : Edit channels xs ys) (name : String) (reads : name ∈ channels) :
    series name xs = series name ys := by
  induction edited with
  | nil => rfl
  | keep r _ ih => simp only [series]; rw [ih]
  | drop r excluded _ ih =>
    have different : r.channel ≠ name := fun eq => excluded (eq ▸ reads)
    simpa [series, different] using ih
  | insert r excluded _ ih =>
    have different : r.channel ≠ name := fun eq => excluded (eq ▸ reads)
    simpa [series, different] using ih

/-- The consumer may choose windows, priors, masks and targets using all the
    selected series jointly. Its other inputs, including seed, are fixed. -/
theorem consumerInvariant {channels : List String} {xs ys : List (Row α)}
    (edited : Edit channels xs ys)
    (consumer : ((name : {s : String // s ∈ channels}) → List α) → β) :
    consumer (fun name => series name.val xs) = consumer (fun name => series name.val ys) := by
  apply congrArg consumer
  funext name
  exact seriesInvariant edited name.val name.property

end CVTL.ChannelProjection
