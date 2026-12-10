module
prelude
public import Expected
import Anneal.MirWp.V2StepShield
import Anneal.MirWp.LeBytesBridge
import Init.Data.UInt.Lemmas

public section
namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirWp.LeBytesBridge

private def word (s : Bool) (x : BitVec 128) : Val := .scalar ⟨.i64,s,x⟩
private def byte (b : UInt8) : Val := .scalar ⟨.i8,false,BitVec.ofNat 128 b.toNat⟩
private def array (bs : List UInt8) : Val := .array (bs.map byte)
private def bytesTy := MirTy.array (.int .i8 false) 8

private theorem byte_trunc (b : UInt8) :
    truncateBits .i8 (BitVec.ofNat 128 b.toNat) = BitVec.ofNat 128 b.toNat :=
  truncateBits_ofNat_of_lt .i8 b.toBitVec.isLt

private theorem byte_array (bs : List UInt8) :
    checkValUniformV2 (fun v => checkValV2 v (.int .i8 false)) (bs.map byte) = true ∧
    byteArrayVals? (bs.map byte) = some bs := by
  induction bs with
  | nil => exact ⟨rfl,rfl⟩
  | cons b bs ih =>
    have hv := (checkValV2_int_iff (v := byte b) (w := .i8) (s := false)).mpr ⟨_,rfl,byte_trunc b⟩
    have hw : (⟨.i8,false,BitVec.ofNat 128 b.toNat⟩ : ScalarVal).wf = true := by
      unfold ScalarVal.wf
      dsimp only
      rw [byte_trunc, beq_self_eq_true]
    constructor
    · change (checkValV2 (byte b) _ && _) = true
      rw [hv, ih.1]
      rfl
    · change (if (IntWidth.beq .i8 .i8 && !false &&
          (⟨.i8,false,BitVec.ofNat 128 b.toNat⟩ : ScalarVal).wf) = true then
          match byteArrayVals? (bs.map byte) with
          | some xs => some (UInt8.ofNat (BitVec.ofNat 128 b.toNat).toNat :: xs)
          | none => none
        else none) = some (b :: bs)
      rw [hw, ih.2]
      change some (UInt8.ofNat (BitVec.ofNat 128 b.toNat).toNat :: bs) = some (b :: bs)
      rw [toNat_bvOfNat_128 (n := b.toNat) (Nat.lt_trans b.toBitVec.isLt (by decide))]
      simp

private theorem round_trip (bits : BitVec 128) (h : truncateBits .i64 bits = bits)
    (m : MemoryState) :
    let bs := encodeUInt profileV2TargetEndian 8 bits.toNat
    execCoreCallOp m (.intToNeBytes .i64 false)
      [(.int .i64 false, word false bits)] bytesTy = .ok (array bs) ∧
    checkValV2 (array bs) bytesTy = true ∧
    execCoreCallOp m (.intFromNeBytes .i64 true)
      [(bytesTy,array bs)] (.int .i64 true) = .ok (word true bits) := by
  let bs := encodeUInt profileV2TargetEndian 8 bits.toNat
  have len : bs.length = 8 := encodeUInt_length _ _ _
  have mapped : (bs.map byte).length = 8 := (list_length_map byte bs).trans len
  have hw : (⟨.i64,false,bits⟩ : ScalarVal).wf = true := by
    unfold ScalarVal.wf
    dsimp only
    rw [h, beq_self_eq_true]
  constructor
  · change execIntToBytes profileV2TargetEndian .i64 false [(.int .i64 false, word false bits)] bytesTy = _
    unfold execIntToBytes
    dsimp only [word]
    rw [hw]
    rfl
  constructor
  · change (Nat.beq (bs.map byte).length 8 && _) = true
    rw [mapped, (byte_array bs).1]
    rfl
  · change execIntFromBytes profileV2TargetEndian .i64 true [(bytesTy,array bs)] (.int .i64 true) = _
    unfold execIntFromBytes
    dsimp only [bytesTy, array]
    change (if (!Nat.beq 8 8 || !Nat.beq (bs.map byte).length 8 ||
      !MirTy.beq (.int .i64 true) (.int .i64 true)) = true then _ else _) = _
    rw [mapped, (byte_array bs).2]
    change Except.ok (word true (truncateBits .i64 (BitVec.ofNat 128
      (decodeUInt profileV2TargetEndian (encodeUInt profileV2TargetEndian 8 bits.toNat))))) = _
    rw [decodeUInt_encodeUInt]
    have hlo : bits.toNat < 2^64 := by
      rw [← h, toNat_truncateBits]
      exact Nat.mod_lt _ (by decide)
    change Except.ok (word true (truncateBits .i64 (BitVec.ofNat 128 (bits.toNat % 2^64)))) = _
    rw [Nat.mod_eq_of_lt hlo]
    have hb : BitVec.ofNat 128 bits.toNat = bits := by
      apply bitVec_eq_of_toNat_eq
      exact Nat.mod_eq_of_lt bits.isLt
    rw [hb]
    exact congrArg (fun x => Except.ok (word true x)) h

private noncomputable abbrev entry := entryProgForBody Captured.program 0

private theorem exec (bits : BitVec 128) (mem : CallerMemory)
    (h : truncateBits .i64 bits = bits) (hm : validCallerMemory mem = true) :
    execProgV2 entry 8 (Spec.input bits mem) (· = Spec.output bits mem) := by
  let v := word false bits
  let ret := word true bits
  let m := entryMemoryWithCaller mem
  let a := array (encodeUInt profileV2TargetEndian 8 bits.toNat)
  have hv : checkValV2 v (.int .i64 false) = true := checkValV2_int_iff.mpr ⟨_,rfl,h⟩
  have hr : checkValV2 ret (.int .i64 true) = true := checkValV2_int_iff.mpr ⟨_,rfl,h⟩
  obtain ⟨toBytes, ha, fromBytes⟩ := round_trip bits h m
  have valid : ValidEntryArgsV2 Captured.body_0 (Spec.input bits mem) := by
    refine ⟨hm, ?_, rfl, rfl, rfl⟩
    change (checkValV2 v (.int .i64 false) && true) = true
    rw [hv]
    rfl
  have ini := initStateV2_ok_of_admitted (p := entry) rfl (by decide) valid
  let empty := LocalSlot.immediate none
  let val := fun (x : Val) => LocalSlot.immediate (some x)
  let st := fun (b i : Nat) (l : List LocalSlot) => stateV2 (frameV2 0 b i l) mem m
  let l0 := [empty,val v,.dead,.dead]
  let l1 := [empty,val v,empty,.dead]
  let l2 := [empty,val v,empty,empty]
  let l3 := [empty,val v,empty,val v]
  let l4 := [empty,val v,val a,empty]
  let l5 := [empty,val v,val a,.dead]
  let l6 := [val ret,val v,empty,.dead]
  let l7 := [val ret,val v,.dead,.dead]
  have copyStep : evalStepV2 entry (st 0 2 l2) = .step (st 0 3 l3) := by
    apply evalStepV2_assign_local (body := Captured.body_0)
      (bb := Captured.body_0.basicBlocks[0]) (ty := .int .i64 false) (v := v)
      rfl rfl rfl rfl rfl
    exact writePlaceDestV2_immediate_ok hv rfl rfl
  have encodeStep : evalStepV2 entry (st 0 3 l3) = .step (st 1 0 l4) := by
    apply evalStepV2_coreCall_ok (body := Captured.body_0)
      (bb := Captured.body_0.basicBlocks[0]) (op := .intToNeBytes .i64 false)
      (dstTy := bytesTy) (resVal := a)
      (f := frameV2 0 0 3 l3) (callers := [])
      (typedArgs := [(.int .i64 false,v)]) (locals1 := l2)
      rfl rfl rfl rfl rfl rfl rfl rfl
    · change (match execCoreCallOp m (.intToNeBytes .i64 false)
          [(.int .i64 false, v)] bytesTy with
        | .ok x => CoreCallOutcome.ok x m | .error k => .fault k) = _
      rw [toBytes]
    · exact writePlaceDestV2_immediate_ok (locals := l2) (lid := 2) (locals' := l4) ha rfl rfl
  have decodeStep : evalStepV2 entry (st 1 1 l5) = .step (st 2 0 l6) := by
    apply evalStepV2_coreCall_ok (body := Captured.body_0)
      (bb := Captured.body_0.basicBlocks[1]) (op := .intFromNeBytes .i64 true)
      (dstTy := .int .i64 true) (resVal := ret)
      (f := frameV2 0 1 1 l5) (callers := [])
      (typedArgs := [(bytesTy,a)]) (locals1 := l1)
      rfl rfl rfl rfl rfl rfl rfl rfl
    · change (match execCoreCallOp m (.intFromNeBytes .i64 true)
          [(bytesTy,a)] (.int .i64 true) with
        | .ok x => CoreCallOutcome.ok x m | .error k => .fault k) = _
      rw [fromBytes]
    · exact writePlaceDestV2_immediate_ok (locals := l1) (lid := 0) (locals' := l6) hr rfl rfl
  have done : evalStepV2 entry (st 2 1 l7) = .done (Spec.output bits mem) := by
    exact evalStepV2_return_entry_ok (body := Captured.body_0)
      (bb := Captured.body_0.basicBlocks[2]) (retTy := .int .i64 true)
      hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
  unfold execProgV2
  rw [ini]
  exact execOutcomeStateV2_step (s := st 0 0 l0) (s' := st 0 1 l1) rfl
    (execOutcomeStateV2_step (s' := st 0 2 l2) rfl
    (execOutcomeStateV2_step copyStep (execOutcomeStateV2_step encodeStep
    (execOutcomeStateV2_step (s' := st 1 1 l5) rfl
    (execOutcomeStateV2_step decodeStep (execOutcomeStateV2_step (s' := st 2 1 l7) rfl
    (execOutcomeStateV2_done done rfl)))))))

private theorem property : Spec.preservesBits Captured.program := by
  intro bits mem h hm
  obtain ⟨hw,hb,hd,hp⟩ := spec_and_behaviorV2_of_exec_eq (exec bits mem h hm)
  exact ⟨hw,hb,hd,hp _ rfl⟩

theorem verify : Expected.claim := by
  refine ⟨rfl,rfl,rfl,rfl,rfl,by decide,?_,property⟩
  intro id body found
  cases id with
  | succ n => cases found
  | zero =>
    change some Captured.body_0 = some body at found
    cases found
    refine ⟨rfl,by decide,?_⟩
    intro q hv _
    obtain ⟨v,args,typed⟩ := checkArgsMatchV2_singleton_inv
      (t0 := .int .i64 false) hv.2.1
    obtain ⟨bits,e,h⟩ := checkValV2_int_iff.mp typed
    subst v
    have eq : q = Spec.input bits q.callerMem := by
      cases q with | mk a m => cases args; rfl
    rw [eq]
    exact (property bits q.callerMem h hv.1).1

end Proof
