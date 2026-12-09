/**
 * Pure domain model for the CVTL Virtual Thermal Load (КВТН) cockpit tab.
 *
 * Keeps all physics/calibration calculations, channel parsing, and Arm payload
 * validation testable without DOM dependencies.
 */

import type { Measurement } from '../../contract/types';
import type { ChannelRings } from '../../state/ring';

export type CvtlMaterial = 'copper_ofhc' | 'ss304' | 'aluminum6061';
export type CvtlBridgeKind = 'constant' | 'cryogenic_contact';

export interface CvtlStateMeta {
  code: number;
  label: string;
  tone: 'muted' | 'caution' | 'ok' | 'fault';
}

export const CVTL_STATE_META: readonly CvtlStateMeta[] = [
  { code: 0, label: 'НЕ ВЗВЕДЁН', tone: 'muted' },
  { code: 1, label: 'ВЗВЕДЁН · ЖДЁТ КРИОКУЛЕР', tone: 'caution' },
  { code: 2, label: 'ИДЁТ НЕСТАЦИОНАРНЫЙ ПРОХОД', tone: 'ok' },
  { code: 3, label: 'ХОЛОДНАЯ КАЛИБРОВКА ОТКЛИКА', tone: 'caution' },
  { code: 4, label: 'ПРОХОД ЗАВЕРШЁН', tone: 'ok' },
  { code: 5, label: 'АВАРИЯ / ОСТАНОВ', tone: 'fault' },
];

/** PRIDE KDE420SA Stage-I reference curve (Q1 = 0, data/machines/kde420sa_stage1_data.csv). */
export const KDE420SA_REFERENCE: readonly { t2K: number; pW: number }[] = [
  { t2K: 4.95, pW: 0.0 },
  { t2K: 6.1, pW: 0.63 },
  { t2K: 7.14, pW: 1.31 },
  { t2K: 11.2, pW: 5.2 },
  { t2K: 16.4, pW: 12.0 },
  { t2K: 23.4, pW: 22.0 },
];

export interface CvtlArmDraft {
  bodyMaterial: CvtlMaterial;
  bodyMassKg: string;
  bodyHeatW: string;
  minHeatCapacityJK: string;
  bridgeKind: CvtlBridgeKind;
  bridgeG: string;
  pMaxW: string;
  triggerDropK: string;
  triggerSlopeKMin: string;
  enableColdConfirm: boolean;
  coldConfirmCsv: string;
  enableFixtureComp: boolean;
}

export const DEFAULT_CVTL_DRAFT: CvtlArmDraft = {
  bodyMaterial: 'copper_ofhc',
  bodyMassKg: '1.5',
  bodyHeatW: '0',
  minHeatCapacityJK: '0',
  bridgeKind: 'constant',
  bridgeG: '2.0',
  pMaxW: '22.0',
  triggerDropK: '1.0',
  triggerSlopeKMin: '0.15',
  enableColdConfirm: false,
  coldConfirmCsv: '5.2, 1.5, 0',
  enableFixtureComp: false,
};

export const CVTL_T1_MISMATCH_WARN_K = 2.0;

export interface CvtlLiveSnapshot {
  state: CvtlStateMeta;
  tBodyK: number | null;
  qBridgeW: number | null;
  pCmdW: number | null;
  pCmdAW: number | null;
  pCmdBW: number | null;
  dhDt60sW: number | null;
  qcMinusB60sW: number | null;
  qcMinusB90sW: number | null;
  t2WinMean60sK: number | null;
  t2SlopeKMin: number | null;
  tfCheckAsymMk: number | null;
  calDeltaMw: number | null;
  calT1MismatchK: number | null;
  calT1MismatchWarning: boolean;
  t2K: number | null;
  pMeasTotalW: number | null;
}

export function isT1MismatchWarning(mismatchK: number | null): boolean {
  return (
    mismatchK !== null &&
    Number.isFinite(mismatchK) &&
    Math.abs(mismatchK) > CVTL_T1_MISMATCH_WARN_K
  );
}

export interface DynamicCurvePoint {
  t2K: number;
  qcW: number;
}

function readNum(latest: Record<string, Measurement>, ...keys: string[]): number | null {
  for (const key of keys) {
    const m = latest[key];
    if (m && m.quality === 'good' && typeof m.value === 'number' && Number.isFinite(m.value)) {
      return m.value;
    }
  }
  return null;
}

export function stateMetaForCode(code: number | null): CvtlStateMeta {
  if (code === null || !Number.isFinite(code)) return CVTL_STATE_META[0]!;
  const idx = Math.max(0, Math.min(CVTL_STATE_META.length - 1, Math.round(code)));
  return CVTL_STATE_META[idx]!;
}

export function readCvtlSnapshot(latest: Record<string, Measurement>): CvtlLiveSnapshot {
  const stateCode = readNum(latest, 'cvtl_state', 'CVTL_1/cvtl_state');
  const pA = readNum(latest, 'smua_P', 'KEITHLEY_1/smua_P');
  const pB = readNum(latest, 'smub_P', 'KEITHLEY_1/smub_P');
  const pMeasTotalW =
    pA !== null && pB !== null ? pA + pB : pA !== null ? pA : pB !== null ? pB : null;
  const calT1MismatchK = readNum(
    latest,
    'cvtl_cal_t1_mismatch_k',
    'CVTL_1/cvtl_cal_t1_mismatch_k',
  );

  return {
    state: stateMetaForCode(stateCode),
    tBodyK: readNum(latest, 'cvtl_t_body_k', 'CVTL_1/cvtl_t_body_k'),
    qBridgeW: readNum(latest, 'cvtl_q_bridge_w', 'CVTL_1/cvtl_q_bridge_w'),
    pCmdW: readNum(latest, 'cvtl_p_cmd_w', 'CVTL_1/cvtl_p_cmd_w'),
    pCmdAW: readNum(latest, 'cvtl_p_cmd_a_w', 'CVTL_1/cvtl_p_cmd_a_w'),
    pCmdBW: readNum(latest, 'cvtl_p_cmd_b_w', 'CVTL_1/cvtl_p_cmd_b_w'),
    dhDt60sW: readNum(latest, 'cvtl_dh_dt_60s_w', 'CVTL_1/cvtl_dh_dt_60s_w'),
    qcMinusB60sW: readNum(latest, 'cvtl_qc_minus_b_60s_w', 'CVTL_1/cvtl_qc_minus_b_60s_w'),
    qcMinusB90sW: readNum(latest, 'cvtl_qc_minus_b_90s_w', 'CVTL_1/cvtl_qc_minus_b_90s_w'),
    t2WinMean60sK: readNum(latest, 'cvtl_t2_win_mean_60s_k', 'CVTL_1/cvtl_t2_win_mean_60s_k'),
    t2SlopeKMin: readNum(latest, 'cvtl_t2_slope_k_min', 'CVTL_1/cvtl_t2_slope_k_min'),
    tfCheckAsymMk: readNum(latest, 'cvtl_tf_check_asym_mk', 'CVTL_1/cvtl_tf_check_asym_mk'),
    calDeltaMw: readNum(latest, 'cvtl_cal_delta_mw', 'CVTL_1/cvtl_cal_delta_mw'),
    calT1MismatchK,
    calT1MismatchWarning: isT1MismatchWarning(calT1MismatchK),
    t2K: readNum(latest, 'T2', 'LS218_1/T2', 'SIM_1/T2'),
    pMeasTotalW,
  };
}

/**
 * Pair CVTL 60 s q_c - B_obj ring buffer with its matching window-mean T2
 * (falling back to instantaneous T2 only when the window-mean channel is absent).
 */
export function buildDynamicCurveFromRings(rings: ChannelRings): DynamicCurvePoint[] {
  const t2Buf =
    rings.get('cvtl_t2_win_mean_60s_k') ??
    rings.get('CVTL_1/cvtl_t2_win_mean_60s_k') ??
    rings.get('T2') ??
    rings.get('LS218_1/T2') ??
    rings.get('SIM_1/T2');
  const qcBuf = rings.get('cvtl_qc_minus_b_60s_w') ?? rings.get('CVTL_1/cvtl_qc_minus_b_60s_w');
  if (!t2Buf || !qcBuf || t2Buf.length === 0 || qcBuf.length === 0) return [];

  const t2Snap = t2Buf.snapshot();
  const qcSnap = qcBuf.snapshot();
  const points: DynamicCurvePoint[] = [];
  let j = 0;
  for (let i = 0; i < qcSnap.times.length; i += 1) {
    const qv = qcSnap.values[i]!;
    const qt = qcSnap.times[i]!;
    if (!Number.isFinite(qv)) continue;
    while (j + 1 < t2Snap.times.length && t2Snap.times[j + 1]! <= qt) {
      j += 1;
    }
    const tv = t2Snap.values[j]!;
    const tt = t2Snap.times[j]!;
    if (!Number.isFinite(tv)) continue;
    if (Math.abs(tt - qt) <= 15_000_000 && tv >= 3.0 && tv <= 35.0) {
      points.push({ t2K: tv, qcW: qv });
    }
  }
  const MAX_CURVE_POINTS = 240;
  if (points.length <= MAX_CURVE_POINTS) {
    return points;
  }
  const strided: DynamicCurvePoint[] = [];
  const lastIdx = points.length - 1;
  for (let k = 0; k < MAX_CURVE_POINTS; k += 1) {
    const idx = Math.round((k * lastIdx) / (MAX_CURVE_POINTS - 1));
    strided.push(points[idx]!);
  }
  return strided;
}

/** Parse descending cold-end confirmation points CSV (empty if disabled). */
export function parseColdConfirmPoints(enabled: boolean, rawCsv: string, pMaxW: number): number[] {
  if (!enabled) return [];
  const nums = rawCsv
    .split(/[;,\s]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => Number(s.replace(',', '.')))
    .filter((v) => Number.isFinite(v) && v >= 0 && v <= pMaxW);
  nums.sort((a, b) => b - a);
  return nums.filter((v, idx) => idx === 0 || Math.abs(v - nums[idx - 1]!) > 1e-4);
}

export function validateAndBuildArmConfig(
  draft: CvtlArmDraft,
  grantId: string,
): { ok: true; payload: Record<string, unknown>; pMaxW: number } | { ok: false; error: string } {
  const mass = Number(draft.bodyMassKg);
  const rawBodyHeat = (draft.bodyHeatW ?? '0').trim().replace(',', '.');
  const bodyHeatW = rawBodyHeat === '' ? 0 : Number(rawBodyHeat);
  const rawMinC = draft.minHeatCapacityJK.trim().replace(',', '.');
  const minHeatCapacityJK = rawMinC === '' ? 0 : Number(rawMinC);
  const gVal = Number(draft.bridgeG);
  const pMax = Number(draft.pMaxW);
  const drop = Number(draft.triggerDropK);
  const slope = Number(draft.triggerSlopeKMin);
  if (!Number.isFinite(mass) || mass <= 0 || mass > 500) {
    return { ok: false, error: 'масса виртуального тела должна быть в (0; 500] кг' };
  }
  if (!Number.isFinite(bodyHeatW) || bodyHeatW < 0 || bodyHeatW > 44) {
    return {
      ok: false,
      error: 'собственное тепло вирт. тела P_body должно быть в [0; 44] Вт',
    };
  }
  if (!Number.isFinite(minHeatCapacityJK) || minHeatCapacityJK < 0 || minHeatCapacityJK > 50_000) {
    return {
      ok: false,
      error: 'мин. C_vb на холодном крае должна быть в [0; 50000] Дж/К (0 = чистый NIST)',
    };
  }
  if (!Number.isFinite(gVal) || gVal <= 0 || gVal > 500) {
    return { ok: false, error: 'проводимость моста G должна быть в (0; 500] Вт/К' };
  }
  if (!Number.isFinite(pMax) || pMax <= 0 || pMax > 44) {
    return { ok: false, error: 'P_max должен быть в (0; 44] Вт (предел Keithley 2604B)' };
  }
  if (!Number.isFinite(drop) || drop < 0.1 || drop > 50) {
    return { ok: false, error: 'порог старта ΔT должен быть в [0.1; 50] К' };
  }
  if (!Number.isFinite(slope) || slope <= 0 || slope > 20) {
    return { ok: false, error: 'порог скорости dT/dt должен быть в (0; 20] К/мин' };
  }

  const bridge =
    draft.bridgeKind === 'constant'
      ? { kind: 'constant', conductance_w_per_k: gVal }
      : { kind: 'cryogenic_contact', g_at_20k_w_per_k: gVal, exponent: 1.8 };

  const coldPoints = parseColdConfirmPoints(draft.enableColdConfirm, draft.coldConfirmCsv, pMax);

  const armNonce =
    typeof globalThis.crypto?.randomUUID === 'function'
      ? globalThis.crypto.randomUUID()
      : `arm-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

  return {
    ok: true,
    pMaxW: pMax,
    payload: {
      command: 'arm',
      arm_nonce: armNonce,
      grant_id: grantId,
      target_source: 'keithley-1',
      body_material: draft.bodyMaterial,
      body_mass_kg: mass,
      body_heat_w: bodyHeatW,
      min_heat_capacity_j_per_k: minHeatCapacityJK,
      bridge,
      p_max_w: pMax,
      t_engage_k: 35.0,
      trigger_drop_k: drop,
      trigger_slope_k_per_min: slope,
      enable_fixture_compensation: draft.enableFixtureComp,
      cold_confirm_points_w: coldPoints,
    },
  };
}
