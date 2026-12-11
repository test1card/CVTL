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
export type CvtlFixtureProfile = 'legacy_44_22' | 'new_50_25';
export type CvtlT1CoverageStatus = 'none' | 'confirmed' | 'partial' | 'unconfirmed';

export function fixtureResistancesForProfile(profile: CvtlFixtureProfile): {
  rAOhm: number;
  rBOhm: number;
} {
  return profile === 'new_50_25' ? { rAOhm: 50, rBOhm: 25 } : { rAOhm: 44, rBOhm: 22 };
}

/**
 * Maximum total A+B power (W) inside Keithley 2604B continuous DC envelope
 * at equal cartridge current with k_v = k_i = 0.9 safety margin:
 * - legacy 44/22 Ohm: 44.18 W -> UI cap 44 W
 * - new 50/25 Ohm (2:1): 75 * (36/50)^2 = 38.88 W (vs 48 W raw at 40 V / 1 A)
 */
export function maxEnvelopePowerW(profile: CvtlFixtureProfile): number {
  return profile === 'new_50_25' ? 38.88 : 44;
}

export interface CvtlStateMeta {
  code: number | null;
  label: string;
  tone: 'muted' | 'caution' | 'ok' | 'fault';
}

export const CVTL_UNKNOWN_STATE: CvtlStateMeta = {
  code: null,
  label: 'НЕИЗВЕСТНО · Unknown',
  tone: 'fault',
};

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
  fixtureProfile: CvtlFixtureProfile;
  bodyMaterial: CvtlMaterial;
  bodyMassKg: string;
  bodyHeatW: string;
  minHeatCapacityJK: string;
  bridgeKind: CvtlBridgeKind;
  bridgeG: string;
  pMaxW: string;
  tEngageK: string;
  triggerDropK: string;
  triggerSlopeKMin: string;
  enableColdConfirm: boolean;
  coldConfirmCsv: string;
  coldQFinishW: string;
  requireT1Confirmation: boolean;
  enableFixtureComp: boolean;
  fixtureMassCuHotKg: string;
  fixtureMassCuMidKg: string;
  fixtureMassCuTailKg: string;
  fixtureMassSsFastenersKg: string;
  bottomCoverInstalled: boolean;
}

export const DEFAULT_CVTL_DRAFT: CvtlArmDraft = {
  fixtureProfile: 'legacy_44_22',
  bodyMaterial: 'copper_ofhc',
  bodyMassKg: '1.5',
  bodyHeatW: '0',
  minHeatCapacityJK: '0',
  bridgeKind: 'constant',
  bridgeG: '2.0',
  pMaxW: '22.0',
  tEngageK: '0.0',
  triggerDropK: '1.0',
  triggerSlopeKMin: '0.15',
  enableColdConfirm: false,
  coldConfirmCsv: '5.2, 1.5, 0',
  coldQFinishW: '0.25',
  requireT1Confirmation: true,
  enableFixtureComp: false,
  fixtureMassCuHotKg: '0.117859',
  fixtureMassCuMidKg: '0.704568',
  fixtureMassCuTailKg: '0.152085',
  fixtureMassSsFastenersKg: '0.020',
  bottomCoverInstalled: false,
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
  calT1WorstMismatchK: number | null;
  calT1CoverageStatus: CvtlT1CoverageStatus;
  calT1MismatchWarning: boolean;
  calShelvesOrdered: number | null;
  calShelvesCompleted: number | null;
  calShelvesSkipped: number | null;
  orderedShelvesW: number[] | null;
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
  if (code === null || !Number.isFinite(code)) return CVTL_UNKNOWN_STATE;
  const idx = Math.round(code);
  if (idx < 0 || idx >= CVTL_STATE_META.length) return CVTL_UNKNOWN_STATE;
  return CVTL_STATE_META[idx]!;
}

function readOrderedShelvesFromConfig(coreConfig: unknown): number[] | null {
  if (!coreConfig || typeof coreConfig !== 'object') return null;
  const cvtl = (coreConfig as Record<string, unknown>).cvtl;
  if (!cvtl || typeof cvtl !== 'object') return null;
  const run = (cvtl as Record<string, unknown>).run;
  if (!run || typeof run !== 'object') return null;
  const runObj = run as Record<string, unknown>;
  if (runObj.command !== 'arm') return null;
  const pts = runObj.cold_confirm_points_w;
  if (!Array.isArray(pts)) return null;
  return pts.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
}

export function readCvtlSnapshot(
  latest: Record<string, Measurement>,
  coreConfig?: unknown,
): CvtlLiveSnapshot {
  const stateCode = readNum(latest, 'cvtl_state', 'CVTL_1/cvtl_state');
  const pA = readNum(latest, 'smua_P', 'KEITHLEY_1/smua_P');
  const pB = readNum(latest, 'smub_P', 'KEITHLEY_1/smub_P');
  // Fail-closed: both branches must be present & good; never display one branch as A+B sum.
  const pMeasTotalW = pA !== null && pB !== null ? pA + pB : null;
  const calDeltaMw = readNum(latest, 'cvtl_cal_delta_mw', 'CVTL_1/cvtl_cal_delta_mw');
  const calT1MismatchK = readNum(
    latest,
    'cvtl_cal_t1_mismatch_k',
    'CVTL_1/cvtl_cal_t1_mismatch_k',
  );
  // Fail-closed: never substitute latest mismatch when worst mismatch is missing.
  const calT1WorstMismatchK = readNum(
    latest,
    'cvtl_cal_t1_worst_mismatch_k',
    'CVTL_1/cvtl_cal_t1_worst_mismatch_k',
  );
  const calT1StatusCode = readNum(latest, 'cvtl_cal_t1_status', 'CVTL_1/cvtl_cal_t1_status');
  const calT1CoverageStatus: CvtlT1CoverageStatus =
    calT1StatusCode !== null
      ? Math.round(calT1StatusCode) === 0
        ? 'confirmed'
        : Math.round(calT1StatusCode) === 1
          ? 'partial'
          : 'unconfirmed'
      : calDeltaMw !== null && calT1MismatchK === null
        ? 'unconfirmed'
        : 'none';
  const orderedShelvesW = readOrderedShelvesFromConfig(coreConfig);
  const calShelvesOrderedRaw = readNum(
    latest,
    'cvtl_cal_shelves_ordered',
    'CVTL_1/cvtl_cal_shelves_ordered',
  );
  const calShelvesOrdered =
    calShelvesOrderedRaw !== null
      ? Math.max(0, Math.round(calShelvesOrderedRaw))
      : orderedShelvesW !== null
        ? orderedShelvesW.length
        : null;
  const calShelvesCompletedRaw = readNum(
    latest,
    'cvtl_cal_shelves_completed',
    'CVTL_1/cvtl_cal_shelves_completed',
  );
  const calShelvesCompleted =
    calShelvesCompletedRaw !== null ? Math.max(0, Math.round(calShelvesCompletedRaw)) : null;
  const calShelvesSkippedRaw = readNum(
    latest,
    'cvtl_cal_shelves_skipped',
    'CVTL_1/cvtl_cal_shelves_skipped',
  );
  const calShelvesSkipped =
    calShelvesSkippedRaw !== null ? Math.max(0, Math.round(calShelvesSkippedRaw)) : null;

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
    calDeltaMw,
    calT1MismatchK,
    calT1WorstMismatchK,
    calT1CoverageStatus,
    calT1MismatchWarning:
      isT1MismatchWarning(calT1WorstMismatchK) || isT1MismatchWarning(calT1MismatchK),
    calShelvesOrdered,
    calShelvesCompleted,
    calShelvesSkipped,
    orderedShelvesW,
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
  const profile = draft.fixtureProfile;
  if (profile !== 'legacy_44_22' && profile !== 'new_50_25') {
    return {
      ok: false,
      error: 'неподдерживаемый профиль оснастки (ожидается legacy_44_22 или new_50_25)',
    };
  }
  const { rAOhm, rBOhm } = fixtureResistancesForProfile(profile);
  const maxEnvW = maxEnvelopePowerW(profile);

  const parseNum = (raw: string | undefined, fallback?: number): number => {
    const cleaned = (raw ?? '').trim().replace(',', '.');
    if (cleaned === '' && fallback !== undefined) return fallback;
    return Number(cleaned);
  };

  const mass = parseNum(draft.bodyMassKg);
  const bodyHeatW = parseNum(draft.bodyHeatW, 0);
  const minHeatCapacityJK = parseNum(draft.minHeatCapacityJK, 0);
  const gVal = parseNum(draft.bridgeG);
  const pMax = parseNum(draft.pMaxW);
  const tEngageK = parseNum(draft.tEngageK, 0);
  const drop = parseNum(draft.triggerDropK);
  const slope = parseNum(draft.triggerSlopeKMin);
  const coldQFinishW = parseNum(draft.coldQFinishW, 0.25);
  const cuHotKg = parseNum(draft.fixtureMassCuHotKg, 0.117859);
  const cuMidKg = parseNum(draft.fixtureMassCuMidKg, 0.704568);
  const cuTailKg = parseNum(draft.fixtureMassCuTailKg, 0.152085);
  const ssFastenersKg = parseNum(draft.fixtureMassSsFastenersKg, 0.02);

  if (!Number.isFinite(mass) || mass <= 0 || mass > 500) {
    return { ok: false, error: 'масса виртуального тела должна быть в (0; 500] кг' };
  }
  if (!Number.isFinite(bodyHeatW) || bodyHeatW < 0 || bodyHeatW > maxEnvW) {
    return {
      ok: false,
      error: `собственное тепло вирт. тела P_body должно быть в [0; ${maxEnvW}] Вт (${rAOhm}/${rBOhm} Ом)`,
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
  if (!Number.isFinite(pMax) || pMax <= 0 || pMax > maxEnvW) {
    return {
      ok: false,
      error: `P_max должен быть в (0; ${maxEnvW}] Вт (огибающая Keithley 2604B для ${rAOhm}/${rBOhm} Ом с запасом 0.9)`,
    };
  }
  if (!Number.isFinite(tEngageK) || tEngageK < 0) {
    return {
      ok: false,
      error: 'порог старта T_engage должен быть конечным числом ≥ 0 К (0 = сразу с 300 К)',
    };
  }
  if (!Number.isFinite(drop) || drop < 0.1 || drop > 50) {
    return { ok: false, error: 'порог старта ΔT должен быть в [0.1; 50] К' };
  }
  if (!Number.isFinite(slope) || slope <= 0 || slope > 20) {
    return { ok: false, error: 'порог скорости dT/dt должен быть в (0; 20] К/мин' };
  }
  if (!Number.isFinite(coldQFinishW) || coldQFinishW < 0 || coldQFinishW > maxEnvW) {
    return {
      ok: false,
      error: `порог входа cold_q_finish_w должен быть в [0; ${maxEnvW}] Вт`,
    };
  }
  const masses = [cuHotKg, cuMidKg, cuTailKg, ssFastenersKg];
  if (
    masses.some((m) => !Number.isFinite(m) || m < 0) ||
    cuMidKg <= 0 ||
    masses.reduce((a, b) => a + b, 0) > 500
  ) {
    return {
      ok: false,
      error: 'массы насадки C1 (Cu/SS304) должны быть конечными ≥ 0 кг, причём Cu (середина) > 0',
    };
  }
  if (draft.bottomCoverInstalled && Math.abs(cuTailKg - 0.152085) < 1e-6) {
    return {
      ok: false,
      error: 'при установленной нижней крышке (~61.4 г) добавьте её взвешенную массу в Cu (хвост, кг)',
    };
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
      fixture_profile: profile,
      r_branch_a_ohm: rAOhm,
      r_branch_b_ohm: rBOhm,
      body_material: draft.bodyMaterial,
      body_mass_kg: mass,
      body_heat_w: bodyHeatW,
      min_heat_capacity_j_per_k: minHeatCapacityJK,
      bridge,
      fixture_masses: {
        cu_hot_kg: cuHotKg,
        cu_mid_kg: cuMidKg,
        cu_tail_kg: cuTailKg,
        ss304_fasteners_kg: ssFastenersKg,
      },
      p_max_w: pMax,
      t_engage_k: tEngageK,
      trigger_drop_k: drop,
      trigger_slope_k_per_min: slope,
      cold_q_finish_w: coldQFinishW,
      require_t1_confirmation: Boolean(draft.requireT1Confirmation),
      enable_fixture_compensation: draft.enableFixtureComp,
      cold_confirm_points_w: coldPoints,
    },
  };
}
