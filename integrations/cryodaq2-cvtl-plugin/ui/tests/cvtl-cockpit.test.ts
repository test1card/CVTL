// @vitest-environment jsdom
import { createComponent } from 'solid-js';
import { render } from 'solid-js/web';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as controlApi from '../src/api/control';
import type { ControlResult, Measurement } from '../src/contract/types';
import { ChannelRings } from '../src/state/ring';
import * as store from '../src/state/store';
import { setConfig, setLatest } from '../src/state/store';
import { CvtlCockpitTile } from '../src/tiles/cvtl/CvtlCockpitTile';
import {
  DEFAULT_CVTL_DRAFT,
  buildDynamicCurveFromRings,
  isT1MismatchWarning,
  maxEnvelopePowerW,
  parseColdConfirmPoints,
  readCvtlSnapshot,
  validateAndBuildArmConfig,
} from '../src/tiles/cvtl/model';

function mkMeas(channel: string, value: number, utcUs = 10_000_000): Measurement {
  return {
    producer_id: 'cvtl-1',
    epoch: 'e1',
    sequence: 1,
    monotonic_ns: utcUs * 1000,
    utc_us: utcUs,
    aperture_start_ns: utcUs * 1000,
    aperture_end_ns: utcUs * 1000 + 1,
    instrument_id: 'CVTL_1',
    channel,
    value,
    unit: 'W',
    quality: 'good',
    clock_mode: 'real_utc',
  };
}

describe('cvtl cockpit model', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    setLatest({});
    setConfig({});
    document.body.innerHTML = '';
  });

  it('sorts cold confirmation points strictly descending (no upward reversal) and filters bounds', () => {
    expect(parseColdConfirmPoints(false, '5.2, 1.5, 0', 22)).toEqual([]);
    expect(parseColdConfirmPoints(true, '0, 5.2, 1.5, 5.2, 99, -1', 22)).toEqual([5.2, 1.5, 0]);
    expect(parseColdConfirmPoints(true, '5.2, 1.5 ', 22)).toEqual([5.2, 1.5]);
    expect(parseColdConfirmPoints(true, '  , ;  ', 22)).toEqual([]);
  });

  it('validates arm payload and rejects invalid power or mass', () => {
    const ok = validateAndBuildArmConfig(DEFAULT_CVTL_DRAFT, 'grant-42');
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.payload.command).toBe('arm');
      expect(ok.payload.grant_id).toBe('grant-42');
      expect(ok.payload.cold_confirm_points_w).toEqual([]);
      expect(ok.payload.body_heat_w).toBe(0);
      expect(ok.payload.min_heat_capacity_j_per_k).toBe(0);
      expect(ok.payload.t_engage_k).toBe(0);
    }

    const bad = validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, pMaxW: '80' }, 'grant-42');
    expect(bad.ok).toBe(false);
  });

  it('serializes and validates optional body_heat_w in [0, 44] W', () => {
    const valid = validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, bodyHeatW: '3.5' }, 'grant-42');
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.payload.body_heat_w).toBeCloseTo(3.5, 6);
    }

    const withComma = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, bodyHeatW: '2,25' },
      'grant-42',
    );
    expect(withComma.ok).toBe(true);
    if (withComma.ok) {
      expect(withComma.payload.body_heat_w).toBeCloseTo(2.25, 6);
    }

    const blank = validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, bodyHeatW: '  ' }, 'grant-42');
    expect(blank.ok).toBe(true);
    if (blank.ok) {
      expect(blank.payload.body_heat_w).toBe(0);
    }

    expect(
      validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, bodyHeatW: '-0.1' }, 'grant-42').ok,
    ).toBe(false);
    expect(
      validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, bodyHeatW: '44.5' }, 'grant-42').ok,
    ).toBe(false);
    expect(
      validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, bodyHeatW: 'abc' }, 'grant-42').ok,
    ).toBe(false);
  });

  it('serializes and validates optional cold-end min_heat_capacity_j_per_k floor', () => {
    const withFloor = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, minHeatCapacityJK: '250' },
      'grant-42',
    );
    expect(withFloor.ok).toBe(true);
    if (withFloor.ok) {
      expect(withFloor.payload.min_heat_capacity_j_per_k).toBe(250);
    }

    const withComma = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, minHeatCapacityJK: '250,5' },
      'grant-42',
    );
    expect(withComma.ok).toBe(true);
    if (withComma.ok) {
      expect(withComma.payload.min_heat_capacity_j_per_k).toBeCloseTo(250.5, 6);
    }

    const withBlankFloor = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, minHeatCapacityJK: '   ' },
      'grant-42',
    );
    expect(withBlankFloor.ok).toBe(true);
    if (withBlankFloor.ok) {
      expect(withBlankFloor.payload.min_heat_capacity_j_per_k).toBe(0);
    }

    expect(
      validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, minHeatCapacityJK: '-5' }, 'grant-42').ok,
    ).toBe(false);
    expect(
      validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, minHeatCapacityJK: '100000' }, 'grant-42')
        .ok,
    ).toBe(false);
    expect(
      validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, minHeatCapacityJK: 'abc' }, 'grant-42').ok,
    ).toBe(false);
  });

  it('reads live CVTL telemetry and pairs T2 with q_c - B_obj from rings', () => {
    const latest: Record<string, Measurement> = {
      'CVTL_1/cvtl_state': mkMeas('cvtl_state', 2),
      'CVTL_1/cvtl_t_body_k': mkMeas('cvtl_t_body_k', 18.5),
      'CVTL_1/cvtl_qc_minus_b_60s_w': mkMeas('cvtl_qc_minus_b_60s_w', 7.42),
      'CVTL_1/cvtl_tf_check_asym_mk': mkMeas('cvtl_tf_check_asym_mk', 12.3),
      'CVTL_1/cvtl_cal_delta_mw': mkMeas('cvtl_cal_delta_mw', -18.5),
      'LS218_1/T2': mkMeas('T2', 11.2),
      'KEITHLEY_1/smua_P': mkMeas('smua_P', 4.0),
      'KEITHLEY_1/smub_P': mkMeas('smub_P', 2.0),
    };
    const snap = readCvtlSnapshot(latest);
    expect(snap.state.code).toBe(2);
    expect(snap.pMeasTotalW).toBeCloseTo(6.0, 6);
    expect(snap.calDeltaMw).toBeCloseTo(-18.5, 6);

    const rings = new ChannelRings();
    rings.push('LS218_1/T2', 10_000_000, 20.0);
    rings.push('LS218_1/T2', 20_000_000, 11.2);
    rings.push('CVTL_1/cvtl_qc_minus_b_60s_w', 10_500_000, 16.0);
    rings.push('CVTL_1/cvtl_qc_minus_b_60s_w', 20_500_000, 5.2);
    const curve = buildDynamicCurveFromRings(rings);
    expect(curve).toEqual([
      { t2K: 20.0, qcW: 16.0 },
      { t2K: 11.2, qcW: 5.2 },
    ]);
  });

  it('reads bare cryodaq-core channel keys directly', () => {
    const latest: Record<string, Measurement> = {
      cvtl_state: mkMeas('cvtl_state', 1),
      cvtl_t_body_k: mkMeas('cvtl_t_body_k', 294.5),
      cvtl_qc_minus_b_60s_w: mkMeas('cvtl_qc_minus_b_60s_w', 3.21),
      T2: mkMeas('T2', 9.4),
      smua_P: mkMeas('smua_P', 2.0),
      smub_P: mkMeas('smub_P', 1.0),
    };
    const snap = readCvtlSnapshot(latest);
    expect(snap.state.code).toBe(1);
    expect(snap.tBodyK).toBeCloseTo(294.5, 6);
    expect(snap.t2K).toBeCloseTo(9.4, 6);
    expect(snap.pMeasTotalW).toBeCloseTo(3.0, 6);

    const rings = new ChannelRings();
    rings.push('T2', 10_000_000, 14.0);
    rings.push('cvtl_qc_minus_b_60s_w', 10_100_000, 9.1);
    expect(buildDynamicCurveFromRings(rings)).toEqual([{ t2K: 14.0, qcW: 9.1 }]);
  });

  it('prefers window-mean T2 (cvtl_t2_win_mean_60s_k) over instantaneous T2 when plotting', () => {
    const latest: Record<string, Measurement> = {
      T2: mkMeas('T2', 14.0),
      cvtl_t2_win_mean_60s_k: mkMeas('cvtl_t2_win_mean_60s_k', 14.5),
      cvtl_qc_minus_b_60s_w: mkMeas('cvtl_qc_minus_b_60s_w', 9.6),
    };
    const snap = readCvtlSnapshot(latest);
    expect(snap.t2K).toBeCloseTo(14.0, 6);
    expect(snap.t2WinMean60sK).toBeCloseTo(14.5, 6);

    const rings = new ChannelRings();
    rings.push('T2', 10_000_000, 14.0);
    rings.push('cvtl_t2_win_mean_60s_k', 10_000_000, 14.5);
    rings.push('cvtl_qc_minus_b_60s_w', 10_000_000, 9.6);
    expect(buildDynamicCurveFromRings(rings)).toEqual([{ t2K: 14.5, qcW: 9.6 }]);
  });

  it('strides long dynamic curves evenly to <= 240 points preserving first and last samples', () => {
    const rings = new ChannelRings();
    const total = 1200; // 4 minutes at 5 Hz (previously truncated to last 48 s!)
    for (let i = 0; i < total; i += 1) {
      const ts = 10_000_000 + i * 200_000;
      const t2 = 25.0 - (20.0 * i) / (total - 1);
      const qc = 22.0 - (22.0 * i) / (total - 1);
      rings.push('cvtl_t2_win_mean_60s_k', ts, t2);
      rings.push('cvtl_qc_minus_b_60s_w', ts, qc);
    }
    const curve = buildDynamicCurveFromRings(rings);
    expect(curve).toHaveLength(240);
    expect(curve[0]!.t2K).toBeCloseTo(25.0, 6);
    expect(curve[0]!.qcW).toBeCloseTo(22.0, 6);
    expect(curve[curve.length - 1]!.t2K).toBeCloseTo(5.0, 6);
    expect(curve[curve.length - 1]!.qcW).toBeCloseTo(0.0, 6);
    // Strictly monotone descending along the whole trajectory (no gaps or reversals)
    for (let i = 1; i < curve.length; i += 1) {
      expect(curve[i]!.t2K).toBeLessThan(curve[i - 1]!.t2K);
    }
  });

  it('displays T1 mismatch warning badge in CvtlCockpitTile iff |cvtl_cal_t1_mismatch_k| > 2.0 K', () => {
    expect(isT1MismatchWarning(null)).toBe(false);
    expect(isT1MismatchWarning(2.0)).toBe(false);
    expect(isT1MismatchWarning(-1.5)).toBe(false);
    expect(isT1MismatchWarning(2.1)).toBe(true);
    expect(isT1MismatchWarning(-6.1)).toBe(true);

    const host = document.createElement('div');
    document.body.append(host);
    const dispose = render(
      () =>
        createComponent(CvtlCockpitTile, {
          instance: { k: 'cvtl', x: 0, y: 0, w: 12, h: 12 },
          config: {},
        }),
      host,
    );
    try {
      // |ΔT1| <= 2.0 K -> numeric readout shown, warning badge absent
      setLatest({
        cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -12.0),
        cvtl_cal_t1_mismatch_k: mkMeas('cvtl_cal_t1_mismatch_k', 1.8),
      });
      expect(host.querySelector('[data-testid="cvtl-t1-mismatch-value"]')?.textContent).toContain(
        'ΔT1 (дин − полка):',
      );
      expect(host.querySelector('[data-testid="cvtl-t1-mismatch-warning"]')).toBeNull();

      // Exact boundary 2.0 K -> warning still absent
      setLatest({
        cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -12.0),
        cvtl_cal_t1_mismatch_k: mkMeas('cvtl_cal_t1_mismatch_k', 2.0),
      });
      expect(host.querySelector('[data-testid="cvtl-t1-mismatch-warning"]')).toBeNull();

      // |ΔT1| > 2.0 K (positive or negative) -> amber warning badge rendered!
      setLatest({
        cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -45.0),
        cvtl_cal_t1_mismatch_k: mkMeas('cvtl_cal_t1_mismatch_k', 6.1),
      });
      const badge = host.querySelector('[data-testid="cvtl-t1-mismatch-warning"]');
      expect(badge).not.toBeNull();
      expect(badge?.textContent).toContain('⚠ ΔT1 > 2 K — возможен сдвиг фона B_obj');

      setLatest({
        cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -45.0),
        'CVTL_1/cvtl_cal_t1_mismatch_k': mkMeas('cvtl_cal_t1_mismatch_k', -3.4),
      });
      expect(host.querySelector('[data-testid="cvtl-t1-mismatch-warning"]')).not.toBeNull();
    } finally {
      dispose();
    }
  });

  it('checks all 3 Stop responses (including config save) and states operator OFF responsibility', async () => {
    const mkResult = (outcome: ControlResult['outcome'], code: string): ControlResult => ({
      schema_version: 1,
      rid: `rid-${code}`,
      outcome,
      code,
      generation: 1,
      utc_us: 10_000_000,
      evidence: {
        audit_recorded: true,
        dispatched: true,
        readback_verified: outcome === 'applied',
      },
    });

    vi.spyOn(store, 'refreshSnapshot').mockResolvedValue();
    const sendSpy = vi
      .spyOn(controlApi, 'send')
      // First click: takeover ok, stop ok, 3rd response (config stop) FAILS -> must show fault!
      .mockResolvedValueOnce(mkResult('applied', 'takeover_ok'))
      .mockResolvedValueOnce(mkResult('applied', 'stop_ok'))
      .mockResolvedValueOnce(mkResult('denied', 'config_save_denied'))
      // Second click: all 3 succeed -> no fault, explicit operator OFF responsibility text!
      .mockResolvedValueOnce(mkResult('applied', 'takeover_ok'))
      .mockResolvedValueOnce(mkResult('applied', 'stop_ok'))
      .mockResolvedValueOnce(mkResult('applied', 'config_ok'));

    const host = document.createElement('div');
    document.body.append(host);
    const dispose = render(
      () =>
        createComponent(CvtlCockpitTile, {
          instance: { k: 'cvtl', x: 0, y: 0, w: 12, h: 12 },
          config: {},
        }),
      host,
    );
    try {
      const stopBtn = host.querySelector('[data-testid="cvtl-stop-btn"]') as HTMLButtonElement;
      expect(stopBtn).not.toBeNull();

      // Case 1: 3rd response (configure stop) fails -> UI MUST mark outcome as fault
      stopBtn.click();
      await vi.waitFor(() => {
        expect(host.querySelector('.cvtl-outcome')?.textContent).toContain('config_save_denied');
      });
      const outcome1 = host.querySelector('.cvtl-outcome');
      expect(outcome1?.classList.contains('is-fault')).toBe(true);
      expect(outcome1?.textContent).toContain('проверяет оператор');

      // Case 2: All 3 responses succeed -> UI clears fault and states operator OFF responsibility
      stopBtn.click();
      await vi.waitFor(() => {
        expect(host.querySelector('.cvtl-outcome')?.textContent).toContain('config_ok');
      });
      const outcome2 = host.querySelector('.cvtl-outcome');
      expect(outcome2?.classList.contains('is-fault')).toBe(false);
      expect(outcome2?.textContent).toContain('проверяет оператор');
      expect(sendSpy).toHaveBeenCalledTimes(6);
    } finally {
      dispose();
    }
  });

  it('supports 44/22 and 50/25 Ohm fixture profiles with safe 0.9 envelope caps and round-trips ColdConfirm/masses', () => {
    expect(maxEnvelopePowerW('legacy_44_22')).toBe(44);
    expect(maxEnvelopePowerW('new_50_25')).toBeCloseTo(38.88, 6);

    const legacyOk = validateAndBuildArmConfig(
      {
        ...DEFAULT_CVTL_DRAFT,
        fixtureProfile: 'legacy_44_22',
        pMaxW: '44',
        bodyHeatW: '44',
        enableColdConfirm: true,
        coldConfirmCsv: '5.2, 1.5, 0',
        coldQFinishW: '5.6',
      },
      'grant-legacy',
    );
    expect(legacyOk.ok).toBe(true);
    if (legacyOk.ok) {
      expect(legacyOk.payload.r_branch_a_ohm).toBe(44);
      expect(legacyOk.payload.r_branch_b_ohm).toBe(22);
      expect(legacyOk.payload.cold_q_finish_w).toBeCloseTo(5.6, 6);
      expect(legacyOk.payload.require_t1_confirmation).toBe(true);
      expect(legacyOk.payload.fixture_masses).toEqual({
        cu_hot_kg: 0.117859,
        cu_mid_kg: 0.704568,
        cu_tail_kg: 0.152085,
        ss304_fasteners_kg: 0.02,
      });
    }

    const new50Ok = validateAndBuildArmConfig(
      {
        ...DEFAULT_CVTL_DRAFT,
        fixtureProfile: 'new_50_25',
        pMaxW: '38.88',
        bodyHeatW: '38.88',
      },
      'grant-50',
    );
    expect(new50Ok.ok).toBe(true);
    if (new50Ok.ok) {
      expect(new50Ok.payload.r_branch_a_ohm).toBe(50);
      expect(new50Ok.payload.r_branch_b_ohm).toBe(25);
      expect(new50Ok.payload.p_max_w).toBeCloseTo(38.88, 6);
    }

    // 50/25 Ohm must reject 39 W, 44 W, and 48 W when 0.9 margin is active
    for (const badP of ['39', '44', '48']) {
      expect(
        validateAndBuildArmConfig(
          { ...DEFAULT_CVTL_DRAFT, fixtureProfile: 'new_50_25', pMaxW: badP },
          'grant-50',
        ).ok,
      ).toBe(false);
      expect(
        validateAndBuildArmConfig(
          { ...DEFAULT_CVTL_DRAFT, fixtureProfile: 'new_50_25', bodyHeatW: badP },
          'grant-50',
        ).ok,
      ).toBe(false);
    }

    // Bottom cover installed without updating cu_tail_kg must be rejected
    expect(
      validateAndBuildArmConfig(
        { ...DEFAULT_CVTL_DRAFT, bottomCoverInstalled: true },
        'grant-cover',
      ).ok,
    ).toBe(false);
    expect(
      validateAndBuildArmConfig(
        {
          ...DEFAULT_CVTL_DRAFT,
          bottomCoverInstalled: true,
          fixtureMassCuTailKg: '0.213485',
        },
        'grant-cover',
      ).ok,
    ).toBe(true);
  });

  it('exposes worst |ΔT1| (never masked by later +1 K shelf) and T1 coverage status in CvtlCockpitTile', () => {
    const host = document.createElement('div');
    document.body.append(host);
    const dispose = render(
      () =>
        createComponent(CvtlCockpitTile, {
          instance: { k: 'cvtl', x: 0, y: 0, w: 12, h: 12 },
          config: {},
        }),
      host,
    );
    try {
      // Earlier +3.0 K shelf must keep warning visible even when latest shelf is +1.0 K
      setLatest({
        cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -12.0),
        cvtl_cal_t1_mismatch_k: mkMeas('cvtl_cal_t1_mismatch_k', 1.0),
        cvtl_cal_t1_worst_mismatch_k: mkMeas('cvtl_cal_t1_worst_mismatch_k', 3.0),
        cvtl_cal_t1_status: mkMeas('cvtl_cal_t1_status', 0),
      });
      expect(host.querySelector('[data-testid="cvtl-t1-mismatch-warning"]')).not.toBeNull();
      expect(
        host.querySelector('[data-testid="cvtl-t1-worst-mismatch-value"]')?.textContent,
      ).toContain('3.00');
      expect(host.querySelector('[data-testid="cvtl-t1-coverage-status"]')?.textContent).toContain(
        'T1 подтверждён (2 ступени)',
      );

      // Unconfirmed T1 shelf (status = 2) renders explicit warning badge
      setLatest({
        cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -5.0),
        cvtl_cal_t1_status: mkMeas('cvtl_cal_t1_status', 2),
      });
      expect(host.querySelector('[data-testid="cvtl-t1-coverage-status"]')?.textContent).toContain(
        'T1 не подтверждён',
      );
    } finally {
      dispose();
    }
  });

  it('fails closed on missing cvtl_state, missing worst ΔT1, or partial A/B power, and displays ordered/completed/skipped shelves', () => {
    // 1. Missing cvtl_state -> Unknown (NEVER Idle), missing smub_P or smua_P -> null P_total,
    //    missing cvtl_cal_t1_worst_mismatch_k -> null (NEVER latest!)
    const partialSnap = readCvtlSnapshot({
      cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -12.0),
      cvtl_cal_t1_mismatch_k: mkMeas('cvtl_cal_t1_mismatch_k', 1.0),
      cvtl_cal_t1_status: mkMeas('cvtl_cal_t1_status', 0),
      smua_P: mkMeas('smua_P', 4.0),
    });
    expect(partialSnap.state.code).toBeNull();
    expect(partialSnap.state.label).toContain('Unknown');
    expect(partialSnap.state.label).not.toContain('НЕ ВЗВЕДЁН');
    expect(partialSnap.pMeasTotalW).toBeNull();
    expect(partialSnap.calT1WorstMismatchK).toBeNull();
    expect(partialSnap.calT1MismatchWarning).toBe(false);

    const onlyBSnap = readCvtlSnapshot({
      smub_P: mkMeas('smub_P', 2.0),
    });
    expect(onlyBSnap.pMeasTotalW).toBeNull();

    // Out-of-range cvtl_state also fails closed to Unknown
    const bogusStateSnap = readCvtlSnapshot({
      cvtl_state: mkMeas('cvtl_state', 99),
    });
    expect(bogusStateSnap.state.code).toBeNull();
    expect(bogusStateSnap.state.label).toContain('Unknown');

    // 2. Render tile with missing telemetry + ordered/completed/skipped shelves
    const host = document.createElement('div');
    document.body.append(host);
    const dispose = render(
      () =>
        createComponent(CvtlCockpitTile, {
          instance: { k: 'cvtl', x: 0, y: 0, w: 12, h: 12 },
          config: {},
        }),
      host,
    );
    try {
      setLatest({
        cvtl_cal_delta_mw: mkMeas('cvtl_cal_delta_mw', -12.0),
        cvtl_cal_t1_mismatch_k: mkMeas('cvtl_cal_t1_mismatch_k', 1.0),
        cvtl_cal_t1_status: mkMeas('cvtl_cal_t1_status', 0),
        smua_P: mkMeas('smua_P', 4.0),
      });
      expect(host.querySelector('[data-testid="cvtl-state-pill"]')?.textContent).toContain(
        'Unknown',
      );
      expect(
        host.querySelector('[data-testid="cvtl-t1-worst-mismatch-value"]')?.textContent,
      ).toContain('Unknown');

      // Show ordered=3, completed=1, skipped=2 distinctly
      setConfig({
        cvtl: {
          run: {
            command: 'arm',
            cold_confirm_points_w: [5.2, 1.5, 0],
          },
        },
      } as never);
      setLatest({
        cvtl_state: mkMeas('cvtl_state', 4),
        cvtl_cal_shelves_ordered: mkMeas('cvtl_cal_shelves_ordered', 3),
        cvtl_cal_shelves_completed: mkMeas('cvtl_cal_shelves_completed', 1),
        cvtl_cal_shelves_skipped: mkMeas('cvtl_cal_shelves_skipped', 2),
      });
      expect(host.querySelector('[data-testid="cvtl-shelves-ordered"]')?.textContent).toContain(
        'Заказано полок: 3',
      );
      expect(host.querySelector('[data-testid="cvtl-shelves-ordered"]')?.textContent).toContain(
        '5.2, 1.5, 0 Вт',
      );
      expect(host.querySelector('[data-testid="cvtl-shelves-completed"]')?.textContent).toContain(
        'Пройдено: 1',
      );
      expect(host.querySelector('[data-testid="cvtl-shelves-skipped"]')?.textContent).toContain(
        'Пропущено: 2',
      );
    } finally {
      dispose();
    }
  });

  it('distinguishes Configure save from plugin Arm confirmation in onArm()', async () => {
    const mkResult = (outcome: ControlResult['outcome'], code: string): ControlResult => ({
      schema_version: 1,
      rid: `rid-${code}`,
      outcome,
      code,
      generation: 1,
      utc_us: 10_000_000,
      evidence: {
        audit_recorded: true,
        dispatched: true,
        readback_verified: outcome === 'applied',
      },
    });
    vi.spyOn(store, 'refreshSnapshot').mockResolvedValue();
    vi.spyOn(controlApi, 'send')
      .mockResolvedValueOnce({
        ...mkResult('applied', 'grant_issued'),
        payload: { grant: { grant_id: 'g-ui-1' } },
      })
      .mockResolvedValueOnce(mkResult('applied', 'configured'));

    const host = document.createElement('div');
    document.body.append(host);
    const dispose = render(
      () =>
        createComponent(CvtlCockpitTile, {
          instance: { k: 'cvtl', x: 0, y: 0, w: 12, h: 12 },
          config: {},
        }),
      host,
    );
    try {
      setLatest({ cvtl_state: mkMeas('cvtl_state', 0) });
      const armBtn = host.querySelector('[data-testid="cvtl-arm-btn"]') as HTMLButtonElement;
      armBtn.click();
      await vi.waitFor(() => {
        expect(host.querySelector('.cvtl-outcome')?.textContent).toContain('configured');
      });
      // Configure returning 'applied' while cvtl_state is still 0 must NOT claim Arm confirmed!
      expect(host.querySelector('.cvtl-outcome')?.textContent).toContain(
        'Arm ещё не подтверждён плагином',
      );
    } finally {
      dispose();
    }
  });

  it('validates and round-trips t_engage_k (0, 35, rejects negatives) in model and CvtlCockpitTile', async () => {
    // 1. Model validation: default 0.0, explicit 0, explicit 35, decimal comma, blank -> 0, negatives/non-finite rejected
    const defRes = validateAndBuildArmConfig(DEFAULT_CVTL_DRAFT, 'grant-t-engage');
    expect(defRes.ok).toBe(true);
    if (defRes.ok) {
      expect(defRes.payload.t_engage_k).toBe(0);
    }

    const zeroRes = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, tEngageK: '0' },
      'grant-t-engage',
    );
    expect(zeroRes.ok).toBe(true);
    if (zeroRes.ok) {
      expect(zeroRes.payload.t_engage_k).toBe(0);
    }

    const thirtyFiveRes = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, tEngageK: '35' },
      'grant-t-engage',
    );
    expect(thirtyFiveRes.ok).toBe(true);
    if (thirtyFiveRes.ok) {
      expect(thirtyFiveRes.payload.t_engage_k).toBe(35);
    }

    const commaRes = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, tEngageK: '35,5' },
      'grant-t-engage',
    );
    expect(commaRes.ok).toBe(true);
    if (commaRes.ok) {
      expect(commaRes.payload.t_engage_k).toBeCloseTo(35.5, 6);
    }

    const blankRes = validateAndBuildArmConfig(
      { ...DEFAULT_CVTL_DRAFT, tEngageK: '   ' },
      'grant-t-engage',
    );
    expect(blankRes.ok).toBe(true);
    if (blankRes.ok) {
      expect(blankRes.payload.t_engage_k).toBe(0);
    }

    for (const badVal of ['-0.1', '-5', '-35', 'abc', 'NaN', 'Infinity']) {
      expect(
        validateAndBuildArmConfig({ ...DEFAULT_CVTL_DRAFT, tEngageK: badVal }, 'grant-t-engage').ok,
      ).toBe(false);
    }

    // 2. UI input round-trip into arm payload
    const mkResult = (outcome: ControlResult['outcome'], code: string): ControlResult => ({
      schema_version: 1,
      rid: `rid-${code}`,
      outcome,
      code,
      generation: 1,
      utc_us: 10_000_000,
      evidence: {
        audit_recorded: true,
        dispatched: true,
        readback_verified: outcome === 'applied',
      },
    });
    vi.spyOn(store, 'refreshSnapshot').mockResolvedValue();
    const sendSpy = vi
      .spyOn(controlApi, 'send')
      .mockResolvedValueOnce({
        ...mkResult('applied', 'grant_issued'),
        payload: { grant: { grant_id: 'g-engage-35' } },
      })
      .mockResolvedValueOnce(mkResult('applied', 'configured'));

    const host = document.createElement('div');
    document.body.append(host);
    const dispose = render(
      () =>
        createComponent(CvtlCockpitTile, {
          instance: { k: 'cvtl', x: 0, y: 0, w: 12, h: 12 },
          config: {},
        }),
      host,
    );
    try {
      setLatest({ cvtl_state: mkMeas('cvtl_state', 0) });
      const input = host.querySelector('[data-testid="cvtl-t-engage-input"]') as HTMLInputElement;
      expect(input).not.toBeNull();
      expect(input.value).toBe('0.0');

      input.value = '35';
      input.dispatchEvent(new Event('input', { bubbles: true }));

      const armBtn = host.querySelector('[data-testid="cvtl-arm-btn"]') as HTMLButtonElement;
      armBtn.click();
      await vi.waitFor(() => {
        expect(sendSpy).toHaveBeenCalledTimes(2);
      });
      const cfgCall = sendSpy.mock.calls[1]![0] as {
        op: string;
        key: string;
        value: Record<string, unknown>;
      };
      expect(cfgCall.op).toBe('configure');
      expect(cfgCall.key).toBe('run');
      expect(cfgCall.value.t_engage_k).toBe(35);
    } finally {
      dispose();
    }
  });
});
