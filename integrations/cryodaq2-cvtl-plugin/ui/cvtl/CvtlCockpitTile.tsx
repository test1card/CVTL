/**
 * CVTL Virtual Thermal Load (КВТН) one-button cockpit tile.
 *
 * Strictly non-stationary VirtualBody cooldown control (auto-triggers when
 * cryocooler cools T2/Tf) with optional cold-end confirmation shelves (no
 * upward reversal) for dynamic-vs-stationary response calibration.
 */

import { For, Show, createMemo, createSignal } from 'solid-js';
import { outcomeIsFailure, outcomeText, send } from '../../api/control';
import { formatNumeric, MISSING, unitLabel } from '../../format/numeric';
import { config, latest, refreshSnapshot, rings } from '../../state/store';
import { replay } from '../../state/ui';
import type { TileProps } from '../types';
import {
  DEFAULT_CVTL_DRAFT,
  KDE420SA_REFERENCE,
  buildDynamicCurveFromRings,
  maxEnvelopePowerW,
  parseColdConfirmPoints,
  readCvtlSnapshot,
  validateAndBuildArmConfig,
  type CvtlArmDraft,
  type CvtlBridgeKind,
  type CvtlFixtureProfile,
  type CvtlMaterial,
} from './model';
import './cvtl.css';

const CHART_W = 520;
const CHART_H = 180;
const PAD_L = 38;
const PAD_R = 14;
const PAD_T = 12;
const PAD_B = 24;
const X_MIN = 4;
const X_MAX = 26;
const Y_MIN = 0;
const Y_MAX = 24;

function sx(tK: number): number {
  const frac = (Math.max(X_MIN, Math.min(X_MAX, tK)) - X_MIN) / (X_MAX - X_MIN);
  return PAD_L + frac * (CHART_W - PAD_L - PAD_R);
}

function sy(pW: number): number {
  const frac = (Math.max(Y_MIN, Math.min(Y_MAX, pW)) - Y_MIN) / (Y_MAX - Y_MIN);
  return CHART_H - PAD_B - frac * (CHART_H - PAD_T - PAD_B);
}

function fmt(val: number | null, unit: string): string {
  if (val === null || !Number.isFinite(val)) return MISSING;
  return `${formatNumeric(val, unit)} ${unitLabel(unit)}`;
}

export function CvtlCockpitTile(_props: TileProps) {
  const [draft, setDraft] = createSignal<CvtlArmDraft>(DEFAULT_CVTL_DRAFT);
  const [busy, setBusy] = createSignal(false);
  const [statusMsg, setStatusMsg] = createSignal('');
  const [statusFault, setStatusFault] = createSignal(false);

  const snap = createMemo(() => readCvtlSnapshot(latest(), config()));
  const dynCurve = createMemo(() => {
    latest(); // subscribe to live measurement ticks
    return buildDynamicCurveFromRings(rings);
  });

  const refPath = createMemo(() =>
    KDE420SA_REFERENCE.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.t2K).toFixed(1)},${sy(p.pW).toFixed(1)}`).join(' '),
  );

  const dynPath = createMemo(() => {
    const pts = dynCurve();
    if (pts.length < 2) return '';
    return pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.t2K).toFixed(1)},${sy(p.qcW).toFixed(1)}`)
      .join(' ');
  });

  const tfCheckWarning = createMemo(() => {
    const a = snap().tfCheckAsymMk;
    const p = snap().pMeasTotalW ?? snap().pCmdW ?? 0;
    const limitMk = 200 + 15 * Math.max(0, p);
    return a !== null && Math.abs(a) > limitMk;
  });

  const isArmedOrActive = createMemo(() => {
    const code = snap().state.code;
    return code !== null && code >= 1 && code <= 3;
  });
  const maxEnvW = createMemo(() => maxEnvelopePowerW(draft().fixtureProfile));
  const shelfThresholdWarn = createMemo(() => {
    const d = draft();
    if (!d.enableColdConfirm) return false;
    const pMax = Number(d.pMaxW.replace(',', '.'));
    const qFin = Number((d.coldQFinishW || '0.25').replace(',', '.'));
    if (!Number.isFinite(pMax) || !Number.isFinite(qFin)) return false;
    const pts = parseColdConfirmPoints(true, d.coldConfirmCsv, pMax);
    return pts.length > 0 && pts[0]! > qFin + 1e-6;
  });

  function updateField<K extends keyof CvtlArmDraft>(key: K, value: CvtlArmDraft[K]): void {
    setDraft((prev) => ({ ...prev, [key]: value }));
  }

  async function onArm(): Promise<void> {
    if (replay()) return;
    const precheck = validateAndBuildArmConfig(draft(), 'pending');
    if (!precheck.ok) {
      setStatusMsg(precheck.error);
      setStatusFault(true);
      return;
    }

    setBusy(true);
    setStatusMsg('выдача гранта…');
    setStatusFault(false);
    try {
      const grantRes = await send(
        {
          op: 'grant',
          delegate_id: 'cvtl-virtual-load',
          allowed_ops: ['set_setpoint', 'stop'],
          min_value: 0,
          max_value: precheck.pMaxW,
          ttl_ms: 12 * 3600 * 1000,
        },
        'keithley-1',
        'оператор: однокнопочное взведение КВТН',
      );
      if (outcomeIsFailure(grantRes)) {
        setStatusMsg(`grant: ${outcomeText(grantRes)}`);
        setStatusFault(true);
        return;
      }
      const payloadObj =
        grantRes.payload && typeof grantRes.payload === 'object'
          ? (grantRes.payload as Record<string, unknown>)
          : undefined;
      const nestedGrant =
        payloadObj?.grant && typeof payloadObj.grant === 'object'
          ? (payloadObj.grant as Record<string, unknown>)
          : undefined;
      const grantId =
        typeof nestedGrant?.grant_id === 'string'
          ? nestedGrant.grant_id
          : typeof payloadObj?.grant_id === 'string'
            ? payloadObj.grant_id
            : grantRes.rid;

      const built = validateAndBuildArmConfig(draft(), grantId);
      if (!built.ok) {
        setStatusMsg(built.error);
        setStatusFault(true);
        return;
      }

      const cfgRes = await send(
        { op: 'configure', key: 'run', value: built.payload },
        'cvtl',
        'оператор: взведение КВТН (ожидание пуска криокулера)',
      );
      if (outcomeIsFailure(cfgRes)) {
        setStatusMsg(`configure: ${outcomeText(cfgRes)}`);
        setStatusFault(true);
        await refreshSnapshot();
        return;
      }
      await refreshSnapshot();
      const postSnap = readCvtlSnapshot(latest(), config());
      if (postSnap.state.code === 1) {
        setStatusMsg(
          `конфиг записан (${outcomeText(cfgRes)}) · плагин подтвердил ВЗВЕДЁН (P_max ≤ ${built.pMaxW} Вт)`,
        );
        setStatusFault(false);
      } else {
        setStatusMsg(
          `конфиг записан (${outcomeText(cfgRes)}), но Arm ещё не подтверждён плагином (cvtl_state: ${postSnap.state.label})`,
        );
        setStatusFault(false);
      }
    } finally {
      setBusy(false);
    }
  }

  async function onStop(): Promise<void> {
    if (replay()) return;
    setBusy(true);
    setStatusMsg('перехват и аппаратный стоп Keithley…');
    setStatusFault(false);
    try {
      // 1. Fence agent grant immediately, 2. Send direct operator Stop to Keithley,
      // 3. Persist stop in config.cvtl.run so a restarted plugin cannot re-arm.
      const takeRes = await send(
        { op: 'takeover' },
        'authority',
        'оператор: перехват и сброс гранта КВТН',
      );
      const stopRes = await send(
        { op: 'stop' },
        'keithley-1',
        'оператор: прямой аппаратный стоп Keithley из КВТН',
      );
      const cfgRes = await send(
        { op: 'configure', key: 'run', value: { command: 'stop' } },
        'cvtl',
        'оператор: фиксация останова КВТН',
      );
      const anyFailed =
        outcomeIsFailure(takeRes) || outcomeIsFailure(stopRes) || outcomeIsFailure(cfgRes);
      // CVTL plugin only dispatches Stop and does NOT confirm physical OFF:
      // verifying physical Keithley OFF is the operator's responsibility (front panel / Keithley tile).
      setStatusMsg(
        `стоп отправлен: ${outcomeText(stopRes)} · перехват: ${outcomeText(takeRes)} · конфиг: ${outcomeText(cfgRes)} · физический OFF на Keithley проверяет оператор (передняя панель / плитка Keithley)`,
      );
      setStatusFault(anyFailed);
      await refreshSnapshot();
    } finally {
      setBusy(false);
    }
  }

  return (
    <section class="card tile" aria-label="КВТН — виртуальная тепловая нагрузка">
      <header class="card-h">
        <h2>КВТН · Нестационарный проход и калибровка отклика</h2>
        <span class="cap">VirtualBody · 4-wire SENSE_REMOTE · без реверса</span>
      </header>
      <div class="cvtl-body">
        <div class="cvtl-action-bar">
          <span class={`cvtl-pill tone-${snap().state.tone}`} data-testid="cvtl-state-pill">
            {snap().state.label}
          </span>
          <Show when={statusMsg().length > 0}>
            <span class={`cvtl-outcome ${statusFault() ? 'is-fault' : ''}`}>{statusMsg()}</span>
          </Show>
          <div class="cvtl-actions">
            <button
              type="button"
              class="cvtl-btn primary"
              data-testid="cvtl-arm-btn"
              disabled={busy() || replay() || isArmedOrActive()}
              onClick={() => void onArm()}
            >
              Взвести КВТН
            </button>
            <button
              type="button"
              class="cvtl-btn danger"
              data-testid="cvtl-stop-btn"
              disabled={busy() || replay()}
              onClick={() => void onStop()}
            >
              Стоп / Перехват
            </button>
          </div>
        </div>

        <div class="cvtl-chart-wrap">
          <div class="cvtl-chart-head">
            <span class="cvtl-chart-title">
              Холодопроизводительность q_c − B_об (Вт) vs T₂ (К)
            </span>
            <div class="cvtl-chart-legend">
              <span>--- KDE420SA Этап I</span>
              <span>— Нестационар КВТН</span>
              <Show when={snap().calDeltaMw !== null}>
                <span>Δq_отклика: {fmt(snap().calDeltaMw, 'мВт')}</span>
              </Show>
              <Show when={snap().calT1MismatchK !== null}>
                <span data-testid="cvtl-t1-mismatch-value">
                  ΔT1 (дин − полка): {fmt(snap().calT1MismatchK, 'K')}
                </span>
              </Show>
              <Show
                when={
                  snap().calT1WorstMismatchK !== null ||
                  snap().calT1MismatchK !== null ||
                  snap().calDeltaMw !== null
                }
              >
                <span data-testid="cvtl-t1-worst-mismatch-value">
                  ΔT1 (худш.):{' '}
                  {snap().calT1WorstMismatchK !== null
                    ? fmt(snap().calT1WorstMismatchK, 'K')
                    : 'Unknown'}
                </span>
              </Show>
              <Show when={snap().calT1CoverageStatus === 'confirmed'}>
                <span class="cvtl-pill tone-ok" data-testid="cvtl-t1-coverage-status" role="status">
                  T1 подтверждён (2 ступени)
                </span>
              </Show>
              <Show when={snap().calT1CoverageStatus === 'partial'}>
                <span
                  class="cvtl-pill tone-caution"
                  data-testid="cvtl-t1-coverage-status"
                  role="status"
                >
                  T1 полка подтверждена · нет дин. покрытия T1
                </span>
              </Show>
              <Show when={snap().calT1CoverageStatus === 'unconfirmed'}>
                <span
                  class="cvtl-pill tone-caution"
                  data-testid="cvtl-t1-coverage-status"
                  role="status"
                >
                  ⚠ T1 не подтверждён (одноступенчатая полка)
                </span>
              </Show>
              <Show when={snap().calT1MismatchWarning}>
                <span
                  class="cvtl-pill tone-caution"
                  data-testid="cvtl-t1-mismatch-warning"
                  role="status"
                >
                  ⚠ ΔT1 &gt; 2 K — возможен сдвиг фона B_obj
                </span>
              </Show>
            </div>
          </div>
          <svg
            class="cvtl-svg"
            viewBox={`0 0 ${CHART_W} ${CHART_H}`}
            role="img"
            aria-label="Кривая q_c - B_об от T2"
          >
            <For each={[0, 6, 12, 18, 24]}>
              {(yVal) => (
                <g>
                  <line
                    x1={PAD_L}
                    x2={CHART_W - PAD_R}
                    y1={sy(yVal)}
                    y2={sy(yVal)}
                    stroke="var(--border-subtle)"
                    stroke-width="1"
                  />
                  <text
                    x={PAD_L - 6}
                    y={sy(yVal) + 3}
                    text-anchor="end"
                    fill="var(--fg-muted)"
                    font-size="9"
                  >
                    {yVal}
                  </text>
                </g>
              )}
            </For>
            <For each={[5, 10, 15, 20, 25]}>
              {(xVal) => (
                <g>
                  <line
                    x1={sx(xVal)}
                    x2={sx(xVal)}
                    y1={PAD_T}
                    y2={CHART_H - PAD_B}
                    stroke="var(--border-subtle)"
                    stroke-width="1"
                  />
                  <text
                    x={sx(xVal)}
                    y={CHART_H - 8}
                    text-anchor="middle"
                    fill="var(--fg-muted)"
                    font-size="9"
                  >
                    {xVal} K
                  </text>
                </g>
              )}
            </For>

            <path
              d={refPath()}
              fill="none"
              stroke="var(--fg-muted)"
              stroke-width="1.4"
              stroke-dasharray="4 3"
            />
            <Show when={dynPath().length > 0}>
              <path d={dynPath()} fill="none" stroke="var(--accent)" stroke-width="2" />
            </Show>
            <Show when={(snap().t2WinMean60sK ?? snap().t2K) !== null && snap().qcMinusB60sW !== null}>
              <circle
                cx={sx((snap().t2WinMean60sK ?? snap().t2K)!)}
                cy={sy(snap().qcMinusB60sW!)}
                r="4"
                fill="var(--status-ok)"
                stroke="var(--surface)"
                stroke-width="1.5"
              />
            </Show>
          </svg>
        </div>

        <div class="cvtl-grid">
          <div class="cvtl-m">
            <span class="k">T₂ (фланец 2-й ст.)</span>
            <span class="v">{fmt(snap().t2K, 'K')}</span>
          </div>
          <div class="cvtl-m">
            <span class="k">T_body (вирт. тело)</span>
            <span class="v">{fmt(snap().tBodyK, 'K')}</span>
          </div>
          <div class="cvtl-m">
            <span class="k">dT₂/dt (60 с OLS)</span>
            <span class="v">{fmt(snap().t2SlopeKMin, 'К/мин')}</span>
          </div>
          <div class="cvtl-m">
            <span class="k">P_изм (A + B)</span>
            <span class="v">{fmt(snap().pMeasTotalW, 'W')}</span>
          </div>
          <div class="cvtl-m">
            <span class="k">q_c − B_об (60 с)</span>
            <span class="v">{fmt(snap().qcMinusB60sW, 'W')}</span>
          </div>
          <div class="cvtl-m">
            <span class="k">q_c − B_об (90 с)</span>
            <span class="v">{fmt(snap().qcMinusB90sW, 'W')}</span>
          </div>
          <div class="cvtl-m">
            <span class="k">dH_C1/dt (3 зоны)</span>
            <span class="v">{fmt(snap().dhDt60sW, 'W')}</span>
          </div>
          <div class={`cvtl-m ${tfCheckWarning() ? 'is-fault' : ''}`}>
            <span class="k">Tf_check − Tf_mid (отлож.)</span>
            <span class="v">{fmt(snap().tfCheckAsymMk, 'мК')}</span>
          </div>
        </div>

        <div class="cvtl-shelves" data-testid="cvtl-shelves-summary">
          <span class="cvtl-pill tone-muted" data-testid="cvtl-shelves-ordered">
            Заказано полок:{' '}
            {snap().calShelvesOrdered !== null ? String(snap().calShelvesOrdered) : 'Unknown'}
            <Show when={snap().orderedShelvesW !== null}>
              {' '}
              ({snap().orderedShelvesW!.length > 0 ? `${snap().orderedShelvesW!.join(', ')} Вт` : 'нет'})
            </Show>
          </span>
          <span
            class={`cvtl-pill ${
              snap().calShelvesCompleted !== null &&
              snap().calShelvesOrdered !== null &&
              snap().calShelvesCompleted! >= snap().calShelvesOrdered!
                ? 'tone-ok'
                : 'tone-muted'
            }`}
            data-testid="cvtl-shelves-completed"
          >
            Пройдено:{' '}
            {snap().calShelvesCompleted !== null ? String(snap().calShelvesCompleted) : 'Unknown'}
          </span>
          <span
            class={`cvtl-pill ${
              snap().calShelvesSkipped !== null && snap().calShelvesSkipped! > 0
                ? 'tone-caution'
                : 'tone-muted'
            }`}
            data-testid="cvtl-shelves-skipped"
          >
            Пропущено:{' '}
            {snap().calShelvesSkipped !== null ? String(snap().calShelvesSkipped) : 'Unknown'}
          </span>
        </div>

        <details class="cvtl-config" open>
          <summary>Параметры виртуального тела и холодной калибровки отклика</summary>
          <div class="cvtl-form">
            <label class="cvtl-field">
              Профиль нагревателей A/B (2:1)
              <select
                data-testid="cvtl-fixture-profile-select"
                value={draft().fixtureProfile}
                onChange={(e) =>
                  updateField('fixtureProfile', e.currentTarget.value as CvtlFixtureProfile)
                }
              >
                <option value="legacy_44_22">44 / 22 Ом (устар., ≤44 Вт)</option>
                <option value="new_50_25">50 / 25 Ом (новый 2:1, ≤38.88 Вт с 0.9)</option>
              </select>
            </label>
            <label class="cvtl-field">
              Материал вирт. тела
              <select
                value={draft().bodyMaterial}
                onChange={(e) => updateField('bodyMaterial', e.currentTarget.value as CvtlMaterial)}
              >
                <option value="copper_ofhc">Медь OFHC (NIST)</option>
                <option value="ss304">Сталь SS304 (NIST)</option>
                <option value="aluminum6061">Алюминий 6061</option>
              </select>
            </label>
            <label class="cvtl-field">
              Масса вирт. тела, кг
              <input
                type="text"
                value={draft().bodyMassKg}
                onInput={(e) => updateField('bodyMassKg', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Мощность вирт. тела P_body, Вт
              <input
                type="text"
                data-testid="cvtl-body-heat-input"
                value={draft().bodyHeatW}
                placeholder="0"
                title={`Постоянное внутреннее тепловыделение виртуального тела (0..${maxEnvW()} Вт)`}
                onInput={(e) => updateField('bodyHeatW', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Проводимость моста G, Вт/К
              <input
                type="text"
                value={draft().bridgeG}
                onInput={(e) => updateField('bridgeG', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Модель моста
              <select
                value={draft().bridgeKind}
                onChange={(e) => updateField('bridgeKind', e.currentTarget.value as CvtlBridgeKind)}
              >
                <option value="constant">Постоянная G</option>
                <option value="cryogenic_contact">Контакт G₂₀·(T/20)^1.8</option>
              </select>
            </label>
            <label class="cvtl-field">
              Предел P_max (2604B, ≤{maxEnvW()} Вт)
              <input
                type="text"
                data-testid="cvtl-pmax-input"
                value={draft().pMaxW}
                onInput={(e) => updateField('pMaxW', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Порог старта T_engage, К (0 = сразу с 300 К)
              <input
                type="text"
                data-testid="cvtl-t-engage-input"
                value={draft().tEngageK}
                placeholder="0 (сразу от 300 К) или 35"
                title="Верхний порог T₂ для старта активного нагрева КВТН (К); 0 = старт сразу от 300 К"
                onInput={(e) => updateField('tEngageK', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Триггер старта: ΔT / dT/dt
              <input
                type="text"
                value={draft().triggerDropK}
                title="Минимальное падение T₂ от старта (К)"
                onInput={(e) => updateField('triggerDropK', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Мин. C_vb на холодном крае, Дж/К
              <input
                type="text"
                value={draft().minHeatCapacityJK}
                placeholder="0 (NIST) или 250"
                title="Нижний порог C_eff(T) = max(m·c_p(T), C_min) ниже 30 К; 0 = чистый NIST, напр. 250 для плавного прохода"
                onInput={(e) => updateField('minHeatCapacityJK', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Паспорт C1 Cu верх (Tf_hot), кг
              <input
                type="text"
                value={draft().fixtureMassCuHotKg}
                onInput={(e) => updateField('fixtureMassCuHotKg', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Паспорт C1 Cu центр (Tf_mid), кг
              <input
                type="text"
                value={draft().fixtureMassCuMidKg}
                onInput={(e) => updateField('fixtureMassCuMidKg', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Паспорт C1 Cu хвост (Tf_tail), кг
              <input
                type="text"
                value={draft().fixtureMassCuTailKg}
                onInput={(e) => updateField('fixtureMassCuTailKg', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-field">
              Паспорт C1 крепёж SS304, кг
              <input
                type="text"
                value={draft().fixtureMassSsFastenersKg}
                onInput={(e) => updateField('fixtureMassSsFastenersKg', e.currentTarget.value)}
              />
            </label>
            <label class="cvtl-check">
              <input
                type="checkbox"
                checked={draft().bottomCoverInstalled}
                onChange={(e) => updateField('bottomCoverInstalled', e.currentTarget.checked)}
              />
              Установлена нижняя крышка / накладка 61.4 г (по умолчанию НЕ включена в 974.51 г Cu — добавьте в Cu хвост!)
            </label>
            <label class="cvtl-check">
              <input
                type="checkbox"
                checked={draft().enableColdConfirm}
                onChange={(e) => updateField('enableColdConfirm', e.currentTarget.checked)}
              />
              Опциональная холодная калибровка отклика в конце (убывающие полки без реверса, Вт):
            </label>
            <Show when={draft().enableColdConfirm}>
              <label class="cvtl-field" style={{ 'grid-column': 'span 2' }}>
                Точки подтверждения (Вт, по убыванию, без реверса вверх)
                <input
                  type="text"
                  value={draft().coldConfirmCsv}
                  onInput={(e) => updateField('coldConfirmCsv', e.currentTarget.value)}
                />
              </label>
              <label class="cvtl-field">
                Порог входа cold_q_finish_w, Вт
                <input
                  type="text"
                  data-testid="cvtl-cold-q-finish-input"
                  value={draft().coldQFinishW}
                  onInput={(e) => updateField('coldQFinishW', e.currentTarget.value)}
                />
              </label>
              <label class="cvtl-check">
                <input
                  type="checkbox"
                  checked={draft().requireT1Confirmation}
                  onChange={(e) => updateField('requireT1Confirmation', e.currentTarget.checked)}
                />
                Требовать непрерывное подтверждение стабильности T1 на полках (|dT1/dt| ≤ 0.02 К/мин)
              </label>
              <Show when={shelfThresholdWarn()}>
                <span class="cvtl-outcome is-fault" style={{ 'grid-column': 'span 3' }}>
                  ⚠ Верхняя полка выше cold_q_finish_w: без поднятия cold_q_finish_w и P_body полки будут пропущены запретом реверса!
                </span>
              </Show>
            </Show>
          </div>
        </details>
      </div>
    </section>
  );
}
