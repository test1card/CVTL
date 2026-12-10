# Интеграционный пакет: плагин КВТН (`cryodaq-cvtl-virtual-load`) и вкладка `/cvtl` для CryoDAQ v2

Этот каталог в репозитории `CVTL` хранит самодостаточный, уже проверенный в сборке и live-E2E комплект плагина виртуальной тепловой нагрузки (КВТН) для бесшовной интеграции в репозиторий **`cryodaq2`** (без каких-либо изменений в `cryodaq-core`, `cryodaq-supervisor` или драйверах).

## 1. Назначение и физика работы

- **Однокнопочный нестационарный режим и пол теплоёмкости на холодном крае:** оператор нажимает **«Взвести КВТН»** (выдаётся ограниченный `Grant` на `keithley-1` + `Configure(cvtl, run)` → состояние `Armed`, мощность `0 Вт`). Как только запускается криокулер и `T2` падает на `≥ ΔT` при МНК-скорости `dT2/dt ≤ -порог` внутри диапазона `T2 ≤ t_engage_k`, плагин сам подхватывает проход и ведёт **строго нестационарный** неявный (backward-Euler) `VirtualBody` (без реверса вверх, чтобы не нагружать криоголову). Ниже 30 К дебаевская `c_p(T) ~ T^3` меди OFHC падает в ~450 раз, поэтому опциональный параметр `min_heat_capacity_j_per_k` (по умолчанию `0.0` = чистый физический материал NIST; например `250 Дж/К` для плавного холодного прохода) задаёт эффективный пол $C_{\text{eff}}(T) = \max(m \cdot c_p(T), C_{\min})$ через точный монотонный интеграл $H_{\text{eff}}(T)$ с сохранением энергии и безусловной устойчивостью вплоть до 5 К.
- **Опциональная калибровка отклика на холодном краю и контроль согласованности `T1`:** по умолчанию `cold_confirm_points_w = []` (чистый нестационарный проход). При включении оператор задаёт нисходящие точки мощности на холодном краю (сортируются строго по убыванию, реверс вверх запрещён, полки выше текущей `p_cmd` пропускаются), а плагин вычисляет калибровочную невязку:
  $$\Delta q_{\text{отклика}}(T_2) = q_{c,\text{дин}}(T_2) - P_{h,\text{полка}}$$
  в которой паразитный фон $B_{\text{об}}$ в первом порядке сокращается, выделяя динамическую систематику отклика (теплоёмкость, градиент, контактное запаздывание). Параллельно в том же `O(1)` 600-бинном массиве по среднеоконной `T2` накапливается среднеоконная (по тому же 60-секундному окну энтальпийного баланса с независимой проверкой свежести `t1_age_s ≤ max_sensor_age_s`) температура 1-й ступени `T1(T2)`: для каждой точки `CalibrationPoint` сохраняются `t1_dyn_k`, `t1_shelf_k` и `t1_mismatch_k = t1_dyn_k - t1_shelf_k`, публикуется телеметрический канал `cvtl_cal_t1_mismatch_k` (и `status_reason` в `ControlOp::Status`), а при `|t1_dyn - t1_shelf| > 2.0 K` выдаётся предупреждение в `status_reason` и янтарный бейдж в кокпите `/cvtl` о возможном сдвиге $\Delta q_{\text{отклика}}$.
- **Изоляция контрольного датчика:** `Tf_check` (`T6` по умолчанию) никогда не участвует в расчёте 3-зонной энтальпии $H_{\text{C1}}$ и $q_c - B_{\text{об}}$ — публикуется только его асимметрия `cvtl_tf_check_asym_mk = (Tf_check - Tf_mid) · 1000`.
- **Честная семантика останова (без подтверждения OFF в плагине):** при устаревшем датчике, перегреве, потере/отзыве `Grant`, команде `Stop`, защёлке `source_faults` или обрыве ingress плагин отправляет команду `Stop` на `keithley-1` и **не пытается подтверждать физический `OFF` по телеметрии** (нет `PendingShutdown`, опроса `smua_output`/`smub_output` и блокировки повторного взведения). Проверка физического выключения прибора (`OFF`) — **ответственность оператора** (передняя панель Keithley / плитка Keithley). При успешной отправке `Stop` плагин чисто переходит в `Idle` (или остаётся в `Fault`, если останов вызван аварией); при ошибке RPC-команды `Stop` во время активного нагрева (`Running` / `ColdConfirm`) плагин логирует ошибку и переходит в `Fault`. Из `Armed` (нагрев не включался, в т.ч. в `driver-sim`) `Stop` чисто переводит в `Idle` без ложного `Fault`.
- **Совместный привод ветвей A/B и согласованный спад мощности:** `allocate_ab_equal_current` и `dispatch_drive_ab` соблюдают совместную семантику ветвей — если мощность любой ветви `<= 1 мкВт`, обе ветви совместно переводятся в явный `Stop` (одна ветвь никогда не пропускается со старой уставкой). Нижняя граница скорости спада `slew_down_w_per_s` интегрируется прямо внутри `VirtualBody::step_bounded`, сохраняя строгий баланс энергии виртуального тела на разгоне, спаде и смене знака градиента.
- **Строгая совместимость с `CVTL journal v1`:** все физические каналы плагина (`cvtl_t_body_k`, `cvtl_q_bridge_w`, `cvtl_p_cmd_w`, `cvtl_p_cmd_a_w`, `cvtl_p_cmd_b_w`, `cvtl_dh_dt_60s_w`, `cvtl_qc_minus_b_60s_w`, `cvtl_qc_minus_b_90s_w`, `cvtl_t2_win_mean_60s_k`, `cvtl_cal_t1_mismatch_k`, `cvtl_cal_t1_worst_mismatch_k`) используют строгие SI-единицы (`K`, `W`), а диагностические (`cvtl_state` → `code`, `cvtl_t2_slope_k_min` → `K/min`, `cvtl_tf_check_asym_mk` → `mK`, `cvtl_cal_delta_mw` → `mW`, `cvtl_cal_t1_status` → `code`, `cvtl_cal_shelves_ordered` / `cvtl_cal_shelves_completed` / `cvtl_cal_shelves_skipped` → `count`) не входят в `ALLOWED_UNITS` экспортёра `cryodaq-core`, поэтому live-телеметрия пишет все 19 каналов в WAL/`/latest`/`/events`, а `GET /export/journal-v1` без правок проходит `cvtl_v2.contracts.validate_journal()`.

## 2. Состав пакета

| Путь в `CVTL/integrations/cryodaq2-cvtl-plugin/` | Куда скопировать в `cryodaq2/` | Назначение |
|---|---|---|
| `plugin/Cargo.toml`, `plugin/README.md`, `plugin/src/*.rs` | `plugins/cvtl-virtual-load/` | Rust-плагин `cryodaq-cvtl-virtual-load` (`O(1)` память, NIST `c_p(T)`, Гаусс–Лежандр `H_eff(T)` с полом `min_heat_capacity_j_per_k`, неявный backward-Euler `VirtualBody::step_bounded`, обязательный явный `fixture_profile` и паспортные поля на `Arm` без неявного профиля по умолчанию для `44/22 Ω` и `50/25 Ω` с обязательным запасом `k_v = k_i <= 0.9` → до `38.88 Вт`, интегрирование энергии `smua_P + smub_P` по временам событий A/B и границам окна энтальпии, дедупликация бинов, сброс `t1_ring` и строгая непрерывность/свежесть `T1` на `ColdConfirm`, худший `|ΔT1|`, счётчики полок `ordered/completed/skipped`, честный `Stop` без OFF-подтверждения) |
| `profiles/patch-cvtl.yaml` | `profiles/patch-cvtl.yaml` | Opt-in рабочий патч (`keithley-1 --sense remote --interval-ms 230` + `cvtl-1 --interval-ms 200`; **НЕ передавать `--t2-channel T2`** — неизвестный флаг завершает бинарник с кодом `2`; **оговорка LS218S:** штатный `millimetron-stand.yaml` в CryoDAQ2 задаёт опрос `ls218-1`/`ls218-2` раз в `2000 ms` (`~0.5 Гц`) и патчем не меняется — для динамики с рябью `1–2 Гц` требуется отдельная проверка частоты уникальных конверсий `>= 5 Гц` или аппаратное усреднение циклов GM) |
| `profiles/patch-cvtl-sim.yaml` | `profiles/patch-cvtl-sim.yaml` | Безопасный изолированный sim-патч (`driver-sim` + `cvtl-1` на `./cryodaq-sim.sock`, `127.0.0.1:7430`) |
| `ui/cvtl/*` | `ui/src/tiles/cvtl/` | Вкладка/плитка `CvtlCockpitTile.tsx` (явный паспортный выбор оснастки `44/22 Ом` vs `50/25 Ом` с безопасным порогом `38.88 Вт`, `Unknown` при неполном/устаревшем снимке без подмены на `Idle`/одну ветвь/последний `ΔT1`, `body_heat_w`, `min_heat_capacity_j_per_k`, `cold_q_finish_w`, `require_t1_confirmation`, паспортные массы C1 с проверкой нижней крышки `61.4 г`, индикатор худшего `|ΔT1| > 2 K`, статуса `T1` и заказанных/пройденных/пропущенных полок, проверка всех 3 ответов на Stop и явное указание ответственности оператора за физический OFF), чистая модель `model.ts`, стили `cvtl.css` (токены Titanium Graphite v5.0.0) |
| `ui/tests/cvtl-cockpit.test.ts` | `ui/tests/cvtl-cockpit.test.ts` | Unit-тесты модели и рендера (24 теста: bare-ключи `/latest`, состояние `Unknown` при неполном/устаревшем снимке, сортировка без реверса, `cvtl_t2_win_mean_60s_k`, `body_heat_w`, `min_heat_capacity_j_per_k`, профили `44/22` и `50/25 Ом` с обязательным порогом `38.88 Вт`, round-trip `cold_q_finish_w`/`fixture_masses`/крышки `61.4 г`, худший `|ΔT1| > 2 K`, статус `T1` и счётчики полок, проверка всех 3 ответов `onStop` и ответственности оператора за OFF) |
| `cryodaq2-wiring.patch` | применить в корне `cryodaq2` | Минимальная врезка в `Cargo.toml`, `Shell.tsx`, `ToolRail.tsx`, `state/ui.ts`, `tiles/{registry.tsx,layouts.ts}`, `dev/mock-core.ts`, `tests/layouts.test.ts`, `docs/OPERATOR_GUIDE*.md` |

## 3. Контракт каналов и управления (`cryodaq-core`)

- **Входы из `/latest` (bare-имена с fallback на `INSTRUMENT/channel`):** `T2`, `T1`, `T3` (`Tf_hot`), `T4` (`Tf_mid`), `T5` (`Tf_tail`), `T6` (`Tf_check`, только диагностика), `smua_P`, `smub_P`.
- **Выходные команды в `POST /control`:**
  - от оператора (из UI): `op: "grant"` на `target: "keithley-1"` (`delegate_id: "cvtl-virtual-load"`, `allowed_ops: ["set_setpoint", "stop"]`) → берётся `payload.grant.grant_id`; затем `op: "configure"`, `target: "cvtl"`, `key: "run"`, `value: { command: "arm", arm_nonce, grant_id, min_heat_capacity_j_per_k, ... }`.
  - от плагина: `Actor::Agent { id: "cvtl-virtual-load", grant_id }` → `SetSetpoint { channel: "smua" | "smub", value, unit: "W" }` и `Stop { reason }` на `target: "keithley-1"`.
- **Выходная телеметрия (ingress `CVTL_1`, `sequence >= 1`):** 19 каналов `cvtl_state`, `cvtl_t_body_k`, `cvtl_q_bridge_w`, `cvtl_p_cmd_w`, `cvtl_p_cmd_a_w`, `cvtl_p_cmd_b_w`, `cvtl_dh_dt_60s_w`, `cvtl_qc_minus_b_60s_w`, `cvtl_qc_minus_b_90s_w`, `cvtl_t2_win_mean_60s_k`, `cvtl_t2_slope_k_min`, `cvtl_tf_check_asym_mk`, `cvtl_cal_delta_mw`, `cvtl_cal_t1_mismatch_k`, `cvtl_cal_t1_worst_mismatch_k`, `cvtl_cal_t1_status`, `cvtl_cal_shelves_ordered`, `cvtl_cal_shelves_completed`, `cvtl_cal_shelves_skipped`.

## 4. Обязательные требования к интеграции на стороне `cryodaq2` (закрывают внешнее ревью)

Перед первым включением живого нагрева через плагин криодаковому агенту необходимо закрыть две вещи в самом `cryodaq2` (помимо копирования пакета и применения `cryodaq2-wiring.patch`):

1. **Плавное обновление уставки мощности в `driver-keithley2604b` без `smua.reset()`:**
   - Сейчас `driver-keithley2604b::execute_setpoint(..., "W")` на каждый новый RID вызывает `start_power → configure_dc_channel`, который шлёт `{tsp}.reset()` и обнуляет `levelv = 0` с перещёлкиванием autorange! При обновлении уставки КВТН каждые 0.5–1 с это неприемлемо.
   - Нужно добавить путь обновления целевой мощности уже включённого канала без повторного `reset()` (или комбинированную атомарную команду A+B для равного тока).
2. **Исключить расчётные каналы `CVTL_1` из `/export/journal-v1`:**
   - По контракту `CVTL/tools/contact_flow/journal.schema.json` в сыром журнале должны быть **только приборные каналы** (без расчётных оценок `cvtl_qc_minus_b_*`, `cvtl_dh_dt_*`, `cvtl_t_body_k`).
   - В `cryodaq-core/src/journal.rs` нужно фильтровать `journal v1` по приборным продюсерам / исключать `instrument_id == "CVTL_1"` (оставляя `cvtl_*` в WAL, `/latest` и `/events` для живого кокпита), а также поддерживать границы окна опыта (`from_utc_us` / `to_utc_us`).
3. **Аргументы CLI в профилях `CryoDAQ2` (`profiles/patch-cvtl.yaml`):**
   - Бинарник `cryodaq-cvtl-virtual-load` принимает только флаги `--socket`, `--http-url`, `--token`, `--id`, `--producer-id`, `--interval-ms` (имена каналов датчиков задаются через `config.cvtl.run`).
   - **НЕЛЬЗЯ передавать `--t2-channel T2`** (или другие неизвестные флаги) в `profiles/patch-cvtl.yaml` — `validate_known_flags` немедленно завершает процесс с кодом выхода `2` до подключения к `cryodaq-core`.
4. **Ответственность за физический OFF прибора:**
   - Плагин КВТН не выполняет подтверждение физического `OFF` Keithley по телеметрии и не блокирует повторное взведение ожиданием `smua_output`/`smub_output`. Контроль фактического отключения выхода прибора (`OFF`) всегда остаётся ответственностью оператора (передняя панель Keithley / плитка Keithley).

## 5. Чеклист интеграции для агента `cryodaq2`

1. Скопировать каталоги по таблице выше (`plugins/cvtl-virtual-load/`, `profiles/patch-cvtl*.yaml`, `ui/src/tiles/cvtl/`, `ui/tests/cvtl-cockpit.test.ts`).
2. Проверить и применить `cryodaq2-wiring.patch` (`git apply --check cryodaq2-wiring.patch`, при конфликтах на свежем `main` — перенести эквивалентные правки вручную в те же 10 файлов).
3. Прогнать все гейты `cryodaq2`:
   ```bash
   cd ui && npm run typecheck && npm run lint && npm test && npm run build && cd ..
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test -p cryodaq-cvtl-virtual-load
   cargo test --workspace -- --skip endurance_20k
   cryodaq-supervisor profiles/millimetron-stand.yaml --patch profiles/patch-cvtl.yaml --dump-config >/dev/null
   cryodaq-supervisor profiles/millimetron-stand.yaml --patch profiles/patch-cvtl-sim.yaml --dump-config >/dev/null
   ```
4. При желании повторить live-E2E: поднять `cryodaq-core` + `driver-sim` + `cryodaq-cvtl-virtual-load`, выполнить `grant` + `configure(cvtl, run, arm)` → проверить `cvtl_state == 1.0`, затем `stop` → `0.0`, выгрузить `GET /export/journal-v1` и прогнать `cvtl_v2.contracts.validate_journal()` из `CVTL/python`.
