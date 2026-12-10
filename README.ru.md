[English](README.md) | Русский

# CVTL / КВТН (криогенная виртуальная тепловая нагрузка)

CVTL моделирует тепловой поток от остывающего тела и воспроизводит его резистивным нагревателем на холодной ступени `stage2` криомашины (`stage1` — тёплая ступень, `stage2` — холодная). Репозиторий объединяет быстрое снятие нагрузочной характеристики 2-й ступени за одно нестационарное захолаживание — вместо многочасовых стационарных полок — и офлайн-оценивание теплового потока с явным бюджетом неопределённости и гейтами пригодности.

Текущая реализация работает со 2-й ступенью (`Q_1 = 0` или контролируемая `T_1`), а контракты данных и архитектура плагина спроектированы так, чтобы позже добавить связь с 1-й ступенью и двухступенчатые проходы без ломки формата записей.

## Три слоя системы

| Слой | Расположение | Задача | Управление железом |
|---|---|---|---|
| 1. Rust-ядро и защиты | [`crates/`](crates/README.md) | Единицы измерения, кривые NIST и LakeShore, расчёт проводки и конверта нагревателей (`cvtl-cli`), крейты защит/управления/журнала/симуляции Фазы A, демон симулятора (`cvtl-daemon`). Целевая ОС стенда — Ubuntu 22.04 LTS. | Только эмулятор (`hardware_enabled: false` в `config/simulator.yaml`). Аппаратный допуск оформляется отдельно ([`docs/M9_PHASE_B.md`](docs/M9_PHASE_B.md)). |
| 2. Живой плагин CryoDAQ2 | [`integrations/cryodaq2-cvtl-plugin/`](integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md) | Самодостаточный бинарь `cryodaq-cvtl-virtual-load` и SolidJS-плитка `/cvtl` для нестационарного прохода `VirtualBody` на Keithley 2604B (`smua` + `smub`, 4-проводный remote sense) и LakeShore 218/336. Бинарь, UI и `profiles/patch-cvtl.yaml` должны быть из одного проверенного интеграционного коммита; до `Arm` проверяйте `/manifest`. | Отправляет `SetSetpoint`/`Stop` в `cryodaq-core` по активному гранту. Проверку физического OFF на Keithley выполняет оператор. |
| 3. Офлайн-контур Python v2 и SciML | [`python/src/cvtl_v2/`](python/src/cvtl_v2/README.md) и [`sciml/`](python/src/cvtl_v2/sciml/README.md) | Проверка контрактов (`journal v1`, `passport v1`, `inference-config.yaml`), конвейер C1 (полки и баланс), сверка с `contact_flow`, 4-узловая T-ветвь ODE с MAP+Laplace / PSIS-IS / BlackJAX NUTS и fail-closed гейты пригодности. | Строго офлайн по сохранённым записям и эмуляторам; не управляет приборами и не выдаёт допусков. |

## Текущие границы и честные ограничения

- **Пока только 2-я ступень:** активное управление `VirtualBody`, 3-зонный баланс насадки C1 и `BayesV2Model` (`boundary_mode == "stage2_boundary"`) работают по границе 2-й ступени (`T2`, `q_c`, `q_c − B_об`). Температура 1-й ступени `T1` отслеживается для диагностики рассогласования калибровки (`|ΔT1| > 2 K`), но активно не греется.
- **Физический OFF проверяет оператор:** кнопка `Стоп / Перехват` в плитке `/cvtl` сбрасывает грант агента, отправляет прямой `Stop` на `keithley-1` и фиксирует `command: "stop"` в конфиге. Плагин намеренно не пытается подтверждать физический OFF по телеметрии; проверка физического отключения на передней панели Keithley, в плитке Keithley или аппаратным выключателем всегда остаётся зоной ответственности оператора.
- **Программные проверки не дают аппаратного допуска:** зелёные тесты Rust, UI и Python не разрешают реальный нагрев на стенде. Физический тракт, единственного владельца GPIB, независимое отключение и прохождение Фазы B (`PB-01…09`) утверждает ответственный за стенд ([`docs/bench/PB01_ADMISSION.md`](docs/bench/PB01_ADMISSION.md), [`docs/bench/PHASE_B_PB01_09.md`](docs/bench/PHASE_B_PB01_09.md)).
- **Уточнённые правила физического стенда и разделение оснасток:** перед живыми проходами на `KDE420SA` строго разделяйте прежний безазотный профиль `44/22 Ом` и новый криостат с заливным экраном `77,4 К` LN2 и независимыми 4-проводными ветвями `50/25 Ом` без тылового daisy-chain ([`docs/bench/FIRST_CRYO_PASS.md`](docs/bench/FIRST_CRYO_PASS.md)). Соблюдайте проверенные требования из [`docs/OPERATOR_GUIDE_CVTL.md`](docs/OPERATOR_GUIDE_CVTL.md) и [`docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md`](docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md) — строго вертикальная установка, размещение `20` рыхлых слоёв ЭВТИ `ЭБК-2М` **снаружи** кондуктивно-охлаждаемого алюминиевого экрана `77,4 К` LN2 (`H ~ 40 см`, верхняя кромка `< 80 К`) в новом криостате (либо сухая `ЭБК-2М` в прежнем безазотном стенде) без прямой/отражённой засветки `300 К` (`1 см²` на `300 К` = `45,9 мВт`), монтаж `DT-670` строго по инструкции OEM конкретного корпуса (без всеобщего запрета `Apiezon-N`), полный крепёж `M3×35` и точные взвешенные массы в `passport v1` и `C1FixtureMasses`, правильный порядок кондиционирования `Bonney 2003` (`0_pre → >= +4 К над минимальной нагрузкой → 0_post → серия → 0_end`), некратный опрос `keithley-1` (`230 мс`, не `500 мс` Найквиста) с настроенной маской/опросом `LS218S` (`Ch1 + Ch5 = 8,0 Гц`, `User Curves 21–28`, переопределение дефолтных `2000 мс` в `driver-lakeshore218`) и явный контроль оператором стабилизации `T1` (`30–60 мин`, `|dT1/dt| <= 0,02 К/мин`) на полках `>= 600–900 с`: строгий режим `ColdConfirm` (`require_t1_confirmation = true`) требует свежий валидный OLS по `T1` и `|dT1/dt| <= 0,02 К/мин`, тогда как в диагностическом режиме (`require_t1_confirmation = false`, умолчание Rust при отсутствии поля) неполное покрытие `T1` может дать диагностическую полку (`cvtl_cal_t1_status = 2`), и ни один режим не заменяет полноценную физическую выдержку.
- **Три разные величины в ваттах:** `q_c` (поток через стык из объекта во 2-ю ступень), `N` (чистый отвод объединённой области) и `Q_2` (холодопроизводительность 2-й ступени при заявленном референсном фоне) разделены на уровне контрактов. Неизвестный физический вход остаётся неизвестным ([`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md)).

## Быстрый старт и проверки

### Rust-workspace (проверено на Rust 1.94.1)

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo run --locked -p cvtl-daemon -- config/simulator.yaml
```

Автономные расчёты M2 (теплоприток по проводке и подбор нагревателя):

```sh
cargo run --locked -p cvtl-cli -- wire data/scenarios/m2-wire-copper.yaml
cargo run --locked -p cvtl-cli -- heater-advisor data/scenarios/m2-heater-candidates.yaml
```

### Python v2 и SciML (Python 3.12, `uv`)

```sh
cd python
uv run --locked pytest -q
uv run --locked ruff check src tests
```

Запуск эталонного оконного расчёта `contact_flow` и офлайн-оценивателя SciML по каноническим `journal v1` и `passport v1`:

```sh
# Опорный оконный расчёт потока через стык
python3 -B -m tools.contact_flow.analyze JOURNAL.json PASSPORT.json --output OUT_DIR

# Офлайн-оцениватель SciML (пишет receipt.json и sciml_report.json)
cd python
uv run --locked python -m cvtl_v2.sciml JOURNAL.json PASSPORT.json \
  --config inference-config.yaml --output OUT_DIR --solver kvaerno3 --step-mode fixed
```

### Прототипы интерфейса (`ui/`, Node.js 22)

```sh
(cd ui && npm ci && npm run build)
python3 -m http.server 8000 --bind 127.0.0.1 --directory ui/dist/svelte-uplot
```

## Карта документации и репозитория

- **Руководство оператора стенда:** [`docs/OPERATOR_GUIDE_CVTL.md`](docs/OPERATOR_GUIDE_CVTL.md) — предпусковой чеклист, физический смысл параметров, автомат состояний `Idle → Armed → Running → ColdConfirm → Done / Fault`, расшифровка всех 16 живых каналов `CVTL_1/*`, предупреждения, правила останова и разбор типовых сбоев.
- **Архитектура системы v2:** [`docs/ARCHITECTURE_V2.md`](docs/ARCHITECTURE_V2.md) — сквозной поток данных от живого прогона в CryoDAQ2 до C1 и SciML, а также точки расширения под 2-ступенчатые измерения.
- **Архитектура Rust-workspace:** [`crates/README.md`](crates/README.md) — карта 12 крейтов, границы ответственности и правила обязательного ревью защищённых крейтов (`cvtl-safety`, `cvtl-instruments`, `cvtl-envelope`, `cvtl-store`, `cvtl-control`).
- **Архитектура плагина CryoDAQ2:** [`integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md`](integrations/cryodaq2-cvtl-plugin/ARCHITECTURE.md) — внутреннее устройство `physics.rs`, `engine.rs`, `main.rs` и `ui/cvtl/`.
- **Архитектура Python-контура v2:** [`python/src/cvtl_v2/README.md`](python/src/cvtl_v2/README.md) — контракты, адаптеры CryoDAQ v1 и таблиц, детектор полок C1, баланс энтальпии, правила против утечек и изоляция C2.
- **Архитектура пакета SciML:** [`python/src/cvtl_v2/sciml/README.md`](python/src/cvtl_v2/sciml/README.md) — $C^1$-термодинамика NIST, 4-узловая T-ветвь ODE, градуированная сетка `StepTo` (`kvaerno3`/`kvaerno5`), MAP+Laplace / PSIS-IS / NUTS и fail-closed гейты пригодности.
- **Дорожная карта и стендовые листы:** [`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md), [`docs/bench/FIRST_CRYO_PASS.md`](docs/bench/FIRST_CRYO_PASS.md), [`docs/bench/PB01_ADMISSION.md`](docs/bench/PB01_ADMISSION.md), [`docs/bench/PHASE_B_PB01_09.md`](docs/bench/PHASE_B_PB01_09.md), [`docs/bench/CAE_FIXTURE_SPEC.md`](docs/bench/CAE_FIXTURE_SPEC.md), [`data/materials/README.md`](data/materials/README.md), [`literature/README.md`](literature/README.md).
- **Архив v1 и правила:** [`docs/legacy-v1/`](docs/legacy-v1/README.md) (исторические M0–M9 `TZ.md`, `GOAL.md`, `START_PROMPT.md`, `PLAN.md`, `STATUS.md`, `OPEN_QUESTIONS.md`), [`AGENTS.md`](AGENTS.md), [`docs/adr/`](docs/adr/0017-sciml-modular-architecture.md).

Ветка `legacy-v1` хранит историю M6–M9 и протоколы GRACE. Шаблоны конфигураций поставки лежат в `config/`, локальные конфигурации и результаты прогонов — в `.local/` и `runs/`.
