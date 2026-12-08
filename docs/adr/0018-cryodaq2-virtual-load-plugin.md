# ADR 0018: Изолированный пакет плагина КВТН для CryoDAQ v2

- **Статус:** Принят
- **Дата:** 2026-12-08
- **Граница:** `integrations/cryodaq2-cvtl-plugin/` (вне `crates/*`; защищённые Rust-крейты `cvtl-safety`, `cvtl-instruments`, `cvtl-envelope`, `cvtl-store`, `cvtl-control` и `config/simulator.yaml` не затрагиваются)

## Контекст

Для первых стендовых испытаний криокулера нужен быстрый сбор и управление мощностью виртуальной тепловой нагрузки (КВТН) в реальном времени поверх уже готового стека `cryodaq2` (Rust `cryodaq-core`, `driver-lakeshore218`, `driver-keithley2604b --sense remote`, веб-кокпит SolidJS). При этом:

1. Основной режим КВТН — **однокнопочный строго нестационарный проход** (`Armed` ждёт запуска криокулера по `ΔT` и `dT₂/dt`, затем ведёт `VirtualBody` без реверса вверх для сохранности криоголовы).
2. Опциональные нисходящие точки на холодном краю (если включены оператором) служат для **калибровки отклика**: $\Delta q_{\text{отклика}}(T_2) = q_{c,\text{дин}}(T_2) - P_{h,\text{полка}}$ сокращает паразитный фон $B_{\text{об}}$ в первом порядке и выделяет динамические систематики.
3. Исследовательский репозиторий `CVTL` и операционный стек `cryodaq2` развиваются независимо; интеграцию в `cryodaq2` должен выполнять владелец вместе с агентом `cryodaq2` без конфликтов с активной разработкой на `main`.

## Альтернативы

1. **Прямые коммиты в `cryodaq2/main` из контура `CVTL`.** Отклонено: создаёт гонки с текущими ветками `cryodaq2` и смешивает владение релизами.
2. **Подключать `cryodaq-cvtl-virtual-load` в корневой `Cargo.toml` репозитория `CVTL`.** Отклонено: `cryodaq-contract` живёт в `cryodaq2`, а добавление внешней зависимости в workspace `CVTL` нарушило бы автономность сборки `CVTL` и затронуло бы границу Rust-слоя.
3. **Хранить самодостаточный интеграционный пакет в `integrations/cryodaq2-cvtl-plugin/` (выбрано).** В `CVTL` лежат исходники плагина (`physics.rs`, `engine.rs`, `main.rs`), opt-in профили (`patch-cvtl.yaml`, `patch-cvtl-sim.yaml`), UI-плитка `/cvtl`, юнит-тесты, точный патч врезки `cryodaq2-wiring.patch` и `INTEGRATION_HANDOFF.md`.

## Критерии приёмки и способ проверки

- **Независимость `CVTL`:** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` и `pytest` в `CVTL` проходят без изменений защищённых крейтов `crates/cvtl-*`.
- **Проверенность интеграционного пакета (подтверждено на ветке `cryodaq2@7faf65f` перед экспортом):**
  - `cryodaq-cvtl-virtual-load`: `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings` (0 предупреждений), 5/5 unit-тестов (энергетический баланс `VirtualBody`, NIST `c_p(T)` roundtrip, DC-конверт Keithley 2604B A/B, авто-старт по охлаждению + калибровка отклика, fail-closed останов при stale-датчике).
  - UI `/cvtl`: `tsc --noEmit`, `eslint .`, `vitest run` (44/44 файла, 326/326 тестов), `vite build` (`163.3 KB / 250.0 KB gz`).
  - Live E2E на бинарях `cryodaq-core` + `driver-sim` + `cryodaq-cvtl-virtual-load`: 12 каналов `cvtl_*`, переход `0 → 1 (Armed) → 0 (Stop)` через `Grant` + `Configure`, и валидация `GET /export/journal-v1` через `cvtl_v2.contracts.validate_journal()` (`rc=0`).
  - `cryodaq-supervisor --dump-config` для `patch-cvtl.yaml` и `patch-cvtl-sim.yaml` без ошибок.
