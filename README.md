# CVTL

CVTL моделирует тепловой поток от остывающего тела и предназначен для его воспроизведения нагревателем на `stage2` криомашины. `stage1` — тёплая ступень, `stage2` — холодная.

Физическое ядро содержит модель виртуального тела, тепловые мосты, баланс насадки и расчёт проводки. CLI рассчитывает пределы мощности и помогает подобрать нагреватель. Источники свойств приведены в [каталоге материалов](data/materials/README.md). Демон пока проверяет конфигурацию и завершается, прототип GUI использует синтетические данные. Целевая ОС стенда — Ubuntu Linux 22.04 LTS. Порядок подключения через имеющиеся PyVISA и GPIB–USB описан в [ADR 0004](docs/adr/0004-keithley-transport.md).

## Запуск и проверка

Проверенная версия Rust — 1.94.1 с компонентами `rustfmt` и `clippy`. Из корня проекта выполнить:

```sh
cargo run --locked -p cvtl-daemon -- config/simulator.yaml
cargo fmt --all -- --check
cargo build --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

## Автономные расчёты M2

```sh
cargo run --locked -p cvtl-cli -- wire data/scenarios/m2-wire-copper.yaml
cargo run --locked -p cvtl-cli -- heater-advisor data/scenarios/m2-heater-candidates.yaml
```

`wire` принимает `schema_version: 1`, словарь `terminals` с температурами в К и список `segments`. У каждого участка есть `from`, `to`, `material`, `length_m`, `strands`, `current_a` и один из параметров `area_mm2` или `diameter_mm`. Геометрия и ток относятся к одной жиле. Выход даёт потоки в каждый узел со знаком и отдельно показывает джоулево тепло и излучение. Для расчёта по временному профилю используются последовательные снимки температур и токов.

### Дополнительные поля участка

- `resistivity` — `source` и `table` с парами `[температура в К, удельное сопротивление в Ом·м]`. Обязательно при ненулевом токе.
- `radiation` — `surface_area_m2` одной жилы, `emissivity` и `environment_k`. При отсутствии поля излучение не входит в баланс.
- `uncertainty` — относительные вариации `k_relative` и `length_relative`, каждая от 0 включительно до 1 исключительно. CLI выводит сценарный диапазон для узла, если вариации указаны у всех его участков.

`heater-advisor` принимает `schema_version: 1`, `voltage_factor`, `current_factor`, `total_limit_w` и `candidates`. В каждом кандидате указываются `label` и `channel_a` с диапазоном `resistance_ohm: [минимум, максимум]`, `loop_resistance_ohm` и `heater_limit_w`. Без `channel_b` расчёт предполагает одинаковые ветви. `null` в поле предела сохраняет статус «предел не задан». Математическая модель, источники и ограничения разобраны в [ADR 0006](docs/adr/0006-wire-and-envelope.md).

Для [сравнения GUI](ui/README.md) нужен Node.js 22. После `npm ci` и `npm run build` в `ui/` четыре сборки доступны в `ui/dist/`. Например, из корня можно открыть выбранный вариант по `http://127.0.0.1:8000`:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory ui/dist/svelte-uplot
```

Использовать `config/` для конфигураций поставки. Локальные конфигурации и результаты прогонов хранить в `.local/` и `runs/` соответственно.

## Карта `v2/sciml-core`

- [`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md) — научная дорожка v2 и параллельная дорожка стенда.
- `docs/bench/` — [лист допуска PB-01](docs/bench/PB01_ADMISSION.md), [ведомость PB-01…09](docs/bench/PHASE_B_PB01_09.md) и [лист диагностического прохода C1](docs/bench/FIRST_CRYO_PASS.md). Текущая Rust-сборка работает с эмулятором; формы не являются аппаратным допуском.
- `crates/`, `ui/`, `config/`, `data/` — существующий Rust-workspace, прототипы интерфейса, конфигурации и справочные данные.
- `tools/contact_flow/` — оконный анализ потока через стык со схемами журнала и паспорта. Основной вход: `python3 -B -m tools.contact_flow.analyze JOURNAL.json PASSPORT.json --output NEW_DIR`. Сценарные вспомогательные модули, которые используют старые `tools/virtual_experiment/` или Fisher-ветки, сохранены без переписывания; для них требуется старое дерево и его входы, описанные в архиве. Новый SciML-контур запланирован, но не реализован на Этапе 0.
- `tools/phase_b/` — офлайн-обработка записанных стендовых метрик; отдельный аппаратный тракт выбирает ответственный.
- [`literature/`](literature/README.md) и [обзор](docs/KVTN_LITERATURE_REVIEW.md) — библиография; PDF остаются локальными.

`legacy-v1` хранит историю M6–M9, в том числе `.grace/` и исторические ссылки в документах. Локальные исследовательские артефакты и полный рабочий diff сохранены в `.local/archive-legacy-v1/`. Публичный снимок `6cd0a9ae017ff0f0051b2774b0d97a2471ae4012` и отдельная ветка `phase-b/read-only-hardware` остаются в истории origin.

[Техническое задание](TZ.md) · [Исторический план M0–M9](docs/PLAN.md) · [Исторический статус](docs/STATUS.md) · [Открытые вопросы](docs/OPEN_QUESTIONS.md)
