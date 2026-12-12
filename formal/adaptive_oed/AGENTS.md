# Обязательные правила работы в `formal/adaptive_oed/` (ветка `OED2`)

> **КРИТИЧЕСКОЕ ПРАВИЛО ПОСЛЕ КАЖДОГО КОМПАКТА / ПЕРЕЗАПУСКА / ПОДКЛЮЧЕНИЯ НОВОГО АГЕНТА:**
> Прежде чем принимать любое научное, физическое, алгоритмическое, формальное или организационное решение по OED2, **обязательно перечитай весь основной пул документов целиком**, включая **полный литературный обзор**, и сверь прочитанное с фактическим состоянием рабочего дерева, GitHub и активных потоков.

## Обязательный пул чтения (относительные пути от корня репозитория)

1. **Текущая цель и рабочий контекст:**
   - [RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md) — актуальная постановка `/goal`, ограничения эксперимента, проверенное состояние и текущие открытые разрывы.
   - [RESEARCH_LOG.md](RESEARCH_LOG.md) — хронология решений, отвергнутых гипотез, контрпримеров и результатов Astra/Neon.
   - [../../AGENTS.md](../../AGENTS.md) — корневые правила CVTL v2 (неприкосновенность Rust-крейтов защит, `config/simulator.yaml`, запрет доступа к железу, антиутечка truth и C2).
2. **Литературная база (читать полностью, особенно Bonney, Jagga, Grossman, Snodgrass, Lotze, Sosso, Wirths, Authelet):**
   - [../../docs/KVTN_LITERATURE_REVIEW.md](../../docs/KVTN_LITERATURE_REVIEW.md)
   - [../../literature/README.md](../../literature/README.md)
   - [../../literature/bibliography.csv](../../literature/bibliography.csv)
3. **Предыдущие исследования CVTL, дорожная карта и ADR:**
   - [../../docs/ROADMAP_V2.md](../../docs/ROADMAP_V2.md)
   - [../../docs/OED1_REPORT.md](../../docs/OED1_REPORT.md)
   - [../../docs/UDE_4B_REPORT.md](../../docs/UDE_4B_REPORT.md)
   - [../../docs/adr/0015-ude-transient-discrepancy.md](../../docs/adr/0015-ude-transient-discrepancy.md)
   - [../../docs/adr/0016-c1-external-cryodaq-and-stationary-curve.md](../../docs/adr/0016-c1-external-cryodaq-and-stationary-curve.md)
   - [../../docs/adr/0020-sciml-physical-conductance-prior.md](../../docs/adr/0020-sciml-physical-conductance-prior.md)
4. **Стендовые протоколы (только справочно, без доступа к приборам):**
   - [../../docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md](../../docs/bench/KDE420SA_Q1_ZERO_PROTOCOL.md)
   - [../../docs/bench/FIRST_CRYO_PASS.md](../../docs/bench/FIRST_CRYO_PASS.md)
5. **Формальная программа и планы OED2:**
   - [../README.md](../README.md)
   - [../STATUS.md](../STATUS.md)
   - [PLAN.md](PLAN.md)
   - [PLAN_JOINT_ASSEMBLY_ADDENDUM.md](PLAN_JOINT_ASSEMBLY_ADDENDUM.md)
   - [PLAN_REPEAT_PASS_ADDENDUM.md](PLAN_REPEAT_PASS_ADDENDUM.md)
   - [VERIFICATION.md](VERIFICATION.md) *(таблица соответствия формул, реализации, теорем Lean, регрессий и открытых разрывов — поддерживать актуальной)*

## Обязательные инварианты работы

- **Управление ветками и PR внутри `OED2`:** агент автономно управляет фича-ветками, открывает PR, синхронизирует ветки с `OED2` и сливает PR **в `OED2`** (включая PR #25 и последующие) строго после зелёного CI, `@codex review` актуальной ревизии и устранения существенных замечаний. **Ветка `main` полностью исключена из автономной разработки** — решение о слиянии `OED2 → main` принимает исключительно владелец.
- **Протокол активного и терминального спуска:**
  - В активной фазе (`ACTIVE_CONTINUOUS_HEATING`) — непрерывный плавный положительный нагрев обеих ветвей (без преждевременных нулей, импульсов, ступенек, полок и фиксированной сетки окон).
  - Терминальный плавный спад (`TERMINAL_RAMP_DOWN`) к подтверждённому нулю A/B → естественное дозахолаживание (`ZERO_LOAD_COOLDOWN_SETTLE`) → установление `T_min_initial` с неопределённостью (`BASE_SETTLED`) → заморозка оценки спуска и `T_min_initial` (`RUN_COMPLETE`) строго ДО любых последующих контрольных нагревов (защита от гистерезиса Bonney).
  - `target_sd`, `diminishing_returns` и прохождение последнего узла — диагностика уточнения, но НЕ основание для обрыва физического прохода.
  - Защиты и `TRIP` безусловно приоритетны и исключают номинальный `target_reached`.
- **Сквозная верификация в Lean 4:** всегда разделять три вердикта (`ход эксперимента`, `завершение спуска`, `обоснованность кривой`), не объявлять сквозную верификацию при открытых звеньях, не допускать `sorry`/`admit`/новых аксиом, переносить содержательные выводы Astra и Neon из временных каталогов в репозиторий с относительными ссылками.
