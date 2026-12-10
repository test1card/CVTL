# ADR 0020. Слабоинформативный физический GP-априор $G_c(T)$, порог шума $\eta_{\min}=0.95$ и режим неэкранированного экрана в `cvtl_v2.sciml`

Статус — принято для Python-контура v2 (`fix/sciml-priors-and-sbc-audit`, PR #18). Основание — [ADR 0017](0017-sciml-modular-architecture.md), [ADR 0019](0019-sciml-solver-convergence.md) и аудит физического масштаба априора `G_c(T)` на $4\text{–}300\text{ K}$, границ экрана для неэкранированных сборок и диагностик SBC/IS.

## Граница и область применения

Изменения ограничены исследовательским офлайн-контуром `python/src/cvtl_v2/sciml/{adapter,model,cli,diagnostics}.py` и связкой однократного чтения входов квитанции в `python/src/cvtl_v2/contracts.py`. Защищённые Rust-крейты, `config/simulator.yaml`, `tools/contact_flow/` и контракты `journal v1` / `passport v1` не затрагиваются; отложенный датчик `Tf_check` и любые поля `truth` по-прежнему строго запрещены.

Решение задаёт:
1. **Дефолтный априор узловой контактной проводимости $G_c(T_k)$** в `from_journal_and_passport()` (`adapter.py`): слабоинформативный инженерный GP-априор на $\beta_k = \ln(G_c(T_k) / 1\text{ Вт/К})$ в температурных узлах `knots_k` (`(4.0, 15.0, 60.0, 300.0) K` по умолчанию).
2. **Сохранение пола шума `eta_min = 0.95`** в `from_journal_and_passport()` (сглаженный softplus-пол масштаба шума $\eta$, не допускающий схлопывания оценённого шума наблюдения ниже паспортного уровня).
3. **Явный режим неэкранированной среды `unshielded_ambient_k`** (`adapter.py`, `cli.py`): задание постоянной радиационной границы $T_{\text{screen}} = \text{unshielded\_ambient\_k} \in [2.2, 330.0]\text{ K}$ (например, `300.0 K` при `passport["temperatures"]["screens"] == []`) вместо неявного отката на `T1`.
4. **Согласованность целевого апостериора и аудит чувствительности:** инвариант `nuts_prior_power == 1.0` в `run_sciml_offline()`, единый конечно-выборочный порог Вехтари $\min(0.7, 1 - 1/\log_{10}(\text{draws}))$, бюджет `is_draws = 2048` по умолчанию и fail-closed учёт коллапса/отказов в `posterior_sbc()` и `cli.py`.

## Рассмотренные альтернативы

1. **Прежний узкий плоский априор (`np.linspace(0.5, 2.5, k)` по `knots_k`, `beta_sd = 0.90`):**
   - Центрировал $G_c$ от $\exp(0.5) \approx 1.65\text{ Вт/К}$ при $4\text{ K}$ до $\exp(2.5) \approx 12.18\text{ Вт/К}$ при $300\text{ K}$ (диапазон центра $7.4\times$).
   - **Отклонён:** при $4\text{ K}$ завышает априорный центр относительно типичных криогенных болтовых контактов меди ($\sim 0.1\text{–}1\text{ Вт/К}$), а при $300\text{ K}$ занижает центр для высокопроводящих тёплых соединений ($\sim 20\text{–}100+\text{ Вт/К}$), искажая априорное смещение на краях диапазона.
2. **Температурно-зависимый слабоинформативный инженерный GP-априор (принято):**
   - Центр $\beta_0(T_k) = \ln(0.25) + 1.10 \cdot (\ln T_k - \ln 4.0)$ при `beta_sd = 1.05`, ядре `gp_kernel = "matern32"` и `gp_length_scale_lnt = 1.5`.
   - Покрывает центр от $0.25\text{ Вт/К}$ при $4\text{ K}$ до $\approx 28.9\text{ Вт/К}$ при $300\text{ K}$ (отношение $\approx 115.6\times$), с маргинальными 95% интервалами $\approx [0.032, 1.96]\text{ Вт/К}$ при $4\text{ K}$ и $\approx [3.69, 226]\text{ Вт/К}$ при $300\text{ K}$, без навязывания монотонности на каждую выборку (`beta_prior_monotonic_per_draw = False`).
3. **Чрезмерно широкий неинформативный априор (`beta_sd >= 2.5–3.0`) и снятие пола шума (`eta_min = 0.0`):**
   - **Отклонён:** при 22-мерной обратной задаче ODE на ограниченных окнах возбуждения уводит априорные траектории в жёсткие/нефизичные области ($G_c < 10^{-3}$ или $> 10^3\text{ Вт/К}$), ухудшает обусловленность MAP/PSIS-IS (`pareto_k`, коллапс весов) и допускает вырождение оценки шума $\eta$ ниже калиброванного пола.
4. **Неявный откат `T_screen = T1` для неэкранированных стендов вместо `unshielded_ambient_k`:**
   - **Отклонён для явной конфигурации стенда:** при $T_1 \approx 45\text{ K}$ и фактическом отсутствии экрана ($T_{\text{env}} \approx 300\text{ K}$) радиационный приток занижается на $>80\text{ Дж}$ за 120 с. Введён явный параметр `unshielded_ambient_k` (`screen_mode = "unshielded_ambient"`, SD смещения экрана `5.0 K` против `25.0 K` при legacy `T1`-откате и `0.50 K` при измеренном канале экрана); одновременное задание `unshielded_ambient_k` и непустого `passport["temperatures"]["screens"]` отклоняется с `ContractError`.

## Критерии выбора, физико-литературные оговорки и чувствительность

- **Научные и вычислительные критерии:** априор должен охватывать инженерный разброс контактной проводимости на $4\text{–}300\text{ K}$ с сохранением высокой априорной валидности траекторий (`prior_predictive_check` `valid_fraction >= 0.75`), не смещать масштаб шума (`eta_min = 0.95`), сохранять идентичность целевой плотности между MAP/IS и NUTS (`nuts_prior_power == 1.0`) и полностью протоколироваться в `adapter_meta` / `effective_run_options` отчёта `sciml_report.json`.
- **Оговорка о непереносимости литературных данных:** литература по медным контактам **не** устанавливает единого универсального степенного закона на всём диапазоне $4\text{–}300\text{ K}$: Dhuley (2019) охватывает $4.2\text{–}12\text{ K}$, Han et al. (2023) — $10\text{–}70\text{ K}$, Gmelin et al. (1999) приводят удельную проводимость $h$ на единицу площади (не переносимую в полное $G_c$ без площади контакта, шероховатости и усилия прижима), а Siddappa & Tariq (2023) демонстрируют немонотонное поведение в $50\text{–}300\text{ K}$. Поэтому `beta_prior` трактуется исключительно как слабоинформативный инженерный GP-априор на узловые $\ln G_c(T_k)$, а не как физический закон с жёсткими показателями степени, и `beta_prior_monotonic_per_draw` остаётся `False`.
- **Анализ чувствительности без утечки truth:** `from_journal_and_passport()` предоставляет явные параметры ширины и формы априора (`beta_sd`, `gp_kernel`, `gp_length_scale_lnt`, `knots_k`, `eta_min`, `unshielded_ambient_k`; последний также задаётся через `--unshielded-ambient-k` и `model.parameters.unshielded_ambient_k`), конструктор `BayesV2Model` принимает произвольные `theta0` и `prior_cholesky` для проверки сдвига центра, а `prior_sensitivity_audit()` оценивает чувствительность по степенному масштабированию априора $\gamma \in \{0.25, 1.0, 4.0\}$ (`prior_power`, дефолт `is_draws = 2048`). Все параметры априора фиксируются без доступа к `Tf_check` и каким-либо эталонным каналам.

## Способ проверки и критерии приёмки

Все проверки выполняются офлайн без утечки `truth` командами:
- `uv run --project python --offline ruff check --no-cache python/src python/tests`
- `cd python && uv run --offline --locked pytest -p no:cacheprovider -q tests/test_sciml_modular.py`

Ключевые проверяемые инварианты в `python/tests/test_sciml_modular.py`:
- **Априор $G_c(T)$ и пол шума (`test_physical_beta_prior_and_eta_min_defaults`):** `eta_min == 0.95`, `beta_prior_sd == 1.05`, `beta_prior_monotonic_per_draw is False`, `gc_knots[0] ≈ 0.25 W/K`, `gc_knots[-1] / gc_knots[0] >= 80.0`, `prior_predictive_check(..., draws=16, seed=0)["valid_fraction"] >= 0.75`.
- **Неэкранированный режим и баланс (`test_unshielded_ambient_300k_screen_and_legacy_t1_fallback`):** `T_screen = 300.0 K` (`screen_mode == "unshielded_ambient"`, `screen_fallback_to_t1 is False`), невязка энтальпийного баланса $< 1\text{ мкВт}$, запрет конфликта с `screens`, fail-closed статус `"rejected"` на урезанном бюджете.
- **SBC-знаменатели, коллапс и порог Вехтари (`test_posterior_sbc_computes_physical_theta_ranks_not_whitened_z`, `test_posterior_sbc_survives_zero_weight_collapse_one_weight_and_map_failure`, `test_vehtari_khat_threshold_and_is_validity_uses_finite_sample_limit`, `test_sciml_default_is_draws_budget_is_2048`):** раздельные знаменатели `requested` / `attempted` / `map_converged` / `computable` / `valid`, корректная обработка `collapsed_zero_weights`, `invalid_is` и `map_failed` (без превращения невычислимых реплик в промахи покрытия, `NaN` в `valid_only` при 0 валидных), `is_draws == 2048` по умолчанию в `prior_sensitivity_audit` и `posterior_sbc`, порог $\min(0.7, 1 - 1/\log_{10}(\text{draws}))$.
- **NUTS-таргет и fail-closed отчётность (`test_nuts_actual_seed_spy_prior_power_guard_and_backend_import_error`, `test_sciml_auto_escalate_nuts_opt_in_and_strict_default`):** отказ при `nuts_prior_power != 1.0` до записи `receipt.json`, однократное чтение входных байтов, фиксация `seed` / `init_rng_seed` и обязательная запись `sciml_report.json` (`overall_status == "rejected"`, код возврата `2`) при сбое NUTS (включая `--auto-escalate-nuts`, без тихого отката на IS).
