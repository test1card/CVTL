# ADR 0017. Модульная архитектура SciML (`cvtl_v2.sciml`) и единый контур пригодности

Статус — принято для Python-контура v2 (`v2/sciml-core`). Основание — [дорожная карта v2](../ROADMAP_V2.md) и результаты сквозного аудита монолита `bayes_v2.py` (~3000 строк).

## Граница и мотивация

- `BayesV2Model` решает **объектную** обратную задачу (`boundary == object_to_stage2`, заданная `T2`, цели `q_c` и `q_c − B_об`). Он не подменяет динамическую модель 2-й ступени (`Q_2(T_2)`, `C_s2_eff(T)`), которая остаётся отдельной постановкой в `thermal.py` / `balance.py`.
- Монолит `bayes_v2.py` объединял в одном файле гладкую термодинамику NIST, непрерывный OU-фильтр Калмана, ODE-модель, оптимизатор MAP/PSIS/NUTS, диагностики/SBC и адаптер `journal v1 + passport v1`. Это усложняло ревью, тестирование границ и повторное использование физического ядра.

## Решение (строгий ациклический DAG модулей)

Реализация разложена в пакет `python/src/cvtl_v2/sciml/` без численного дрейфа, а `cvtl_v2.bayes_v2` сохранён как обратно-совместимый фасад:

| Модуль | Ответственность |
|---|---|
| `sciml/physics.py` | Гладкие $c_p(T)$, $H(T)$, $T(H)$ (NIST Cu/SS304, нагреватели), $k_{\text{Cu}}(T; \text{RRR})$ (Hust–Lankford Mono 177), PCHIP и базис натурального кубического сплайна |
| `sciml/observation.py` | Многоканальный непрерывный OU + белый фильтр Калмана (`obs_times_s`), событийное расписание и генератор синтетического шума |
| `sciml/model.py` | GP-априор (`build_gp_prior_cholesky`), `BayesV2Model` (форвард ODE, цели `q_c` и `q_c − B_об`, log-likelihood, AD/GN-якобиан), `evaluate_targets_batch` |
| `sciml/inference.py` | `fit_map_laplace_v2`, `_psis_khat` + порог Vehtari, точечно-массовые `weighted_quantiles` (Hyndman–Fan type 2), `laplace_student_t_is`, `sample_preconditioned_nuts` (опциональный extra `nuts`) |
| `sciml/diagnostics.py` | `prior_predictive_check`, `prior_sensitivity_audit`, `residual_and_ppc_diagnostics`, `posterior_sbc` и единый слой решений **`assess_inference_suitability()`** |
| `sciml/adapter.py` | Канонически валидируемый вход `from_journal_and_passport()` (`validate_journal` + `validate_passport` + `heater_sense` + полная изоляция `Tf_check`) |
| `sciml/cli.py` / `__main__.py` | Офлайн-CLI `python -m cvtl_v2.sciml`: проверка контрактов, криптографическая квитанция `receipt.json` (SHA-256), запуск оценивателя и запись замороженного `sciml_report.json` |

## Альтернативы

1. **Оставить монолит `bayes_v2.py`:** отклонено — затрудняет независимую проверку физики, адаптера и гейтов пригодности.
2. **Включить нейронный UDE (`v2/agent-ude-4b`) в основное ядро C1:** отклонено — на первом живом C1 приоритет у физически проверяемого энтальпийного оценивателя с честными интервалами; UDE остаётся отдельной моделью сравнения.
3. **Убрать фасад `bayes_v2.py`:** отклонено — сохранение фасада обеспечивает нулевую поломку существующих тестов и исследовательских скриптов.

## Критерии и способ проверки

- **Нулевой дрейф:** все существующие тесты `test_bayes_v2.py`, `test_enthalpy_conservation.py`, `test_contact_flow_parity.py` и `test_sciml_modular.py` проходят без изменений численных порогов.
- **Fail-closed пригодность:** `assess_inference_suitability()` разделяет `computational_ok`, `identifiability_ok` и `metrological_ok` (`suitable` / `diagnostic_only` / `rejected`), гарантируя, что `is_valid=False`, несошедшийся MAP, дивергенции/невалидные `R-hat` NUTS или неидентифицируемый масштаб никогда не выдаются как пригодный интервал.
- **Строгая граница цели:** `run_sciml_offline()` принимает только `target_quantity == "q_c"` и `boundary_mode == "stage2_boundary"`, и инвариантен к отложенному каналу `Tf_check`.
