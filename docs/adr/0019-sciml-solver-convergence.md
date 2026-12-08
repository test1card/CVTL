# ADR 0019. Детерминированная градуированная сетка (`StepTo`), выбор ESDIRK-решателя (`kvaerno3`/`kvaerno5`) и сходимость MAP/AD в `cvtl_v2.sciml`

Статус — принято для Python-контура v2 (`v2/sciml-core`). Основание — [ADR 0017](0017-sciml-modular-architecture.md), диагностика несогласованности `AD vs FD`, медлительности `value_and_grad` и несходимости `fit_map_laplace_v2` на синтетических данных `BayesV2Model` и 3D Ansys `T1` (`transient_T1_exact_tet10.csv`, без утечки эталонных каналов `q_contact_W`, `H_C1_J`, `Tf_check_K`).

## Граница и диагноз первопричин

Изменения строго ограничены исследовательским SciML-контуром (`python/src/cvtl_v2/sciml/{physics,model,inference,adapter,cli}.py`). Аппаратные Rust-крейты, `config/simulator.yaml`, `tools/contact_flow/` и контракты `journal v1` / `passport v1` не затрагиваются; инвариант энтальпийного баланса $\le 1\text{ мкВт}$ и точное поинтервальное сохранение энергии нагревателя сохранены.

Исследование на 30-ступенчатом профиле `T1` (`grid_step_s=100 s`, $t \in [0, 3568]\text{ с}$, 22 параметра) и на синтетической 4-узловой модели выявило четыре независимые причины:

1. **Переключения шага `PIDController` разрушают гладкость $\log p(z)$ для FD, L-BFGS-B и HMC/NUTS.** При `DirectAdjoint` Diffrax дифференцирует при замороженной последовательности шагов (`rev_vs_fwd ~ 1e-16`), тогда как конечные разности (`verify_gradient_ad_vs_fd`, `exact_hess`) и линейный поиск L-BFGS-B сдвигают $z \to z \pm \varepsilon e_i$, вызывая переключение числа/величины шагов и скачок численной ошибки $O(\text{rtol}\cdot T) \times N_{\text{obs}}/\sigma^2$. Это давало расхождение `AD vs FD` `27.4%` при `rtol=1e-6` и `3.26e-3` (`max_abs=86.7`) при `rtol=1e-8`, а также создавало шумовой пол для Wolfe line search (`gnorm ~ 0.5–50`, `converged=False`).
2. **Ложные отказы `optx.Newton` на машинном округлении `float64`.** Жёсткие пороги `rf_rtol = min(rtol*1e-2, 1e-10)`, `rf_atol = min(min_atol*0.1, 1e-12)` на приращениях стадий $k_i = y_i - y_0$ при полной энтальпии $H \sim 10^2\text{–}10^3\text{ Дж}$ требовали точности ниже уровня округления `decode(H0 + k_i)`, порождая 5–11x лишних отказов шага (`rej=196` на `T1`, `rej=36` vs `7` на 2-ступенчатом тесте).
3. **Избыточная стоимость `Kvaerno5` (6 неявных стадий) + 30 сбросов на скачках + `decode` 6×GL8.** На `T1-100s` адаптивный `Kvaerno5` делал `2013` принятых и `196` отклонённых шагов (`1x fwd = 1040 ms`, `1x value_and_grad = 2968 ms`). Внутри `rhs` обращение энтальпии `decode`/`decode_mixed` (6 итераций Ньютона × 8-точечная GL) занимало $>60\%$ времени.
4. **Хрупкость `fit_map_laplace_v2`.** `ftol=1e-12` при `lbfgs_maxiter=80` без чистого рестарта останавливал L-BFGS-B после неудачных проб на границе области; в Фазе 2 отказ конечной разности `exact_hess` прерывал полировку (`newton_steps=0`) вместо отката на гарантированно СПД матрицу Гаусса–Ньютона `gn_mat(z)`.

## Решение

1. **Детерминированная градуированная сетка (`step_mode="fixed"`, по умолчанию) + `dfx.StepTo` в `model.py`:**
   - `_build_graded_step_grid(times, jumps, max_dt_s, n_sub_jump)` включает все узлы `times`, строит геометрический пограничный слой после $t_0$ и каждого скачка мощности (`dt_lo = min(2 ms, 0.02*seg)` до `dt_hi = min(0.5*seg, 5 s)`), и дробит интервалы крупнее `max_dt_s` (масштабируется с `grid_dt` и `rtol`).
   - В `_clamp_jump_step` для обоих решателей (`_JumpKvaerno3`, `_JumpKvaerno5Fixed`) принудительно сбрасывается FSAL (`made_jump |= at_jump`) и зажимается интервал мощности на узлах `jumps`, обеспечивая поинтервальное сохранение энергии нагревателя $\sim 2\cdot 10^{-7}\text{ мкВт}$ и энтальпийный баланс $\sim 10^{-8}\text{ мкВт}$.
   - Сохранён режим `step_mode="adaptive"` (с округло-устойчивыми порогами `Newton`, `root_find_max_steps=16` и жёстким PI-контроллером `pcoeff=0.4, icoeff=0.3`).
2. **Выбор решателя `solver: "kvaerno5" | "kvaerno3"` в `BayesV2Model`, `from_journal_and_passport`, `cli.py`:**
   - По умолчанию `solver="kvaerno5"` (5-й порядок, 100% валидность априорных проверок и сходимость $\|g(10^{-8}) - g(10^{-9})\|/\|g(10^{-9})\| < 10^{-6}$ без изменения существующих тестов).
   - Опция `solver="kvaerno3"` (3 неявные стадии, $c_i \le 1$, без перелёта $c_2=1.2303$) обеспечивает 15.3x ускорение `value_and_grad` и наибольший бассейн сходимости для BlackJAX NUTS на 3D Ansys `T1`.
3. **Ускорение `decode` / `decode_mixed` / `decode_h` в `physics.py`:**
   - Переход с 6×GL8 на 4 итерации Ньютона × 5-точечная квадратура Гаусса–Лежандра (`_GL5`) с объединённым вычислением точек для смешанного узла Cu+SS304 (точность обращения $< 2.5\cdot 10^{-12}\text{ К}$, без потери точности энтальпии).
4. **Надёжность `fit_map_laplace_v2` в `inference.py`:**
   - `lbfgs_maxiter=120`, `ftol=1e-14`, `maxcor=30`, единичный чистый рестарт L-BFGS-B при ранней остановке с `gnorm > tolerance`, и откат Фазы 2 на `gn_mat(z)` при не-конечном `exact_hess`.

## Рассмотренные альтернативы

1. **Только ослабление `Newton` в адаптивном `PIDController`:** отклонено как основное решение — снижает число отказов шага, но `AD vs FD` на `T1-100s` остаётся `4.55e-3` (`passed_1e5=False`) и скорость `value_and_grad` остаётся $>1\text{ с}$. Сохранено как улучшение `step_mode="adaptive"`.
2. **`dfx.VeryChord` / `_RoundoffAwareChord` вместо `optx.Newton` на `Kvaerno5`:** отклонено — заморозка якобиана на 6 стадиях вызывала `~950` отказов шага на 100-секундном тесте и 47 с компиляции.
3. **Замена кусочно-постоянной мощности на гистосплайн (`CubicSpline` от $E_{\text{cum}}$) по умолчанию:** отклонено — нарушает контракт точной ZOH-реконструкции импульсов и ступенек (`test_bayes_v2.py` 0.2 с импульс).
4. **`jax.vmap` вместо `jax.lax.map` для батчей на CPU:** отклонено — бенчмарк на `StepTo-K3` показал `205.3 ms/eval` у `lax.map` против `266.1 ms/eval` у `vmap` для `22x value_and_grad` из-за лучшей локальности кэша CPU.

## Проверка и измеренные метрики (`T1-100s`, 30 скачков, 22 параметра)

| Конфигурация | `1x fwd` | `1x val+grad` | `bal` (мкВт) | `AD vs FD (1e-5)` | Synthetic MAP | 3D Ansys `T1` MAP | 3D Ansys PSIS-IS (512) |
|---|---|---|---|---|---|---|---|
| Baseline (`kvaerno5`, `adaptive`, `rtol=1e-8`) | 1040.4 ms | 2967.8 ms | $2.5\cdot 10^{-8}$ | `3.26e-3` (`False`) | `conv=False` (`gnorm~0.5`) | `conv=False` (`gnorm~50`) | `valid=False` |
| `kvaerno5`, `fixed` (`max_dt=15, n_sub=6`) | 117.5 ms (**8.9x**) | 338.6 ms (**8.8x**) | $1.4\cdot 10^{-8}$ | `1.39e-10` (`True`) | `conv=True`, `nd=1.73e-3` | `conv=True`, `nd=1.21e-3` | `khat=0.337`, `ess=118.3` |
| `kvaerno3`, `fixed` (`max_dt=15, n_sub=6`) | 63.5 ms (**16.4x**) | 193.7 ms (**15.3x**) | $1.1\cdot 10^{-8}$ | `1.31e-10` (`True`) | `conv=True`, `nd=2.34e-3` (58.9 s) | `conv=True`, `nd=1.20e-5`, `|g|=1.74e-5` (62.9 s) | **`valid=True`, `khat=0.262`, `ess=130.0`** |

Рекомендованные аргументы для 12-ядерного прогона BlackJAX NUTS на `omarchy`: `BayesV2Model(..., solver="kvaerno3", step_mode="fixed", max_dt_s=15.0, n_sub_jump=6)` (или через `from_journal_and_passport(..., solver="kvaerno3", step_mode="fixed")`).

## Критерии приёмки

- `verify_gradient_ad_vs_fd(..., eps=1e-5)` возвращает `passed_1e5 == True` (`rel_l2_error < 1e-5`) и `passed_rev_vs_fwd_1e7 == True` для `kvaerno3` и `kvaerno5`.
- `fit_map_laplace_v2` возвращает `converged == True` (`min_hessian_eig > 0`, `newton_decrement <= 5e-3`) на корректно специфицированной 4-узловой синтетике и на 3D Ansys `T1`.
- Энтальпийный баланс $\le 1\text{ мкВт}$ и поинтервальная консервация энергии нагревателя $\le 0.01\text{ мкВт}$ выполняются для обоих решателей.
- Все существующие тесты `cd python && uv run --locked pytest -q` и линтер `ruff check src tests` проходят на 100%.
