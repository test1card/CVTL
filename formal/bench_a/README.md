# Сертификат оконного баланса Bench A

Для всех 26 окон эталона `test_closed_form_step_and_off` верхняя граница абсолютной объектной невязки составляет **0,044905258912 мкВт** при критерии **≤ 1 мкВт**. Наибольшая граница получена на окне [26, 32] с. В отчёте каждому окну соответствуют пять границ в аттоджоулях (10⁻¹⁸ Дж), граница ошибки деления и суммарная граница в аттоваттах (10⁻¹⁸ Вт).

## Происхождение данных

`freeze.py` вызывает исходные pytest-фикстуры `bench_a` и `a_tight`, затем штатную функцию `window_balance`. Он сохраняет значения binary64 в шестнадцатеричном виде, включая числитель и возвращённую невязку. Проверяются точное наличие концов окна в сохранённой сетке и совпадение частного с возвращённым результатом. Включены все окна длиной 6, 12, 24 и 48 с, в том числе окна вокруг фронтов нагревателя в 11 и 29 с. Файлы расчёта и фикстуры закреплены ревизией `dbdd874e7bd9e5e6648ca407cf2b3734600a62f9`. [Фикстура](../../python/tests/conftest.py) · [Численный тест](../../python/tests/test_enthalpy_conservation.py) · [Оконный баланс](../../python/src/cvtl_v2/balance.py)

| Данные | SHA-256 |
| --- | --- |
| `window-inputs.json`, два совпавших запуска CPU с JAX/jaxlib 0.12.1, Diffrax 0.7.2 и NumPy 2.5.5 | `50487c9ebe1522b10d3f4f0677ee7671f40b182095036e9961491d09e61f1a41` |
| Воспроизводимый отчёт `certificates.json` | `7a603a03fbe0691c52760b0a1917ed32f5e8ea2e370fd42d3c78a87fbb4d8b46` |

## Расчёт границ

В эталоне температура ступени равна 15 К, начальная температура объекта 22 К и теплоёмкость объекта `C = 10 Дж/К`. Тепловая проводимость контакта `G` и фон `B` берутся как точные рациональные значения входных binary64 для 0,6 Вт/К и 0,2 Вт соответственно.

На каждом сегменте постоянной мощности `P` имеем `T_eq = 15 + (P+B)/G`, `x = G·dt/C` и `D = exp(−x)`. Решение уравнения `C·dT/dt = P+B−G·(T−15)` даёт конечную температуру `T_eq+(T_start−T_eq)·D`. Независимое интегрирование контакта на том же сегменте даёт `(P+B)·dt+C·(T_start−T_eq)·(1−D)`. Энтальпия меняется на `C·(T_b−T_a)`, фоновая энергия равна `B·(b−a)`, энергия нагревателя получается из пересечения окна с интервалом включения.

`check.py` использует точную рациональную арифметику библиотеки Python. Он заключает `D` между частичными суммами экспоненциального ряда до степеней 25 и 24 включительно, распространяет интервалы по сегментам и сравнивает каждый из четырёх энергетических каналов с его собственным интервалом. Округление числителя и деления оценивается по точным рациональным разностям сохранённых значений. Все публикуемые границы округляются вверх. Для короткого окна [26, 32] с ошибки ΔH и энергии контакта ограничены 134715795385 и 134715755528 аДж соответственно. Каждая входит в бюджет по модулю.

В Lean теорема `objectResidualBound` переводит четыре ошибки энергий, ошибку числителя и ошибку деления в границу невязки при положительной использованной длительности и точном объектном балансе. В стандартной библиотеке `checkerBounds` ограничивает предел сумм при явной предпосылке о сходимости. Опциональная теорема Mathlib `ratCheckerBounds_realExp` снимает эту предпосылку для экспоненты. Для любого рационального `0 ≤ x < 2` она доказывает, что точные рациональные границы после 24 итераций заключают между собой вещественное `exp(−x)`. Доказательство связывает рекуррентные значения с рядом по факториалам и переносит результат с вещественных чисел на рациональные. [Граница невязки](../Residual.lean) · [Огибающая ряда](ExpEnclosure.lean) · [Связь с вещественной экспонентой](BenchAReal.lean)

Для одного участка постоянной мощности при `C > 0` и `G > 0` теоремы `initialValue` и `segmentODE` проверяют начальную температуру и дифференциальное уравнение для приведённого выше решения. `segmentUnique` доказывает единственность значения на конце участка при непрерывности температуры на замкнутом отрезке и выполнении ОДУ внутри него. Это допускает скачки мощности в граничные моменты. `contactIntegral` по формуле Ньютона — Лейбница доказывает выражение для энергии контакта на участке. [Температура и контактная энергия участка](BenchAODE.lean)

Теорема `evaluateSolution` соединяет произвольное конечное число участков с неотрицательными длительностями, переносит конечную температуру на начало следующего участка и отождествляет сумму контактных энергий с интегралом потока. Теорема `windowFromPrefixes` доказывает нулевую невязку при вычитании двух накопленных бюджетов с общего начала.

Для полного профиля Bench A теорема `benchA_anyWindow` выводит баланс из одной траектории для любого вещественного окна `0 ≤ a ≤ b ≤ 48`. Оба префикса получаются отсечением участков в точках `a` и `b`. Вклад нагревателя равен `2·max(0, min(b,29)−max(a,11))` Дж. В частности, на окне [26, 32] с нагреватель передаёт 6 Дж до выключения, а фон добавляет `6·B` Дж. Численный отчёт по 26 строкам, привязку к значениям binary64, выполнение интервальных операций и округление границ проверяет Python. [Баланс составного окна](BenchAWindow.lean)

Для полного окна [0, 48] с [BenchAEndpoint](BenchAEndpoint.lean) использует тот же аналитический профиль и точные диадические значения из архива. LeanCert в режиме проверки ядром заключает конечную температуру между **16,41159812886537 и 16,41159812886539 К**. Отдельно Lean выводит, что расхождения сохранённых изменения энтальпии и контактной энергии с этим решением каждое меньше **1,1 нДж**. Для среднего контактного потока это меньше **2,30·10⁻¹¹ Вт** на данном окне. Граница относится к сравнению конкретных сохранённых значений с аналитической моделью.

## Воспроизведение

Из корня репозитория в окружении Python 3.12 с зависимостями из `python/uv.lock` выполните команды ниже. Для проверки одного архивного файла через `check.py` достаточно стандартной библиотеки Python. Команды сохраняют производные материалы в `.local/formal/bench_a`.

```bash
out=.local/formal/bench_a
py=.local/formal/pyenv/bin/python
lean=.local/formal/mathlib/lean/bin/lean
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
"$py" formal/bench_a/freeze.py "$out/replay.json"
cmp formal/bench_a/window-inputs.json "$out/replay.json"
"$py" formal/bench_a/check.py formal/bench_a/window-inputs.json "$out/certificates.json"
sha256sum formal/bench_a/window-inputs.json "$out/certificates.json"
"$py" -m pytest -q -p no:cacheprovider python/tests/test_enthalpy_conservation.py::test_closed_form_step_and_off

"$lean" -DwarningAsError=true -R formal -o "$out/WindowBalance.olean" formal/WindowBalance.lean
LEAN_PATH="$out" "$lean" -DwarningAsError=true -R formal formal/Residual.lean
"$lean" -DwarningAsError=true -R formal/bench_a formal/bench_a/ExpEnclosure.lean
```

### Опциональная проверка экспоненты, решения ОДУ и оконного баланса

Проверенная версия — официальный Lean 4.35.0 с Lake и Mathlib v4.35.0, ревизия `56a005855ea17e0b0958f73ec801ae140b0a1679`. Команды используют локальную распаковку официального релиза Lean в `.local/formal/mathlib/lean` и checkout Mathlib в `.local/formal/mathlib/mathlib4`. Первая загрузка кеша Mathlib требует доступа к сети. Из корня репозитория выполните:

```bash
root=$PWD
export PATH="$root/.local/formal/mathlib/lean/bin:$PATH"
export XDG_CACHE_HOME="$root/.local/formal/mathlib/cache"
(
  cd "$root/.local/formal/mathlib/mathlib4"
  test "$(git rev-parse HEAD)" = 56a005855ea17e0b0958f73ec801ae140b0a1679
  lake exe cache get Mathlib/Analysis/SpecialFunctions/Exponential.lean \
    Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean \
    Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean \
    Mathlib/Topology/Order/IntermediateValue.lean \
    Mathlib/Topology/Algebra/Ring/Real.lean \
    Mathlib/Analysis/Real/Sqrt.lean \
    Mathlib/Tactic/FieldSimp.lean Mathlib/Tactic/Linarith.lean Mathlib/Tactic/Ring.lean \
    Mathlib/Analysis/SpecialFunctions/Log/Basic.lean \
    Mathlib/MeasureTheory/Measure/Typeclasses/Probability.lean \
    Mathlib/Analysis/Calculus/MeanValue.lean
)
bash formal/verify_mathlib.sh
```

Для дополнительной проверки [BenchAEndpoint](BenchAEndpoint.lean) подготовьте отдельный checkout LeanCert на коммите `44b323a0d6af00211d5013f6e021432db032087c` с тем же Lean 4.35.0. В этом checkout выполните `lake build LeanCert.Tactic`, затем из корня CVTL запустите `LEANCERT_ROOT=/абсолютный/путь/к/leancert bash formal/verify_mathlib.sh`.
