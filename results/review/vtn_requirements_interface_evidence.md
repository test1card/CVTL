# VTN requirements: interface and dataflow evidence (read-only)

Дата среза: 2026-11-14. Проект: `/Users/vladimir/Projects/CVTL`.
Назначение: фактическая справка для нового документа требований. Это не ревью физики,
не оценка ячеек и не повторная проверка выводов; только существующий интерфейс, единицы,
определения времени и поток данных. Runtime, `docs/`, данные и сервер не затрагивались.

Прочитано: `AGENTS.md`; `tools/virtual_experiment/coupled_cooldown/protocol_pilot.py`
(1–1142); `vtn_continuation_engine.py` (1–275); `run_stationarity_continuation.py` (1–459);
`run_weekend_matrix.py` (1–225); `run_weekend_expansion.py` (1–180); `model.py` (1–142);
`mass_steady.py` (1–90); `steady_tail.py` (1–85); `apiezon_bridge.py` (1–80);
`unlimited.py` (1–80); `run.py` (1–60); `test_protocol_pilot.py` (1–291).

---

## 0. Что важно знать до чтения требований

1. Имён `observation_arrays`, `online_observed`, `observed_energy` в коде **нет**. AST-обход
   всех `FunctionDef` в `protocol_pilot.py` и поиск по всему дереву проекта (включая `.local/`)
   не находят ни одного вхождения. Реальные символы перечислены в §1; требования должны
   ссылаться на них.
2. Виртуальный поток считается по **снятой (delivered) температуре fixture**, замороженной
   на такт, а не по истинному состоянию fixture (§6).
3. Контроллер получает `Tv` из **истинного состояния модели**, а `T2`/`Tf` — из последнего
   доставленного отсчёта (§5). Это разные источники в одном такте.
4. Оценщик всегда работает с `Protocol("free","free")`: он не использует `Tv`, мост или
   `virtual_bridge_energy_j`. Связь с генератором — только через массы, таблицы, карту и
   множители сценария (§7).
5. Truth-интегралов девять; оконных потребителей у них два (`contact_energy_j`,
   `cooling_energy_j`). `virtual_bridge_energy_j` и `heater_energy_j` не имеют оконного
   экспорта (§8).

---

## 1. Существующие символы вместо названных в задании

| Названо в задании | Фактический символ | Строки | Роль |
|---|---|---|---|
| `observation_arrays` | `observation_grid` | 204–222 | создаёт 8 массивов наблюдений и три потока шума |
| `observation_arrays` (заполнение) | `fill_observations` | 318–344 | синтезирует `T1/T2/Tf` и `U/I` на каждом такте |
| `online_observed` | `delivered_temperature` + такт `simulate_trajectory` | 165–171, 373–383 | выбирает последний доставленный отсчёт на границе такта |
| `observed_energy` | inline в `estimate_windows` | 593, 600, 623 | `power = voltage_v * current_a`, затем трапеция |
| `estimate_windows` | `estimate_windows` | 588–685 | 22 поля окна + 8 массивов `*_eligible` / `*_first` |
| `truth_windows` | `truth_windows` | 692–715 | 5 полей: `cell`, `strict`, `extension_code`, `q_c`, `Q2` |

`observation_grid` объявлена на 204, `delivered_temperature` на 165, `command_request` на 174,
`fill_observations` на 318, `integrate_observed` на 578, `estimate_windows` на 588,
`truth_windows` на 692, метод `PilotModel.powers` на 126 (проверено AST, см. §10).

---

## 2. Время: measurement / aperture / delivery / use

| Понятие | Поле или константа | Определение | Строки |
|---|---|---|---|
| measurement time | `obs["time_s"]` | `i * OBS_STEP_S`; `t=0` — старт из 300 К | 26, 204–206, 356–358 |
| sampling period | `OBS_STEP_S = .4` | с; сетка наблюдений | 27 |
| command tick | `TICK_S = 2.` | с; интервал ODE и команды | 26 |
| temperature aperture | `APERTURE_S = .10` | с; окно `[max(t−a,0), t]`, 3 узла Гаусса–Лежандра | 28, 45, 324–337 |
| U/I aperture | `IV_APERTURE_S = .021` | с; то же окно для `voltage_v`, `current_a` | 29, 326 |
| temperature delivery | `obs["temperature_delivery_s"]` | `time_s + .207`; `.373` при `scenario.missing & (index+1)%20==0` | 218 |
| U/I delivery | `obs["iv_delivery_s"]` | `time_s + .021` | 219 |
| control lookback | — | `times >= t − 6.` и `delivery <= t`; возраст > 2 с → данных нет | 167–170 |
| control window | `current_obs` | последние 16 отсчётов = 6.4 с | 376 |
| window release | `est["delivery_s"]` | `max` по присутствующим отсчётам окна от `max(temperature_delivery_s, iv_delivery_s)` | 595, 619 |
| window duration | `est["duration_s"]` | `time[end] − time[begin]`, т.е. 6/12/24 с на сетке 0.4 с | 613, 495 |
| truth time | `truth["time_s"]` | неравномерная плотная сетка: 0.1 с + узлы решателя + экстремумы кубики | 230–273 |

Следствия, важные для требований:

- Записанное значение — **среднее по апертуре**, а не мгновенный отсчёт. Апертура
  заканчивается в `measurement time`; обе апертуры короче `OBS_STEP_S` и не пересекают
  границу такта (комментарий 320–321).
- `delivery_s` окна — это время **последнего** доставленного отсчёта окна, а не `end_s`.
  Тест фиксирует `delivery_s = 6.4 + .207` для 6-секундного окна с началом в 0
  (`test_protocol_pilot.py:185`).
- Энергия окна интегрируется по `time_s` (времени измерения), а не по `delivery_s`
  (600, 623–625). Радиус `timing` использует худшую задержку `.373` с (654).
- Поскольку `.207` и `.373` меньше `OBS_STEP_S`, на границе такта самый новый доставленный
  отсчёт — обычно `t − .4` с (возраст 0.4 с), при NaN — `t − .8` с и т.д. до порога 2 с.
  Это вывод из 167–170 и 218, а не измерение.

---

## 3. Схема наблюдений: поля, единицы, шум

`observation_grid` (204–222) создаёт ровно восемь массивов:

| Поле | Единица | Источник |
|---|---|---|
| `time_s` | с | сетка 0.4 с |
| `temperature_delivery_s` | с | `time_s + temp_delay` |
| `iv_delivery_s` | с | `time_s + .021` |
| `stage1_k` | К | апертурное среднее истинной `T1` + шум |
| `stage2_k` | К | апертурное среднее истинной `T2` + шум |
| `fixture_k` | К | апертурное среднее истинной `Tf` + шум |
| `voltage_v` | В | `sqrt(heater * R(Tf))`, апертура, мультипликативный шум |
| `current_a` | А | `sqrt(heater / R(Tf))`, апертура, мультипликативный шум |

`vtn_k` в наблюдениях **отсутствует**: `Tv` не измеряется и не доставляется.

Шум (205–219), всё — константы кода, не оценки:

- смещения температур: `N(0,.005)` (скаляр) + `N(0,.009,size=3)` К, постоянные на прогон
  и канал;
- дрейф: `U(−.005,.005) * min(t/COMMON_S,1)` К, общий для трёх температурных каналов;
- белый шум температур: `N(0,.002)` К на отсчёт и канал;
- U/I: мультипликативный `1 + U(−.0025,.0025,2)` (постоянный на канал) плюс белый
  `N(0,.0005)` (безразмерный) на отсчёт;
- пропуски: `scenario.missing & (index+1)%97==0` → `NaN` одновременно во всех пяти каналах
  (217, 342);
- в `t=0`: `T1=T2=Tf=300+noise_t[0]`, `V=I=0` (356–358).

`COMMON_S = 9000` с (31) — не только насыщение дрейфа: по значению он совпадает с
`CUT_S = 9000` (496), который задаёт границу `cut` в отчётности.

---

## 4. Обработка обеих ветвей

### 4.1 Две ветви синтеза сенсоров (`fill_observations`, 324–344)

| | температурная ветвь | ветвь U/I |
|---|---|---|
| апертура | `APERTURE_S = .10` с | `IV_APERTURE_S = .021` с |
| вход | истинные `T1,T2,Tf` из плотного решения | `Tf` в узлах апертуры + применённый `heater` |
| формула | среднее Гаусса трёх температур | `R = interp(Tf,[4,300],[8,10])` Ом; `V=sqrt(P·R)`, `I=sqrt(P/R)` |
| шум | аддитивный, К | мультипликативный, безразмерный |
| пропуск | `NaN` | `NaN` |
| потребитель | контроллер (`T2`,`Tf`) и оценщик | **только оценщик** (593) |

`V·I = heater · n_V · n_I` после применения шумовых множителей, т.е. мощность
восстанавливается только в среднем;
шум входит произведением двух каналов. При `heater=0` обе величины строго 0
(произведение 0 на шумовой множитель). Мощность в U/I — **применённый** heater, не
`request` (433 передаёт `heater`).

### 4.2 Две ветви управления (`command_request`, 174–196)

| family | вход | формула | строки |
|---|---|---|---|
| `free` | — | `0` | 175–176 |
| `profile` | `T2` последнего доставленного отсчёта | `amplitude * interp(T2, [2.8…300], [0…0])` | 181–184 |
| `rate` | ≥3 доставленных `T2` | ОЛС-наклон по `T2`, нормированный на темп зоны | 185–192 |
| `vtn` | `Tv` (истинный) и `Tf` (доставленный) | `model.bridge(Tv, Tf)` | 193–196 |

Общая для всех ветвей деталь: `delivered_temperature` требует конечными **и** `stage2_k`,
**и** `fixture_k` (168). Поэтому пропуск в канале fixture обнуляет и `profile`/`rate`,
хотя они используют только `T2`.

---

## 5. Откуда контроллер реально получает Tv / Tf / T2

| Величина | Источник в такте | Строки | Свойства |
|---|---|---|---|
| `Tv` | `model.temperatures(state[:node_count])[3]` | 378 | истинное состояние VTN-узла; без шума и задержки; в наблюдениях отсутствует |
| `T2` | `obs["stage2_k"][indices[-1]]` | 180 | последний доставленный; шум + задержка; возраст обычно 0.4 с |
| `Tf` | `obs["fixture_k"][indices[-1]]` | 193, 379 | тот же механизм; используется и как граница моста |

`indices = delivered_temperature(t, current_obs)` (165–171). Если индексов нет или возраст
последнего > 2 с — `request = 0` (178–179), а `fixture := vtn` (380–382), т.е. обмен
замораживается. Для `vtn` вне диапазона `model.grid` — `request = 0` (194–195) и тот же
`fixture := vtn` (380).

Применение команды отделено от запроса: `heater_command` (199–201) сначала клиппирует
`request` в `[0, 30]` Вт, затем ограничивает шаг ±4 Вт за такт 2 с. Поэтому
`truth["command_w"]` (применённое) ≠ `truth["command_requested_w"]` (запрошенное), и
`truth["heater_w"]` — применённое. Дефициты считаются в 429–431 и 485–487.

Для `vtn` запрос равен **мгновенной мощности моста** на границе такта: отдельного закона
управления, интегратора или уставки нет, обратная связь возникает только через физику моста.
`request` может быть отрицательным; тогда `applied_heater` даёт 0. Нагрев идёт только в fixture-узел; VTN нагревается через мост.

---

## 6. Виртуальная энергия: истинный fixture или снятый?

Ответ: **снятый (delivered) `fixture_k`, замороженный на весь такт**. Цепочка:

1. `simulate_trajectory:379` — `fixture = current_obs["fixture_k"][available[-1]]`.
2. `solve_interval:287–289` — `derivative` вызывает `model.powers(values, heater, fixture)`;
   значение неизменно на всём интервале `[start, end]`.
3. `PilotModel.powers:131` — `virtual_flow = self.bridge(extra[0], observed_fixture)` где
   `extra[0]` — истинная `Tv` из состояния.
4. `powers:137–143` — `changes[3] = -virtual_flow`; `changes[2] = heater − contact + rf`;
   слагаемого `+virtual_flow` в fixture **нет**.
5. `virtual_bridge_energy_j` — интеграл этого гибридного потока:
   `∫ bridge(Tv_true(t), Tf_obs_frozen) dt` (40–44, 143, 466).

Следствия (структурные, без числовых оценок):

- Истинная `Tf` живёт своей ODE и не чувствует VTN; мост — односторонний обмен с
  измеренной границей. `net_energy` (145–152) повторяет `powers`, поэтому
  `energy_check_j` (488–489) сходится поузлово, но не проверяет переток VTN↔fixture:
  при `virtual_flow ≠ 0` сумма изменений энтальпий узлов не обязана быть нулевой.
- `virtual_bridge_energy_j` — не «истинная» виртуальная энергия и не «наблюдённая»:
  это гибрид `Tv` (истинная) × `Tf` (снятая, замороженная, с шумом/задержкой/пропусками).
- При отсутствии свежего отсчёта или выходе `Tf` из `grid` мост тождественно 0
  (`bridge(vtn, vtn) = 0`), и `virtual_bridge_energy_j` перестаёт расти.
- Значение `fixture`, реально переданное в мост на каждом такте, **нигде не
  экспортируется**. В truth есть истинная `fixture_k` и `command_w`, но не «Tf, попавшая в
  мост». Восстановить её из `observations.npz` можно только повторив правило 379 и
  `delivered_temperature`. Для прошлых отрезков продолжения это невозможно: их
  `observations.npz` удаляется при завершении следующего отрезка (`prune_old_checkpoint`,
  `run_stationarity_continuation.py:210–215`).
- Продолжение использует ровно ту же цепочку: `vtn_continuation_engine.py:166–170`, затем
  `solve_interval` на 179. В re-play-части архива команда берётся из архива (173–177), но
  `fixture` по-прежнему из наблюдений.

---

## 7. Связь номинальной тепловой модели оценщика с истинным генератором

Оценщик всегда строится как `PilotModel(..., Protocol("free","free"))`; `virtual=False`,
`bridge_scale=0`. Он не использует `Tv`, мост и виртуальные интегралы. Общими с генератором
остаются классы и таблицы, различаются множители сценария.

| Параметр | Истинный генератор | Номинальный оценщик | Строки |
|---|---|---|---|
| массы stage1/stage2 | `calibration["mass_kg"]` | те же | 78–80 |
| масса fixture | `FIXTURE_KG = .972` кг | та же | `mass_steady.py:22` |
| контактный закон | `EqualContacts` (Apiezon) | тот же класс | 76 |
| множитель контакта | `scenario.contact` | `1.0` (`Scenario("nominal")`) | 84 |
| площади излучения stage1/stage2 | `loaded_area * scenario.radiation` | `loaded_area * 1.0` | 88–93 |
| площадь fixture | `scenario.fixture_area` | `scenario.fixture_area` **только в `score_job`**; в остальных двух местах `0` | 92, 867, 172, expansion:127 |
| амплитуда stage2 storage | `calibration * scenario.storage * (1 − hidden[0])` | `calibration * 1.0` | 86–87 |
| hidden-узел | `amplitude * hidden[0] * weight`, `tau` | отсутствует | 103–108 |
| карта охлаждения | `WarmMap(CoupledMap())` | та же | 77 |
| VTN-узел | `protocol.mass`, `bridge_scale` | отсутствует | 98–102 |

Три разных места построения номинальной модели:

- `score_job:867` — `Scenario("nominal", 0, fixture_area=scenario.fixture_area)`: **единственное**
  место, где истинная `Af` попадает в оценщик (важно для `control-storage`,
  `protocol_pilot.py:821–822`).
- `run_stationarity_continuation.py:172` — `Scenario("nominal", 0)` без `fixture_area`
  (Af = 0).
- `run_weekend_expansion.py:127` — `Scenario("nominal", 0)` без `fixture_area` (Af = 0).

`known_thermal` диагностика (`score_job:880–884`) строит `PilotModel(calibration, scenario,
Protocol("free","free"))` с **истинным** сценарием, но `hidden=(0,0)` по умолчанию. Поэтому:

- для `hidden`-прогонов (`GENERATORS = {"nominal": (0,0), "hidden": (.10,10.)}`,
  `run_weekend_expansion.py:29`; `HIDDEN_OPTIONS = ((.10,10.),(.25,30.))`,
  `protocol_pilot.py:824`) даже `known_thermal` не воспроизводит разделение ёмкости:
  истинная видимая stage2 = `amp*storage*(1−h)`, а `known_thermal` = `amp*storage`;
- `known_thermal` считается только при `not hidden[0] and digest is not None and not fine`
  (880) и сохраняется лишь как `scores["known_thermal"]` + `cells-known-thermal.csv`;
  массива оценок для него нет.

`run_weekend_matrix.ScaledPilotModel` (74–87) умножает `areas[:2]` только для
`MatrixScenario`; номинальная модель строится с базовым `Scenario` и остаётся нескейленной —
это заявлено в комментарии `install_adapter` (83–87).

---

## 8. Truth-интегралы: что уже есть

Все — накопленные от `t=0`, Дж; производные задаются в `PilotModel.powers` (126–143) и
интегрируются решателем; `heater_energy_j` интегрируется аналитически по такту (409, 459).

| Поле | Что интегрирует | Строки |
|---|---|---|
| `stage1_cooling_energy_j` | `q1` — мощность карты на stage1 | 40–44, 143 |
| `cooling_energy_j` | `q2` — мощность карты на stage2; истинный `Q2` | 40–44, 143 |
| `contact_energy_j` | `contact = scenario.contact * copper.contact(T2,Tf)[2]` | 129, 143 |
| `stage1_radiation_energy_j` | `r1 = σ A1 (300⁴−T1⁴)` | 130, 143 |
| `stage2_radiation_energy_j` | `r2 = σ A2 (300⁴−T2⁴)` | 130, 143 |
| `fixture_radiation_energy_j` | `rf = σ Af (300⁴−Tf⁴)` | 130, 143 |
| `virtual_bridge_energy_j` | `bridge(Tv, Tf_obs_frozen)` — гибрид (§6) | 131, 143 |
| `hidden_exchange_energy_j` | `hidden_flow` (только при `hidden`) | 133–136, 143 |
| `heater_energy_j` | `∫ heater dt`, применённая мощность | 409, 459 |

Потребители:

- `truth_windows:712–714` — только `contact_energy_j` → `q_c` и `cooling_energy_j` → `Q2`,
  через `(interp(end) − interp(begin)) / duration_s`.
- `validate_windows:719–720` — вызывает `truth_windows`; других интегралов не читает.
- `energy_check_j` — только `net_energy` (145–152), поузловой, но лишь в сводке
  плато/останова (443–447, 488–489).
- `virtual_bridge_energy_j`, `heater_energy_j`, `fixture_radiation_energy_j`,
  `stage2_radiation_energy_j`, `hidden_exchange_energy_j` не имеют оконного потребителя и
  не попадают в `window_reference.npz`.

Чего среди truth-интегралов нет:

- интеграла виртуального потока по **истинной** `Tf` (есть только по снятой);
- интеграла `requested_heat_w` (есть только мгновенный ряд `requested_heat_w`);
- интеграла измеренной электрической мощности (`V·I`) — он есть только как оценка
  `heat_w` внутри `estimate_windows`;
- поузловых энтальпий в экспорте (только температуры; энтальпия восстанавливается по
  таблицам);
- отдельного интеграла «fixture storage» (энтальпия fixture восстанавливается из `Tf` и таблицы, но не экспортируется как интеграл).

---

## 9. Q2(T2) без ячеек: что уже есть и 9 обязательных экспортных пробелов

### 9.1 Существующее

`estimate_windows` (665–672) возвращает 22 поля на окно:
`begin_s, end_s, delivery_s, duration_s, cell, guarded, quality, strict, heat_w,
fixture_bg_w, stage2_bg_w, fixture_release_w, stage2_release_w, q_c, Q2, q_c_radius,
Q2_radius, energy_radius_w, fixture_temperature_radius_w, stage2_temperature_radius_w,
fixture_physics_radius_w, stage2_physics_radius_w`; плюс 8 массивов
`{q_c,Q2}_{synthetic,supported}_{eligible,first}` (676–684). Все мощности — Вт, времена — с.

`truth_windows` (711–714) возвращает ровно 5 полей: `cell`, `strict`, `extension_code`
(uint8-маска кодов карты), `q_c`, `Q2` (Вт). `cell` — индекс в `EDGES` (десятые доли К),
а не температура; `extension_code` — побитовое ИЛИ кодов плотных отсчётов (0 — строгая
опора, 2 — тёплый патч, 1/3 — продолжение краёв).

`truth_windows` не фильтрует окна по доставке: условие `delivery_s <= cap` живёт только в
`validate_windows` (746) и в `merge_cold_coverage` (75–76). `cell` в обоих случаях — бина
`[min T2, max T2]` без guard (`guarded_cells(lo, hi, 0.)`, 617 и 711), а `guarded` дополнительно
требует зазор `GUARD_K` (506–512). Поэтому `cell` не является температурной координатой и не
заменяет T2.

`window_reference.npz`: в `score_job:878` сохраняется `truth_windows` без изменений; в
`run_weekend_expansion.execute_row:139` добавляются только `begin_s`, `end_s`.
`delivery_s`, `duration_s`, `quality`, `guarded` и температуры в эталон не попадают.

`cells.csv` — по ячейкам (16 колонок, 718–810), `new-claims.json` — по первым заявкам
сегмента (`run_stationarity_continuation.py:105–113`): `lower_k, upper_k, begin_s, end_s,
delivery_s, estimate_w, radius_w, reference_w, strict, reference_cell, accepted`; температур
нет.

Ключ соединения «оценка ↔ эталон» сейчас — **позиция в массиве** (truth_windows вызывает
`est["begin_s"]/est["end_s"]`), а не явный ключ. Для компактных прогонов
`compact_estimates` оставляет только объединение индексов `*_first` (108–116), поэтому
пооконные массивы, кроме первых представителей, теряются; `compact_truth` оставляет
10-секундные бины, экстремумы и переходы карты (89–105). Следовательно, новый экспорт
Q2(T2) обязан писаться **до** компактизации.

### 9.2 Обязательные пробелы (9)

Формулировки — требования к полям, не выбор физики/матрицы.

**G1. Наблюдённые моменты T2.**
`t2_observed_mean_k`, `t2_observed_min_k`, `t2_observed_max_k`, К, на окно; по тем же
отсчётам и маске `present`, что `heat_w` и `cell`. Сейчас `lo`/`hi` вычисляются (615–616)
только для `guarded_cells` (617–618) и не возвращаются (665–672); `cell` — номер бина,
не температура.

**G2. Истинные моменты T2.**
`t2_truth_mean_k`, `t2_truth_min_k`, `t2_truth_max_k`, К, по плотным отсчётам в
`[begin_s, end_s]` (тот же диапазон индексов, что 695–710). Сейчас `lo`/`hi` (697, 708)
используются только для `cell` и отбрасываются; `truth_windows` их не возвращает (711).

**G3. Температуры T1 и Tf.**
`t1_observed_*`, `tf_observed_*`, `t1_truth_*`, `tf_truth_*` (mean/min/max, К). Нужны,
потому что `Q2` оценщика содержит `f_rad` и `f_storage`, зависящие от `Tf` (603, 624, 644),
а `T1` определяет допустимость карты (599). Сейчас пооконных температур нет ни для одного
узла.

**G4. Ключи и время на стороне эталона.**
`run_id`, `segment_index`, `window_index`, `begin_s`, `end_s`, `duration_s`, `delivery_s` в
файле эталона. Сейчас `truth_windows` не возвращает ни времени, ни `duration_s` (692–715);
`execute_row` добавляет только `begin_s`/`end_s`; `score_job` не добавляет ничего (878);
`delivery_s` в эталоне отсутствует всегда.

**G5. Наблюдённая энергия нагревателя.**
`heater_observed_j` (Дж) = `∫ V·I dt` по тому же окну и маске, что `heat_w`;
`heater_observed_span_s` (с) — фактический интервал интегрирования. Сейчас есть только
средняя мощность `heat_w` (623) и кумулятивный `integrate_observed` (578–585), но не
оконная энергия в Дж.

**G6. Истинные оконные энергии.**
`heater_truth_j`, `virtual_truth_j`, `contact_truth_j`, `stage2_radiation_truth_j`,
`fixture_radiation_truth_j`, `hidden_truth_j`, Дж, как разности существующих кумулятивных
массивов той же интерполяцией, что 712–714. Сейчас окно получает только `q_c` (из
`contact_energy_j`) и `Q2` (из `cooling_energy_j`); `virtual_bridge_energy_j` и
`heater_energy_j` оконно не читаются.

**G7. Радиус и его компоненты у эталонного окна.**
`q_c_radius_w`, `Q2_radius_w`, `energy_radius_w`, `fixture_temperature_radius_w`,
`stage2_temperature_radius_w`, `fixture_physics_radius_w`, `stage2_physics_radius_w`, Вт.
Сейчас они есть только в `estimates.npz` (663–671); в `window_reference.npz` их нет, а в
компактных прогонах сохраняются лишь первые представители (108–116).

**G8. Величины VTN.**
`vtn_truth_mean_k`, `vtn_truth_min_k`, `vtn_truth_max_k` (К), `virtual_truth_j` (из G6) и
явный признак `vtn_observed = false`; дополнительно `t_fixture_used_k` (К) — то самое замороженное
значение `fixture` из 379, попавшее в `bridge`. Сейчас `vtn_k` есть только как плотный
truth-ряд (463–465), в наблюдениях канала нет, а `fixture`, использованная мостом, не
логируется.

**G9. Пригодность окна в эталонной таблице.**
`quality`, `guarded`, `strict`, `extension_code`, `cell` в одной строке на окно. Сейчас
`strict`/`extension_code` — на стороне truth (711), `quality`/`guarded` — на стороне
оценки (666–667); в `window_reference.npz` `quality` не попадает, поэтому
«доставленное, но непригодное» окно нельзя исключить из Q2(T2) без повторного чтения
`estimates.npz`.

---

## 10. Проверка (read-only, AST/исходники)

Команда не импортирует проектные модули, ничего не пишет и не запускает симуляций:

```bash
cd /Users/vladimir/Projects/CVTL && python3 - <<'PY'
import ast, pathlib
p = pathlib.Path("tools/virtual_experiment/coupled_cooldown/protocol_pilot.py")
src = p.read_text(); tree = ast.parse(src)
top = {n.name: n.lineno for n in tree.body if isinstance(n, ast.FunctionDef)}
assert (top["observation_grid"], top["delivered_temperature"], top["command_request"],
        top["fill_observations"], top["integrate_observed"], top["estimate_windows"],
        top["truth_windows"]) == (204, 165, 174, 318, 578, 588, 692)
assert not ({"observation_arrays","online_observed","observed_energy"}
            & {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)})
c = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
     and isinstance(n.value, ast.Constant)}
assert (c["TICK_S"], c["OBS_STEP_S"], c["APERTURE_S"], c["IV_APERTURE_S"]) == (2., .4, .10, .021)
assert "virtual_flow = self.bridge(extra[0], observed_fixture) if self.virtual else 0." in src
assert 'fixture = current_obs["fixture_k"][available[-1]] if len(available) else None' in src
assert 'power = obs["voltage_v"] * obs["current_a"]' in src
assert "fixture_area=scenario.fixture_area" in src
print("OK")
PY
```

Результат выполнения: `OK`, код выхода `0`. Дополнительно AST-проверкой подтверждено:
`estimate_windows` содержит 22 именованных поля строки, `truth_windows` — ровно
`['cell','strict','extension_code']` + `q_c`,`Q2`; имена-призраки отсутствуют; сигнатура
`_observation_range` и строка `available = pilot.delivered_temperature(start, current_obs)`
есть в `vtn_continuation_engine.py`.

---

## 11. Файлы и диапазоны

- `tools/virtual_experiment/coupled_cooldown/protocol_pilot.py`: 26–33 (константы), 50–68
  (`Scenario`,`Protocol`), 70–152 (`PilotModel`), 165–201 (доставка/команда), 204–222
  (наблюдения), 230–284 (плотная сетка/коды), 287–344 (решатель/заполнение), 347–491
  (такт и truth), 493–501 (имена/окна/края), 578–715 (оценка/эталон), 718–810
  (валидация/ячейки), 853–896 (`score_job`).
- `tools/virtual_experiment/coupled_cooldown/vtn_continuation_engine.py`: 18–34
  (checkpoint), 48–75 (шум/наблюдения), 77–275 (продолжение, стык, truth).
- `tools/virtual_experiment/coupled_cooldown/run_stationarity_continuation.py`: 58–115
  (слияние покрытия/заявки), 128–196 (сегмент/файлы), 384–438 (self-test).
- `tools/virtual_experiment/coupled_cooldown/run_weekend_matrix.py`: 60–102 (поля/адаптер),
  108–172 (матрица).
- `tools/virtual_experiment/coupled_cooldown/run_weekend_expansion.py`: 29–30 (генераторы),
  89–116 (компактизация), 120–150 (экспорт).
- `tools/virtual_experiment/coupled_cooldown/model.py`: 45–104 (Copper), 106–131
  (ColdStorage), 133–140 (radiation/cold_balance).
- `tools/virtual_experiment/coupled_cooldown/mass_steady.py`: 22 (`FIXTURE_KG`), 28–37
  (`EqualContacts`), 40–83 (`ExtendedMap`).
- `tools/virtual_experiment/coupled_cooldown/steady_tail.py`: 21–25 (лимиты), 72–76
  (`continued_storage`).
- `tools/virtual_experiment/coupled_cooldown/apiezon_bridge.py`: 22–23 (холодные
  константы), 52–67 (`conductance`/`bridge`).
- `tools/virtual_experiment/coupled_cooldown/unlimited.py`: 21–75 (`WarmMap`, коды 0/1/2/3).
- `tools/virtual_experiment/coupled_cooldown/run.py`: 21–40 (legacy-схема, не используется
  пилотом), 117–119 (`applied_heater`).
- `tools/virtual_experiment/coupled_cooldown/test_protocol_pilot.py`: 63–80 (контроллер),
  116–129 (guard), 142–152 (первые окна), 155–247 (калориметрия/доставка/эталон).
