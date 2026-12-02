# Исходники формул и схем ВТН

В [основном плане](../../VTN_FULL_COOLDOWN_PLAN_ELI5.md) эти блоки показаны готовыми изображениями. При правке исходника обновите соответствующее изображение.

## Установка и расчёт ВТН

[Изображение](01-system.png)

```mermaid
flowchart TB
    subgraph software["Расчёт ВТН"]
        body["Виртуальная медь 5 кг · Запас Hᵥ и температура Tᵥ"]
        bridge["Виртуальный мост · По Tᵥ, T𝒻 и T₂ считает запрос Pᵣₑ𝓆"]
        body -.-> bridge
        bridge -.->|"Списать запрошенную энергию"| body
    end
    subgraph plant["Физическая установка или её модель"]
        source["Источник и нагреватель"]
        fixture["Насадка с датчиком T𝒻"]
        cold["stage2 с датчиком T₂"]
        warm["stage1 с датчиком T₁"]
        surroundings["Стенки, экран, провода и опоры"]
        removal["Головка отводит тепло от stage2"]
        source -->|"Фактическая мощность Pₕ"| fixture
        fixture -->|"Поток q꜀ через физический стык"| cold
        surroundings -->|"Внешние притоки"| fixture
        surroundings --> cold
        surroundings --> warm
        cold -->|"Отвод Q₂"| removal
        warm -.->|"T₁ влияет на доступный Q₂"| removal
    end
    bridge -.->|"Уставка мощности с учётом ограничений"| source
    fixture -.->|"Измеренная T𝒻"| bridge
    cold -.->|"Измеренная T₂"| bridge
```

## Тепловой запас виртуального тела

[Изображение](eq-01-enthalpy.png)

```latex
h(T)=\int_{4\,\mathrm K}^{T}c_p(u)\,du,\qquad
H_v=m_v h(T_v).
```

## Интегрирование по правилу трапеций

[Изображение](eq-02-trapezoid.png)

```latex
h_{j+1}=h_j+\frac{c_p(T_j)+c_p(T_{j+1})}{2}(T_{j+1}-T_j).
```

## Запрос мощности виртуального моста

[Изображение](eq-03-bridge.png)

```latex
K(T)=\int_{4\,\mathrm K}^{T}k(u)\,du,\qquad
P_{\rm req}=\frac{A}{L}[K(T_v)-K(T_f)],\qquad
\frac{A}{L}=\frac{G_{\rm ref}(T_2)}{k(300\,\mathrm K)}.
```

## Граница энергетического баланса

[Изображение](02-balance.png)

```mermaid
flowchart TB
    heater["Нагреватель · Eₕ"]
    fixtureEnv["Внешнее тепло к насадке · Eₑₓₜ,𝒻"]
    stageEnv["Внешнее тепло к stage2 · Eₑₓₜ,₂"]
    subgraph coldAssembly["Граница расчёта"]
        fixture["Насадка · изменение запаса ΔH𝒻"]
        stage["stage2 · изменение запаса ΔH₂"]
        fixture -->|"Внутренний поток q꜀"| stage
    end
    heater --> fixture
    fixtureEnv --> fixture
    stageEnv --> stage
    stage -->|"Энергия отвода Eₒᵤₜ,₂"| result["Делим на длительность окна · получаем средние ватты"]
```

## Раздельные балансы насадки и stage2

[Изображение](eq-04-two-node-balance.png)

```latex
\dot H_f=P_h+P_{\rm ext,f}-q_c,\qquad
\dot H_2=q_c+P_{\rm ext,2}-Q_2 .
```

## Средний отвод за окно

[Изображение](eq-05-cooling-balance.png)

```latex
\bar Q_2=\frac{E_h+E_{\rm ext,2}+E_{\rm ext,f}-\Delta H_2-\Delta H_f}{\Delta t}.
```

## Энтальпия stage2 в сценарии

[Изображение](eq-06-stage2-enthalpy.png)

```latex
H_2(T)=m_2 h_{\rm Cu}(T)+A_H\int_{4\,\mathrm K}^{T}
\frac{u}{u+4{,}2\,\mathrm K}\frac{du}{1+(u/25\,\mathrm K)^6}.
```

## Слепая проверка

[Изображение](03-blind-check.png)

```mermaid
flowchart TB
    wirths["Wirths · матрица нагрузок и температур двух ступеней"]
    chao["Chao · внешняя опора по времени и обеим температурам"]
    generator["Синтетическая головка · генерирует траекторию и скрытый отвод"]
    observations["Видимый журнал · температуры, время, энергия нагрева"]
    inputs["Заданные модели запасов и внешних притоков"]
    estimate["Оцениватель · считает отвод по балансу и сохраняет ответ"]
    truth["Эталон отвода · открываем после фиксации ответа"]
    compare["Сверка · ошибка расчёта и чувствительность к входам"]
    wirths --> generator
    chao --> generator
    generator --> observations
    observations --> estimate
    inputs --> estimate
    generator -.-> truth
    estimate --> compare
    truth --> compare
```

## Чувствительность отвода к ошибкам входов

[Изображение](eq-07-sensitivity.png)

```latex
\delta Q_2=\delta P_{\rm ext}-\delta C_2\dot T_2.
```

## Парная разность энергий

[Изображение](eq-08-paired-balance.png)

```latex
E_{\rm out,L}-E_{\rm out,F}
=(E_{h,L}-E_{h,F})+(E_{\rm ext,L}-E_{\rm ext,F})
-(\Delta H_{f,L}-\Delta H_{f,F}).
```

## Время теплообмена через стык

[Изображение](eq-09-contact-time.png)

```latex
\tau_{f2}\simeq R_c\frac{C_f C_2}{C_f+C_2}.
```

## Оценка скорости охлаждения

[Изображение](eq-10-rate-estimate.png)

```latex
\widehat v_2=-\frac{\sum_j(t_j-\bar t)(T_{2,j}-\bar T_2)}
{\sum_j(t_j-\bar t)^2}.
```

## Расчёт поправки по скорости

[Изображение](eq-11-rate-controller.png)

```latex
e_v=\widehat v_2-v_\star,\qquad
P_{\rm raw}=P_0+K_p e_v+K_i\int e_v\,dt,\qquad
P_{\rm req}=\operatorname{clip}(P_{\rm raw},0,P_{\rm prog,max}(T_2)).
```

## Контур регулирования скорости

[Изображение](04-rate-control.png)

```mermaid
flowchart TB
    samples["Свежие отсчёты T₂ и время"]
    speed["Оценка скорости по наклону"]
    target["Целевая скорость по температурной ячейке"]
    difference["Сравниваем фактическую и целевую скорость"]
    request["Поправка к базовой мощности"]
    limits["Сначала форма профиля, затем пределы источника"]
    heating["Фактический нагрев насадки"]
    response["Через стык меняется охлаждение stage2"]
    samples --> speed --> difference
    target --> difference
    difference -->|"Быстрее цели · добавить нагрев"| request
    difference -->|"Медленнее цели · уменьшить нагрев"| request
    request --> limits --> heating --> response --> samples
```

## Эквивалентная проводимость адаптивного моста

[Изображение](eq-12-effective-bridge.png)

```latex
G_{\rm eff}=
\frac{P_{\rm req}\,k(300\,\mathrm K)}
{\int_{T_f}^{T_v} k(u)\,du}.
```

## Накопленная разность энергий

[Изображение](eq-13-energy-deficit.png)

```latex
\Delta E(t)=\int_0^t (P_{\rm req}-P_h)\,dt.
```

## Тепловой баланс у холодной границы

[Изображение](eq-14-cold-balance.png)

```latex
Q_2(T_1,T_2)-q_c-P_{\rm ext,2}>0,\qquad
q_c=P_h+P_{\rm ext,f}-\dot H_f.
```

## Четыре исхода холодного участка

[Изображение](05-cold-outcomes.png)

```mermaid
flowchart TB
    trial["Продолжаем захолаживание с проверкой границ модели"]
    domain{"Допустимы карта, материал и стык?"}
    target{"Есть первое пересечение 4,0 К?"}
    plateau{"Дрейф и тепловой баланс подтверждают плато?"}
    horizon{"Истекло расчётное время?"}
    outside["Граница модели · записываем состояние и причину"]
    crossing["Первое пересечение · сохраняем время и температуры"]
    stable["Плато выше цели · записываем баланс и притоки"]
    stop["Конец горизонта · сохраняем последнюю точку"]
    trial --> domain
    domain -->|"Нет"| outside
    domain -->|"Да"| target
    target -->|"Да"| crossing
    target -->|"Нет"| plateau
    plateau -->|"Да"| stable
    plateau -->|"Нет"| horizon
    horizon -->|"Да"| stop
    horizon -->|"Нет"| trial
```

## Последовательность работ

[Изображение](06-workflow.png)

```mermaid
flowchart TB
    baseline["1 · Повторяем опоры и проверяем границу 4 К"]
    criteria["2 · Фиксируем окна, неопределённость и покрытие по зонам"]
    compare["3 · Сравниваем свободный ход, прежний и новый профиль"]
    feedback{"Открытый профиль теряет нужное разрешение?"}
    regulate["Проверяем коррекцию по скорости"]
    repeat["4 · Повторяем при другом шаге и разбросе входов"]
    inputs["5 · Получаем независимые данные нашей установки"]
    run["6 · После допуска сравниваем физические прогоны"]
    baseline --> criteria --> compare --> feedback
    feedback -->|"Да"| regulate --> repeat
    feedback -->|"Нет"| repeat
    repeat -.->|"Дальнейшая программа стенда"| inputs --> run
```
