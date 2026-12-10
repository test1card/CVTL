# Формальная верификация CVTL

Исходная ревизия аудита — `da32afe1b4f7246eb90904a384753c9c1fea341f` из `v2/sciml-core`. Рабочая ветка — `formal/lean-anneal`. Изменения вносятся через PR в `v2/sciml-core`. На актуальной ревизии PR требуется ревью `@codex`.

В `formal/` находятся спецификации, доказательства и результаты аудита. Ошибки CVTL фиксируются с указанием исходной ревизии и наблюдаемого поведения. Правки рабочего кода CVTL в этот аудит не входят.

## Запуск

Для математических доказательств нужен Lean 4.35.0. При отдельной установке Lean укажите `LEAN_BIN` с абсолютным путём к исполняемому файлу.

```bash
LEAN_BIN="$(command -v lean)" bash formal/verify.sh math
```

Чтобы проверить архив Bench A точной рациональной арифметикой, запустите `bash formal/verify.sh bench-a`. Для этого достаточно стандартной библиотеки Python. Команды для повторной симуляции на CPU и проверки теоремы об экспоненте приведены в [сертификате Bench A](bench_a/README.md).

Для проверки Rust нужен Linux x86-64 с glibc и `cargo-anneal` версии `0.2.0-alpha.17`. Ниже установка с имеющимся `cargo`. `setup` проверяет закреплённый в релизе архив, содержащий Rust, Lean и инструменты проверки. [Релиз Anneal](https://github.com/google/anneal/releases/tag/anneal-v0.2.0-alpha.17) · [Руководство Anneal](https://github.com/google/anneal/blob/anneal-v0.2.0-alpha.17/docs/alpha.md)

```bash
export XDG_CACHE_HOME="$PWD/.local/formal/cache"
CARGO_HOME="$PWD/.local/formal/cargo" cargo install --locked \
  --root "$PWD/.local/formal/cli" cargo-anneal --version '=0.2.0-alpha.17'
.local/formal/cli/bin/cargo-anneal anneal setup
bash formal/verify.sh
```

Общий запуск проверяет стандартные теоремы Lean, архив Bench A и два выбранных тела Rust. Подкоманды `parquet` и `branch-index` запускают отдельные доказательства для `parquet_unsigned` и `Branch::index`. Оба берут байты из текущих исходников. В `.local/formal/runs/` сохраняются хэши полного файла и извлечённого определения, MIR, конфигурация компиляции и квитанция. Область каждого утверждения — одно выбранное тело на `x86_64-unknown-linux-gnu`.

[Обязательства по участкам и исходникам](COVERAGE.md) · [Текущие доказательства и находки](STATUS.md)
