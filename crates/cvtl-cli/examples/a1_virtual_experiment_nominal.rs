//! First recorded cooldown with a separate synthetic reference.

use std::{
    env,
    error::Error,
    fs::{self, File},
    io::Write,
    path::Path,
    process::ExitCode,
    thread,
    time::{Duration, Instant},
};

use cvtl_analysis::m8::{Options, Report, WindowReport};
use cvtl_cli::{analyze_archive, run_replay};
use cvtl_safety::{machine::OutputState, supervisor::OperatorAction};
use cvtl_sim::{
    keithley::KeithleySimulator,
    lakeshore::LakeShoreSim,
    recording::{A1Contact, A1Truth, RecordingLoop, COOLDOWN_PERIOD},
};
use cvtl_store::{
    record::{Correlation, Event, Inputs, Quality},
    recovery::{recover, Tail},
    session::{CloseResult, Completed},
};
use serde::Serialize;
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const RUN: &str = "run-01";
const TICKS: u32 = 355;
const IV_DELAY: Duration = Duration::from_millis(21);
const TEMPERATURE_QUERY_DELAY: Duration = Duration::from_micros(10_300);
const BENCH_READ_P50: Duration = Duration::from_micros(206_800);
const STARTS_S: [f64; 3] = [3.0, 102.0, 125.0];
const Q2_TOLERANCE_W: f64 = 0.01;
const R300_K_PER_W: [f64; 3] = [2.25, 3.0, 3.75];

#[derive(Clone, Copy)]
struct Observation {
    begin_ns: u64,
    end_ns: u64,
    left_k: [f64; 2],
    right_fixture_k: f64,
}

#[derive(Serialize)]
struct ContactBand {
    lower: f64,
    center: f64,
    upper: f64,
}

impl ContactBand {
    fn from_scaled_flow(scaled_w: f64) -> Self {
        let [edge_a, center, edge_b] = R300_K_PER_W.map(|r| scaled_w / r);
        Self {
            lower: edge_a.min(edge_b),
            center,
            upper: edge_a.max(edge_b),
        }
    }

    fn shifted(&self, offset_w: f64) -> Self {
        Self {
            lower: self.lower + offset_w,
            center: self.center + offset_w,
            upper: self.upper + offset_w,
        }
    }

    fn covers(&self, truth: f64) -> bool {
        self.upper > self.lower && (self.lower..=self.upper).contains(&truth)
    }
}

struct Run {
    receipt: Completed,
    truth: Vec<A1Truth>,
    timing: Value,
    peak_heater_w: f64,
}

#[derive(Serialize)]
struct WindowEstimate {
    requested_start_s: f64,
    begin_ns: u64,
    end_ns: u64,
    analysis: Report,
    contact_flow_w: ContactBand,
    stage2_only_q2_w: ContactBand,
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let root = args
        .next()
        .ok_or("Укажите новый локальный каталог результата")?;
    if args.next().is_some() {
        return Err("Нужен один новый локальный каталог результата".into());
    }
    fs::create_dir(&root)?;
    let root = fs::canonicalize(root)?;
    let archive = root.join(RUN);
    let run = record(&archive)?;
    let (replay, status) = run_replay(&archive)?;
    let replay: Value = serde_json::from_str(&replay)?;
    write_json(&root.join("replay.json"), &replay)?;
    if status != ExitCode::SUCCESS || replay["replayed_ticks"] != TICKS {
        return Err("Реплей не подтвердил все такты".into());
    }
    let observed = read_observations(&archive, &run.receipt)?;
    let contact = A1Contact::new()?;
    let snapshot: yaml_serde::Value =
        yaml_serde::from_reader(File::open(archive.join("config.snapshot.yaml"))?)?;
    let capacity = snapshot["test_only"]["a1"]["head_capacity_j_per_k"][2]
        .as_f64()
        .filter(|capacity| capacity.is_finite() && *capacity > 0.0)
        .ok_or("Нет положительной теплоёмкости насадки в архиве")?;

    let mut estimates = Vec::new();
    for start in STARTS_S {
        let report = analyze_archive(
            &archive,
            Options {
                start_s: Some(start),
                window_s: 12.0,
                ..Options::default()
            },
            None,
        )?;
        let window = report.window.as_ref().ok_or_else(|| {
            report
                .reason
                .as_deref()
                .unwrap_or("Нет оценки M8")
                .to_owned()
        })?;
        let q2 = report.q2_eff_w.ok_or("Нет номинального отвода M8")?.nominal;
        let rows = window_rows(&observed, window)?;
        let flow = contact_band(rows, &contact)?;
        let first = &rows[0];
        let last = rows.last().unwrap();
        let dt = seconds(last.end_ns - first.begin_ns);
        let fixture_storage = capacity * (last.right_fixture_k - first.left_k[1]) / dt;
        let single_node = flow.shifted(q2 - window.mean_heater_w + fixture_storage);
        estimates.push(WindowEstimate {
            requested_start_s: start,
            begin_ns: first.begin_ns,
            end_ns: last.end_ns,
            analysis: report,
            contact_flow_w: flow,
            stage2_only_q2_w: single_node,
        });
    }
    write_json(
        &root.join("estimates.json"),
        &json!({"contact_r300_k_per_w": R300_K_PER_W, "windows": estimates}),
    )?;

    write_json(&root.join("truth.json"), &run.truth)?;
    let comparison = compare(&observed, &run.truth, &estimates)?;
    let summary = json!({
        "profile": "test_only_cooldown_rm_kp",
        "ticks": TICKS,
        "period_ms": COOLDOWN_PERIOD.as_millis(),
        "recorded_duration_s": seconds(run.truth.last().unwrap().end_ns - run.truth[0].begin_ns),
        "output": "off_verified",
        "peak_measured_heater_w": run.peak_heater_w,
        "timing": run.timing,
        "initial_temperatures_k": run.truth[0].start_temperatures_k,
        "final_temperatures_k": run.truth.last().unwrap().end_temperatures_k,
        "initial_body_k": run.truth[0].body_start_k,
        "final_body_k": run.truth.last().unwrap().body_end_k,
        "initial_contact_g_w_per_k": run.truth[0].contact_conductance_w_per_k,
        "last_contact_g_w_per_k": run.truth.last().unwrap().contact_conductance_w_per_k,
        "last_contact_force_n_per_bolt": run.truth.last().unwrap().contact_force_n_per_bolt,
        "windows": comparison,
    });
    write_json(&root.join("comparison.json"), &summary)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn record(archive: &Path) -> Result<Run> {
    let source = KeithleySimulator::start_with_iv_delay(IV_DELAY)?;
    let thermometer = LakeShoreSim::spawn_with_query_delay(TEMPERATURE_QUERY_DELAY)?;
    let epoch = Instant::now();
    let mut owner =
        RecordingLoop::new_a1_cooldown(&source, &thermometer, RUN, archive.into(), epoch)?;
    loop {
        let status = owner.poll();
        if let Some(failure) = status.failure {
            return Err(failure.into());
        }
        if status.ready {
            break;
        }
        if epoch.elapsed() >= Duration::from_secs(2) {
            return Err("Журнал не готов к запуску".into());
        }
        thread::park_timeout(Duration::from_millis(2));
    }
    owner.recover()?;
    owner.operate(OperatorAction::Arm)?;
    owner.operate(OperatorAction::Start)?;
    let start = Instant::now() + COOLDOWN_PERIOD;
    let mut truth = Vec::with_capacity(TICKS as usize);
    let mut acquisition = Vec::with_capacity(TICKS as usize);
    let mut acknowledgements = Vec::with_capacity(TICKS as usize);
    let mut peak_heater_w: f64 = 0.0;
    for index in 0..TICKS {
        let due = start + COOLDOWN_PERIOD * index;
        while let Some(remaining) = due.checked_duration_since(Instant::now()) {
            if let Some(failure) = owner.poll().failure {
                return Err(failure.into());
            }
            thread::park_timeout(remaining.min(Duration::from_millis(5)));
        }
        let tick = owner.tick(due)?;
        let Some((read, ack)) = tick.acquisition_latency.zip(tick.command_latency) else {
            return Err(format!("Такт {} без полного обмена", index + 1).into());
        };
        if tick.missed || read < BENCH_READ_P50 || ack >= COOLDOWN_PERIOD {
            return Err(format!("Такт {} вне условий обмена: {read:?}, {ack:?}", index + 1).into());
        }
        acquisition.push(read);
        acknowledgements.push(ack);
        peak_heater_w = peak_heater_w.max(tick.measured_w.ok_or("Нет измерения мощности")?);
        truth.push(tick.a1_truth.ok_or("Нет теплового шага")?);
    }
    owner.begin_close()?;
    if owner.output_state() != OutputState::OffVerified {
        return Err("OFF обеих ветвей не подтверждён".into());
    }
    let receipt = loop {
        match owner.poll_close() {
            CloseResult::Completed(proof) => break proof,
            CloseResult::Pending => thread::park_timeout(Duration::from_millis(2)),
            result => return Err(format!("Журнал не завершён ({result:?})").into()),
        }
    };
    if peak_heater_w <= 0.0 {
        return Err("Нагрев в прогоне не наблюдался".into());
    }
    write_json(
        &archive.join("completed.json"),
        &json!({
            "receipt": {
                "run": RUN,
                "generation": receipt.generation,
                "last_seq": receipt.last_seq,
                "output_state": "off_verified",
            },
            "diagnostics": {"wiring": [], "fixture": []},
        }),
    )?;
    let timing = json!({
        "bench_serial_acquisition_p50_ms": 206.8,
        "bench_serial_acquisition_p95_ms": 372.5,
        "loopback_read_a_to_acquired_ms": quantiles(&mut acquisition),
        "loopback_read_a_to_last_ack_ms": quantiles(&mut acknowledgements),
    });
    Ok(Run {
        receipt,
        truth,
        timing,
        peak_heater_w,
    })
}

fn quantiles(values: &mut [Duration]) -> Value {
    values.sort_unstable();
    let at =
        |percent: usize| values[(values.len() * percent).div_ceil(100) - 1].as_secs_f64() * 1e3;
    json!({"p50": at(50), "p95": at(95), "max": at(100)})
}

fn read_observations(archive: &Path, receipt: &Completed) -> Result<Vec<Observation>> {
    let mut previous = None;
    let mut rows = Vec::with_capacity(TICKS as usize);
    let recovered = recover(File::open(archive.join("raw.ndjson.zst"))?, |row| {
        let Event::Inputs { frame } = row.event else {
            return;
        };
        let current = observed_pair(&frame);
        if let Correlation::Tick(_) = row.correlation {
            if let Some(interval) = observation(&frame, previous, current) {
                rows.push(interval);
            }
        }
        previous = current;
    })?;
    if recovered.tail != Tail::FrameBoundary
        || recovered.records != receipt.last_seq
        || rows.len() != TICKS as usize
        || rows
            .iter()
            .any(|r| !(1..=500_000_000).contains(&(r.end_ns - r.begin_ns)))
        || rows
            .windows(2)
            .any(|pair| pair[0].end_ns != pair[1].begin_ns)
    {
        return Err("Raw не подтверждает непрерывный ряд тепловых интервалов".into());
    }
    Ok(rows)
}

fn observed_pair(frame: &Inputs<'_>) -> Option<([f64; 2], u64)> {
    let [_, stage2, fixture, _] = frame.temperatures;
    (stage2.quality == Quality::Measured && fixture.quality == Quality::Measured).then_some(())?;
    Some((
        [stage2.temperature_k?, fixture.temperature_k?],
        fixture.read_started_ns?,
    ))
}

fn observation(
    frame: &Inputs<'_>,
    previous: Option<([f64; 2], u64)>,
    current: Option<([f64; 2], u64)>,
) -> Option<Observation> {
    let (left_k, held_at_ns) = previous?;
    let step = frame.a1_step_v1?;
    let end_ns = held_at_ns.checked_add(step.held_tf_age_ns)?;
    Some(Observation {
        begin_ns: end_ns.checked_sub(step.interval_ns)?,
        end_ns,
        left_k,
        right_fixture_k: current?.0[1],
    })
}

fn window_rows<'a>(rows: &'a [Observation], window: &WindowReport) -> Result<&'a [Observation]> {
    let origin = rows[0].begin_ns;
    let at = |time| origin + Duration::from_secs_f64(time).as_nanos() as u64;
    let (begin, end) = (at(window.start_s), at(window.end_s));
    let start = rows.partition_point(|r| r.begin_ns < begin);
    let selected = rows
        .get(start..start + window.intervals)
        .ok_or("Неполное окно")?;
    if selected.first().map(|r| r.begin_ns) != Some(begin)
        || selected.last().map(|r| r.end_ns) != Some(end)
        || seconds(end - begin) < 10.0
    {
        return Err("Границы наблюдаемых интервалов отличаются от M8".into());
    }
    Ok(selected)
}

fn contact_band(rows: &[Observation], contact: &A1Contact) -> Result<ContactBand> {
    let scaled = rows
        .iter()
        .map(|row| {
            let [stage2, fixture] = row.left_k;
            let shape = contact.shape(stage2, fixture)?;
            Ok((row.begin_ns, row.end_ns, shape * (fixture - stage2)))
        })
        .collect::<std::result::Result<Vec<_>, String>>()?;
    let mean = weighted_mean(rows[0].begin_ns, rows.last().unwrap().end_ns, scaled)?;
    Ok(ContactBand::from_scaled_flow(mean))
}

fn seconds(ns: u64) -> f64 {
    Duration::from_nanos(ns).as_secs_f64()
}

fn weighted_mean(
    begin_ns: u64,
    end_ns: u64,
    intervals: impl IntoIterator<Item = (u64, u64, f64)>,
) -> Result<f64> {
    let mut position = begin_ns;
    let mut integral = 0.0;
    for (begin, end, power) in intervals {
        if begin != position || end <= begin || end > end_ns || !power.is_finite() {
            return Err("Неверный или разорванный интервал".into());
        }
        integral += power * (end - begin) as f64;
        position = end;
    }
    if position != end_ns || end_ns <= begin_ns || !integral.is_finite() {
        return Err("Неполное или непредставимое окно".into());
    }
    Ok(integral / (end_ns - begin_ns) as f64)
}

fn compare_q2(estimate: f64, truth: f64) -> Result<f64> {
    let error = (estimate - truth).abs();
    if error <= Q2_TOLERANCE_W {
        Ok(error)
    } else {
        Err(format!("Ошибка Q₂ {error:.6} Вт превысила допуск").into())
    }
}

fn compare(
    observed: &[Observation],
    truth: &[A1Truth],
    estimates: &[WindowEstimate],
) -> Result<Vec<Value>> {
    if observed.len() != truth.len()
        || observed
            .iter()
            .zip(truth)
            .any(|(a, b)| a.begin_ns != b.begin_ns || a.end_ns != b.end_ns)
        || truth[0].start_temperatures_k != [300.0; 4]
        || (truth[0].body_start_k - 300.0).abs() > 1e-9
        || (truth[0].contact_conductance_w_per_k
            - truth.last().unwrap().contact_conductance_w_per_k)
            .abs()
            < 0.01
    {
        return Err("Истинная траектория расходится с условиями опыта".into());
    }
    let mut comparisons = Vec::new();
    let mut cold_q2 = Vec::new();
    for (index, estimate) in estimates.iter().enumerate() {
        let begin = estimate.begin_ns;
        let end = estimate.end_ns;
        let chosen = || {
            truth
                .iter()
                .filter(|row| row.begin_ns >= begin && row.end_ns <= end)
        };
        let q2 = weighted_mean(
            begin,
            end,
            chosen().map(|r| (r.begin_ns, r.end_ns, r.gross_removal_w[1])),
        )?;
        let contact_w = weighted_mean(
            begin,
            end,
            chosen().map(|r| (r.begin_ns, r.end_ns, r.contact_w)),
        )?;
        let estimated_q2 = estimate.analysis.q2_eff_w.ok_or("Нет оценки Q₂")?.nominal;
        let error = compare_q2(estimated_q2, q2)?;
        let temperature = estimate
            .analysis
            .window
            .as_ref()
            .ok_or("Нет окна")?
            .mean_temperatures_k[1];
        if (index == 0 && temperature <= 150.0) || (index != 0 && temperature >= 35.0) {
            return Err("Окно вне заранее принятого температурного диапазона".into());
        }
        if index != 0 {
            cold_q2.push(q2);
        }
        for (key, band, reference) in [
            ("contact_flow_w", &estimate.contact_flow_w, contact_w),
            ("stage2_only_q2_w", &estimate.stage2_only_q2_w, q2),
        ] {
            if !band.covers(reference) {
                return Err(format!("Полоса {key} не покрыла эталон окна {}", index + 1).into());
            }
        }
        comparisons.push(json!({
            "estimate": estimate,
            "truth_q2_w": q2,
            "truth_contact_w": contact_w,
            "abs_q2_error_w": error,
            "relative_q2_error": error / q2.abs(),
        }));
    }
    if (cold_q2[0] - cold_q2[1]).abs() < 0.05 {
        return Err("Холодные окна недостаточно различимы по эталону".into());
    }
    Ok(comparisons)
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let pending = path.with_extension("pending");
    let mut file = File::create_new(&pending)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    fs::rename(pending, path)?;
    File::open(path.parent().ok_or("Нет каталога результата")?)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighting_uses_complete_unequal_intervals_and_rejects_gaps() {
        let trace = [(10, 12, 2.0), (12, 18, 6.0)];
        assert_eq!(weighted_mean(10, 18, trace).unwrap(), 5.0);
        assert!(weighted_mean(10, 18, [(10, 12, 2.0), (13, 18, 6.0)]).is_err());
        assert!(weighted_mean(10, 18, [(10, 12, 2.0)]).is_err());
        assert!(weighted_mean(10, 18, [(10, 18, f64::NAN)]).is_err());
        assert!(compare_q2(5.005, 5.0).is_ok());
        assert!(compare_q2(5.1, 5.0).is_err());
    }

    #[test]
    fn contact_band_applies_one_resistance_to_the_entire_signed_window() {
        let scale = weighted_mean(0, 8, [(0, 2, 12.0), (2, 8, -8.0)]).unwrap();
        let band = ContactBand::from_scaled_flow(scale);
        assert_eq!(band.lower, -3.0 / 2.25);
        assert_eq!(band.center, -1.0);
        assert_eq!(band.upper, -3.0 / 3.75);
        let zero = ContactBand::from_scaled_flow(0.0);
        assert_eq!([zero.lower, zero.center, zero.upper], [0.0; 3]);
        assert_eq!(band.shifted(10.0).center, 9.0);
    }
}
