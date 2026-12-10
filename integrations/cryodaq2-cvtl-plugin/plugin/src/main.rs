// START_MODULE_CONTRACT
//   PURPOSE: CryoDAQ v2 CVTL Virtual Thermal Load (КВТН) plugin binary: registers over ingress (`PLG-01`..`PLG-09`), reads config.cvtl.run + /latest, and executes grant-gated non-stationary VirtualBody runs.
//   SCOPE: Connects to cryodaq-core ingress + HTTP API; zero changes to cryodaq-core.
//   DEPENDS: chrono, cryodaq-contract, cryodaq-cvtl-virtual-load
// END_MODULE_CONTRACT

use chrono::Utc;
use cryodaq_contract::{
    default_socket_endpoint, now_monotonic_ns, now_utc_us, parse_cli_flag, parse_u64_flag,
    validate_known_flags, Actor, ChannelDescriptor, ClockMode, CommandOutcome, CommandReceipt,
    ControlOp, ControlOutcome, ControlRequest, CoreClient, CoreCommand, GrantRecord, IngressClient,
    IngressError, IngressFrame, Measurement, PluginMessage, PluginRegistration, Quality,
    ReceiptOutcome, SourceFaultLatch, SCHEMA_VERSION,
};
use cryodaq_cvtl_virtual_load::engine::{
    CvtlAction, CvtlEngine, CvtlRunConfig, CvtlState, CvtlTelemetry, SensorFrame,
};
use cryodaq_cvtl_virtual_load::physics::MIN_BRANCH_DRIVE_W;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const PRODUCER_DEFAULT: &str = "cvtl-1";
const INSTRUMENT_ID: &str = "CVTL_1";
const DELEGATE_ID: &str = "cvtl-virtual-load";

#[derive(Debug, Clone, PartialEq, Eq)]
struct StopDispatch {
    reason: String,
    /// True when CVTL was in an active heating state (`Running` or `ColdConfirm`) when stopped.
    was_heating: bool,
    /// Original target source and grant captured at Stop time so a subsequent re-arm with
    /// a different `target_source` never redirects a queued Stop away from the heated source.
    target_source: String,
    grant_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BranchDispatch {
    Stop,
    SetBoth { p_a_w: f64, p_b_w: f64 },
}

fn is_heating_state(state: CvtlState) -> bool {
    matches!(state, CvtlState::Running | CvtlState::ColdConfirm)
}

fn merge_stop(
    slot: &mut Option<StopDispatch>,
    reason: String,
    was_heating: bool,
    target_source: &str,
    grant_id: Option<&str>,
) {
    match slot {
        Some(existing) => {
            existing.reason = reason;
            if was_heating && !existing.was_heating {
                existing.target_source = target_source.to_string();
                existing.grant_id = grant_id.map(str::to_string);
            }
            existing.was_heating |= was_heating;
        }
        None => {
            *slot = Some(StopDispatch {
                reason,
                was_heating,
                target_source: target_source.to_string(),
                grant_id: grant_id.map(str::to_string),
            });
        }
    }
}

fn classify_drive_ab(p_a_w: f64, p_b_w: f64) -> BranchDispatch {
    if !p_a_w.is_finite()
        || !p_b_w.is_finite()
        || p_a_w <= MIN_BRANCH_DRIVE_W
        || p_b_w <= MIN_BRANCH_DRIVE_W
    {
        BranchDispatch::Stop
    } else {
        BranchDispatch::SetBoth { p_a_w, p_b_w }
    }
}

fn needs_exit_shutdown(state: CvtlState, pending_stop: &Option<StopDispatch>) -> bool {
    is_heating_state(state) || pending_stop.as_ref().is_some_and(|s| s.was_heating)
}

fn execute_stop_dispatch<F>(
    pending_stop: &mut Option<StopDispatch>,
    stop: StopDispatch,
    mut dispatch_fn: F,
) -> Result<(), String>
where
    F: FnMut(&StopDispatch) -> Result<(), String>,
{
    match dispatch_fn(&stop) {
        Ok(()) => Ok(()),
        Err(err) => {
            if stop.was_heating && !is_permanent_grant_rejection(&err) {
                merge_stop(
                    pending_stop,
                    stop.reason,
                    true,
                    &stop.target_source,
                    stop.grant_id.as_deref(),
                );
            }
            Err(err)
        }
    }
}

struct DriveAbFailure {
    err: String,
    stop_retry_err: Option<String>,
}

#[derive(Deserialize)]
struct LatestResp {
    #[serde(default)]
    latest: BTreeMap<String, Measurement>,
}

#[derive(Deserialize)]
struct AlarmsResp {
    #[serde(default)]
    source_faults: BTreeMap<String, SourceFaultLatch>,
}

#[derive(Deserialize)]
struct LimitsResp {
    #[serde(default)]
    generation: u64,
    #[serde(default)]
    grants: BTreeMap<String, GrantRecord>,
}

#[derive(Deserialize)]
struct ConfigResp {
    #[serde(default)]
    config: BTreeMap<String, BTreeMap<String, Value>>,
}

fn register_plugin(
    client: &mut IngressClient,
    producer_id: &str,
    epoch: &str,
) -> Result<(), String> {
    let descriptors = [
        (
            "cvtl_state",
            "code",
            "0=idle 1=armed 2=running 3=cold_confirm 4=done 5=fault",
        ),
        (
            "cvtl_t_body_k",
            "K",
            "virtual thermal load body temperature",
        ),
        ("cvtl_q_bridge_w", "W", "virtual thermal bridge flow"),
        ("cvtl_p_cmd_w", "W", "total commanded CVTL heater power"),
        ("cvtl_p_cmd_a_w", "W", "branch A commanded heater power"),
        ("cvtl_p_cmd_b_w", "W", "branch B commanded heater power"),
        (
            "cvtl_dh_dt_60s_w",
            "W",
            "3-zone Cu+SS304 fixture body enthalpy rate (60 s; excludes heater-core dH_h/dt)",
        ),
        (
            "cvtl_qc_minus_b_60s_w",
            "W",
            "online Cu+SS304-only balance (E_h - dH_Cu+SS)/60s (excludes heater-core dH_h/L; full balance offline)",
        ),
        (
            "cvtl_qc_minus_b_90s_w",
            "W",
            "online Cu+SS304-only balance (E_h - dH_Cu+SS)/90s (excludes heater-core dH_h/L; full balance offline)",
        ),
        (
            "cvtl_t2_win_mean_60s_k",
            "K",
            "window-mean T2 paired with 60 s balance",
        ),
        (
            "cvtl_t2_slope_k_min",
            "K/min",
            "rolling 60 s OLS slope of T2",
        ),
        (
            "cvtl_tf_check_asym_mk",
            "mK",
            "held-out Tf_check minus Tf_mid diagnostic",
        ),
        (
            "cvtl_cal_delta_mw",
            "mW",
            "dynamic minus cold-shelf response calibration residual",
        ),
        (
            "cvtl_cal_t1_mismatch_k",
            "K",
            "dynamic vs shelf Stage-1 T1 mismatch (latest shelf)",
        ),
        (
            "cvtl_cal_t1_worst_mismatch_k",
            "K",
            "worst dynamic vs shelf Stage-1 T1 mismatch across shelves",
        ),
        (
            "cvtl_cal_t1_status",
            "code",
            "0=t1_confirmed 1=shelf_t1_only 2=t1_unconfirmed",
        ),
        (
            "cvtl_cal_shelves_ordered",
            "count",
            "number of ordered ColdConfirm shelves",
        ),
        (
            "cvtl_cal_shelves_completed",
            "count",
            "number of completed ColdConfirm shelves",
        ),
        (
            "cvtl_cal_shelves_skipped",
            "count",
            "number of skipped ColdConfirm shelves",
        ),
    ];
    let channels = descriptors
        .into_iter()
        .map(|(channel, unit, location)| ChannelDescriptor {
            instrument_id: INSTRUMENT_ID.into(),
            channel: channel.into(),
            unit: unit.into(),
            location: location.into(),
            revision: 1,
            descriptor_hash: format!("cvtl:{channel}:v1"),
            calibration_sha256: None,
        })
        .collect();

    let reg = PluginMessage::Register(PluginRegistration {
        producer_id: producer_id.to_string(),
        epoch: epoch.to_string(),
        plugin_type: "cvtl-virtual-load".into(),
        channels,
        ui_presets: Vec::new(),
    });
    client
        .send_committed(&reg)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn handle_core_command(
    engine: &mut CvtlEngine,
    pending_stop: &mut Option<StopDispatch>,
    cmd: &CoreCommand,
) -> CommandReceipt {
    match &cmd.op {
        ControlOp::Stop { reason } => {
            let was_heating = is_heating_state(engine.state());
            let target_source = engine.config().target_source.clone();
            let grant_id = engine.config().grant_id.clone();
            let stop_reason = format!("core stop: {reason}");
            let _ = engine.request_stop(stop_reason.clone());
            merge_stop(
                pending_stop,
                stop_reason,
                was_heating,
                &target_source,
                grant_id.as_deref(),
            );
            CommandReceipt::new(
                cmd.rid.clone(),
                CommandOutcome::Applied,
                json!({ "cvtl_state": engine.state(), "reason": reason }),
            )
        }
        ControlOp::Status { .. } => {
            let eff = engine.effective_config_receipt().cloned();
            let ordered_shelves_w = eff.as_ref().map(|c| c.cold_confirm_points_w.clone());
            CommandReceipt::new(
                cmd.rid.clone(),
                CommandOutcome::Applied,
                json!({
                    "cvtl_state": engine.state(),
                    "status_reason": engine.status_reason(),
                    "arm_accepted": engine.arm_accepted(),
                    "last_arm_error": engine.last_arm_error(),
                    "effective_config": eff,
                    "ordered_shelves_w": ordered_shelves_w,
                    "completed_shelves": engine.calibration_points(),
                    "skipped_shelves_w": engine.skipped_shelves_w(),
                    "cal_t1_worst_mismatch_k": engine.cal_t1_worst_mismatch_k(),
                    "cal_t1_coverage_status": engine.cal_t1_coverage_status(),
                    "calibration_points": engine.calibration_points(),
                }),
            )
        }
        _ => CommandReceipt::new(
            cmd.rid.clone(),
            CommandOutcome::Denied,
            json!({ "error": format!("unsupported op '{}' on cvtl-virtual-load", cmd.op.name()) }),
        ),
    }
}

fn send_with_commands(
    client: &mut IngressClient,
    engine: &mut CvtlEngine,
    pending_stop: &mut Option<StopDispatch>,
    msg: &PluginMessage,
) -> Result<(), IngressError> {
    client.send_msg(msg)?;
    loop {
        match client.recv_frame()? {
            IngressFrame::ProducerReceipt(receipt) => match receipt.outcome {
                ReceiptOutcome::Committed | ReceiptOutcome::AlreadyCommitted => return Ok(()),
                ReceiptOutcome::Rejected | ReceiptOutcome::Conflict => {
                    return Err(IngressError::Rejected {
                        outcome: receipt.outcome,
                        detail: receipt.detail,
                    });
                }
            },
            IngressFrame::CoreCommand(cmd) => {
                let receipt = handle_core_command(engine, pending_stop, &cmd);
                client.send_command_receipt(&receipt)?;
            }
            IngressFrame::CommandReceipt(_) => {}
        }
    }
}

struct TelemetryStream<'a> {
    producer_id: &'a str,
    epoch: &'a str,
    seq: &'a mut u64,
}

fn emit_telemetry(
    client: &mut IngressClient,
    engine: &mut CvtlEngine,
    pending_stop: &mut Option<StopDispatch>,
    stream: TelemetryStream<'_>,
    tel: &CvtlTelemetry,
) -> Result<(), IngressError> {
    let ts_utc_us = Utc::now().timestamp_micros();
    let pairs: [(&str, &str, Option<f64>); 19] = [
        ("cvtl_state", "code", Some(tel.state.as_code())),
        ("cvtl_t_body_k", "K", tel.t_body_k),
        ("cvtl_q_bridge_w", "W", Some(tel.q_bridge_w)),
        ("cvtl_p_cmd_w", "W", Some(tel.p_cmd_w)),
        ("cvtl_p_cmd_a_w", "W", Some(tel.p_cmd_a_w)),
        ("cvtl_p_cmd_b_w", "W", Some(tel.p_cmd_b_w)),
        ("cvtl_dh_dt_60s_w", "W", tel.dh_dt_60s_w),
        ("cvtl_qc_minus_b_60s_w", "W", tel.qc_minus_b_60s_w),
        ("cvtl_qc_minus_b_90s_w", "W", tel.qc_minus_b_90s_w),
        ("cvtl_t2_win_mean_60s_k", "K", tel.t2_win_mean_60s_k),
        ("cvtl_t2_slope_k_min", "K/min", tel.t2_slope_k_per_min),
        ("cvtl_tf_check_asym_mk", "mK", tel.tf_check_asym_mk),
        ("cvtl_cal_delta_mw", "mW", tel.cal_delta_mw),
        ("cvtl_cal_t1_mismatch_k", "K", tel.cal_t1_mismatch_k),
        (
            "cvtl_cal_t1_worst_mismatch_k",
            "K",
            tel.cal_t1_worst_mismatch_k,
        ),
        ("cvtl_cal_t1_status", "code", tel.cal_t1_coverage_status),
        ("cvtl_cal_shelves_ordered", "count", tel.cal_shelves_ordered),
        (
            "cvtl_cal_shelves_completed",
            "count",
            tel.cal_shelves_completed,
        ),
        ("cvtl_cal_shelves_skipped", "count", tel.cal_shelves_skipped),
    ];

    for (channel, unit, maybe_val) in pairs {
        let start_ns = now_monotonic_ns().max(1);
        let end_ns = now_monotonic_ns().max(start_ns).saturating_add(1);
        let s = *stream.seq;
        *stream.seq = stream.seq.saturating_add(1);
        let (quality, value) = match maybe_val {
            Some(v) if v.is_finite() => (Quality::Good, Some(v)),
            _ => (Quality::Missing, None),
        };
        let msg = PluginMessage::Measurement(Measurement {
            producer_id: stream.producer_id.to_string(),
            epoch: stream.epoch.to_string(),
            sequence: s,
            monotonic_ns: end_ns,
            utc_us: ts_utc_us,
            aperture_start_ns: start_ns,
            aperture_end_ns: end_ns,
            instrument_id: INSTRUMENT_ID.into(),
            channel: channel.into(),
            value,
            unit: unit.into(),
            quality,
            descriptor_hash: Some(format!("cvtl:{channel}:v1")),
            clock_mode: ClockMode::RealUtc,
        });
        send_with_commands(client, engine, pending_stop, &msg)?;
    }
    Ok(())
}

fn read_channel(
    latest: &BTreeMap<String, Measurement>,
    key: &str,
    now_us: i64,
) -> (Option<f64>, f64, Option<i64>) {
    let found = latest
        .get(key)
        .or_else(|| key.rsplit_once('/').and_then(|(_, bare)| latest.get(bare)));
    match found {
        Some(m) if m.quality == Quality::Good => match m.value {
            Some(v) if v.is_finite() => {
                if m.utc_us > now_us.saturating_add(5_000_000) {
                    return (None, f64::INFINITY, None);
                }
                let age_s = ((now_us - m.utc_us).max(0) as f64) / 1_000_000.0;
                (Some(v), age_s, Some(m.utc_us))
            }
            _ => (None, f64::INFINITY, None),
        },
        _ => (None, f64::INFINITY, None),
    }
}

fn send_control_op(
    http: &CoreClient,
    target: &str,
    grant_id: Option<&str>,
    rid_seq: &mut u64,
    op: ControlOp,
    tag: &str,
) -> Result<(), String> {
    let Some(gid) = grant_id else {
        return Err("missing grant_id".into());
    };
    *rid_seq += 1;
    let req = ControlRequest {
        schema_version: SCHEMA_VERSION,
        rid: format!("cvtl-{}-{tag}-{}", now_utc_us().abs(), *rid_seq),
        actor: Actor::Agent {
            id: DELEGATE_ID.into(),
            grant_id: gid.to_string(),
        },
        target: target.to_string(),
        op,
    };
    match http.control(&req) {
        Ok(res) => match res.outcome {
            ControlOutcome::Applied | ControlOutcome::Observed => Ok(()),
            other => Err(format!("{tag} outcome={other:?} ({})", res.code)),
        },
        Err(e) => Err(format!("{tag} transport error: {e}")),
    }
}

fn dispatch_stop(
    http: &CoreClient,
    target: &str,
    grant_id: Option<&str>,
    rid_seq: &mut u64,
    reason: &str,
) -> Result<(), String> {
    send_control_op(
        http,
        target,
        grant_id,
        rid_seq,
        ControlOp::Stop {
            reason: reason.to_string(),
        },
        "stop",
    )
}

/// Dispatch DriveAb with strict joint A/B semantics:
/// either BOTH branches are strictly above `MIN_BRANCH_DRIVE_W` and BOTH receive `SetSetpoint`,
/// or the entire request maps to explicit `Stop` on the source target.
/// Never silently omits one branch while it could still hold a prior non-zero setpoint.
fn dispatch_drive_ab(
    http: &CoreClient,
    target: &str,
    grant_id: Option<&str>,
    rid_seq: &mut u64,
    p_a_w: f64,
    p_b_w: f64,
) -> Result<(), DriveAbFailure> {
    let BranchDispatch::SetBoth { p_a_w, p_b_w } = classify_drive_ab(p_a_w, p_b_w) else {
        return dispatch_stop(
            http,
            target,
            grant_id,
            rid_seq,
            "уставка ветви ниже порога привода -> явный Stop",
        )
        .map_err(|err| DriveAbFailure {
            err: err.clone(),
            stop_retry_err: Some(err),
        });
    };
    let res_a = send_control_op(
        http,
        target,
        grant_id,
        rid_seq,
        ControlOp::SetSetpoint {
            channel: "smua".into(),
            value: p_a_w,
            unit: "W".into(),
        },
        "pa",
    );
    let res_b = if res_a.is_ok() {
        send_control_op(
            http,
            target,
            grant_id,
            rid_seq,
            ControlOp::SetSetpoint {
                channel: "smub".into(),
                value: p_b_w,
                unit: "W".into(),
            },
            "pb",
        )
    } else {
        Ok(())
    };
    if let Err(err) = res_a.and(res_b) {
        // Best-effort fail-closed Stop on partial A/B failure; retain StopDispatch for retry
        // only when the fallback Stop RPC itself fails transiently.
        if let Err(stop_err) = dispatch_stop(
            http,
            target,
            grant_id,
            rid_seq,
            &format!("частичный отказ A/B: {err}"),
        ) {
            return Err(DriveAbFailure {
                err: format!("{err}; повторный Stop также не удался: {stop_err}"),
                stop_retry_err: Some(stop_err),
            });
        }
        return Err(DriveAbFailure {
            err,
            stop_retry_err: None,
        });
    }
    Ok(())
}

fn is_permanent_grant_rejection(err: &str) -> bool {
    err.contains("missing grant_id")
        || err.contains("grant_missing")
        || err.contains("grant_fenced")
        || err.contains("grant_expired")
        || err.contains("grant_scope_mismatch")
        || err.contains("grant_op_denied")
}

fn shutdown_active_source_with_retries<F>(
    engine: &mut CvtlEngine,
    pending_stop: &mut Option<StopDispatch>,
    exit_reason: &str,
    max_attempts: usize,
    retry_delay: Duration,
    mut dispatch_stop_fn: F,
) -> Result<(), String>
where
    F: FnMut(&StopDispatch) -> Result<(), String>,
{
    if !needs_exit_shutdown(engine.state(), pending_stop) {
        return Ok(());
    }
    let stop = match pending_stop.take() {
        Some(existing) => {
            if is_heating_state(engine.state()) {
                let _ = engine.request_stop(exit_reason);
            }
            existing
        }
        None => {
            let cfg_snap = engine.config().clone();
            let _ = engine.request_stop(exit_reason);
            StopDispatch {
                reason: exit_reason.to_string(),
                was_heating: true,
                target_source: cfg_snap.target_source,
                grant_id: cfg_snap.grant_id,
            }
        }
    };

    let attempts = max_attempts.max(1);
    for attempt in 0..attempts {
        match dispatch_stop_fn(&stop) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if is_permanent_grant_rejection(&err) || attempt + 1 >= attempts {
                    engine.latch_fault(format!("отказ Stop при выходе: {err}"));
                    return Err(err);
                }
                if !retry_delay.is_zero() {
                    std::thread::sleep(retry_delay);
                }
            }
        }
    }
    Ok(())
}

fn matches_source_target(fault_target: &str, target_source: &str) -> bool {
    fault_target == target_source
        || fault_target
            .strip_prefix(target_source)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn has_latched_source_fault(
    source_faults: &BTreeMap<String, SourceFaultLatch>,
    target_source: &str,
) -> bool {
    source_faults
        .iter()
        .any(|(target, latch)| latch.latched && matches_source_target(target, target_source))
}

fn grant_stop_margin_us(grant: &GrantRecord, interval_ms: u64) -> i64 {
    let desired_us = (interval_ms.saturating_mul(3).max(5_000) as i64).saturating_mul(1_000);
    let ttl_us = grant
        .expires_utc_us
        .saturating_sub(grant.issued_utc_us)
        .max(0);
    desired_us.min(ttl_us / 4)
}

fn is_grant_usable_for_heating(
    grant: &GrantRecord,
    core_generation: u64,
    now_us: i64,
    target_source: &str,
    interval_ms: u64,
) -> bool {
    let margin_us = grant_stop_margin_us(grant, interval_ms);
    !grant.revoked
        && grant.generation == core_generation
        && now_us.saturating_add(margin_us) < grant.expires_utc_us
        && grant.delegate_id == DELEGATE_ID
        && grant.target == target_source
        && grant.allowed_ops.iter().any(|op| op == "set_setpoint")
        && grant.allowed_ops.iter().any(|op| op == "stop")
}

struct ConfigSnapshotTracker {
    startup_snapshot_established: bool,
    last_applied_cfg: Option<Value>,
}

impl ConfigSnapshotTracker {
    fn new(initial_fetch: Option<Option<Value>>) -> Self {
        match initial_fetch {
            Some(run_val) => Self {
                startup_snapshot_established: true,
                last_applied_cfg: run_val,
            },
            None => Self {
                startup_snapshot_established: false,
                last_applied_cfg: None,
            },
        }
    }

    fn poll_update(&mut self, fetched: Option<Option<Value>>) -> Option<Value> {
        let maybe_run = fetched?;
        if !self.startup_snapshot_established {
            self.startup_snapshot_established = true;
            self.last_applied_cfg = maybe_run;
            return None;
        }
        let run_val = maybe_run?;
        if self.last_applied_cfg.as_ref() != Some(&run_val) {
            self.last_applied_cfg = Some(run_val.clone());
            Some(run_val)
        } else {
            None
        }
    }
}

fn parse_run_config_from_json(run_val: Value) -> Result<CvtlRunConfig, String> {
    let obj = run_val
        .as_object()
        .ok_or_else(|| "config.cvtl.run must be a JSON object".to_string())?;
    let cmd = obj
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "config.cvtl.run missing string 'command'".to_string())?;
    if cmd == "arm" {
        for required in [
            "fixture_profile",
            "r_branch_a_ohm",
            "r_branch_b_ohm",
            "p_max_w",
            "fixture_masses",
        ] {
            if obj.get(required).is_none_or(Value::is_null) {
                return Err(format!(
                    "arm payload missing required passport field '{required}'"
                ));
            }
        }
    }
    serde_json::from_value::<CvtlRunConfig>(run_val)
        .map_err(|err| format!("invalid config.cvtl.run payload: {err}"))
}

fn fetch_cvtl_run_config(http: &CoreClient) -> Option<Option<Value>> {
    let (st, val) = http.get_json("/config").ok()?;
    if st != 200 {
        return None;
    }
    let parsed = serde_json::from_value::<ConfigResp>(val).ok()?;
    Some(
        parsed
            .config
            .get("cvtl")
            .and_then(|m| m.get("run"))
            .cloned(),
    )
}

fn parse_poll_interval_ms(args: &[String]) -> Result<u64, String> {
    parse_u64_flag(args, "--interval-ms", 200, false)
        .map(|v| v.clamp(100, 10_000))
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(e) = validate_known_flags(
        &args,
        &[
            "--socket",
            "--http-url",
            "--token",
            "--id",
            "--producer-id",
            "--interval-ms",
        ],
        &[],
    ) {
        eprintln!("cvtl-virtual-load: {e}");
        return ExitCode::from(2);
    }
    let socket = parse_cli_flag(&args, "--socket")
        .or_else(|| env::var("CRYODAQ_SOCKET").ok())
        .unwrap_or_else(default_socket_endpoint);
    let http_url = parse_cli_flag(&args, "--http-url")
        .or_else(|| env::var("CRYODAQ_HTTP").ok())
        .unwrap_or_else(|| "http://127.0.0.1:7420".into());
    let token = parse_cli_flag(&args, "--token").or_else(|| env::var("CRYODAQ_TOKEN").ok());
    let producer_id = parse_cli_flag(&args, "--id")
        .or_else(|| parse_cli_flag(&args, "--producer-id"))
        .or_else(|| env::var("CRYODAQ_PLUGIN_ID").ok())
        .unwrap_or_else(|| PRODUCER_DEFAULT.into());
    let interval_ms = match parse_poll_interval_ms(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("cvtl-virtual-load: {e}");
            return ExitCode::from(2);
        }
    };

    let epoch = format!("cvtl-{}", Utc::now().timestamp_micros());
    let mut ingress = match IngressClient::connect(&socket) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("cvtl-virtual-load: connect failed on {socket}: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = register_plugin(&mut ingress, &producer_id, &epoch) {
        eprintln!("cvtl-virtual-load: registration failed: {e}");
        return ExitCode::FAILURE;
    }

    let http = CoreClient::new(&http_url).with_auth_token(token);
    let mut engine = CvtlEngine::new(CvtlRunConfig::default());
    let mut seq: u64 = 1;
    let mut rid_seq: u64 = 0;
    let mut pending_stop: Option<StopDispatch> = None;
    // Snapshot any pre-existing `config.cvtl.run` on startup so a process restart NEVER
    // silently re-arms from a stale persisted `arm` command (even if the initial /config
    // read fails transiently and succeeds later in the loop).
    let mut cfg_tracker = ConfigSnapshotTracker::new(fetch_cvtl_run_config(&http));
    let boot = Instant::now();

    loop {
        let now_us = now_utc_us();
        let now_s = boot.elapsed().as_secs_f64();
        let mut stop_dispatch = pending_stop.take();

        let latest = http
            .get_json("/latest")
            .ok()
            .and_then(|(st, val)| {
                if st == 200 {
                    serde_json::from_value::<LatestResp>(val)
                        .ok()
                        .map(|r| r.latest)
                } else {
                    None
                }
            })
            .unwrap_or_default();

        // Poll operator config updates (`config.cvtl.run`) for one-button Arm / Stop
        if let Some(run_val) = cfg_tracker.poll_update(fetch_cvtl_run_config(&http)) {
            match parse_run_config_from_json(run_val) {
                Ok(new_cfg) => match new_cfg.command.as_str() {
                    "arm" => {
                        if is_heating_state(engine.state()) {
                            let msg = "cannot re-arm while actively heating; stop first";
                            eprintln!("cvtl-virtual-load: rejecting re-arm: {msg}");
                            engine.note_rejected_arm(msg);
                        } else {
                            // Flush any queued Stop on the previous target before replacing
                            // config so a changed `target_source` never drops its Stop.
                            let mut flush_faulted = false;
                            if let Some(stop) = stop_dispatch.take() {
                                let was_heating = stop.was_heating;
                                let stop_target = stop.target_source.clone();
                                if let Err(err) =
                                    execute_stop_dispatch(&mut pending_stop, stop, |s| {
                                        dispatch_stop(
                                            &http,
                                            &s.target_source,
                                            s.grant_id.as_deref(),
                                            &mut rid_seq,
                                            &s.reason,
                                        )
                                    })
                                {
                                    eprintln!(
                                        "cvtl-virtual-load: queued Stop RPC to {stop_target} before re-arm failed ({err}); verify Keithley OFF directly"
                                    );
                                    if was_heating {
                                        let msg = format!(
                                            "ошибка команды Stop на {stop_target} перед повторным Arm ({err}); проверьте OFF на приборе"
                                        );
                                        engine.latch_fault(msg);
                                        flush_faulted = true;
                                    }
                                }
                            }
                            if !flush_faulted {
                                let (t2, _, _) = read_channel(&latest, &new_cfg.t2_channel, now_us);
                                if let Err(err) = engine.arm(new_cfg, t2) {
                                    eprintln!("cvtl-virtual-load: arm rejected: {err}");
                                    engine.note_rejected_arm(&err);
                                }
                            }
                        }
                    }
                    "stop" => {
                        let was_heating = is_heating_state(engine.state());
                        let target_source = engine.config().target_source.clone();
                        let grant_id = engine.config().grant_id.clone();
                        let _ = engine.request_stop("команда оператора из UI");
                        merge_stop(
                            &mut stop_dispatch,
                            "команда оператора из UI".into(),
                            was_heating,
                            &target_source,
                            grant_id.as_deref(),
                        );
                    }
                    _ => {}
                },
                Err(err) => {
                    eprintln!("cvtl-virtual-load: {err}");
                    engine.note_rejected_arm(&err);
                }
            }
        }

        let cfg_snap = engine.config().clone();
        let (t2_k, t2_age_s, t2_utc_us) = read_channel(&latest, &cfg_snap.t2_channel, now_us);
        let (t1_k, t1_age_s, t1_utc_us) = read_channel(&latest, &cfg_snap.t1_channel, now_us);
        let (tf_hot_k, tf_hot_age_s, _) = read_channel(&latest, &cfg_snap.tf_hot_channel, now_us);
        let (tf_mid_k, tf_mid_age_s, _) = read_channel(&latest, &cfg_snap.tf_mid_channel, now_us);
        let (tf_tail_k, tf_tail_age_s, _) =
            read_channel(&latest, &cfg_snap.tf_tail_channel, now_us);
        let (tf_check_k, tf_check_age_s, _) =
            read_channel(&latest, &cfg_snap.tf_check_channel, now_us);
        let (p_meas_a_w, p_meas_a_age_s, p_meas_a_utc_us) =
            read_channel(&latest, &cfg_snap.power_a_channel, now_us);
        let (p_meas_b_w, p_meas_b_age_s, p_meas_b_utc_us) =
            read_channel(&latest, &cfg_snap.power_b_channel, now_us);

        // Fail-closed: transport/parse failure reading `/alarms` counts as latched fault!
        let source_fault_latched = match http.get_json("/alarms") {
            Ok((200, val)) => match serde_json::from_value::<AlarmsResp>(val) {
                Ok(r) => has_latched_source_fault(&r.source_faults, &cfg_snap.target_source),
                Err(_) => true,
            },
            _ => true,
        };

        let grant_valid = if let Some(gid) = cfg_snap.grant_id.as_deref() {
            http.get_json("/limits")
                .ok()
                .and_then(|(st, val)| {
                    if st == 200 {
                        serde_json::from_value::<LimitsResp>(val).ok()
                    } else {
                        None
                    }
                })
                .is_some_and(|lim| {
                    lim.grants.get(gid).is_some_and(|g| {
                        is_grant_usable_for_heating(
                            g,
                            lim.generation,
                            now_us,
                            &cfg_snap.target_source,
                            interval_ms,
                        )
                    })
                })
        } else {
            false
        };

        let frame = SensorFrame {
            now_s,
            t2_k,
            t2_age_s,
            t2_utc_us,
            t1_k,
            t1_age_s,
            t1_utc_us,
            tf_hot_k,
            tf_hot_age_s,
            tf_mid_k,
            tf_mid_age_s,
            tf_tail_k,
            tf_tail_age_s,
            tf_check_k,
            tf_check_age_s,
            p_meas_a_w,
            p_meas_a_age_s,
            p_meas_a_utc_us,
            p_meas_b_w,
            p_meas_b_age_s,
            p_meas_b_utc_us,
            source_fault_latched,
            grant_valid,
        };
        let state_before_tick = engine.state();
        let (action, mut tel) = engine.tick(&frame);
        if let CvtlAction::Stop { ref reason } = action {
            merge_stop(
                &mut stop_dispatch,
                reason.clone(),
                is_heating_state(state_before_tick),
                &cfg_snap.target_source,
                cfg_snap.grant_id.as_deref(),
            );
        }

        // Honest shutdown semantics: send Stop command without attempting to confirm physical OFF
        // via telemetry (verifying physical Keithley OFF is the operator's responsibility).
        // Retain StopDispatch only if Stop RPC failed transiently during active heating so subsequent
        // ticks and exit shutdown retry delivery to the original target_source.
        if let Some(stop) = stop_dispatch {
            let was_heating = stop.was_heating;
            let stop_target = stop.target_source.clone();
            if let Err(err) = execute_stop_dispatch(&mut pending_stop, stop, |s| {
                dispatch_stop(
                    &http,
                    &s.target_source,
                    s.grant_id.as_deref(),
                    &mut rid_seq,
                    &s.reason,
                )
            }) {
                eprintln!(
                    "cvtl-virtual-load: Stop RPC to {stop_target} failed ({err}); verify Keithley OFF directly"
                );
                if was_heating {
                    let msg = format!(
                        "ошибка команды Stop на {stop_target} ({err}); проверьте OFF на приборе"
                    );
                    engine.latch_fault(msg.clone());
                    tel.state = CvtlState::Fault;
                    tel.p_cmd_w = 0.0;
                    tel.p_cmd_a_w = 0.0;
                    tel.p_cmd_b_w = 0.0;
                    tel.status_reason = msg;
                }
            }
        } else if is_heating_state(engine.state()) {
            if let CvtlAction::DriveAb { p_a_w, p_b_w } = action {
                if let Err(failure) = dispatch_drive_ab(
                    &http,
                    &cfg_snap.target_source,
                    cfg_snap.grant_id.as_deref(),
                    &mut rid_seq,
                    p_a_w,
                    p_b_w,
                ) {
                    if let Some(ref stop_err) = failure.stop_retry_err {
                        if !is_permanent_grant_rejection(stop_err) {
                            merge_stop(
                                &mut pending_stop,
                                format!("частичный отказ A/B: {}", failure.err),
                                true,
                                &cfg_snap.target_source,
                                cfg_snap.grant_id.as_deref(),
                            );
                        }
                    }
                    let msg = format!("отказ доставки уставки A/B: {}", failure.err);
                    eprintln!("cvtl-virtual-load: {msg}");
                    engine.latch_fault(msg.clone());
                    tel.state = CvtlState::Fault;
                    tel.p_cmd_w = 0.0;
                    tel.p_cmd_a_w = 0.0;
                    tel.p_cmd_b_w = 0.0;
                    tel.status_reason = msg;
                }
            }
        }

        if let Err(e) = emit_telemetry(
            &mut ingress,
            &mut engine,
            &mut pending_stop,
            TelemetryStream {
                producer_id: &producer_id,
                epoch: &epoch,
                seq: &mut seq,
            },
            &tel,
        ) {
            let stop_res = shutdown_active_source_with_retries(
                &mut engine,
                &mut pending_stop,
                "потеря ingress-канала КВТН при активном нагреве",
                3,
                Duration::from_millis(100),
                |s| {
                    dispatch_stop(
                        &http,
                        &s.target_source,
                        s.grant_id.as_deref(),
                        &mut rid_seq,
                        &s.reason,
                    )
                },
            );
            if let Err(err) = stop_res {
                eprintln!("cvtl-virtual-load: exit Stop failed: {err}");
                return ExitCode::FAILURE;
            }
            if e.is_disconnected() {
                return ExitCode::SUCCESS;
            }
            eprintln!("cvtl-virtual-load: ingress emit error: {e}");
            return ExitCode::FAILURE;
        }

        match ingress.wait_interval_with_commands(Duration::from_millis(interval_ms), |cmd| {
            handle_core_command(&mut engine, &mut pending_stop, cmd)
        }) {
            Ok(()) => {}
            Err(e) => {
                let stop_res = shutdown_active_source_with_retries(
                    &mut engine,
                    &mut pending_stop,
                    "разрыв ingress-ожидания КВТН при активном нагреве",
                    3,
                    Duration::from_millis(100),
                    |s| {
                        dispatch_stop(
                            &http,
                            &s.target_source,
                            s.grant_id.as_deref(),
                            &mut rid_seq,
                            &s.reason,
                        )
                    },
                );
                if let Err(err) = stop_res {
                    eprintln!("cvtl-virtual-load: exit Stop failed: {err}");
                    return ExitCode::FAILURE;
                }
                if e.is_disconnected() {
                    return ExitCode::SUCCESS;
                }
                eprintln!("cvtl-virtual-load: wait loop error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cryodaq_cvtl_virtual_load::engine::FixtureResistanceProfile;

    fn mk_measurement(
        channel: &str,
        value: Option<f64>,
        quality: Quality,
        utc_us: i64,
    ) -> Measurement {
        Measurement {
            producer_id: "ls218-1".into(),
            epoch: "ep-1".into(),
            sequence: 1,
            monotonic_ns: 100,
            utc_us,
            aperture_start_ns: 90,
            aperture_end_ns: 100,
            instrument_id: "LS218_1".into(),
            channel: channel.into(),
            value,
            unit: "K".into(),
            quality,
            descriptor_hash: None,
            clock_mode: ClockMode::RealUtc,
        }
    }

    #[test]
    fn classify_drive_ab_enforces_joint_ab_semantics_and_never_omits_one_branch() {
        // P1-1a: 2.4 uW across 44/22 Ohm yields A=1.6 uW (> 1 uW), B=0.8 uW (<= 1 uW).
        // Must map jointly to Stop rather than updating only A and leaving B at prior power!
        assert_eq!(classify_drive_ab(1.6e-6, 0.8e-6), BranchDispatch::Stop);
        assert_eq!(classify_drive_ab(0.8e-6, 1.6e-6), BranchDispatch::Stop);
        assert_eq!(classify_drive_ab(0.0, 0.0), BranchDispatch::Stop);
        assert_eq!(classify_drive_ab(f64::NAN, 1.0), BranchDispatch::Stop);
        assert_eq!(classify_drive_ab(1.0, -0.1), BranchDispatch::Stop);

        // Both branches strictly above MIN_BRANCH_DRIVE_W -> set BOTH branches explicitly.
        assert_eq!(
            classify_drive_ab(2.2e-6, 1.1e-6),
            BranchDispatch::SetBoth {
                p_a_w: 2.2e-6,
                p_b_w: 1.1e-6,
            }
        );
    }

    #[test]
    fn shutdown_policy_allows_clean_armed_stop_and_rearm_without_off_confirmation() {
        let test_cfg = CvtlRunConfig {
            fixture_profile: Some(FixtureResistanceProfile::Legacy44_22),
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(test_cfg.clone());
        eng.arm(test_cfg.clone(), Some(4.22)).unwrap();
        assert_eq!(eng.state(), CvtlState::Armed);

        // Core Stop from Armed (e.g. driver-sim without Keithley telemetry) transitions cleanly to Idle
        // with was_heating = false so best-effort Stop failure does not produce a fake Fault.
        let mut pending: Option<StopDispatch> = None;
        let stop_cmd = CoreCommand {
            rid: "rid-1".into(),
            target: "cvtl-1".into(),
            generation: 1,
            op: ControlOp::Stop {
                reason: "operator stop".into(),
            },
        };
        let receipt = handle_core_command(&mut eng, &mut pending, &stop_cmd);
        assert_eq!(receipt.outcome, CommandOutcome::Applied);
        assert_eq!(eng.state(), CvtlState::Idle);
        let stop = pending.expect("stop queued for best-effort Keithley dispatch");
        assert!(!stop.was_heating);
        assert!(!needs_exit_shutdown(CvtlState::Idle, &Some(stop)));

        // Re-arm immediately succeeds without waiting for OFF confirmation telemetry
        eng.arm(test_cfg, Some(4.22)).unwrap();
        assert_eq!(eng.state(), CvtlState::Armed);

        // Exit shutdown guard triggers for active heating states or pending heating stop
        assert!(needs_exit_shutdown(CvtlState::Running, &None));
        assert!(needs_exit_shutdown(CvtlState::ColdConfirm, &None));
        assert!(!needs_exit_shutdown(CvtlState::Armed, &None));
        assert!(!needs_exit_shutdown(CvtlState::Idle, &None));
        let mut heating_stop = None;
        merge_stop(
            &mut heating_stop,
            "active stop".into(),
            true,
            "keithley-old",
            Some("grant-old"),
        );
        merge_stop(
            &mut heating_stop,
            "follow-up".into(),
            false,
            "keithley-new",
            Some("grant-new"),
        );
        let hs = heating_stop.as_ref().unwrap();
        assert!(hs.was_heating);
        assert_eq!(hs.target_source, "keithley-old");
        assert_eq!(hs.grant_id.as_deref(), Some("grant-old"));
        assert!(needs_exit_shutdown(CvtlState::Idle, &heating_stop));
    }

    #[test]
    fn failed_heating_stop_rpc_is_retained_for_retry_while_armed_failure_and_success_clear() {
        let mut pending: Option<StopDispatch> = None;

        // 1. Transient Stop failure while heating retains original target/grant for next tick & exit
        let heating = StopDispatch {
            reason: "T2 silence trip".into(),
            was_heating: true,
            target_source: "keithley-1".into(),
            grant_id: Some("grant-1".into()),
        };
        let err = execute_stop_dispatch(&mut pending, heating, |_| {
            Err("stop transport error: connection refused".into())
        })
        .unwrap_err();
        assert!(err.contains("connection refused"));
        let retained = pending
            .take()
            .expect("failed heating Stop must be retained");
        assert!(retained.was_heating);
        assert_eq!(retained.target_source, "keithley-1");
        assert_eq!(retained.grant_id.as_deref(), Some("grant-1"));
        assert!(needs_exit_shutdown(
            CvtlState::Fault,
            &Some(retained.clone())
        ));

        // 2. Retry succeeds -> cleared cleanly without OFF confirmation
        execute_stop_dispatch(&mut pending, retained, |_| Ok(())).unwrap();
        assert!(pending.is_none());

        // 3. Transient Stop failure when NOT heating (e.g. Armed under driver-sim) is NOT retained
        let armed_only = StopDispatch {
            reason: "operator stop".into(),
            was_heating: false,
            target_source: "keithley-1".into(),
            grant_id: Some("grant-2".into()),
        };
        assert!(execute_stop_dispatch(&mut pending, armed_only, |_| {
            Err("stop transport error: connection refused".into())
        })
        .is_err());
        assert!(pending.is_none());
    }

    #[test]
    fn source_fault_check_requires_latched_and_matches_subtargets() {
        let mut faults = BTreeMap::new();
        faults.insert(
            "keithley-1".into(),
            SourceFaultLatch {
                target: "keithley-1".into(),
                latched: false,
                automatic_trip_armed: true,
                cleared_via_override: false,
                readback_verified: true,
                updated_utc_us: 1_000,
                last_fault_code: None,
                reason: "armed only".into(),
            },
        );
        assert!(!has_latched_source_fault(&faults, "keithley-1"));

        faults.insert(
            "keithley-1/smua".into(),
            SourceFaultLatch {
                target: "keithley-1/smua".into(),
                latched: true,
                automatic_trip_armed: true,
                cleared_via_override: false,
                readback_verified: true,
                updated_utc_us: 2_000,
                last_fault_code: Some("OCP".into()),
                reason: "tripped".into(),
            },
        );
        assert!(has_latched_source_fault(&faults, "keithley-1"));
        assert!(!has_latched_source_fault(&faults, "keithley-2"));
    }

    #[test]
    fn read_channel_rejects_bad_and_missing_quality() {
        let mut latest = BTreeMap::new();
        latest.insert(
            "T6".into(),
            mk_measurement("T6", Some(380.0), Quality::Bad, 1_000_000),
        );
        latest.insert(
            "T2".into(),
            mk_measurement("T2", Some(18.5), Quality::Good, 1_000_000),
        );
        let (t6, _, _) = read_channel(&latest, "T6", 2_000_000);
        let (t2, age_s, ts) = read_channel(&latest, "T2", 2_000_000);
        assert!(t6.is_none());
        assert_eq!(t2, Some(18.5));
        assert!((age_s - 1.0).abs() < 1e-6);
        assert_eq!(ts, Some(1_000_000));
    }

    #[test]
    fn grant_triggers_proactive_stop_before_authority_expiry() {
        let grant = GrantRecord {
            grant_id: "g-1".into(),
            delegate_id: DELEGATE_ID.into(),
            target: "keithley-1".into(),
            allowed_ops: vec!["set_setpoint".into(), "stop".into()],
            min_value: Some(0.0),
            max_value: Some(25.0),
            generation: 3,
            issued_utc_us: 0,
            expires_utc_us: 60_000_000, // 60 s TTL -> 5 s stop margin
            revoked: false,
            reason: "cvtl test".into(),
        };
        assert!(is_grant_usable_for_heating(
            &grant,
            3,
            50_000_000,
            "keithley-1",
            500
        ));
        // At 56 s (4 s left before expiry, while grant is STILL valid in AuthorityEngine),
        // CVTL must treat grant as expiring so Stop is dispatched before grant_expired.
        assert!(!is_grant_usable_for_heating(
            &grant,
            3,
            56_000_000,
            "keithley-1",
            500
        ));
    }

    #[test]
    fn startup_config_snapshot_waits_for_first_successful_read() {
        let mut tracker = ConfigSnapshotTracker::new(None);
        let stale_arm = json!({ "command": "arm", "arm_nonce": "old-1" });
        // Transient failed poll keeps snapshot pending
        assert!(tracker.poll_update(None).is_none());
        // First successful /config establishes baseline snapshot without firing stale arm
        assert!(tracker.poll_update(Some(Some(stale_arm.clone()))).is_none());
        // Repeating the same config does not trigger
        assert!(tracker.poll_update(Some(Some(stale_arm))).is_none());
        // Subsequent new arm config DOES trigger
        let fresh_arm = json!({ "command": "arm", "arm_nonce": "new-2" });
        assert_eq!(
            tracker.poll_update(Some(Some(fresh_arm.clone()))),
            Some(fresh_arm)
        );
    }

    #[test]
    fn exit_shutdown_stops_active_source_with_bounded_retry_and_noop_when_idle() {
        // 1. Idle without pending stop is an immediate no-op (preserves PLG-09 exit timing).
        let mut idle_eng = CvtlEngine::new(CvtlRunConfig::default());
        let mut none_pending = None;
        let mut calls = 0usize;
        shutdown_active_source_with_retries(
            &mut idle_eng,
            &mut none_pending,
            "ingress disconnect",
            3,
            Duration::ZERO,
            |_| {
                calls += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, 0);

        // 2. Active Running state dispatches Stop on exit and retries transient HTTP errors.
        let mut active_eng = CvtlEngine::new(CvtlRunConfig::default());
        let arm_cfg = CvtlRunConfig {
            fixture_profile: Some(FixtureResistanceProfile::Legacy44_22),
            grant_id: Some("g-active".into()),
            target_source: "keithley-1".into(),
            ..Default::default()
        };
        active_eng.arm(arm_cfg, Some(25.0)).unwrap();
        for s in 0..60 {
            let t = 25.0 - 0.1 * (s as f64);
            active_eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_mid_k: Some(t),
                grant_valid: true,
                ..Default::default()
            });
        }
        assert_eq!(active_eng.state(), CvtlState::Running);

        let mut active_pending = None;
        let mut attempts = 0usize;
        let mut stopped_target = None;
        shutdown_active_source_with_retries(
            &mut active_eng,
            &mut active_pending,
            "ingress disconnect",
            3,
            Duration::ZERO,
            |s| {
                attempts += 1;
                if attempts < 2 {
                    return Err("transient transport error".into());
                }
                stopped_target = Some((s.target_source.clone(), s.grant_id.clone()));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(attempts, 2);
        assert_eq!(
            stopped_target,
            Some(("keithley-1".into(), Some("g-active".into())))
        );
        assert_eq!(active_eng.state(), CvtlState::Idle);
    }

    #[test]
    fn poll_interval_defaults_to_200ms_and_clamps_to_100_10000() {
        assert_eq!(parse_poll_interval_ms(&[]).unwrap(), 200);
        assert_eq!(
            parse_poll_interval_ms(&["--interval-ms".into(), "50".into()]).unwrap(),
            100
        );
        assert_eq!(
            parse_poll_interval_ms(&["--interval-ms".into(), "150".into()]).unwrap(),
            150
        );
        assert_eq!(
            parse_poll_interval_ms(&["--interval-ms".into(), "25000".into()]).unwrap(),
            10_000
        );
    }

    #[test]
    fn r4_parse_run_config_rejects_bare_arm_and_missing_passport_fields() {
        assert!(parse_run_config_from_json(json!({ "command": "arm" })).is_err());
        assert!(parse_run_config_from_json(json!({
            "command": "arm",
            "fixture_profile": "new_50_25"
        }))
        .is_err());
        assert!(parse_run_config_from_json(json!({
            "command": "arm",
            "fixture_profile": "new_50_25",
            "r_branch_a_ohm": 50.0,
            "r_branch_b_ohm": 25.0,
            "p_max_w": 38.88,
            "fixture_masses": {
                "cu_hot_kg": 0.117859,
                "cu_mid_kg": 0.704568,
                "cu_tail_kg": 0.152085,
                "ss304_fasteners_kg": 0.02
            }
        }))
        .is_ok());
        assert!(parse_run_config_from_json(json!({ "command": "stop" })).is_ok());
    }

    #[test]
    fn r4_status_receipt_returns_effective_accepted_config_and_rejected_rearm_error() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        let mut pending = None;

        let arm_cfg = CvtlRunConfig {
            command: "arm".into(),
            arm_nonce: Some("nonce-r4".into()),
            grant_id: Some("grant-r4".into()),
            fixture_profile: Some(FixtureResistanceProfile::New50_25),
            r_branch_a_ohm: 50.0,
            r_branch_b_ohm: 25.0,
            p_max_w: 38.88,
            body_heat_w: 2.25,
            cold_q_finish_w: 5.6,
            cold_confirm_points_w: vec![5.2, 1.5, 0.0],
            require_t1_confirmation: true,
            ..Default::default()
        };
        eng.arm(arm_cfg, Some(20.0)).unwrap();

        // Rejected re-arm (k_v=1.0 / 48 W) preserves Armed state and records error
        let bad_rearm = CvtlRunConfig {
            command: "arm".into(),
            fixture_profile: Some(FixtureResistanceProfile::New50_25),
            r_branch_a_ohm: 50.0,
            r_branch_b_ohm: 25.0,
            k_v: 1.0,
            k_i: 1.0,
            p_max_w: 48.0,
            ..Default::default()
        };
        assert!(eng.arm(bad_rearm, Some(20.0)).is_err());

        let status_cmd = CoreCommand {
            rid: "rid-status".into(),
            target: "cvtl-1".into(),
            generation: 1,
            op: ControlOp::Status {
                related_rid: "rid-arm".into(),
            },
        };
        let receipt = handle_core_command(&mut eng, &mut pending, &status_cmd);
        assert_eq!(receipt.outcome, CommandOutcome::Applied);
        let payload = &receipt.readback;
        assert_eq!(payload["cvtl_state"], json!("armed"));
        assert_eq!(payload["arm_accepted"], json!(true));
        assert!(payload["last_arm_error"]
            .as_str()
            .is_some_and(|s| s.contains("0.9")));
        let eff = &payload["effective_config"];
        assert_eq!(eff["fixture_profile"], json!("new_50_25"));
        assert_eq!(eff["r_branch_a_ohm"], json!(50.0));
        assert_eq!(eff["r_branch_b_ohm"], json!(25.0));
        assert_eq!(eff["p_max_w"], json!(38.88));
        assert_eq!(eff["body_heat_w"], json!(2.25));
        assert_eq!(eff["cold_q_finish_w"], json!(5.6));
        assert_eq!(eff["cold_confirm_points_w"], json!([5.2, 1.5, 0.0]));
        assert_eq!(eff["require_t1_confirmation"], json!(true));
        assert_eq!(payload["ordered_shelves_w"], json!([5.2, 1.5, 0.0]));
        assert_eq!(payload["completed_shelves"], json!([]));
        assert_eq!(payload["skipped_shelves_w"], json!([]));
    }
}
