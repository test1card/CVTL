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

fn attempt_shutdown_on_exit(
    http: &CoreClient,
    engine: &CvtlEngine,
    pending_stop: &Option<StopDispatch>,
    rid_seq: &mut u64,
    exit_reason: &str,
) {
    if !needs_exit_shutdown(engine.state(), pending_stop) {
        return;
    }
    let cfg = engine.config();
    let (target, grant) = match pending_stop {
        Some(stop) => (stop.target_source.as_str(), stop.grant_id.as_deref()),
        None => (cfg.target_source.as_str(), cfg.grant_id.as_deref()),
    };
    if let Err(err) = dispatch_stop(http, target, grant, rid_seq, exit_reason) {
        eprintln!(
            "cvtl-virtual-load: best-effort Stop before exit failed ({err}); verify Keithley OFF directly"
        );
    }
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
            "3-zone C1 fixture enthalpy rate (60 s)",
        ),
        (
            "cvtl_qc_minus_b_60s_w",
            "W",
            "non-stationary contact flow q_c - B_obj (60 s)",
        ),
        (
            "cvtl_qc_minus_b_90s_w",
            "W",
            "non-stationary contact flow q_c - B_obj (90 s)",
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
            "dynamic vs shelf Stage-1 T1 mismatch",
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
        ControlOp::Status { .. } => CommandReceipt::new(
            cmd.rid.clone(),
            CommandOutcome::Applied,
            json!({
                "cvtl_state": engine.state(),
                "status_reason": engine.status_reason(),
                "calibration_points": engine.calibration_points(),
            }),
        ),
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

fn emit_telemetry(
    client: &mut IngressClient,
    engine: &mut CvtlEngine,
    pending_stop: &mut Option<StopDispatch>,
    producer_id: &str,
    epoch: &str,
    seq: &mut u64,
    tel: &CvtlTelemetry,
) -> Result<(), IngressError> {
    let ts_utc_us = Utc::now().timestamp_micros();
    let pairs: [(&str, &str, Option<f64>); 14] = [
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
    ];

    for (channel, unit, maybe_val) in pairs {
        let start_ns = now_monotonic_ns();
        let end_ns = now_monotonic_ns().max(start_ns).saturating_add(1);
        let s = *seq;
        *seq = seq.saturating_add(1);
        let (quality, value) = match maybe_val {
            Some(v) if v.is_finite() => (Quality::Good, Some(v)),
            _ => (Quality::Missing, None),
        };
        let msg = PluginMessage::Measurement(Measurement {
            producer_id: producer_id.to_string(),
            epoch: epoch.to_string(),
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
) -> Result<(), String> {
    let BranchDispatch::SetBoth { p_a_w, p_b_w } = classify_drive_ab(p_a_w, p_b_w) else {
        return dispatch_stop(
            http,
            target,
            grant_id,
            rid_seq,
            "уставка ветви ниже порога привода -> явный Stop",
        );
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
        // Best-effort fail-closed Stop on partial A/B failure; return error so caller latches Fault.
        if let Err(stop_err) = dispatch_stop(
            http,
            target,
            grant_id,
            rid_seq,
            &format!("частичный отказ A/B: {err}"),
        ) {
            return Err(format!("{err}; повторный Stop также не удался: {stop_err}"));
        }
        return Err(err);
    }
    Ok(())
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
    let interval_ms = match parse_u64_flag(&args, "--interval-ms", 1000, false) {
        Ok(v) => v.clamp(200, 10_000),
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
    // Track startup `/config` sync explicitly: NEVER accept an `arm` command until at least one
    // `/config` read has succeeded and its pre-existing value has been consumed (Codex P1 fix).
    let mut startup_config_synced = false;
    let mut last_applied_cfg: Option<Value> = None;
    if let Ok((200, val)) = http.get_json("/config") {
        if let Ok(parsed) = serde_json::from_value::<ConfigResp>(val) {
            startup_config_synced = true;
            last_applied_cfg = parsed
                .config
                .get("cvtl")
                .and_then(|m| m.get("run"))
                .cloned();
        }
    }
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
        if let Ok((200, val)) = http.get_json("/config") {
            if let Ok(parsed) = serde_json::from_value::<ConfigResp>(val) {
                let run_val_opt = parsed.config.get("cvtl").and_then(|m| m.get("run"));
                if !startup_config_synced {
                    // Consume the first successful config snapshot without executing any stale `arm`.
                    startup_config_synced = true;
                    last_applied_cfg = run_val_opt.cloned();
                } else if let Some(run_val) = run_val_opt {
                    if last_applied_cfg.as_ref() != Some(run_val) {
                        last_applied_cfg = Some(run_val.clone());
                        if let Ok(new_cfg) =
                            serde_json::from_value::<CvtlRunConfig>(run_val.clone())
                        {
                            match new_cfg.command.as_str() {
                                "arm" => {
                                    if is_heating_state(engine.state()) {
                                        eprintln!(
                                            "cvtl-virtual-load: rejecting re-arm while actively heating; stop first"
                                        );
                                    } else {
                                        // Flush any queued Stop on the previous target before replacing
                                        // config so a changed `target_source` never drops its Stop.
                                        let mut flush_faulted = false;
                                        if let Some(stop) = stop_dispatch.take() {
                                            if let Err(err) = dispatch_stop(
                                                &http,
                                                &stop.target_source,
                                                stop.grant_id.as_deref(),
                                                &mut rid_seq,
                                                &stop.reason,
                                            ) {
                                                eprintln!(
                                                    "cvtl-virtual-load: queued Stop RPC to {} before re-arm failed ({err}); verify Keithley OFF directly",
                                                    stop.target_source
                                                );
                                                if stop.was_heating {
                                                    let msg = format!(
                                                        "ошибка команды Stop на {} перед повторным Arm ({err}); проверьте OFF на приборе",
                                                        stop.target_source
                                                    );
                                                    engine.latch_fault(msg);
                                                    flush_faulted = true;
                                                }
                                            }
                                        }
                                        if !flush_faulted {
                                            let (t2, _, _) =
                                                read_channel(&latest, &new_cfg.t2_channel, now_us);
                                            if let Err(err) = engine.arm(new_cfg, t2) {
                                                eprintln!("cvtl-virtual-load: arm rejected: {err}");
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
                            }
                        }
                    }
                }
            }
        }

        let cfg_snap = engine.config().clone();
        let (t2_k, t2_age_s, t2_utc_us) = read_channel(&latest, &cfg_snap.t2_channel, now_us);
        let (t1_k, t1_age_s, _) = read_channel(&latest, &cfg_snap.t1_channel, now_us);
        let (tf_hot_k, tf_hot_age_s, _) = read_channel(&latest, &cfg_snap.tf_hot_channel, now_us);
        let (tf_mid_k, tf_mid_age_s, _) = read_channel(&latest, &cfg_snap.tf_mid_channel, now_us);
        let (tf_tail_k, tf_tail_age_s, _) =
            read_channel(&latest, &cfg_snap.tf_tail_channel, now_us);
        let (tf_check_k, _, _) = read_channel(&latest, &cfg_snap.tf_check_channel, now_us);
        let (p_meas_a_w, p_meas_a_age_s, _) =
            read_channel(&latest, &cfg_snap.power_a_channel, now_us);
        let (p_meas_b_w, p_meas_b_age_s, _) =
            read_channel(&latest, &cfg_snap.power_b_channel, now_us);

        // Fail-closed: transport/parse failure reading `/alarms` counts as latched fault!
        let source_fault_latched = match http.get_json("/alarms") {
            Ok((200, val)) => match serde_json::from_value::<AlarmsResp>(val) {
                Ok(r) => r.source_faults.contains_key(&cfg_snap.target_source),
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
                        !g.revoked
                            && g.generation == lim.generation
                            && now_us <= g.expires_utc_us
                            && g.delegate_id == DELEGATE_ID
                            && g.target == cfg_snap.target_source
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
            tf_hot_k,
            tf_hot_age_s,
            tf_mid_k,
            tf_mid_age_s,
            tf_tail_k,
            tf_tail_age_s,
            tf_check_k,
            p_meas_a_w,
            p_meas_a_age_s,
            p_meas_b_w,
            p_meas_b_age_s,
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
        if let Some(stop) = stop_dispatch {
            if let Err(err) = dispatch_stop(
                &http,
                &stop.target_source,
                stop.grant_id.as_deref(),
                &mut rid_seq,
                &stop.reason,
            ) {
                eprintln!(
                    "cvtl-virtual-load: Stop RPC to {} failed ({err}); verify Keithley OFF directly",
                    stop.target_source
                );
                if stop.was_heating {
                    let msg = format!(
                        "ошибка команды Stop на {} ({err}); проверьте OFF на приборе",
                        stop.target_source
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
                if let Err(err) = dispatch_drive_ab(
                    &http,
                    &cfg_snap.target_source,
                    cfg_snap.grant_id.as_deref(),
                    &mut rid_seq,
                    p_a_w,
                    p_b_w,
                ) {
                    let msg = format!("отказ доставки уставки A/B: {err}");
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
            &producer_id,
            &epoch,
            &mut seq,
            &tel,
        ) {
            attempt_shutdown_on_exit(
                &http,
                &engine,
                &pending_stop,
                &mut rid_seq,
                "обрыв ingress при отправке телеметрии КВТН",
            );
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
            Err(e) if e.is_disconnected() => {
                attempt_shutdown_on_exit(
                    &http,
                    &engine,
                    &pending_stop,
                    &mut rid_seq,
                    "разрыв ingress в цикле ожидания КВТН",
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                attempt_shutdown_on_exit(
                    &http,
                    &engine,
                    &pending_stop,
                    &mut rid_seq,
                    "ошибка ingress в цикле ожидания КВТН",
                );
                eprintln!("cvtl-virtual-load: wait loop error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        eng.arm(CvtlRunConfig::default(), Some(4.22)).unwrap();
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
        eng.arm(CvtlRunConfig::default(), Some(4.22)).unwrap();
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
}
