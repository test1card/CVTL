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
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const PRODUCER_DEFAULT: &str = "cvtl-1";
const INSTRUMENT_ID: &str = "CVTL_1";
const DELEGATE_ID: &str = "cvtl-virtual-load";
const OFF_POWER_THRESHOLD_W: f64 = 0.05;

#[derive(Debug, Clone, Copy)]
struct BranchRead {
    output_state: Option<f64>,
    output_age_s: f64,
    output_utc_us: Option<i64>,
    power_w: Option<f64>,
    power_age_s: f64,
    power_utc_us: Option<i64>,
}

impl BranchRead {
    fn new(
        output: (Option<f64>, f64, Option<i64>),
        power: (Option<f64>, f64, Option<i64>),
    ) -> Self {
        Self {
            output_state: output.0,
            output_age_s: output.1,
            output_utc_us: output.2,
            power_w: power.0,
            power_age_s: power.1,
            power_utc_us: power.2,
        }
    }
}

#[derive(Debug, Clone)]
struct PendingShutdown {
    reason: String,
    /// UTC timestamp when shutdown was initiated.
    initiated_utc_us: i64,
    /// UTC timestamp when ControlOp::Stop was actually acknowledged (None until dispatched).
    dispatched_utc_us: Option<i64>,
    /// Monotonic time when shutdown was initiated (used to escalate missing OFF confirmation).
    initiated_s: f64,
    /// True once ControlOp::Stop was acknowledged (Applied/Observed) by cryodaq-core.
    stop_dispatched: bool,
    last_error: Option<String>,
}

impl PendingShutdown {
    fn new(reason: String, initiated_utc_us: i64, initiated_s: f64, stop_dispatched: bool) -> Self {
        Self {
            reason,
            initiated_utc_us,
            dispatched_utc_us: stop_dispatched.then_some(initiated_utc_us),
            initiated_s,
            stop_dispatched,
            last_error: None,
        }
    }

    fn reference_utc_us(&self) -> i64 {
        self.dispatched_utc_us.unwrap_or(self.initiated_utc_us)
    }

    /// Physical A/B OFF requires BOTH fresh post-stop output-state == 0 (disabled)
    /// AND fresh post-stop measured power <= 0.05 W on BOTH branches.
    fn has_fresh_off_ab(&self, a: BranchRead, b: BranchRead, max_age_s: f64) -> bool {
        let ref_utc_us = self.reference_utc_us();
        let is_off = |r: BranchRead| {
            let output_off = r
                .output_state
                .is_some_and(|v| v.is_finite() && v.abs() < 0.5)
                && r.output_age_s <= max_age_s
                && r.output_utc_us.is_some_and(|ts| ts >= ref_utc_us);
            let power_zero = r
                .power_w
                .is_some_and(|p| p.is_finite() && p.abs() <= OFF_POWER_THRESHOLD_W)
                && r.power_age_s <= max_age_s
                && r.power_utc_us.is_some_and(|ts| ts >= ref_utc_us);
            output_off && power_zero
        };
        is_off(a) && is_off(b)
    }

    /// Detects either branch still enabled (output >= 0.5) OR delivering > 0.05 W
    /// strictly AFTER ControlOp::Stop was actually dispatched (ignores pre-dispatch samples).
    fn has_post_stop_active_output(&self, a: BranchRead, b: BranchRead, max_age_s: f64) -> bool {
        let Some(dispatched_utc_us) = self.dispatched_utc_us else {
            return false;
        };
        if !self.stop_dispatched {
            return false;
        }
        let is_on = |r: BranchRead| {
            let output_on = r.output_state.is_some_and(|v| v.is_finite() && v >= 0.5)
                && r.output_age_s <= max_age_s
                && r.output_utc_us.is_some_and(|ts| ts > dispatched_utc_us);
            let power_on = r
                .power_w
                .is_some_and(|p| p.is_finite() && p.abs() > OFF_POWER_THRESHOLD_W)
                && r.power_age_s <= max_age_s
                && r.power_utc_us.is_some_and(|ts| ts > dispatched_utc_us);
            output_on || power_on
        };
        is_on(a) || is_on(b)
    }

    fn should_dispatch_stop(&self, now_s: f64, max_age_s: f64, post_stop_nonzero: bool) -> bool {
        !self.stop_dispatched || post_stop_nonzero || (now_s - self.initiated_s >= max_age_s)
    }
}

fn queue_shutdown(
    pending: &mut Option<PendingShutdown>,
    reason: String,
    now_us: i64,
    now_s: f64,
    stop_dispatched: bool,
) {
    match pending {
        Some(existing) => {
            // Preserve an already-acknowledged shutdown when the same reason repeats
            // (e.g. during a zero-watt shelf); only re-arm dispatch on a genuinely new reason.
            if existing.reason != reason {
                existing.reason = reason;
                if !stop_dispatched {
                    existing.stop_dispatched = false;
                }
            }
        }
        None => {
            *pending = Some(PendingShutdown::new(reason, now_us, now_s, stop_dispatched));
        }
    }
}

fn needs_exit_shutdown(state: CvtlState, pending: &Option<PendingShutdown>) -> bool {
    matches!(state, CvtlState::Running | CvtlState::ColdConfirm) || pending.is_some()
}

fn attempt_shutdown_on_exit(
    http: &CoreClient,
    engine: &CvtlEngine,
    pending_shutdown: &Option<PendingShutdown>,
    rid_seq: &mut u64,
    exit_reason: &str,
) {
    if !needs_exit_shutdown(engine.state(), pending_shutdown) {
        return;
    }
    let cfg = engine.config();
    if let Err(err) = dispatch_stop(
        http,
        &cfg.target_source,
        cfg.grant_id.as_deref(),
        rid_seq,
        exit_reason,
    ) {
        eprintln!(
            "cvtl-virtual-load: fail-closed Stop before exit failed ({err}); independent OFF required"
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
    pending_stop_reason: &mut Option<String>,
    cmd: &CoreCommand,
) -> CommandReceipt {
    match &cmd.op {
        ControlOp::Stop { reason } => {
            let stop_reason = format!("core stop: {reason}");
            let _ = engine.request_stop(stop_reason.clone());
            *pending_stop_reason = Some(stop_reason);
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
    pending_stop_reason: &mut Option<String>,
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
                let receipt = handle_core_command(engine, pending_stop_reason, &cmd);
                client.send_command_receipt(&receipt)?;
            }
            IngressFrame::CommandReceipt(_) => {}
        }
    }
}

fn emit_telemetry(
    client: &mut IngressClient,
    engine: &mut CvtlEngine,
    pending_stop_reason: &mut Option<String>,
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
        send_with_commands(client, engine, pending_stop_reason, &msg)?;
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

/// Dispatch DriveAb fail-closed: checks outcome of both A and B commands.
/// On partial or indeterminate failure, immediately attempts Stop to the entire source target
/// and returns Err((reason, stop_fail_ok)) so the caller retains a PendingShutdown until
/// Stop succeeds and fresh post-stop A/B OFF evidence arrives.
fn dispatch_drive_ab(
    http: &CoreClient,
    target: &str,
    grant_id: Option<&str>,
    rid_seq: &mut u64,
    p_a_w: f64,
    p_b_w: f64,
) -> Result<(), (String, bool)> {
    // Driver rejects SetSetpoint(<= 0 W): zero request always maps to explicit Stop.
    if p_a_w <= 1e-6 && p_b_w <= 1e-6 {
        return match dispatch_stop(
            http,
            target,
            grant_id,
            rid_seq,
            "нулевая уставка КВТН -> явный Stop",
        ) {
            Ok(()) => Ok(()),
            Err(err) => Err((err, false)),
        };
    }
    let res_a = if p_a_w > 1e-6 {
        send_control_op(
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
        )
    } else {
        Ok(())
    };
    let res_b = if res_a.is_ok() && p_b_w > 1e-6 {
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
        // Fail-closed: immediately attempt Stop on BOTH branches and report whether Stop succeeded.
        let stop_fail_ok = dispatch_stop(
            http,
            target,
            grant_id,
            rid_seq,
            &format!("частичный отказ A/B: {err}"),
        )
        .is_ok();
        return Err((err, stop_fail_ok));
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
    let producer_id = parse_cli_flag(&args, "--producer-id")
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
    let mut pending_stop_reason: Option<String> = None;
    let mut pending_shutdown: Option<PendingShutdown> = None;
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

        if let Some(reason) = pending_stop_reason.take() {
            queue_shutdown(&mut pending_shutdown, reason, now_us, now_s, false);
        }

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
                                    if pending_shutdown.is_some() {
                                        engine.latch_fault(
                                            "взведение заблокировано: предыдущий останов A/B не подтверждён",
                                        );
                                    } else if matches!(
                                        engine.state(),
                                        CvtlState::Running | CvtlState::ColdConfirm
                                    ) {
                                        eprintln!(
                                            "cvtl-virtual-load: rejecting re-arm while actively heating; stop first"
                                        );
                                    } else {
                                        let (t2, _, _) =
                                            read_channel(&latest, &new_cfg.t2_channel, now_us);
                                        if let Err(err) = engine.arm(new_cfg, t2) {
                                            eprintln!("cvtl-virtual-load: arm rejected: {err}");
                                        }
                                    }
                                }
                                "stop" => {
                                    let _ = engine.request_stop("команда оператора из UI");
                                    queue_shutdown(
                                        &mut pending_shutdown,
                                        "команда оператора из UI".into(),
                                        now_us,
                                        now_s,
                                        false,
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
        let (p_meas_a_w, p_meas_a_age_s, p_meas_a_utc_us) =
            read_channel(&latest, &cfg_snap.power_a_channel, now_us);
        let (p_meas_b_w, p_meas_b_age_s, p_meas_b_utc_us) =
            read_channel(&latest, &cfg_snap.power_b_channel, now_us);
        let out_a = read_channel(&latest, &cfg_snap.output_a_channel, now_us);
        let out_b = read_channel(&latest, &cfg_snap.output_b_channel, now_us);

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
        let (action, mut tel) = engine.tick(&frame);
        if let CvtlAction::Stop { ref reason } = action {
            queue_shutdown(&mut pending_shutdown, reason.clone(), now_us, now_s, false);
        }

        if let Some(mut ps) = pending_shutdown.take() {
            let branch_a = BranchRead::new(out_a, (p_meas_a_w, p_meas_a_age_s, p_meas_a_utc_us));
            let branch_b = BranchRead::new(out_b, (p_meas_b_w, p_meas_b_age_s, p_meas_b_utc_us));
            let fresh_off_ab = ps.has_fresh_off_ab(branch_a, branch_b, cfg_snap.max_sensor_age_s);
            let post_stop_active =
                ps.has_post_stop_active_output(branch_a, branch_b, cfg_snap.max_sensor_age_s);
            if fresh_off_ab && (ps.stop_dispatched || !grant_valid) {
                // Shutdown confirmed by fresh post-stop output-state==0 AND power<=0.05 W on A/B!
            } else {
                if post_stop_active {
                    ps.stop_dispatched = false;
                }
                if ps.should_dispatch_stop(now_s, cfg_snap.max_sensor_age_s, post_stop_active) {
                    match dispatch_stop(
                        &http,
                        &cfg_snap.target_source,
                        cfg_snap.grant_id.as_deref(),
                        &mut rid_seq,
                        &ps.reason,
                    ) {
                        Ok(()) => {
                            ps.stop_dispatched = true;
                            ps.dispatched_utc_us = Some(now_utc_us());
                            ps.last_error = None;
                        }
                        Err(err) => {
                            ps.stop_dispatched = false;
                            ps.last_error = Some(err);
                        }
                    }
                }
                let timed_out = now_s - ps.initiated_s >= cfg_snap.max_sensor_age_s;
                if let Some(ref err) = ps.last_error {
                    let msg = format!(
                        "отказ останова Keithley ({err}); повтор на следующем такте, требуется независимое отключение"
                    );
                    engine.latch_fault(msg.clone());
                    tel.state = CvtlState::Fault;
                    tel.p_cmd_w = 0.0;
                    tel.p_cmd_a_w = 0.0;
                    tel.p_cmd_b_w = 0.0;
                    tel.status_reason = msg;
                } else if post_stop_active || timed_out {
                    let msg = if post_stop_active {
                        "выход Keithley A/B остаётся включённым или P > 0.05 Вт после Stop — повторный останов, требуется независимое отключение"
                            .to_string()
                    } else {
                        format!(
                            "нет свежего подтверждения output=0 и OFF A/B за {:.0} с после Stop — требуется независимое отключение",
                            cfg_snap.max_sensor_age_s
                        )
                    };
                    ps.stop_dispatched = false;
                    engine.latch_fault(msg.clone());
                    tel.state = CvtlState::Fault;
                    tel.p_cmd_w = 0.0;
                    tel.p_cmd_a_w = 0.0;
                    tel.p_cmd_b_w = 0.0;
                    tel.status_reason = msg;
                }
                pending_shutdown = Some(ps);
            }
        } else if matches!(engine.state(), CvtlState::Running | CvtlState::ColdConfirm) {
            if let CvtlAction::DriveAb { p_a_w, p_b_w } = action {
                if let Err((err, stop_fail_ok)) = dispatch_drive_ab(
                    &http,
                    &cfg_snap.target_source,
                    cfg_snap.grant_id.as_deref(),
                    &mut rid_seq,
                    p_a_w,
                    p_b_w,
                ) {
                    let msg = format!("отказ доставки уставки A/B: {err}");
                    engine.latch_fault(msg.clone());
                    pending_shutdown = Some(PendingShutdown::new(
                        format!("частичный отказ A/B: {err}"),
                        now_us,
                        now_s,
                        stop_fail_ok,
                    ));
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
            &mut pending_stop_reason,
            &producer_id,
            &epoch,
            &mut seq,
            &tel,
        ) {
            attempt_shutdown_on_exit(
                &http,
                &engine,
                &pending_shutdown,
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
            handle_core_command(&mut engine, &mut pending_stop_reason, cmd)
        }) {
            Ok(()) => {}
            Err(e) if e.is_disconnected() => {
                attempt_shutdown_on_exit(
                    &http,
                    &engine,
                    &pending_shutdown,
                    &mut rid_seq,
                    "разрыв ingress в цикле ожидания КВТН",
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                attempt_shutdown_on_exit(
                    &http,
                    &engine,
                    &pending_shutdown,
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
    fn pending_shutdown_requires_fresh_post_stop_ab_off_and_retries_failed_stop() {
        let initiated_utc_us = 1_000_000;
        let ps = PendingShutdown::new("safety fault".into(), initiated_utc_us, 10.0, false);

        // Failed stop must retry immediately
        assert!(ps.should_dispatch_stop(10.5, 15.0, false));

        // Pre-stop 0 W + output=0 samples (utc_us < initiated_utc_us) MUST NOT confirm shutdown
        assert!(!ps.has_fresh_off_ab(
            BranchRead::new(
                (Some(0.0), 0.5, Some(initiated_utc_us - 1)),
                (Some(0.0), 0.5, Some(initiated_utc_us - 1)),
            ),
            BranchRead::new(
                (Some(0.0), 0.5, Some(initiated_utc_us - 1)),
                (Some(0.0), 0.5, Some(initiated_utc_us - 1)),
            ),
            15.0,
        ));

        // Pre-dispatch active output (before Stop is sent) MUST NOT trigger post-stop fault!
        let open_load_a = BranchRead::new(
            (Some(1.0), 0.5, Some(initiated_utc_us + 500_000)),
            (Some(0.0), 0.5, Some(initiated_utc_us + 500_000)),
        );
        let off_b = BranchRead::new(
            (Some(0.0), 0.5, Some(initiated_utc_us + 500_000)),
            (Some(0.0), 0.5, Some(initiated_utc_us + 500_000)),
        );
        assert!(!ps.has_fresh_off_ab(open_load_a, off_b, 15.0));
        assert!(
            !ps.has_post_stop_active_output(open_load_a, off_b, 15.0),
            "pre-dispatch samples must not falsely fault before Stop is actually dispatched"
        );

        // Once Stop IS dispatched, near-zero power with output STILL ENABLED (open-circuit load!)
        // strictly after dispatched_utc_us MUST NOT confirm OFF and MUST trigger re-dispatch!
        let ps_acked = PendingShutdown::new("safety fault".into(), initiated_utc_us, 10.0, true);
        assert!(!ps_acked.has_fresh_off_ab(open_load_a, off_b, 15.0));
        assert!(ps_acked.has_post_stop_active_output(open_load_a, off_b, 15.0));

        // Missing output-state telemetry MUST NOT confirm shutdown even if power is 0 W
        let missing_out_a = BranchRead::new(
            (None, f64::INFINITY, None),
            (Some(0.0), 0.5, Some(initiated_utc_us + 500_000)),
        );
        assert!(!ps_acked.has_fresh_off_ab(missing_out_a, off_b, 15.0));

        // Post-stop non-zero branch triggers re-dispatch
        let post_on = ps_acked.has_post_stop_active_output(
            off_b,
            BranchRead::new(
                (Some(0.0), 0.5, Some(initiated_utc_us + 500_000)),
                (Some(2.5), 0.5, Some(initiated_utc_us + 500_000)),
            ),
            15.0,
        );
        assert!(post_on);
        assert!(ps_acked.should_dispatch_stop(11.0, 15.0, post_on));

        // Timeout without OFF confirmation also triggers re-dispatch
        assert!(ps_acked.should_dispatch_stop(26.0, 15.0, false));
        assert!(!ps_acked.should_dispatch_stop(12.0, 15.0, false));

        // Fresh post-stop output==0 AND |P|<=0.05 W on BOTH branches resolves shutdown
        assert!(ps_acked.has_fresh_off_ab(
            BranchRead::new(
                (Some(0.0), 0.5, Some(initiated_utc_us + 1_000_000)),
                (Some(0.01), 0.5, Some(initiated_utc_us + 1_000_000)),
            ),
            BranchRead::new(
                (Some(0.0), 0.5, Some(initiated_utc_us + 1_000_000)),
                (Some(0.02), 0.5, Some(initiated_utc_us + 1_000_000)),
            ),
            15.0,
        ));

        // Repeated identical zero-shelf Stop reason MUST preserve stop_dispatched == true
        let mut pending = Some(ps_acked.clone());
        queue_shutdown(
            &mut pending,
            "safety fault".into(),
            initiated_utc_us + 100,
            11.0,
            false,
        );
        assert!(pending.as_ref().unwrap().stop_dispatched);
        // A genuinely new stop reason resets stop_dispatched so it re-dispatches
        queue_shutdown(
            &mut pending,
            "operator stop".into(),
            initiated_utc_us + 200,
            12.0,
            false,
        );
        assert!(!pending.as_ref().unwrap().stop_dispatched);

        // Exit shutdown guard triggers for Running, ColdConfirm, or any pending shutdown
        assert!(needs_exit_shutdown(CvtlState::Running, &None));
        assert!(needs_exit_shutdown(CvtlState::ColdConfirm, &None));
        assert!(needs_exit_shutdown(CvtlState::Fault, &pending));
        assert!(!needs_exit_shutdown(CvtlState::Idle, &None));
    }
}
