// START_MODULE_CONTRACT
//   PURPOSE: One-button CVTL Virtual Thermal Load (КВТН) state machine, 3-zone enthalpy balance, and dynamic-vs-shelf response calibration.
//   SCOPE: O(1) bounded rings and bins, strictly non-stationary cooldown drive, optional descending cold-end confirmation without reversal, fail-closed active heating safety.
//   DEPENDS: serde, crate::physics
// END_MODULE_CONTRACT

use crate::physics::{
    allocate_ab_equal_current, BridgeModel, C1FixtureMasses, MaterialKind, VirtualBody,
    MIN_BRANCH_DRIVE_W,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MAX_BALANCE_RING: usize = 600; // >= 10 min at 1 Hz (covers 60 s and 90 s windows in O(1) RAM)
const MAX_SLOPE_RING: usize = 360; // >= 6 min at 1 Hz for OLS dT2/dt
const TEMP_BIN_MIN_K: f64 = 3.0;
const TEMP_BIN_STEP_K: f64 = 0.5;
const TEMP_BIN_COUNT: usize = 600; // 3.0..303.0 K in 0.5 K bins -> fixed O(1) array!
const T1_MISMATCH_WARN_K: f64 = 2.0; // Stage-1 T1 divergence threshold between dynamic descent and cold shelf

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CvtlState {
    #[default]
    Idle,
    Armed,
    Running,
    ColdConfirm,
    Done,
    Fault,
}

impl CvtlState {
    pub fn as_code(self) -> f64 {
        match self {
            Self::Idle => 0.0,
            Self::Armed => 1.0,
            Self::Running => 2.0,
            Self::ColdConfirm => 3.0,
            Self::Done => 4.0,
            Self::Fault => 5.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CvtlRunConfig {
    pub command: String, // "arm" | "stop" | "idle"
    /// Unique per-arm nonce so restarting the plugin NEVER re-arms from a stale persisted config.
    pub arm_nonce: Option<String>,
    pub grant_id: Option<String>,
    pub target_source: String,
    pub t2_channel: String,
    pub t1_channel: String,
    pub tf_hot_channel: String,
    pub tf_mid_channel: String,
    pub tf_tail_channel: String,
    pub tf_check_channel: String,
    pub power_a_channel: String,
    pub power_b_channel: String,
    pub body_material: MaterialKind,
    pub body_mass_kg: f64,
    pub body_heat_w: f64,
    /// Optional cold-end effective heat capacity floor (J/K). `0.0` = pure physical NIST material;
    /// when `> 0.0`, VirtualBody uses `C_eff(T) = max(m * c_p(T), min_heat_capacity_j_per_k)`.
    pub min_heat_capacity_j_per_k: f64,
    pub bridge: BridgeModel,
    pub fixture_masses: C1FixtureMasses,
    pub enable_fixture_compensation: bool,
    pub fixture_parasitic_w: f64,
    pub p_max_w: f64,
    pub r_branch_a_ohm: f64,
    pub r_branch_b_ohm: f64,
    pub k_v: f64,
    pub k_i: f64,
    pub slew_up_w_per_s: f64,
    pub slew_down_w_per_s: f64,
    pub t_max_k: f64,
    /// Upper temperature bound for engaging active CVTL heating (K). If > 0, Armed waits until T2 <= t_engage_k
    /// so heating never starts at room temperature (295 K). Set 0.0 to allow engaging from any T.
    pub t_engage_k: f64,
    pub max_sensor_age_s: f64,
    /// Cooldown auto-trigger: T2 dropped by >= trigger_drop_k AND slope <= -trigger_slope_k_per_min
    pub trigger_drop_k: f64,
    pub trigger_slope_k_per_min: f64,
    /// Cold-end entry threshold: once T2 <= cold_entry_k and q_bridge <= cold_q_finish_w, finish or enter optional cold confirmation.
    pub cold_entry_k: f64,
    pub cold_q_finish_w: f64,
    /// Optional descending cold-end confirmation points in W (NO upward reversal!). Empty by default = pure non-stationary run.
    pub cold_confirm_points_w: Vec<f64>,
    pub confirm_dwell_s: f64,
    pub confirm_slope_limit_k_per_min: f64,
    /// Maximum |dH_C1/dt| (W) allowed during stationary ColdConfirm dwell so fixture enthalpy drift
    /// never biases stationary heater power vs dynamic q_c - B_obj.
    pub confirm_dh_dt_limit_w: f64,
}

impl Default for CvtlRunConfig {
    fn default() -> Self {
        Self {
            command: "idle".into(),
            arm_nonce: None,
            grant_id: None,
            target_source: "keithley-1".into(),
            t2_channel: "T2".into(),
            t1_channel: "T1".into(),
            tf_hot_channel: "T3".into(),
            tf_mid_channel: "T4".into(),
            tf_tail_channel: "T5".into(),
            tf_check_channel: "T6".into(),
            power_a_channel: "smua_P".into(),
            power_b_channel: "smub_P".into(),
            body_material: MaterialKind::CopperOfhc,
            body_mass_kg: 1.5,
            body_heat_w: 0.0,
            min_heat_capacity_j_per_k: 0.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            fixture_masses: C1FixtureMasses::default(),
            enable_fixture_compensation: false,
            fixture_parasitic_w: 0.0,
            p_max_w: 22.0,
            r_branch_a_ohm: 44.0,
            r_branch_b_ohm: 22.0,
            k_v: 0.9,
            k_i: 0.9,
            slew_up_w_per_s: 0.5,
            slew_down_w_per_s: 2.0,
            t_max_k: 315.0,
            t_engage_k: 35.0,
            max_sensor_age_s: 15.0,
            trigger_drop_k: 1.0,
            trigger_slope_k_per_min: 0.15,
            cold_entry_k: 12.0,
            cold_q_finish_w: 0.25,
            cold_confirm_points_w: Vec::new(),
            confirm_dwell_s: 300.0,
            confirm_slope_limit_k_per_min: 0.008,
            confirm_dh_dt_limit_w: 0.02,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SensorFrame {
    pub now_s: f64,
    pub t2_k: Option<f64>,
    pub t2_age_s: f64,
    /// Optional source timestamp of T2 (UTC microseconds) used to deduplicate repeated `/latest` polls.
    pub t2_utc_us: Option<i64>,
    pub t1_k: Option<f64>,
    pub t1_age_s: f64,
    pub tf_hot_k: Option<f64>,
    pub tf_hot_age_s: f64,
    pub tf_mid_k: Option<f64>,
    pub tf_mid_age_s: f64,
    pub tf_tail_k: Option<f64>,
    pub tf_tail_age_s: f64,
    /// Strictly held-out symmetry diagnostic sensor — NEVER enters H_C1 or q_c calculation!
    pub tf_check_k: Option<f64>,
    pub p_meas_a_w: Option<f64>,
    pub p_meas_a_age_s: f64,
    pub p_meas_b_w: Option<f64>,
    pub p_meas_b_age_s: f64,
    pub source_fault_latched: bool,
    pub grant_valid: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CvtlAction {
    None,
    DriveAb { p_a_w: f64, p_b_w: f64 },
    Stop { reason: String },
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CalibrationPoint {
    pub t2_k: f64,
    pub p_shelf_w: f64,
    pub q_dyn_w: Option<f64>,
    /// Dynamic minus stationary response calibration residual in mW (parasitic B_obj cancels!).
    pub delta_resp_mw: Option<f64>,
    /// Binned Stage-1 temperature T1 (K) recorded during dynamic descent near `t2_k`.
    pub t1_dyn_k: Option<f64>,
    /// Mean Stage-1 temperature T1 (K) measured during the cold-end confirmation shelf.
    pub t1_shelf_k: Option<f64>,
    /// Signed Stage-1 mismatch `t1_dyn_k - t1_shelf_k` (K); |ΔT1| > 2.0 K can bias Δq_resp.
    pub t1_mismatch_k: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct CvtlTelemetry {
    pub state: CvtlState,
    pub t_body_k: Option<f64>,
    pub q_bridge_w: f64,
    pub p_cmd_w: f64,
    pub p_cmd_a_w: f64,
    pub p_cmd_b_w: f64,
    pub p_meas_w: Option<f64>,
    pub dh_dt_60s_w: Option<f64>,
    pub qc_minus_b_60s_w: Option<f64>,
    pub qc_minus_b_90s_w: Option<f64>,
    /// Window-mean T2 paired with `qc_minus_b_60s_w` so UI plotting has zero cooldown phase lag.
    pub t2_win_mean_60s_k: Option<f64>,
    pub t2_slope_k_per_min: Option<f64>,
    pub tf_check_asym_mk: Option<f64>,
    pub cal_delta_mw: Option<f64>,
    /// Stage-1 temperature mismatch `t1_dyn_k - t1_shelf_k` (K) for the latest calibration point.
    pub cal_t1_mismatch_k: Option<f64>,
    pub status_reason: String,
}

#[derive(Debug, Clone, Copy)]
struct BalanceSample {
    t_s: f64,
    h_c1_j: f64,
    e_h_cum_j: f64,
    t2_cum_ks: f64,
    t1_cum_ks: f64,
    gap_epoch: u64,
    t1_gap_epoch: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct TempBin {
    count: u32,
    sum_qc_w: f64,
    t1_count: u32,
    sum_t1_k: f64,
}

fn ols_slope_k_per_min(samples: &VecDeque<(f64, f64)>, window_s: f64) -> Option<f64> {
    let &(t_last, _) = samples.back()?;
    let t_min = t_last - window_s;
    let mut n = 0.0_f64;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut t_first = t_last;
    for &(t, y) in samples {
        if t < t_min {
            continue;
        }
        if n == 0.0 {
            t_first = t;
        }
        let x = t - t_first;
        n += 1.0;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    if n < 5.0 || (t_last - t_first) < window_s * 0.75 {
        return None;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let slope_k_per_s = (n * sxy - sx * sy) / denom;
    Some(slope_k_per_s * 60.0)
}

pub struct CvtlEngine {
    cfg: CvtlRunConfig,
    state: CvtlState,
    body: Option<VirtualBody>,
    armed_baseline_t_k: Option<f64>,
    last_tick_s: Option<f64>,
    last_t2_utc_us: Option<i64>,
    p_cmd_w: f64,
    /// Hard monotone ceiling applied once cold-end confirmation starts (prevents ANY upward power reversal).
    monotone_p_ceiling_w: f64,
    e_h_cum_j: f64,
    t2_cum_ks: f64,
    t1_cum_ks: f64,
    balance_gap_epoch: u64,
    t1_gap_epoch: u64,
    balance_ring: VecDeque<BalanceSample>,
    t2_ring: VecDeque<(f64, f64)>,
    dyn_bins: Box<[TempBin; TEMP_BIN_COUNT]>,
    confirm_idx: usize,
    confirm_zero_stop_sent: bool,
    confirm_stable_since_s: Option<f64>,
    confirm_p_meas_sum_w: f64,
    confirm_p_meas_count: u32,
    confirm_t1_sum_k: f64,
    confirm_t1_count: u32,
    calibration_points: Vec<CalibrationPoint>,
    last_reason: String,
}

impl CvtlEngine {
    pub fn new(cfg: CvtlRunConfig) -> Self {
        let p_max = cfg.p_max_w;
        Self {
            cfg,
            state: CvtlState::Idle,
            body: None,
            armed_baseline_t_k: None,
            last_tick_s: None,
            last_t2_utc_us: None,
            p_cmd_w: 0.0,
            monotone_p_ceiling_w: p_max,
            e_h_cum_j: 0.0,
            t2_cum_ks: 0.0,
            t1_cum_ks: 0.0,
            balance_gap_epoch: 0,
            t1_gap_epoch: 0,
            balance_ring: VecDeque::with_capacity(MAX_BALANCE_RING),
            t2_ring: VecDeque::with_capacity(MAX_SLOPE_RING),
            dyn_bins: Box::new([TempBin::default(); TEMP_BIN_COUNT]),
            confirm_idx: 0,
            confirm_zero_stop_sent: false,
            confirm_stable_since_s: None,
            confirm_p_meas_sum_w: 0.0,
            confirm_p_meas_count: 0,
            confirm_t1_sum_k: 0.0,
            confirm_t1_count: 0,
            calibration_points: Vec::new(),
            last_reason: "ожидание взведения".into(),
        }
    }

    fn make_virtual_body(&self, initial_temp_k: f64) -> VirtualBody {
        VirtualBody::with_min_heat_capacity(
            self.cfg.body_material,
            self.cfg.body_mass_kg,
            self.cfg.body_heat_w,
            self.cfg.bridge,
            initial_temp_k,
            self.cfg.min_heat_capacity_j_per_k,
        )
    }

    fn format_t1_mismatch_warning(t1_dyn_k: f64, t1_shelf_k: f64, mismatch_k: f64) -> String {
        format!(
            "внимание: расхождение T1 ({t1_dyn_k:.1} K дин. vs {t1_shelf_k:.1} K полка, ΔT1={mismatch_k:+.1} K > {T1_MISMATCH_WARN_K:.1} K) — возможен сдвиг Δq_отклика"
        )
    }

    fn worst_t1_mismatch_warning(&self) -> Option<String> {
        self.calibration_points
            .iter()
            .filter_map(|pt| match (pt.t1_dyn_k, pt.t1_shelf_k, pt.t1_mismatch_k) {
                (Some(td), Some(ts), Some(diff)) if diff.abs() > T1_MISMATCH_WARN_K => {
                    Some((diff.abs(), td, ts, diff))
                }
                _ => None,
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, td, ts, diff)| Self::format_t1_mismatch_warning(td, ts, diff))
    }

    pub fn state(&self) -> CvtlState {
        self.state
    }

    pub fn config(&self) -> &CvtlRunConfig {
        &self.cfg
    }

    pub fn calibration_points(&self) -> &[CalibrationPoint] {
        &self.calibration_points
    }

    pub fn status_reason(&self) -> &str {
        &self.last_reason
    }

    /// Arm the one-button CVTL state machine: validates config, resets VirtualBody to live port temp,
    /// keeps heater OFF, and waits for cryocooler cooldown trigger.
    pub fn arm(&mut self, mut cfg: CvtlRunConfig, port_temp_k: Option<f64>) -> Result<(), String> {
        if matches!(self.state, CvtlState::Running | CvtlState::ColdConfirm) {
            return Err("cannot re-arm while actively heating; stop first".into());
        }
        if !cfg.body_mass_kg.is_finite() || cfg.body_mass_kg <= 0.0 {
            return Err("body_mass_kg must be positive finite".into());
        }
        if !cfg.min_heat_capacity_j_per_k.is_finite() || cfg.min_heat_capacity_j_per_k < 0.0 {
            return Err("min_heat_capacity_j_per_k must be non-negative finite".into());
        }
        if !cfg.p_max_w.is_finite() || cfg.p_max_w <= 0.0 {
            return Err("p_max_w must be positive finite".into());
        }
        if !cfg.slew_up_w_per_s.is_finite() || cfg.slew_up_w_per_s < 0.0 {
            return Err("slew_up_w_per_s must be nonnegative finite".into());
        }
        if !cfg.slew_down_w_per_s.is_finite() || cfg.slew_down_w_per_s < 0.0 {
            return Err("slew_down_w_per_s must be nonnegative finite".into());
        }
        if !cfg.max_sensor_age_s.is_finite() || cfg.max_sensor_age_s <= 0.0 {
            return Err("max_sensor_age_s must be positive finite".into());
        }
        if !cfg.k_v.is_finite() || !(0.0..=1.0).contains(&cfg.k_v) {
            return Err("k_v must be finite within [0, 1]".into());
        }
        if !cfg.k_i.is_finite() || !(0.0..=1.0).contains(&cfg.k_i) {
            return Err("k_i must be finite within [0, 1]".into());
        }
        if !cfg.r_branch_a_ohm.is_finite()
            || cfg.r_branch_a_ohm <= 0.0
            || !cfg.r_branch_b_ohm.is_finite()
            || cfg.r_branch_b_ohm <= 0.0
        {
            return Err("branch resistances must be positive finite".into());
        }
        // Enforce strictly descending cold confirmation points (NO upward reversal!)
        cfg.cold_confirm_points_w
            .retain(|p| p.is_finite() && *p >= 0.0 && *p <= cfg.p_max_w);
        cfg.cold_confirm_points_w.sort_by(|a, b| b.total_cmp(a));
        cfg.cold_confirm_points_w
            .dedup_by(|a, b| (*a - *b).abs() < 1e-4);

        self.cfg = cfg;
        self.state = CvtlState::Armed;
        self.p_cmd_w = 0.0;
        self.monotone_p_ceiling_w = self.cfg.p_max_w;
        self.confirm_idx = 0;
        self.confirm_zero_stop_sent = false;
        self.confirm_stable_since_s = None;
        self.confirm_p_meas_sum_w = 0.0;
        self.confirm_p_meas_count = 0;
        self.confirm_t1_sum_k = 0.0;
        self.confirm_t1_count = 0;
        self.calibration_points.clear();
        self.dyn_bins.fill(TempBin::default());
        // Reset balance history on re-arm so fixture mass/channel updates never inject artificial dH/dt steps.
        self.balance_ring.clear();
        self.e_h_cum_j = 0.0;
        self.t2_cum_ks = 0.0;
        self.t1_cum_ks = 0.0;
        self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
        self.t1_gap_epoch = self.t1_gap_epoch.saturating_add(1);
        self.armed_baseline_t_k = port_temp_k;
        self.body = port_temp_k.map(|t0| self.make_virtual_body(t0));
        self.last_reason = "взведён · ждёт запуска криокулера".into();
        Ok(())
    }

    pub fn request_stop(&mut self, reason: impl Into<String>) -> CvtlAction {
        let msg = reason.into();
        self.state = CvtlState::Idle;
        self.p_cmd_w = 0.0;
        self.last_reason = format!("остановлен: {msg}");
        CvtlAction::Stop { reason: msg }
    }

    fn record_dynamic_bin(&mut self, t2_k: f64, qc_w: f64, t1_k: Option<f64>) {
        if !t2_k.is_finite() || !qc_w.is_finite() || t2_k < TEMP_BIN_MIN_K {
            return;
        }
        let idx = ((t2_k - TEMP_BIN_MIN_K) / TEMP_BIN_STEP_K).floor() as isize;
        if idx >= 0 && (idx as usize) < TEMP_BIN_COUNT {
            let b = &mut self.dyn_bins[idx as usize];
            b.count = b.count.saturating_add(1);
            b.sum_qc_w += qc_w;
            if let Some(t1) = t1_k.filter(|v| v.is_finite() && *v > 1.5) {
                b.t1_count = b.t1_count.saturating_add(1);
                b.sum_t1_k += t1;
            }
        }
    }

    /// Interpolate/lookup recorded non-stationary `q_c - B_obj` near `t2_k` (±1.0 K neighborhood).
    pub fn dynamic_qc_at_t2(&self, t2_k: f64) -> Option<f64> {
        if !t2_k.is_finite() {
            return None;
        }
        let center = ((t2_k - TEMP_BIN_MIN_K) / TEMP_BIN_STEP_K).round() as isize;
        let mut count = 0_u64;
        let mut sum = 0.0_f64;
        for d in -2..=2 {
            let idx = center + d;
            if idx >= 0 && (idx as usize) < TEMP_BIN_COUNT {
                let b = self.dyn_bins[idx as usize];
                count += u64::from(b.count);
                sum += b.sum_qc_w;
            }
        }
        if count > 0 {
            Some(sum / (count as f64))
        } else {
            None
        }
    }

    /// Lookup recorded non-stationary Stage-1 temperature `T1` near `t2_k` (±1.0 K neighborhood).
    pub fn dynamic_t1_at_t2(&self, t2_k: f64) -> Option<f64> {
        if !t2_k.is_finite() {
            return None;
        }
        let center = ((t2_k - TEMP_BIN_MIN_K) / TEMP_BIN_STEP_K).round() as isize;
        let mut count = 0_u64;
        let mut sum = 0.0_f64;
        for d in -2..=2 {
            let idx = center + d;
            if idx >= 0 && (idx as usize) < TEMP_BIN_COUNT {
                let b = self.dyn_bins[idx as usize];
                count += u64::from(b.t1_count);
                sum += b.sum_t1_k;
            }
        }
        if count > 0 {
            Some(sum / (count as f64))
        } else {
            None
        }
    }

    /// Returns `(dH_dt_W, q_c_minus_B_W, mean_T2_K, mean_T1_K)` over `window_s`,
    /// or `None` if any balance gap occurred. `mean_T1_K` is `Some` only when `T1` stayed
    /// fresh with zero gaps across the entire window.
    fn window_balance(&self, window_s: f64) -> Option<(f64, f64, f64, Option<f64>)> {
        let last = self.balance_ring.back()?;
        let target_t = last.t_s - window_s;
        let first = self
            .balance_ring
            .iter()
            .find(|s| s.t_s >= target_t)
            .filter(|s| (last.t_s - s.t_s) >= window_s * 0.75)?;
        if last.gap_epoch != self.balance_gap_epoch || first.gap_epoch != last.gap_epoch {
            return None;
        }
        let dt = last.t_s - first.t_s;
        if dt <= 1.0 {
            return None;
        }
        let dh_dt = (last.h_c1_j - first.h_c1_j) / dt;
        let p_avg = (last.e_h_cum_j - first.e_h_cum_j) / dt;
        let t2_mean = (last.t2_cum_ks - first.t2_cum_ks) / dt;
        let t1_mean =
            if last.t1_gap_epoch == self.t1_gap_epoch && first.t1_gap_epoch == last.t1_gap_epoch {
                Some((last.t1_cum_ks - first.t1_cum_ks) / dt)
            } else {
                None
            };
        // q_c - B_obj = (E_h - dH_C1) / L
        Some((dh_dt, p_avg - dh_dt, t2_mean, t1_mean))
    }

    /// Advance the CVTL engine by one telemetry tick.
    pub fn latch_fault(&mut self, reason: impl Into<String>) {
        self.state = CvtlState::Fault;
        self.p_cmd_w = 0.0;
        self.last_reason = reason.into();
    }

    pub fn tick(&mut self, frame: &SensorFrame) -> (CvtlAction, CvtlTelemetry) {
        let dt_raw_s = self
            .last_tick_s
            .map(|prev| (frame.now_s - prev).max(0.0))
            .unwrap_or(0.0);
        // Separate elapsed accounting interval from bounded numerical control dt_s.
        let dt_s = dt_raw_s.clamp(0.0, 10.0);
        self.last_tick_s = Some(frame.now_s);

        let fresh_pa = frame
            .p_meas_a_w
            .filter(|v| v.is_finite() && frame.p_meas_a_age_s <= self.cfg.max_sensor_age_s);
        let fresh_pb = frame
            .p_meas_b_w
            .filter(|v| v.is_finite() && frame.p_meas_b_age_s <= self.cfg.max_sensor_age_s);
        let p_meas_both = match (fresh_pa, fresh_pb) {
            (Some(a), Some(b)) => Some((a + b).max(0.0)),
            _ => None,
        };
        let p_meas = p_meas_both.or_else(|| match (fresh_pa, fresh_pb) {
            (Some(a), None) => Some(a.max(0.0)),
            (None, Some(b)) => Some(b.max(0.0)),
            _ => None,
        });
        let fresh_t2 = frame
            .t2_k
            .filter(|t| t.is_finite() && *t > 1.5 && frame.t2_age_s <= self.cfg.max_sensor_age_s);
        let fresh_t1 = frame
            .t1_k
            .filter(|t| t.is_finite() && *t > 1.5 && frame.t1_age_s <= self.cfg.max_sensor_age_s);
        let fresh_tf_mid = frame.tf_mid_k.filter(|t| {
            t.is_finite() && *t > 1.5 && frame.tf_mid_age_s <= self.cfg.max_sensor_age_s
        });
        let fresh_tf_hot = frame.tf_hot_k.filter(|t| {
            t.is_finite() && *t > 1.5 && frame.tf_hot_age_s <= self.cfg.max_sensor_age_s
        });
        let fresh_tf_tail = frame.tf_tail_k.filter(|t| {
            t.is_finite() && *t > 1.5 && frame.tf_tail_age_s <= self.cfg.max_sensor_age_s
        });

        // Any tick delay > max_sensor_age_s, missing/stale power, or missing/stale fixture temp
        // invalidates balance windows spanning this gap (never silently integrate 0 W or cached T!).
        let tick_gap = dt_raw_s > self.cfg.max_sensor_age_s;
        // Accumulate fresh T1 over the same balance windows with an independent gap epoch so
        // missing/stale T1 invalidates only window-mean T1 (never the primary C1 heat balance).
        if let (false, Some(t1)) = (tick_gap, fresh_t1) {
            if dt_raw_s > 0.0 {
                self.t1_cum_ks += t1 * dt_raw_s;
            }
        } else {
            self.t1_gap_epoch = self.t1_gap_epoch.saturating_add(1);
        }
        if let (false, Some(pm), Some(t2), Some(tf_mid)) =
            (tick_gap, p_meas_both, fresh_t2, fresh_tf_mid)
        {
            if dt_raw_s > 0.0 {
                self.e_h_cum_j += pm * dt_raw_s;
                self.t2_cum_ks += t2 * dt_raw_s;
            }
            // Strictly 3-zone enthalpy H_C1(Tf_hot, Tf_mid, Tf_tail): Tf_check is NEVER used here!
            let h_j = self
                .cfg
                .fixture_masses
                .enthalpy_j(fresh_tf_hot, tf_mid, fresh_tf_tail);
            if self.balance_ring.len() >= MAX_BALANCE_RING {
                self.balance_ring.pop_front();
            }
            self.balance_ring.push_back(BalanceSample {
                t_s: frame.now_s,
                h_c1_j: h_j,
                e_h_cum_j: self.e_h_cum_j,
                t2_cum_ks: self.t2_cum_ks,
                t1_cum_ks: self.t1_cum_ks,
                gap_epoch: self.balance_gap_epoch,
                t1_gap_epoch: self.t1_gap_epoch,
            });
        } else {
            self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
        }

        // Track T2 rolling ring for OLS slope, deduplicating repeated /latest polls by source timestamp.
        if let Some(t2) = fresh_t2 {
            let is_fresh_sample = match (frame.t2_utc_us, self.last_t2_utc_us) {
                (Some(ts), Some(prev)) => ts > prev,
                _ => true,
            };
            if is_fresh_sample {
                if frame.t2_utc_us.is_some() {
                    self.last_t2_utc_us = frame.t2_utc_us;
                }
                if self.t2_ring.len() >= MAX_SLOPE_RING {
                    self.t2_ring.pop_front();
                }
                self.t2_ring.push_back((frame.now_s, t2));
            }
        }

        let t2_slope = ols_slope_k_per_min(&self.t2_ring, 60.0);
        let bal60 = self.window_balance(60.0);
        let bal90 = self.window_balance(90.0);
        let tf_check_asym_mk = match (frame.tf_check_k, frame.tf_mid_k) {
            (Some(chk), Some(mid)) if chk.is_finite() && mid.is_finite() => {
                Some((chk - mid) * 1000.0)
            }
            _ => None,
        };

        // Fail-closed: active CVTL control strictly requires fresh T2 (NO silent fallback to Tf_mid!).
        let (port_t, port_age) = (
            frame.t2_k.filter(|t| t.is_finite() && *t > 1.5),
            frame.t2_age_s,
        );

        let mut action = CvtlAction::None;
        let mut q_bridge_w = 0.0;

        // Fail-closed protection whenever actively armed/running/confirming
        let is_active = matches!(
            self.state,
            CvtlState::Armed | CvtlState::Running | CvtlState::ColdConfirm
        );
        if is_active {
            if frame.source_fault_latched {
                self.state = CvtlState::Fault;
                self.p_cmd_w = 0.0;
                self.last_reason = "аварийная защёлка источника".into();
                action = CvtlAction::Stop {
                    reason: self.last_reason.clone(),
                };
            } else if !frame.grant_valid {
                self.state = CvtlState::Idle;
                self.p_cmd_w = 0.0;
                self.last_reason = "грант отозван / истёк (перехват)".into();
                action = CvtlAction::Stop {
                    reason: self.last_reason.clone(),
                };
            } else if let Some(tp) = port_t {
                if tp > self.cfg.t_max_k {
                    self.state = CvtlState::Fault;
                    self.p_cmd_w = 0.0;
                    self.last_reason =
                        format!("превышен T_max ({tp:.1} K > {:.1} K)", self.cfg.t_max_k);
                    action = CvtlAction::Stop {
                        reason: self.last_reason.clone(),
                    };
                }
            }
            if matches!(self.state, CvtlState::Running | CvtlState::ColdConfirm)
                && (port_t.is_none() || port_age > self.cfg.max_sensor_age_s)
            {
                self.state = CvtlState::Fault;
                self.p_cmd_w = 0.0;
                self.last_reason =
                    format!("потеря/устаревание датчика T2 при нагреве (возраст {port_age:.1} с)");
                action = CvtlAction::Stop {
                    reason: self.last_reason.clone(),
                };
            }
        }

        match self.state {
            CvtlState::Armed => {
                if let Some(tp) = port_t {
                    let base = *self.armed_baseline_t_k.get_or_insert(tp);
                    // Track upward drift while still warm/off so baseline stays exact
                    if tp > base {
                        self.armed_baseline_t_k = Some(tp);
                    }
                    if self.body.is_none() {
                        self.body = Some(self.make_virtual_body(tp));
                    }
                    let drop = self.armed_baseline_t_k.unwrap_or(tp) - tp;
                    let slope_ok = t2_slope.is_some_and(|s| s <= -self.cfg.trigger_slope_k_per_min);
                    let in_engage_band = self.cfg.t_engage_k <= 0.0 || tp <= self.cfg.t_engage_k;
                    if drop >= self.cfg.trigger_drop_k && slope_ok && in_engage_band {
                        let start_body_t = if self.cfg.t_engage_k > 0.0 {
                            self.armed_baseline_t_k
                                .unwrap_or(tp)
                                .min(self.cfg.t_engage_k + self.cfg.trigger_drop_k)
                        } else {
                            self.armed_baseline_t_k.unwrap_or(tp)
                        };
                        self.body = Some(self.make_virtual_body(start_body_t));
                        self.monotone_p_ceiling_w = self.cfg.p_max_w;
                        self.state = CvtlState::Running;
                        self.last_reason = format!(
                            "захолаживание поймано (T2={tp:.2} К, ΔT=-{drop:.2} К, dT/dt={:.2} К/мин) → КВТН активен",
                            t2_slope.unwrap_or(0.0)
                        );
                    }
                }
            }
            CvtlState::Running => {
                if let (Some(tp), Some(body)) = (port_t, self.body.as_mut()) {
                    let fixture_offset_w = if self.cfg.enable_fixture_compensation {
                        bal60.map_or(0.0, |(dh_dt, _, _, _)| dh_dt - self.cfg.fixture_parasitic_w)
                    } else {
                        0.0
                    };
                    let dt_slew = dt_s.max(0.1);
                    let max_up = self.p_cmd_w + self.cfg.slew_up_w_per_s * dt_slew;
                    let min_dn = (self.p_cmd_w - self.cfg.slew_down_w_per_s * dt_slew).max(0.0);
                    // Apply p_max_w, slew-up/slew-down limits, and physical A/B envelope BEFORE stepping
                    // VirtualBody so the virtual body's enthalpy matches actual delivered power on both
                    // ramp-up and ramp-down (unipolar heater: q_bridge >= 0).
                    let (max_ab_a, max_ab_b) = allocate_ab_equal_current(
                        self.cfg.p_max_w.min(max_up),
                        self.cfg.r_branch_a_ohm,
                        self.cfg.r_branch_b_ohm,
                        self.cfg.k_v,
                        self.cfg.k_i,
                    );
                    let p_total_max = max_ab_a + max_ab_b;
                    let p_min_slew = min_dn.min(p_total_max);
                    let q_bridge_max = (p_total_max - fixture_offset_w).max(0.0);
                    let q_bridge_min = (p_min_slew - fixture_offset_w).clamp(0.0, q_bridge_max);
                    let mut candidate_body = body.clone();
                    let q_bridge_candidate =
                        candidate_body.step_bounded(tp, dt_s, q_bridge_min, q_bridge_max);
                    let p_req = (q_bridge_candidate.max(0.0) + fixture_offset_w).max(0.0);
                    let p_slewed = p_req.clamp(p_min_slew, p_total_max);
                    let (pa, pb) = allocate_ab_equal_current(
                        p_slewed,
                        self.cfg.r_branch_a_ohm,
                        self.cfg.r_branch_b_ohm,
                        self.cfg.k_v,
                        self.cfg.k_i,
                    );
                    if pa <= MIN_BRANCH_DRIVE_W || pb <= MIN_BRANCH_DRIVE_W {
                        // Joint branch cutoff collapses actual heater delivery to 0 W:
                        // recompute the step at p_heater = 0 W while preserving any negative
                        // fixture_offset_w (e.g. parasitic background) up to q_bridge_max.
                        let q_zero_max = (-fixture_offset_w).clamp(0.0, q_bridge_max);
                        q_bridge_w = body.step_bounded(tp, dt_s, 0.0, q_zero_max);
                        if self.p_cmd_w > 0.0 {
                            action = CvtlAction::Stop {
                                reason: "нулевая мощность VirtualBody -> явный Stop".into(),
                            };
                        }
                        self.p_cmd_w = 0.0;
                    } else {
                        *body = candidate_body;
                        q_bridge_w = q_bridge_candidate;
                        self.p_cmd_w = pa + pb;
                        action = CvtlAction::DriveAb {
                            p_a_w: pa,
                            p_b_w: pb,
                        };
                    }

                    // Record non-stationary dynamic curve bin q_c - B_obj and WINDOW-MEAN T1 against
                    // WINDOW-MEAN T2 (avoiding endpoint registration bias for both T2 and T1 during cooldown!).
                    if let Some((_, qc60, t2_win_mean, t1_win_mean)) = bal60 {
                        self.record_dynamic_bin(t2_win_mean, qc60, t1_win_mean);
                    }

                    // Transition at cold end with HARD monotone ceiling (ZERO upward reversal!)
                    let first_reachable_idx = self
                        .cfg
                        .cold_confirm_points_w
                        .iter()
                        .position(|&pw| pw <= self.p_cmd_w + 1e-6);
                    if tp <= self.cfg.cold_entry_k
                        && q_bridge_w <= self.cfg.cold_q_finish_w
                        && t2_slope.is_some_and(|s| s.abs() <= 0.05)
                    {
                        if let Some(start_idx) = first_reachable_idx {
                            self.monotone_p_ceiling_w = self.p_cmd_w;
                            self.state = CvtlState::ColdConfirm;
                            self.confirm_idx = start_idx;
                            self.confirm_zero_stop_sent = false;
                            self.confirm_stable_since_s = None;
                            self.confirm_p_meas_sum_w = 0.0;
                            self.confirm_p_meas_count = 0;
                            self.confirm_t1_sum_k = 0.0;
                            self.confirm_t1_count = 0;
                            self.last_reason = if start_idx > 0 {
                                format!(
                                    "холодная калибровка: пропущено {start_idx} недостижимых полок выше {:.2} Вт (запрет реверса)",
                                    self.monotone_p_ceiling_w
                                )
                            } else {
                                "холодная калибровка отклика (полки строго по убыванию)".into()
                            };
                        } else {
                            self.state = CvtlState::Done;
                            self.p_cmd_w = 0.0;
                            self.last_reason = "нестационарный проход КВТН завершён".into();
                            action = CvtlAction::Stop {
                                reason: self.last_reason.clone(),
                            };
                        }
                    }
                }
            }
            CvtlState::ColdConfirm => {
                // Skip any shelf above monotone ceiling (hard no-reversal guarantee)
                while let Some(&p) = self.cfg.cold_confirm_points_w.get(self.confirm_idx) {
                    if p <= self.monotone_p_ceiling_w + 1e-6 {
                        break;
                    }
                    self.confirm_idx += 1;
                    self.confirm_zero_stop_sent = false;
                }
                if let Some(&target_p) = self.cfg.cold_confirm_points_w.get(self.confirm_idx) {
                    let capped_target = target_p
                        .min(self.monotone_p_ceiling_w)
                        .min(self.cfg.p_max_w);
                    let min_dn =
                        (self.p_cmd_w - self.cfg.slew_down_w_per_s * dt_s.max(0.1)).max(0.0);
                    // ColdConfirm can ONLY hold or step DOWN, never ramp UP!
                    let p_slewed = capped_target.clamp(min_dn, self.p_cmd_w);
                    self.monotone_p_ceiling_w = self.monotone_p_ceiling_w.min(p_slewed);
                    let (pa, pb) = allocate_ab_equal_current(
                        p_slewed,
                        self.cfg.r_branch_a_ohm,
                        self.cfg.r_branch_b_ohm,
                        self.cfg.k_v,
                        self.cfg.k_i,
                    );
                    if pa <= MIN_BRANCH_DRIVE_W || pb <= MIN_BRANCH_DRIVE_W {
                        if self.p_cmd_w > 0.0 || !self.confirm_zero_stop_sent {
                            action = CvtlAction::Stop {
                                reason: "нулевая холодная полка -> явный Stop".into(),
                            };
                            self.confirm_zero_stop_sent = true;
                        }
                        self.p_cmd_w = 0.0;
                    } else {
                        self.p_cmd_w = pa + pb;
                        action = CvtlAction::DriveAb {
                            p_a_w: pa,
                            p_b_w: pb,
                        };
                    }

                    // Require target power reached, measured power settled on target, flat T2, AND
                    // valid near-zero fixture enthalpy derivative |dH_C1/dt| across 60 s and 15 s windows.
                    let bal15 = self.window_balance(15.0);
                    let fixture_steady = bal60.is_some_and(|(dh_dt, _, _, _)| {
                        dh_dt.is_finite() && dh_dt.abs() <= self.cfg.confirm_dh_dt_limit_w
                    }) && bal15.is_some_and(|(dh_dt, _, _, _)| {
                        dh_dt.is_finite() && dh_dt.abs() <= self.cfg.confirm_dh_dt_limit_w
                    });
                    let p_tol_w = 0.05_f64.max(0.05 * capped_target);
                    let cmd_settled = (self.p_cmd_w - capped_target).abs() <= 0.05;
                    let meas_settled =
                        p_meas_both.is_some_and(|pm| (pm - capped_target).abs() <= p_tol_w);
                    let stable = cmd_settled
                        && meas_settled
                        && t2_slope
                            .is_some_and(|s| s.abs() <= self.cfg.confirm_slope_limit_k_per_min)
                        && fixture_steady;
                    if stable {
                        let since = *self.confirm_stable_since_s.get_or_insert(frame.now_s);
                        // Accept shelf ONLY from actual measured power on BOTH branches (never substitute p_cmd!).
                        if let Some(pm) = p_meas_both {
                            self.confirm_p_meas_sum_w += pm;
                            self.confirm_p_meas_count = self.confirm_p_meas_count.saturating_add(1);
                        }
                        if let Some(t1) = fresh_t1 {
                            self.confirm_t1_sum_k += t1;
                            self.confirm_t1_count = self.confirm_t1_count.saturating_add(1);
                        }
                        if frame.now_s - since >= self.cfg.confirm_dwell_s {
                            if let (Some(t2), true) = (frame.t2_k, self.confirm_p_meas_count > 0) {
                                let p_shelf = self.confirm_p_meas_sum_w
                                    / f64::from(self.confirm_p_meas_count);
                                let q_dyn = self.dynamic_qc_at_t2(t2);
                                let delta_mw = q_dyn.map(|qd| (qd - p_shelf) * 1000.0);
                                let t1_dyn_k = self.dynamic_t1_at_t2(t2);
                                let t1_shelf_k = if self.confirm_t1_count > 0 {
                                    Some(self.confirm_t1_sum_k / f64::from(self.confirm_t1_count))
                                } else {
                                    fresh_t1
                                };
                                let t1_mismatch_k = match (t1_dyn_k, t1_shelf_k) {
                                    (Some(td), Some(ts)) => Some(td - ts),
                                    _ => None,
                                };
                                self.calibration_points.push(CalibrationPoint {
                                    t2_k: t2,
                                    p_shelf_w: p_shelf,
                                    q_dyn_w: q_dyn,
                                    delta_resp_mw: delta_mw,
                                    t1_dyn_k,
                                    t1_shelf_k,
                                    t1_mismatch_k,
                                });
                                if let (Some(td), Some(ts), Some(diff)) =
                                    (t1_dyn_k, t1_shelf_k, t1_mismatch_k)
                                {
                                    if diff.abs() > T1_MISMATCH_WARN_K {
                                        self.last_reason =
                                            Self::format_t1_mismatch_warning(td, ts, diff);
                                    }
                                }
                            }
                            self.confirm_idx += 1;
                            self.confirm_zero_stop_sent = false;
                            self.confirm_stable_since_s = None;
                            self.confirm_p_meas_sum_w = 0.0;
                            self.confirm_p_meas_count = 0;
                            self.confirm_t1_sum_k = 0.0;
                            self.confirm_t1_count = 0;
                            if self.confirm_idx >= self.cfg.cold_confirm_points_w.len() {
                                self.state = CvtlState::Done;
                                self.p_cmd_w = 0.0;
                                self.last_reason = match self.worst_t1_mismatch_warning() {
                                    Some(warn) => {
                                        format!(
                                            "проход КВТН и калибровка отклика завершены · {warn}"
                                        )
                                    }
                                    None => "проход КВТН и калибровка отклика завершены".into(),
                                };
                                action = CvtlAction::Stop {
                                    reason: self.last_reason.clone(),
                                };
                            }
                        }
                    } else {
                        self.confirm_stable_since_s = None;
                        self.confirm_p_meas_sum_w = 0.0;
                        self.confirm_p_meas_count = 0;
                        self.confirm_t1_sum_k = 0.0;
                        self.confirm_t1_count = 0;
                    }
                } else {
                    self.state = CvtlState::Done;
                    self.p_cmd_w = 0.0;
                    if let Some(warn) = self.worst_t1_mismatch_warning() {
                        self.last_reason = format!("холодная калибровка завершена · {warn}");
                    } else {
                        self.last_reason = "холодная калибровка завершена".into();
                    }
                    action = CvtlAction::Stop {
                        reason: self.last_reason.clone(),
                    };
                }
            }
            CvtlState::Idle | CvtlState::Done | CvtlState::Fault => {}
        }

        let (p_cmd_a_w, p_cmd_b_w) = match action {
            CvtlAction::DriveAb { p_a_w, p_b_w } => (p_a_w, p_b_w),
            _ => (0.0, 0.0),
        };
        let cal_delta_mw = self
            .calibration_points
            .last()
            .and_then(|pt| pt.delta_resp_mw);
        let cal_t1_mismatch_k = self
            .calibration_points
            .last()
            .and_then(|pt| pt.t1_mismatch_k);

        let telemetry = CvtlTelemetry {
            state: self.state,
            t_body_k: self.body.as_ref().map(VirtualBody::temperature_k),
            q_bridge_w,
            p_cmd_w: self.p_cmd_w,
            p_cmd_a_w,
            p_cmd_b_w,
            p_meas_w: p_meas,
            dh_dt_60s_w: bal60.map(|(dh, _, _, _)| dh),
            qc_minus_b_60s_w: bal60.map(|(_, qc, _, _)| qc),
            qc_minus_b_90s_w: bal90.map(|(_, qc, _, _)| qc),
            t2_win_mean_60s_k: bal60.map(|(_, _, t2_mean, _)| t2_mean),
            t2_slope_k_per_min: t2_slope,
            tf_check_asym_mk,
            cal_delta_mw,
            cal_t1_mismatch_k,
            status_reason: self.last_reason.clone(),
        };
        (action, telemetry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn armed_waits_for_cryocooler_cooldown_then_drives_nonstationary_and_calibrates() {
        let mut cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            cold_entry_k: 12.0,
            cold_q_finish_w: 0.5,
            cold_confirm_points_w: vec![0.0, 2.0], // unsorted on purpose -> must sort descending [2.0, 0.0]!
            confirm_dwell_s: 20.0,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg.clone(), Some(300.0)).unwrap();
        assert_eq!(eng.state(), CvtlState::Armed);
        assert_eq!(eng.config().cold_confirm_points_w, vec![2.0, 0.0]);

        // 1. Cryocooler OFF at 300 K -> stays ARMED with 0 W!
        for step in 0..20 {
            let (act, tel) = eng.tick(&SensorFrame {
                now_s: step as f64,
                t2_k: Some(300.0),
                tf_mid_k: Some(300.0),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(eng.state(), CvtlState::Armed);
            assert_eq!(act, CvtlAction::None);
            assert_eq!(tel.p_cmd_w, 0.0);
        }

        // 1b. Cooling at room temperature (299 -> 285 K, above default t_engage_k=35 K) must NOT fire!
        let mut t_s = 20.0;
        for step in 0..60 {
            t_s += 1.0;
            let t_warm = 300.0 - 0.2 * (step as f64);
            let (act, tel) = eng.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(t_warm),
                tf_mid_k: Some(t_warm),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(
                eng.state(),
                CvtlState::Armed,
                "must not engage active heating at room temperature {t_warm} K"
            );
            assert_eq!(act, CvtlAction::None);
            assert_eq!(tel.p_cmd_w, 0.0);
        }

        // 2. Cryocooler enters engage band (<= 35 K) and cools -> auto-triggers RUNNING and drives!
        let mut drove_active = false;
        let mut t_cur: f64 = 35.0;
        for _ in 0..100 {
            t_s += 1.0;
            t_cur = (t_cur - 0.2).max(8.0);
            let (act, tel) = eng.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(t_cur),
                tf_hot_k: Some(t_cur + 0.2),
                tf_mid_k: Some(t_cur + 0.1),
                tf_tail_k: Some(t_cur + 0.05),
                tf_check_k: Some(999.0), // huge outlier on held-out Tf_check must NOT affect balance!
                p_meas_a_w: Some(tel_dummy_a(eng.p_cmd_w)),
                p_meas_b_w: Some(tel_dummy_b(eng.p_cmd_w)),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::Running && matches!(act, CvtlAction::DriveAb { .. }) {
                assert!(tel.p_cmd_w > 0.0);
                drove_active = true;
                break;
            }
        }
        assert!(
            drove_active,
            "should auto-trigger RUNNING and emit DriveAb on cryocooler cooldown in engage band"
        );

        // 3. Cold-end response calibration: dynamic q_c - B_obj vs stationary shelf P_h (STRICTLY NO UPWARD REVERSAL!)
        let mut cal_cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            // 5.2 W is ABOVE current p_cmd (~0.1 W at cold end) -> MUST be skipped; 0.0 W is reachable!
            cold_confirm_points_w: vec![5.2, 0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.02,
            ..Default::default()
        };
        cal_cfg.fixture_masses = C1FixtureMasses {
            cu_hot_kg: 0.1,
            cu_mid_kg: 0.7,
            cu_tail_kg: 0.15,
            ss304_fasteners_kg: 0.0,
        };
        let mut cal_eng = CvtlEngine::new(cal_cfg.clone());
        cal_eng.arm(cal_cfg, Some(22.0)).unwrap();
        let mut t = 0.0;
        let mut peak_after_cold = f64::INFINITY;
        // Cool down from 22 K -> 8.0 K over 120 s (enough for 60 s OLS window + balance ring)
        for step in 0..140 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.05 } else { 0.0 };
            let (_, tel) = cal_eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if cal_eng.state() == CvtlState::ColdConfirm {
                if peak_after_cold.is_infinite() {
                    peak_after_cold = tel.p_cmd_w;
                }
                assert!(
                    tel.p_cmd_w <= peak_after_cold + 1e-6,
                    "ColdConfirm must NEVER ramp upward: {} > {}",
                    tel.p_cmd_w,
                    peak_after_cold
                );
            }
        }
        // Hold flat at 8.0 K with real measured power = 0.0 W -> completes ColdConfirm -> Done
        for _ in 0..100 {
            t += 1.0;
            let (_, tel) = cal_eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            assert!(
                tel.p_cmd_w <= 0.5,
                "unreachable 5.2 W shelf must be skipped, got p_cmd={}",
                tel.p_cmd_w
            );
            if cal_eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(cal_eng.state(), CvtlState::Done);
        assert_eq!(cal_eng.calibration_points().len(), 1);
        let cp = cal_eng.calibration_points()[0];
        assert!((cp.t2_k - 8.0).abs() < 1e-6);
        assert!(cp.p_shelf_w.abs() < 1e-6);

        // Verify Tf_check never contaminates 3-zone enthalpy balance
        cfg.cold_confirm_points_w.clear();
        let mut e1 = CvtlEngine::new(cfg.clone());
        let mut e2 = CvtlEngine::new(cfg);
        e1.arm(e1.config().clone(), Some(20.0)).unwrap();
        e2.arm(e2.config().clone(), Some(20.0)).unwrap();
        let mut qc1 = None;
        let mut qc2 = None;
        for s in 0..80 {
            let t = 20.0 - 0.1 * (s as f64);
            let (_, r1) = e1.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_hot_k: Some(t + 0.2),
                tf_mid_k: Some(t + 0.1),
                tf_tail_k: Some(t + 0.05),
                tf_check_k: Some(t + 0.1),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            let (_, r2) = e2.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_hot_k: Some(t + 0.2),
                tf_mid_k: Some(t + 0.1),
                tf_tail_k: Some(t + 0.05),
                tf_check_k: Some(250.0), // extreme held-out perturbation!
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            qc1 = r1.qc_minus_b_60s_w;
            qc2 = r2.qc_minus_b_60s_w;
        }
        assert!(qc1.is_some());
        assert_eq!(qc1, qc2, "Tf_check must never influence q_c - B_obj");
    }

    #[test]
    fn missing_t2_fails_closed_even_when_tf_mid_is_fresh() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        eng.arm(CvtlRunConfig::default(), Some(25.0)).unwrap();
        for s in 0..60 {
            let t = 25.0 - 0.1 * (s as f64);
            eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_mid_k: Some(t),
                grant_valid: true,
                ..Default::default()
            });
        }
        assert_eq!(eng.state(), CvtlState::Running);
        // Drop T2 while Tf_mid stays completely fresh -> MUST fail closed!
        let (act, tel) = eng.tick(&SensorFrame {
            now_s: 61.0,
            t2_k: None,
            t2_age_s: f64::INFINITY,
            tf_mid_k: Some(18.9),
            tf_mid_age_s: 0.1,
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(eng.state(), CvtlState::Fault);
        assert!(matches!(act, CvtlAction::Stop { .. }));
        assert_eq!(tel.p_cmd_w, 0.0);
    }

    #[test]
    fn shelf_never_accepted_without_measured_power() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.05,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 10.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(20.0)).unwrap();
        let mut t = 0.0;
        for s in 0..100 {
            t += 1.0;
            let temp = (20.0 - 0.15 * (s as f64)).max(8.0);
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                tf_mid_k: Some(temp),
                p_meas_a_w: None,
                p_meas_b_w: None,
                grant_valid: true,
                ..Default::default()
            });
        }
        for _ in 0..90 {
            t += 1.0;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                tf_mid_k: Some(8.0),
                p_meas_a_w: None,
                p_meas_b_w: None,
                grant_valid: true,
                ..Default::default()
            });
        }
        assert!(
            eng.calibration_points().is_empty(),
            "shelf MUST NOT be recorded when p_meas is absent"
        );
    }

    #[test]
    fn stale_sensor_during_active_heating_fails_closed_to_stop() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        eng.arm(CvtlRunConfig::default(), Some(20.0)).unwrap();
        for s in 0..60 {
            let t = 20.0 - 0.1 * (s as f64);
            eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_mid_k: Some(t),
                grant_valid: true,
                ..Default::default()
            });
        }
        assert_eq!(eng.state(), CvtlState::Running);
        let (act, tel) = eng.tick(&SensorFrame {
            now_s: 61.0,
            t2_k: Some(14.0),
            t2_age_s: 25.0, // exceeds max_sensor_age_s=15
            tf_mid_k: Some(14.0),
            tf_mid_age_s: 25.0,
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(eng.state(), CvtlState::Fault);
        assert!(matches!(act, CvtlAction::Stop { .. }));
        assert_eq!(tel.p_cmd_w, 0.0);
    }

    #[test]
    fn balance_invalidated_on_power_gap_stale_fixture_or_rearm_mass_change() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        eng.arm(CvtlRunConfig::default(), Some(20.0)).unwrap();
        // 1. Missing heater power for 100 s -> balance MUST be None (never 0.0 W!)
        for s in 0..100 {
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(20.0),
                tf_mid_k: Some(20.0),
                p_meas_a_w: None,
                p_meas_b_w: None,
                grant_valid: true,
                ..Default::default()
            });
            assert!(tel.qc_minus_b_60s_w.is_none());
            assert!(tel.qc_minus_b_90s_w.is_none());
        }
        // 2. Establish valid steady 3.0 W balance over 80 s
        let mut last_qc = None;
        for s in 100..180 {
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(20.0),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            last_qc = tel.qc_minus_b_60s_w;
        }
        assert!((last_qc.unwrap() - 3.0).abs() < 1e-6);

        // 3. Stale fixture reading invalidates window immediately
        let (_, tel_stale) = eng.tick(&SensorFrame {
            now_s: 181.0,
            t2_k: Some(20.0),
            tf_mid_k: Some(20.0),
            tf_mid_age_s: 30.0,
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(tel_stale.qc_minus_b_60s_w.is_none());

        // 4. Re-arm with doubled fixture mass resets balance history -> no spurious dH/dt
        let mut cfg2 = CvtlRunConfig::default();
        cfg2.fixture_masses.cu_mid_kg *= 2.0;
        eng.arm(cfg2, Some(20.0)).unwrap();
        let (_, tel_rearm) = eng.tick(&SensorFrame {
            now_s: 182.0,
            t2_k: Some(20.0),
            tf_mid_k: Some(20.0),
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(tel_rearm.qc_minus_b_60s_w.is_none());
    }

    #[test]
    fn virtual_body_respects_slew_and_ab_envelope_energy_conservation() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 1.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 5.0,
            },
            slew_up_w_per_s: 0.5,
            t_engage_k: 35.0,
            trigger_drop_k: 1.0,
            trigger_slope_k_per_min: 0.1,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(30.0)).unwrap();
        // Drive Armed -> Running around T2 = 25 K
        let mut t_s = 0.0;
        for step in 0..60 {
            t_s += 1.0;
            let t2 = 30.0 - 0.1 * (step as f64);
            eng.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(t2),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::Running {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::Running);
        let h_before = eng.body.as_ref().unwrap().enthalpy_j();
        // Jump T2 down by 5 K so unclamped bridge flow is ~25 W, while 1 s slew allows only 0.5 W
        let (_, tel) = eng.tick(&SensorFrame {
            now_s: t_s + 1.0,
            t2_k: Some(18.0),
            grant_valid: true,
            ..Default::default()
        });
        let h_after = eng.body.as_ref().unwrap().enthalpy_j();
        let dh_removed_j = h_before - h_after;
        assert!(
            (tel.p_cmd_w - 0.5).abs() < 1e-6,
            "expected slew-limited 0.5 W, got {}",
            tel.p_cmd_w
        );
        assert!(
            (dh_removed_j - 0.5).abs() < 1e-4,
            "virtual body must lose only delivered energy (0.5 J), not unclamped flow: lost {dh_removed_j} J"
        );
    }

    #[test]
    fn cold_confirm_rejects_shelf_while_fixture_enthalpy_is_drifting() {
        let mut cfg = CvtlRunConfig {
            body_mass_kg: 0.05,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.02,
            confirm_dh_dt_limit_w: 0.02,
            ..Default::default()
        };
        cfg.fixture_masses = C1FixtureMasses {
            cu_hot_kg: 0.1,
            cu_mid_kg: 0.7,
            cu_tail_kg: 0.15,
            ss304_fasteners_kg: 0.0,
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();
        let mut t = 0.0;
        // Cool down to 10.0 K and enter ColdConfirm
        for step in 0..160 {
            t += 1.0;
            let temp = (22.0 - 0.15 * (step as f64)).max(10.0);
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::ColdConfirm);
        // Hold T2 flat at 10.0 K with 0 W settled power while fixture temperatures drift upward at +0.05 K/s
        let mut tf_drift = 10.0;
        for _ in 0..90 {
            t += 1.0;
            tf_drift += 0.05;
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(10.0),
                tf_hot_k: Some(tf_drift),
                tf_mid_k: Some(tf_drift),
                tf_tail_k: Some(tf_drift),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(
                tel.state,
                CvtlState::ColdConfirm,
                "shelf must NOT complete while fixture enthalpy is drifting (dH/dt={:?})",
                tel.dh_dt_60s_w
            );
        }
        assert!(eng.calibration_points().is_empty());

        // Now stabilize fixture temperatures -> once 60 s balance settles (|dH/dt| <= 0.02 W) + 15 s dwell, shelf completes!
        for _ in 0..100 {
            t += 1.0;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(10.0),
                tf_hot_k: Some(tf_drift),
                tf_mid_k: Some(tf_drift),
                tf_tail_k: Some(tf_drift),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::Done);
        assert_eq!(eng.calibration_points().len(), 1);
    }

    #[test]
    fn cold_confirm_waits_for_slew_down_and_zero_shelf_emits_stop_only_once() {
        // 1. Slow slew-down toward 0.1 W shelf must NOT start dwell while still ramping down
        let cfg = CvtlRunConfig {
            body_mass_kg: 1.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            slew_up_w_per_s: 5.0,
            slew_down_w_per_s: 0.001, // extremely slow ramp-down (Codex R4 repro!)
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 10.0,
            cold_confirm_points_w: vec![0.1],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();
        let mut t = 0.0;
        for step in 0..180 {
            t += 1.0;
            let temp = (22.0 - 0.15 * (step as f64)).max(10.0);
            let p_now = eng.p_cmd_w;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_now * 0.6667),
                p_meas_b_w: Some(p_now * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::ColdConfirm);
        assert!(eng.p_cmd_w > 0.5);
        // Even after 90 s of flat 10 K, p_cmd is still ramping down -> MUST NOT finish!
        for _ in 0..90 {
            t += 1.0;
            let p_now = eng.p_cmd_w;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(10.0),
                tf_hot_k: Some(10.0),
                tf_mid_k: Some(10.0),
                tf_tail_k: Some(10.0),
                p_meas_a_w: Some(p_now * 0.6667),
                p_meas_b_w: Some(p_now * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(eng.state(), CvtlState::ColdConfirm);
        }
        assert!(eng.calibration_points().is_empty());

        // 2. Zero-watt ColdConfirm shelf emits Stop only ONCE (not every tick!)
        let zcfg = CvtlRunConfig {
            body_mass_kg: 0.05,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 30.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..Default::default()
        };
        let mut zeng = CvtlEngine::new(zcfg.clone());
        zeng.arm(zcfg, Some(20.0)).unwrap();
        let mut zt = 0.0;
        let mut zero_stops = 0;
        for step in 0..160 {
            zt += 1.0;
            let temp = (20.0 - 0.15 * (step as f64)).max(8.0);
            let (act, _) = zeng.tick(&SensorFrame {
                now_s: zt,
                t2_k: Some(temp),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            if zeng.state() == CvtlState::ColdConfirm && matches!(act, CvtlAction::Stop { .. }) {
                zero_stops += 1;
            }
        }
        assert_eq!(
            zero_stops, 1,
            "zero-watt shelf must emit Stop once, not spam every tick"
        );
    }

    #[test]
    fn arm_rejected_while_running_preserves_active_state_and_power() {
        let mut cfg = CvtlRunConfig {
            body_mass_kg: 1.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            slew_up_w_per_s: 5.0,
            t_engage_k: 35.0,
            trigger_drop_k: 1.0,
            trigger_slope_k_per_min: 0.1,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg.clone(), Some(30.0)).unwrap();
        let mut t_s = 0.0;
        let mut active_p = 0.0;
        for step in 0..80 {
            t_s += 1.0;
            let t2 = 30.0 - 0.15 * (step as f64);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(t2),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::Running && tel.p_cmd_w > 0.5 {
                active_p = tel.p_cmd_w;
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::Running);
        assert!(active_p > 0.5);

        // Attempting to re-arm while Running MUST fail and leave state/config/power intact!
        cfg.target_source = "keithley-2".into();
        let err = eng.arm(cfg, Some(20.0)).unwrap_err();
        assert!(err.contains("actively heating"));
        assert_eq!(eng.state(), CvtlState::Running);
        assert_eq!(eng.config().target_source, "keithley-1");
        assert!((eng.p_cmd_w - active_p).abs() < 1e-9);
    }

    #[test]
    fn arm_rejects_negative_slew_rates() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        let bad_dn = CvtlRunConfig {
            slew_down_w_per_s: -1.0,
            ..Default::default()
        };
        assert!(eng.arm(bad_dn, Some(20.0)).is_err());
        let bad_up = CvtlRunConfig {
            slew_up_w_per_s: -0.5,
            ..Default::default()
        };
        assert!(eng.arm(bad_up, Some(20.0)).is_err());
        let bad_ki = CvtlRunConfig {
            k_i: -0.9,
            ..Default::default()
        };
        assert!(eng.arm(bad_ki, Some(20.0)).is_err());
        let bad_kv = CvtlRunConfig {
            k_v: 1.5,
            ..Default::default()
        };
        assert!(eng.arm(bad_kv, Some(20.0)).is_err());
        assert_eq!(eng.state(), CvtlState::Idle);
    }

    #[test]
    fn arm_validates_and_applies_min_heat_capacity_floor() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        let bad_neg = CvtlRunConfig {
            min_heat_capacity_j_per_k: -10.0,
            ..Default::default()
        };
        assert!(eng.arm(bad_neg, Some(25.0)).is_err());

        let bad_nan = CvtlRunConfig {
            min_heat_capacity_j_per_k: f64::NAN,
            ..Default::default()
        };
        assert!(eng.arm(bad_nan, Some(25.0)).is_err());

        let base_cfg = CvtlRunConfig {
            body_mass_kg: 1.5,
            min_heat_capacity_j_per_k: 0.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            ..Default::default()
        };
        let floor_cfg = CvtlRunConfig {
            min_heat_capacity_j_per_k: 250.0,
            ..base_cfg.clone()
        };

        let mut e_pure = CvtlEngine::new(base_cfg.clone());
        let mut e_floor = CvtlEngine::new(floor_cfg.clone());
        e_pure.arm(base_cfg, Some(25.0)).unwrap();
        e_floor.arm(floor_cfg, Some(25.0)).unwrap();

        let mut q_pure = 0.0;
        let mut q_floor = 0.0;
        for step in 0..320 {
            let t_s = step as f64;
            let t2 = (25.0 - 0.1 * t_s).max(6.0);
            let frame = SensorFrame {
                now_s: t_s,
                t2_k: Some(t2),
                tf_mid_k: Some(t2),
                grant_valid: true,
                ..Default::default()
            };
            let (_, tp) = e_pure.tick(&frame);
            let (_, tf) = e_floor.tick(&frame);
            q_pure = tp.q_bridge_w;
            q_floor = tf.q_bridge_w;
        }
        assert!(
            q_floor > q_pure + 2.0,
            "floored VirtualBody should sustain higher cold-end load: q_floor={q_floor} vs q_pure={q_pure}"
        );
    }

    #[test]
    fn cold_confirm_tracks_t1_mismatch_and_warns_above_2k() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.02,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        let mut t = 0.0;
        // Dynamic descent with Stage-1 T1 = 36.1 K until ColdConfirm begins
        for step in 0..220 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.05 } else { 0.0 };
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t1_k: Some(36.1),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::ColdConfirm);
        // Cold-end shelf at T2 = 8.0 K with Stage-1 T1 cooled down to 30.0 K (ΔT1 = +6.1 K > 2.0 K)
        let mut last_reason = String::new();
        let mut last_cal_t1_mismatch = None;
        for _ in 0..100 {
            t += 1.0;
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: Some(30.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            last_reason = tel.status_reason;
            last_cal_t1_mismatch = tel.cal_t1_mismatch_k;
            if eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::Done);
        assert_eq!(eng.calibration_points().len(), 1);
        let cp = eng.calibration_points()[0];
        assert!(
            (cp.t1_dyn_k.expect("t1_dyn_k recorded") - 36.1).abs() < 1e-6,
            "cp={cp:?}"
        );
        assert!(
            (cp.t1_shelf_k.expect("t1_shelf_k recorded") - 30.0).abs() < 1e-6,
            "cp={cp:?}"
        );
        assert!(
            (cp.t1_mismatch_k.expect("t1_mismatch_k recorded") - 6.1).abs() < 1e-6,
            "cp={cp:?}"
        );
        assert!(
            (last_cal_t1_mismatch.expect("telemetry exposes cal_t1_mismatch_k") - 6.1).abs() < 1e-6
        );
        assert_eq!(eng.status_reason(), last_reason);
        assert!(
            last_reason.contains("расхождение T1")
                && last_reason.contains("36.1")
                && last_reason.contains("30.0"),
            "expected T1 mismatch warning in status_reason, got: {last_reason}"
        );
    }

    #[test]
    fn cold_confirm_consistent_t1_within_2k_does_not_warn() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.02,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        let mut t = 0.0;
        for step in 0..220 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.05 } else { 0.0 };
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t1_k: Some(31.2),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::ColdConfirm);
        let mut last_reason = String::new();
        for _ in 0..100 {
            t += 1.0;
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: Some(30.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            last_reason = tel.status_reason;
            if eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::Done);
        let cp = eng.calibration_points()[0];
        assert!((cp.t1_mismatch_k.unwrap() - 1.2).abs() < 1e-6);
        assert!(
            !last_reason.contains("расхождение T1"),
            "unexpected T1 warning when |ΔT1| <= 2.0 K: {last_reason}"
        );
    }

    #[test]
    fn cold_confirm_excludes_stale_t1_from_dynamic_and_shelf_averages() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.02,
            ..Default::default()
        };

        // Case 1: Fresh T1 during dynamic descent (36.1 K), frozen/stale T1 during shelf (age 30 s > 15 s)
        let mut eng1 = CvtlEngine::new(cfg.clone());
        eng1.arm(cfg.clone(), Some(22.0)).unwrap();
        let mut t = 0.0;
        for step in 0..220 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.05 } else { 0.0 };
            eng1.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t1_k: Some(36.1),
                t1_age_s: 0.2,
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if eng1.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng1.state(), CvtlState::ColdConfirm);
        let mut last_reason_1 = String::new();
        for _ in 0..100 {
            t += 1.0;
            let (_, tel) = eng1.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: Some(30.0),
                t1_age_s: 30.0, // stale (> max_sensor_age_s = 15 s) -> MUST be excluded!
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            last_reason_1 = tel.status_reason;
            if eng1.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(eng1.state(), CvtlState::Done);
        let cp1 = eng1.calibration_points()[0];
        assert!((cp1.t1_dyn_k.expect("fresh dynamic T1 recorded") - 36.1).abs() < 1e-6);
        assert!(
            cp1.t1_shelf_k.is_none(),
            "stale shelf T1 must be excluded: {cp1:?}"
        );
        assert!(
            cp1.t1_mismatch_k.is_none(),
            "mismatch must be None without fresh shelf T1: {cp1:?}"
        );
        assert!(!last_reason_1.contains("расхождение T1"));

        // Case 2: Stale T1 during dynamic descent (age 30 s), fresh T1 during shelf (30.0 K)
        let mut eng2 = CvtlEngine::new(cfg.clone());
        eng2.arm(cfg, Some(22.0)).unwrap();
        let mut t2_s = 0.0;
        for step in 0..220 {
            t2_s += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.05 } else { 0.0 };
            eng2.tick(&SensorFrame {
                now_s: t2_s,
                t2_k: Some(temp),
                t1_k: Some(36.1),
                t1_age_s: 30.0, // stale during dynamic pass -> MUST be excluded!
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if eng2.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng2.state(), CvtlState::ColdConfirm);
        let mut last_reason_2 = String::new();
        for _ in 0..100 {
            t2_s += 1.0;
            let (_, tel) = eng2.tick(&SensorFrame {
                now_s: t2_s,
                t2_k: Some(8.0),
                t1_k: Some(30.0),
                t1_age_s: 0.2,
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            last_reason_2 = tel.status_reason;
            if eng2.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(eng2.state(), CvtlState::Done);
        let cp2 = eng2.calibration_points()[0];
        assert!(
            cp2.t1_dyn_k.is_none(),
            "stale dynamic T1 must be excluded: {cp2:?}"
        );
        assert!((cp2.t1_shelf_k.expect("fresh shelf T1 recorded") - 30.0).abs() < 1e-6);
        assert!(
            cp2.t1_mismatch_k.is_none(),
            "mismatch must be None without fresh dynamic T1: {cp2:?}"
        );
        assert!(!last_reason_2.contains("расхождение T1"));
    }

    #[test]
    fn dynamic_t1_binning_uses_window_mean_and_rejects_window_gaps() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 1.5,
            min_heat_capacity_j_per_k: 250.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            trigger_drop_k: 1.0,
            trigger_slope_k_per_min: 0.1,
            cold_entry_k: 5.0, // stay in Running throughout 25 -> 11.5 K
            ..Default::default()
        };

        // 1. Clean descent: T2(t) = 25 - 0.1*t, T1(t) = 42 - 0.1*t (-6 K/min).
        // Lookup at 16.0 K averages 0.5 K bins [15.0, 17.5) whose center is T2 = 16.25 K,
        // where exact window-mean T1 is 33.25 K whereas instantaneous endpoint T1 is 30.25 K (3.0 K lower!).
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg.clone(), Some(25.0)).unwrap();
        for step in 0..=135 {
            let t = step as f64;
            let t2 = 25.0 - 0.1 * t;
            let t1 = 42.0 - 0.1 * t;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(t2),
                t1_k: Some(t1),
                t1_age_s: 0.2,
                tf_hot_k: Some(t2),
                tf_mid_k: Some(t2),
                tf_tail_k: Some(t2),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
        }
        assert_eq!(eng.state(), CvtlState::Running);
        let t1_at_16 = eng
            .dynamic_t1_at_t2(16.0)
            .expect("window-mean T1 must be binned around T2=16 K");
        assert!(
            (t1_at_16 - 33.25).abs() < 0.1,
            "expected window-mean T1 (~33.25 K, NOT 3 K lower endpoint ~30.25 K), got {t1_at_16:.3} K"
        );

        // 2. Single stale T1 sample at t = 90 s (inside every 60 s window spanning t in [90, 150))
        // must invalidate t1_win_mean around T2 = 16 K while keeping primary heat balance qc60 intact!
        let mut eng_gap = CvtlEngine::new(cfg.clone());
        eng_gap.arm(cfg, Some(25.0)).unwrap();
        for step in 0..=135 {
            let t = step as f64;
            let t2 = 25.0 - 0.1 * t;
            let t1 = 42.0 - 0.1 * t;
            let t1_age = if step == 90 { 30.0 } else { 0.2 };
            eng_gap.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(t2),
                t1_k: Some(t1),
                t1_age_s: t1_age,
                tf_hot_k: Some(t2),
                tf_mid_k: Some(t2),
                tf_tail_k: Some(t2),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
        }
        assert!(
            eng_gap.dynamic_qc_at_t2(16.0).is_some(),
            "T1 gap must NOT invalidate primary heat balance q_c - B_obj"
        );
        assert!(
            eng_gap.dynamic_t1_at_t2(16.0).is_none(),
            "window-mean T1 must be None when T1 had a stale/missing gap inside the 60 s window, got {:?}",
            eng_gap.dynamic_t1_at_t2(16.0)
        );
    }

    #[test]
    fn audit_down_slew_mismatch_conserves_energy_and_handles_sign_change() {
        // 1. Exact Round-2 review repro: Running, T_body = T_port = 20 K, prev_cmd = 10 W,
        // dt = 1 s, slew_down = 0.1 W/s, fixture compensation OFF.
        let cfg = CvtlRunConfig {
            body_mass_kg: 1.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            enable_fixture_compensation: false,
            slew_down_w_per_s: 0.1,
            slew_up_w_per_s: 0.5,
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.state = CvtlState::Running;
        eng.body = Some(eng.make_virtual_body(20.0));
        eng.p_cmd_w = 10.0;
        eng.last_tick_s = Some(100.0);

        let h_before = eng.body.as_ref().unwrap().enthalpy_j();
        let (act, tel) = eng.tick(&SensorFrame {
            now_s: 101.0,
            t2_k: Some(20.0),
            grant_valid: true,
            ..Default::default()
        });
        let h_after = eng.body.as_ref().unwrap().enthalpy_j();
        let dh_removed = h_before - h_after;

        assert!(matches!(act, CvtlAction::DriveAb { .. }));
        assert!(
            (tel.p_cmd_w - 9.9).abs() < 1e-6,
            "expected down-slew command 9.9 W, got {}",
            tel.p_cmd_w
        );
        assert!(
            (tel.q_bridge_w - 9.9).abs() < 1e-6,
            "bridge flux must match down-slew command (9.9 W), not 0 W: got {}",
            tel.q_bridge_w
        );
        assert!(
            (dh_removed - 9.9).abs() < 1e-4,
            "virtual body enthalpy loss must match delivered 9.9 J, got {dh_removed} J"
        );

        // 2. Full ramp-down to 0 W + sign change of heat flow (T_port warms above T_body):
        let cfg_dn = CvtlRunConfig {
            body_mass_kg: 1.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            enable_fixture_compensation: false,
            slew_down_w_per_s: 2.0,
            slew_up_w_per_s: 0.5,
            ..Default::default()
        };
        let mut eng_dn = CvtlEngine::new(cfg_dn);
        eng_dn.state = CvtlState::Running;
        eng_dn.body = Some(eng_dn.make_virtual_body(20.0));
        eng_dn.p_cmd_w = 10.0;
        eng_dn.last_tick_s = Some(0.0);

        let h_start = eng_dn.body.as_ref().unwrap().enthalpy_j();
        let mut e_delivered_j = 0.0;
        let expected_p = [8.0, 6.0, 4.0, 2.0, 0.0];
        for (idx, &exp_p) in expected_p.iter().enumerate() {
            let t_s = (idx + 1) as f64;
            // After step 1, port warms to 25 K (> T_body) so natural bridge flow reverses sign!
            let t_port = if idx >= 1 { 25.0 } else { 20.0 };
            let (act, tel) = eng_dn.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(t_port),
                grant_valid: true,
                ..Default::default()
            });
            assert!(
                (tel.p_cmd_w - exp_p).abs() < 1e-6,
                "step {idx}: expected p_cmd={exp_p}, got {}",
                tel.p_cmd_w
            );
            assert!(
                (tel.q_bridge_w - exp_p).abs() < 1e-6,
                "step {idx}: expected q_bridge={exp_p}, got {}",
                tel.q_bridge_w
            );
            if exp_p > 0.0 {
                assert!(matches!(act, CvtlAction::DriveAb { .. }));
            } else {
                assert!(
                    matches!(act, CvtlAction::Stop { .. }),
                    "final 0 W step must issue explicit Stop, got {act:?}"
                );
            }
            e_delivered_j += tel.p_cmd_w * 1.0;
        }
        let h_end = eng_dn.body.as_ref().unwrap().enthalpy_j();
        assert!(
            ((h_start - h_end) - e_delivered_j).abs() < 1e-4,
            "total ramp-down enthalpy loss ({}) must match delivered energy ({e_delivered_j})",
            h_start - h_end
        );

        // Next tick with reverse gradient (T_body < T_port = 25 K) at 0 W: stays at 0 W, no phantom energy!
        let h_at_zero = eng_dn.body.as_ref().unwrap().enthalpy_j();
        let (act_rev, tel_rev) = eng_dn.tick(&SensorFrame {
            now_s: 6.0,
            t2_k: Some(25.0),
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(act_rev, CvtlAction::None);
        assert_eq!(tel_rev.p_cmd_w, 0.0);
        assert_eq!(tel_rev.q_bridge_w, 0.0);
        assert!((eng_dn.body.as_ref().unwrap().enthalpy_j() - h_at_zero).abs() < 1e-9);
    }

    #[test]
    fn tiny_power_transition_from_10w_to_2_4uw_issues_joint_stop() {
        // P1-1a regression: 44/22 Ohm transitioning from 10 W down to ~2.4 uW
        // (where A=1.6 uW > 1 uW, B=0.8 uW <= 1 uW) MUST emit Stop so branch B is not left at ~3.33 W!
        let cfg = CvtlRunConfig {
            body_mass_kg: 1.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            r_branch_a_ohm: 44.0,
            r_branch_b_ohm: 22.0,
            slew_down_w_per_s: 100.0, // allow dropping from 10 W to 2.4 uW in one 1 s step
            ..Default::default()
        };
        let mut eng = CvtlEngine::new(cfg);
        eng.state = CvtlState::Running;
        // ΔT = 1.2e-6 K * G = 2.0 W/K => q_bridge ≈ 2.4 uW
        eng.body = Some(eng.make_virtual_body(20.0 + 1.2e-6));
        let h_before = eng.body.as_ref().unwrap().enthalpy_j();
        eng.p_cmd_w = 10.0;
        eng.last_tick_s = Some(10.0);

        let (act, tel) = eng.tick(&SensorFrame {
            now_s: 11.0,
            t2_k: Some(20.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(
            matches!(act, CvtlAction::Stop { .. }),
            "10 W -> 2.4 uW across 44/22 Ohm must issue Stop instead of omitting branch B, got {act:?}"
        );
        assert_eq!(tel.p_cmd_w, 0.0);
        assert_eq!(tel.p_cmd_a_w, 0.0);
        assert_eq!(tel.p_cmd_b_w, 0.0);
        assert_eq!(tel.q_bridge_w, 0.0);
        assert!(
            (eng.body.as_ref().unwrap().enthalpy_j() - h_before).abs() < 1e-12,
            "joint branch cutoff to 0 W must not remove undelivered energy from VirtualBody"
        );
    }

    fn tel_dummy_a(p: f64) -> f64 {
        p * (44.0 / 66.0)
    }
    fn tel_dummy_b(p: f64) -> f64 {
        p * (22.0 / 66.0)
    }
}
