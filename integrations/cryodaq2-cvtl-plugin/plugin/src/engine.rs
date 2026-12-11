// START_MODULE_CONTRACT
//   PURPOSE: One-button CVTL Virtual Thermal Load (КВТН) state machine, 3-zone enthalpy balance, and dynamic-vs-shelf response calibration.
//   SCOPE: O(1) bounded rings and bins, strictly non-stationary cooldown drive, optional descending cold-end confirmation without reversal, fail-closed active heating safety.
//   DEPENDS: serde, crate::physics
// END_MODULE_CONTRACT

use crate::physics::{
    allocate_ab_equal_current, max_ab_equal_current_power_w, BridgeModel, C1FixtureMasses,
    MaterialKind, VirtualBody, MIN_BRANCH_DRIVE_W,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MAX_BALANCE_RING: usize = 3000; // >= 10 min at 5 Hz (200 ms) covering 60 s and 90 s windows in O(1) RAM
const MAX_SLOPE_RING: usize = 1800; // >= 6 min at 5 Hz (200 ms) for OLS dT2/dt
const MAX_BALANCE_DT_S: f64 = 10.0; // Matches dt_s.clamp(0.0, 10.0); longer stalls bump balance_gap_epoch
const MAX_POWER_SAMPLE_INTERVAL_S: f64 = 1.05; // Enforce >= ~1 Hz power cadence so 2 s polling cannot hide step edges
const MAX_AB_UTC_SKEW_US: i64 = 1_000_000; // Max allowed timestamp skew (1 s) between smua_P and smub_P
const MAX_ENVELOPE_MARGIN: f64 = 0.9; // Mandatory >= 10% Keithley 2604B DC safety margin on k_v and k_i
const BALANCE_EDGE_AVG_S: f64 = 3.0; // Edge window for dH/dt to reject 1-1.2 Hz GM ripple
const TEMP_BIN_MIN_K: f64 = 3.0;
const TEMP_BIN_STEP_K: f64 = 0.5;
const TEMP_BIN_COUNT: usize = 600; // 3.0..303.0 K in 0.5 K bins -> fixed O(1) array!
const MAX_DYNAMIC_BRACKET_K: f64 = 2.5; // Max T2 span between bracketing bins for local linear interpolation
const EXACT_T2_MATCH_TOL_K: f64 = 1e-9; // Floating-point tolerance for exact bin mean_t2 hit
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

fn default_confirm_t1_slope_limit_k_per_min() -> f64 {
    0.02
}

/// Qualified independent 2:1 heater fixture resistance profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FixtureResistanceProfile {
    #[serde(rename = "legacy_44_22")]
    Legacy44_22,
    #[serde(rename = "new_50_25")]
    New50_25,
}

impl FixtureResistanceProfile {
    pub fn nominal_ohms(self) -> (f64, f64) {
        match self {
            Self::Legacy44_22 => (44.0, 22.0),
            Self::New50_25 => (50.0, 25.0),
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
    #[serde(default)]
    pub fixture_profile: Option<FixtureResistanceProfile>,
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
    /// Maximum |dT1/dt| (K/min) allowed during stationary ColdConfirm dwell when fresh T1 is present.
    #[serde(default = "default_confirm_t1_slope_limit_k_per_min")]
    pub confirm_t1_slope_limit_k_per_min: f64,
    /// When true, ColdConfirm shelves strictly require unbroken fresh T1 OLS confirmation throughout dwell.
    #[serde(default)]
    pub require_t1_confirmation: bool,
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
            fixture_profile: None,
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
            confirm_t1_slope_limit_k_per_min: default_confirm_t1_slope_limit_k_per_min(),
            require_t1_confirmation: false,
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
    /// Optional source timestamp of T1 (UTC microseconds) used to deduplicate T1 OLS and shelf averages.
    pub t1_utc_us: Option<i64>,
    pub tf_hot_k: Option<f64>,
    pub tf_hot_age_s: f64,
    pub tf_mid_k: Option<f64>,
    pub tf_mid_age_s: f64,
    pub tf_tail_k: Option<f64>,
    pub tf_tail_age_s: f64,
    /// Strictly held-out symmetry diagnostic sensor — NEVER enters H_C1 or q_c calculation!
    pub tf_check_k: Option<f64>,
    pub tf_check_age_s: f64,
    pub p_meas_a_w: Option<f64>,
    pub p_meas_a_age_s: f64,
    pub p_meas_a_utc_us: Option<i64>,
    pub p_meas_b_w: Option<f64>,
    pub p_meas_b_age_s: f64,
    pub p_meas_b_utc_us: Option<i64>,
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
    /// True iff Stage-1 T1 remained fresh, unbroken, and OLS-stable throughout the shelf dwell.
    #[serde(default)]
    pub t1_confirmed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectiveArmConfig {
    pub fixture_profile: FixtureResistanceProfile,
    pub r_branch_a_ohm: f64,
    pub r_branch_b_ohm: f64,
    pub k_v: f64,
    pub k_i: f64,
    pub p_max_w: f64,
    pub body_heat_w: f64,
    pub cold_q_finish_w: f64,
    pub fixture_masses: C1FixtureMasses,
    pub cold_confirm_points_w: Vec<f64>,
    pub require_t1_confirmation: bool,
    pub arm_nonce: Option<String>,
    pub grant_id: Option<String>,
    pub target_source: String,
    pub min_heat_capacity_j_per_k: f64,
    pub enable_fixture_compensation: bool,
}

impl EffectiveArmConfig {
    pub fn from_config(cfg: &CvtlRunConfig, profile: FixtureResistanceProfile) -> Self {
        Self {
            fixture_profile: profile,
            r_branch_a_ohm: cfg.r_branch_a_ohm,
            r_branch_b_ohm: cfg.r_branch_b_ohm,
            k_v: cfg.k_v,
            k_i: cfg.k_i,
            p_max_w: cfg.p_max_w,
            body_heat_w: cfg.body_heat_w,
            cold_q_finish_w: cfg.cold_q_finish_w,
            fixture_masses: cfg.fixture_masses,
            cold_confirm_points_w: cfg.cold_confirm_points_w.clone(),
            require_t1_confirmation: cfg.require_t1_confirmation,
            arm_nonce: cfg.arm_nonce.clone(),
            grant_id: cfg.grant_id.clone(),
            target_source: cfg.target_source.clone(),
            min_heat_capacity_j_per_k: cfg.min_heat_capacity_j_per_k,
            enable_fixture_compensation: cfg.enable_fixture_compensation,
        }
    }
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
    /// 3-zone Cu+SS304 fixture body enthalpy rate `dH_Cu+SS/dt` over 60 s (W).
    /// Covers only the instrumented Cu+SS304 fixture body (omits heater-core `dH_h/dt` because
    /// no dedicated heater-core thermometer exists online; at steady `ColdConfirm`, `dH_h = 0`,
    /// and full electrical-to-contact balance with qualified passport parts is done offline).
    pub dh_dt_60s_w: Option<f64>,
    /// Online Cu+SS304-only balance `(E_h - dH_Cu+SS) / L` over 60 s (W) = `q_c - B_obj + dH_h / L`.
    /// Omits heater-core enthalpy `dH_h / L` online (no dedicated heater-core thermometer; vanishes
    /// at steady `ColdConfirm`; full qualified-passport balance is computed offline).
    pub qc_minus_b_60s_w: Option<f64>,
    /// Same Cu+SS304-only online balance `(E_h - dH_Cu+SS) / L` over 90 s (W) (omits heater-core
    /// `dH_h / L`; full qualified-passport balance is computed offline).
    pub qc_minus_b_90s_w: Option<f64>,
    /// Window-mean T2 paired with `qc_minus_b_60s_w` so UI plotting has zero cooldown phase lag.
    pub t2_win_mean_60s_k: Option<f64>,
    pub t2_slope_k_per_min: Option<f64>,
    pub tf_check_asym_mk: Option<f64>,
    pub cal_delta_mw: Option<f64>,
    /// Stage-1 temperature mismatch `t1_dyn_k - t1_shelf_k` (K) for the latest calibration point.
    pub cal_t1_mismatch_k: Option<f64>,
    /// Signed Stage-1 mismatch for the calibration shelf with largest |ΔT1| (never masked by later shelves).
    pub cal_t1_worst_mismatch_k: Option<f64>,
    /// Stage-1 T1 coverage status across calibration shelves:
    /// `0.0` = all confirmed with dynamic coverage, `1.0` = shelf confirmed / dynamic T1 missing,
    /// `2.0` = at least one shelf completed without confirmed T1 OLS.
    pub cal_t1_coverage_status: Option<f64>,
    /// Number of ColdConfirm shelves ordered by the active armed config.
    pub cal_shelves_ordered: Option<f64>,
    /// Number of ColdConfirm shelves actually completed and recorded.
    pub cal_shelves_completed: Option<f64>,
    /// Number of ordered ColdConfirm shelves skipped by no-reversal ceiling.
    pub cal_shelves_skipped: Option<f64>,
    pub status_reason: String,
}

#[derive(Debug, Clone, Copy)]
struct BalanceSample {
    t_s: f64,
    h_c1_j: f64,
    e_a_cum_j: f64,
    e_b_cum_j: f64,
    t2_cum_ks: f64,
    t1_cum_ks: f64,
    gap_epoch: u64,
    t1_gap_epoch: u64,
}

#[derive(Debug, Clone, Copy)]
struct PendingBalanceSample {
    t_s: f64,
    h_c1_j: f64,
    t2_cum_ks: f64,
    t1_cum_ks: f64,
    gap_epoch: u64,
    t1_gap_epoch: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct TempBin {
    count: u32,
    sum_t2_k: f64,
    sum_qc_w: f64,
    t1_count: u32,
    t1_sum_t2_k: f64,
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
    accepted_arm_receipt: Option<EffectiveArmConfig>,
    last_arm_error: Option<String>,
    state: CvtlState,
    body: Option<VirtualBody>,
    armed_baseline_t_k: Option<f64>,
    last_tick_s: Option<f64>,
    last_t2_utc_us: Option<i64>,
    last_t1_utc_us: Option<i64>,
    last_balance_sample_s: Option<f64>,
    last_power_sample_s: Option<f64>,
    last_power_fresh_a_s: Option<f64>,
    last_power_fresh_b_s: Option<f64>,
    last_power_a_utc_us: Option<i64>,
    last_power_b_utc_us: Option<i64>,
    last_power_a_w: Option<f64>,
    last_power_b_w: Option<f64>,
    last_t1_sample_s: Option<f64>,
    last_t1_fresh_s: Option<f64>,
    p_cmd_w: f64,
    /// Hard monotone ceiling applied once cold-end confirmation starts (prevents ANY upward power reversal).
    monotone_p_ceiling_w: f64,
    e_a_cum_j: f64,
    e_a_t_s: f64,
    e_a_origin: Option<(i64, f64)>,
    e_a_knots: VecDeque<(f64, f64)>,
    e_b_cum_j: f64,
    e_b_t_s: f64,
    e_b_origin: Option<(i64, f64)>,
    e_b_knots: VecDeque<(f64, f64)>,
    t2_cum_ks: f64,
    t1_cum_ks: f64,
    balance_gap_epoch: u64,
    power_epoch: u64,
    t1_gap_epoch: u64,
    last_fixture_coverage: Option<(bool, bool)>,
    pending_balance: VecDeque<PendingBalanceSample>,
    balance_ring: VecDeque<BalanceSample>,
    t2_ring: VecDeque<(f64, f64)>,
    t1_ring: VecDeque<(f64, f64)>,
    dyn_bins: Box<[TempBin; TEMP_BIN_COUNT]>,
    confirm_idx: usize,
    confirm_zero_stop_sent: bool,
    confirm_stable_since_s: Option<f64>,
    confirm_t1_start_epoch: Option<u64>,
    confirm_power_epoch: Option<u64>,
    confirm_e_a_start_j: Option<f64>,
    confirm_e_a_start_t_s: Option<f64>,
    confirm_e_b_start_j: Option<f64>,
    confirm_e_b_start_t_s: Option<f64>,
    confirm_t2_sum_k: f64,
    confirm_t2_count: u32,
    confirm_t1_sum_k: f64,
    confirm_t1_count: u32,
    calibration_points: Vec<CalibrationPoint>,
    skipped_confirm_points_w: Vec<f64>,
    last_reason: String,
}

impl CvtlEngine {
    pub fn new(cfg: CvtlRunConfig) -> Self {
        let p_max = cfg.p_max_w;
        Self {
            cfg,
            accepted_arm_receipt: None,
            last_arm_error: None,
            state: CvtlState::Idle,
            body: None,
            armed_baseline_t_k: None,
            last_tick_s: None,
            last_t2_utc_us: None,
            last_t1_utc_us: None,
            last_balance_sample_s: None,
            last_power_sample_s: None,
            last_power_fresh_a_s: None,
            last_power_fresh_b_s: None,
            last_power_a_utc_us: None,
            last_power_b_utc_us: None,
            last_power_a_w: None,
            last_power_b_w: None,
            last_t1_sample_s: None,
            last_t1_fresh_s: None,
            p_cmd_w: 0.0,
            monotone_p_ceiling_w: p_max,
            e_a_cum_j: 0.0,
            e_a_t_s: 0.0,
            e_a_origin: None,
            e_a_knots: VecDeque::with_capacity(64),
            e_b_cum_j: 0.0,
            e_b_t_s: 0.0,
            e_b_origin: None,
            e_b_knots: VecDeque::with_capacity(64),
            t2_cum_ks: 0.0,
            t1_cum_ks: 0.0,
            balance_gap_epoch: 0,
            power_epoch: 0,
            t1_gap_epoch: 0,
            last_fixture_coverage: None,
            pending_balance: VecDeque::with_capacity(64),
            balance_ring: VecDeque::with_capacity(MAX_BALANCE_RING),
            t2_ring: VecDeque::with_capacity(MAX_SLOPE_RING),
            t1_ring: VecDeque::with_capacity(MAX_SLOPE_RING),
            dyn_bins: Box::new([TempBin::default(); TEMP_BIN_COUNT]),
            confirm_idx: 0,
            confirm_zero_stop_sent: false,
            confirm_stable_since_s: None,
            confirm_t1_start_epoch: None,
            confirm_power_epoch: None,
            confirm_e_a_start_j: None,
            confirm_e_a_start_t_s: None,
            confirm_e_b_start_j: None,
            confirm_e_b_start_t_s: None,
            confirm_t2_sum_k: 0.0,
            confirm_t2_count: 0,
            confirm_t1_sum_k: 0.0,
            confirm_t1_count: 0,
            calibration_points: Vec::new(),
            skipped_confirm_points_w: Vec::new(),
            last_reason: "ожидание взведения".into(),
        }
    }

    fn push_energy_knot(knots: &mut VecDeque<(f64, f64)>, t_s: f64, e_cum_j: f64) {
        if let Some(&(last_t, _)) = knots.back() {
            if t_s < last_t - 1e-12 {
                knots.clear();
            } else if (t_s - last_t).abs() <= 1e-12 {
                if let Some(back) = knots.back_mut() {
                    *back = (t_s, e_cum_j);
                }
                return;
            }
        }
        if knots.len() >= MAX_BALANCE_RING {
            knots.pop_front();
        }
        knots.push_back((t_s, e_cum_j));
    }

    fn eval_confirmed_energy(knots: &VecDeque<(f64, f64)>, t_s: f64) -> Option<f64> {
        let &(t_last, e_last) = knots.back()?;
        if t_s > t_last + 1e-9 {
            return None;
        }
        let &(t_first, e_first) = knots.front()?;
        if t_s < t_first - 1e-9 {
            return None;
        }
        if t_s <= t_first {
            return Some(e_first);
        }
        if t_s >= t_last {
            return Some(e_last);
        }
        let mut prev = (t_first, e_first);
        for &(t1, e1) in knots.iter().skip(1) {
            if t1 >= t_s - 1e-12 {
                let dt = t1 - prev.0;
                if dt <= 1e-12 {
                    return Some(e1);
                }
                let alpha = ((t_s - prev.0) / dt).clamp(0.0, 1.0);
                return Some(prev.1 + alpha * (e1 - prev.1));
            }
            prev = (t1, e1);
        }
        Some(e_last)
    }

    fn prune_energy_knots(knots: &mut VecDeque<(f64, f64)>, keep_from_s: Option<f64>) {
        match keep_from_s {
            Some(t_min) => {
                while knots.len() >= 2 && knots[1].0 <= t_min + 1e-9 {
                    knots.pop_front();
                }
            }
            None => {
                while knots.len() > 1 {
                    knots.pop_front();
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn init_power_integrator_state(
        &mut self,
        t_a_s: f64,
        t_b_s: f64,
        utc_a: Option<i64>,
        utc_b: Option<i64>,
        pa: f64,
        pb: f64,
        now_s: f64,
    ) {
        self.e_a_t_s = t_a_s;
        self.e_b_t_s = t_b_s;
        self.e_a_origin = utc_a.map(|u| (u, t_a_s));
        self.e_b_origin = utc_b.map(|u| (u, t_b_s));
        self.last_power_sample_s = Some(now_s);
        self.last_power_fresh_a_s = Some(now_s);
        self.last_power_fresh_b_s = Some(now_s);
        self.last_power_a_utc_us = utc_a;
        self.last_power_b_utc_us = utc_b;
        self.last_power_a_w = Some(pa);
        self.last_power_b_w = Some(pb);
        self.e_a_knots.clear();
        self.e_b_knots.clear();
        Self::push_energy_knot(&mut self.e_a_knots, t_a_s, self.e_a_cum_j);
        Self::push_energy_knot(&mut self.e_b_knots, t_b_s, self.e_b_cum_j);
    }

    fn flush_pending_balance(&mut self) {
        while let Some(front) = self.pending_balance.front().copied() {
            let (Some(ea), Some(eb)) = (
                Self::eval_confirmed_energy(&self.e_a_knots, front.t_s),
                Self::eval_confirmed_energy(&self.e_b_knots, front.t_s),
            ) else {
                break;
            };
            self.pending_balance.pop_front();
            if self.balance_ring.len() >= MAX_BALANCE_RING {
                self.balance_ring.pop_front();
            }
            self.balance_ring.push_back(BalanceSample {
                t_s: front.t_s,
                h_c1_j: front.h_c1_j,
                e_a_cum_j: ea,
                e_b_cum_j: eb,
                t2_cum_ks: front.t2_cum_ks,
                t1_cum_ks: front.t1_cum_ks,
                gap_epoch: front.gap_epoch,
                t1_gap_epoch: front.t1_gap_epoch,
            });
            if self.state == CvtlState::Running {
                if let Some((_, qc60, t2_win_mean, t1_win_mean)) = self.window_balance(60.0) {
                    self.record_dynamic_bin(t2_win_mean, qc60, t1_win_mean);
                }
            }
        }
        let keep_from = self.pending_balance.front().map(|p| p.t_s);
        Self::prune_energy_knots(&mut self.e_a_knots, keep_from);
        Self::prune_energy_knots(&mut self.e_b_knots, keep_from);
    }

    fn reset_power_integrator(&mut self) {
        self.power_epoch = self.power_epoch.saturating_add(1);
        self.last_power_sample_s = None;
        self.last_power_fresh_a_s = None;
        self.last_power_fresh_b_s = None;
        self.last_power_a_utc_us = None;
        self.last_power_b_utc_us = None;
        self.last_power_a_w = None;
        self.last_power_b_w = None;
        self.e_a_origin = None;
        self.e_b_origin = None;
        self.e_a_knots.clear();
        self.e_b_knots.clear();
        self.pending_balance.clear();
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

    fn worst_t1_mismatch_point(&self) -> Option<&CalibrationPoint> {
        self.calibration_points
            .iter()
            .filter(|pt| pt.t1_mismatch_k.is_some_and(f64::is_finite))
            .max_by(|a, b| {
                a.t1_mismatch_k
                    .unwrap()
                    .abs()
                    .total_cmp(&b.t1_mismatch_k.unwrap().abs())
            })
    }

    fn worst_t1_mismatch_warning(&self) -> Option<String> {
        let pt = self.worst_t1_mismatch_point()?;
        let (Some(td), Some(ts), Some(diff)) = (pt.t1_dyn_k, pt.t1_shelf_k, pt.t1_mismatch_k)
        else {
            return None;
        };
        if diff.abs() > T1_MISMATCH_WARN_K {
            Some(Self::format_t1_mismatch_warning(td, ts, diff))
        } else {
            None
        }
    }

    /// Stage-1 T1 coverage status across recorded shelves:
    /// `0.0` = all confirmed with dynamic T1 coverage, `1.0` = confirmed on shelf without dynamic T1 coverage,
    /// `2.0` = at least one shelf lacked confirmed T1 OLS.
    pub fn cal_t1_coverage_status(&self) -> Option<f64> {
        if self.calibration_points.is_empty() {
            None
        } else if self.calibration_points.iter().any(|pt| !pt.t1_confirmed) {
            Some(2.0)
        } else if self
            .calibration_points
            .iter()
            .any(|pt| pt.t1_dyn_k.is_none())
        {
            Some(1.0)
        } else {
            Some(0.0)
        }
    }

    pub fn cal_t1_worst_mismatch_k(&self) -> Option<f64> {
        self.worst_t1_mismatch_point()
            .and_then(|pt| pt.t1_mismatch_k)
    }

    fn format_cold_confirm_completion_reason(&self, prefix: &str) -> String {
        let mut notes = Vec::new();
        if !self.skipped_confirm_points_w.is_empty() {
            notes.push(format!(
                "пройдено {} из {} полок (пропущено {})",
                self.calibration_points.len(),
                self.cfg.cold_confirm_points_w.len(),
                self.skipped_confirm_points_w.len()
            ));
        }
        if self.calibration_points.iter().any(|pt| !pt.t1_confirmed) {
            notes.push(
                "внимание: стабильность T1 не подтверждена (одноступенчатая полка)".to_string(),
            );
        } else if self
            .calibration_points
            .iter()
            .any(|pt| pt.t1_dyn_k.is_none())
        {
            notes.push("T1 на полке подтверждён, но нет динамического покрытия T1".to_string());
        }
        if let Some(warn) = self.worst_t1_mismatch_warning() {
            notes.push(warn);
        }
        if notes.is_empty() {
            prefix.to_string()
        } else {
            format!("{prefix} · {}", notes.join(" · "))
        }
    }

    pub fn note_rejected_arm(&mut self, err: &str) {
        self.last_arm_error = Some(err.to_string());
        if !matches!(self.state, CvtlState::Running | CvtlState::ColdConfirm) {
            self.last_reason = format!("отказ Arm: {err}");
        }
    }

    pub fn state(&self) -> CvtlState {
        self.state
    }

    pub fn config(&self) -> &CvtlRunConfig {
        &self.cfg
    }

    pub fn effective_config_receipt(&self) -> Option<&EffectiveArmConfig> {
        self.accepted_arm_receipt.as_ref()
    }

    pub fn arm_accepted(&self) -> bool {
        self.accepted_arm_receipt.is_some()
    }

    pub fn last_arm_error(&self) -> Option<&str> {
        self.last_arm_error.as_deref()
    }

    pub fn calibration_points(&self) -> &[CalibrationPoint] {
        &self.calibration_points
    }

    pub fn skipped_shelves_w(&self) -> &[f64] {
        &self.skipped_confirm_points_w
    }

    pub fn status_reason(&self) -> &str {
        &self.last_reason
    }

    fn reject_arm(&mut self, msg: impl Into<String>) -> Result<(), String> {
        let err = msg.into();
        self.note_rejected_arm(&err);
        Err(err)
    }

    /// Arm the one-button CVTL state machine: validates config, resets VirtualBody to live port temp,
    /// keeps heater OFF, and waits for cryocooler cooldown trigger.
    pub fn arm(&mut self, mut cfg: CvtlRunConfig, port_temp_k: Option<f64>) -> Result<(), String> {
        if matches!(self.state, CvtlState::Running | CvtlState::ColdConfirm) {
            return self.reject_arm("cannot re-arm while actively heating; stop first");
        }
        if !cfg.body_mass_kg.is_finite() || cfg.body_mass_kg <= 0.0 || cfg.body_mass_kg > 500.0 {
            return self.reject_arm("body_mass_kg must be finite within (0, 500]");
        }
        if !cfg.min_heat_capacity_j_per_k.is_finite() || cfg.min_heat_capacity_j_per_k < 0.0 {
            return self.reject_arm("min_heat_capacity_j_per_k must be non-negative finite");
        }
        if !cfg.confirm_t1_slope_limit_k_per_min.is_finite()
            || cfg.confirm_t1_slope_limit_k_per_min < 0.0
        {
            return self.reject_arm("confirm_t1_slope_limit_k_per_min must be non-negative finite");
        }
        if !cfg.slew_up_w_per_s.is_finite() || cfg.slew_up_w_per_s < 0.0 {
            return self.reject_arm("slew_up_w_per_s must be nonnegative finite");
        }
        if !cfg.slew_down_w_per_s.is_finite() || cfg.slew_down_w_per_s < 0.0 {
            return self.reject_arm("slew_down_w_per_s must be nonnegative finite");
        }
        if !cfg.max_sensor_age_s.is_finite() || cfg.max_sensor_age_s <= 0.0 {
            return self.reject_arm("max_sensor_age_s must be positive finite");
        }
        if !cfg.t_max_k.is_finite() || cfg.t_max_k <= 1.5 {
            return self.reject_arm("t_max_k must be finite above 1.5 K");
        }
        if !cfg.t_engage_k.is_finite() || cfg.t_engage_k < 0.0 {
            return self.reject_arm("t_engage_k must be non-negative finite");
        }
        if !cfg.confirm_dwell_s.is_finite()
            || cfg.confirm_dwell_s < 0.0
            || !cfg.confirm_slope_limit_k_per_min.is_finite()
            || cfg.confirm_slope_limit_k_per_min < 0.0
            || !cfg.confirm_dh_dt_limit_w.is_finite()
            || cfg.confirm_dh_dt_limit_w < 0.0
        {
            return self.reject_arm("confirm thresholds must be non-negative finite");
        }
        if !cfg.k_v.is_finite() || cfg.k_v <= 0.0 || cfg.k_v > MAX_ENVELOPE_MARGIN {
            return self.reject_arm(format!(
                "k_v must be finite within (0, {MAX_ENVELOPE_MARGIN}] (mandatory 10% safety margin)"
            ));
        }
        if !cfg.k_i.is_finite() || cfg.k_i <= 0.0 || cfg.k_i > MAX_ENVELOPE_MARGIN {
            return self.reject_arm(format!(
                "k_i must be finite within (0, {MAX_ENVELOPE_MARGIN}] (mandatory 10% safety margin)"
            ));
        }
        if !cfg.r_branch_a_ohm.is_finite()
            || cfg.r_branch_a_ohm <= 0.0
            || !cfg.r_branch_b_ohm.is_finite()
            || cfg.r_branch_b_ohm <= 0.0
        {
            return self.reject_arm("branch resistances must be positive finite");
        }
        let Some(profile) = cfg.fixture_profile else {
            return self.reject_arm(
                "fixture_profile is required (expected 'legacy_44_22' or 'new_50_25'; implicit default profile is not allowed)",
            );
        };
        let is_legacy_44_22 =
            (cfg.r_branch_a_ohm - 44.0).abs() <= 1e-6 && (cfg.r_branch_b_ohm - 22.0).abs() <= 1e-6;
        let is_new_50_25 =
            (cfg.r_branch_a_ohm - 50.0).abs() <= 1e-6 && (cfg.r_branch_b_ohm - 25.0).abs() <= 1e-6;
        if !is_legacy_44_22 && !is_new_50_25 {
            return self.reject_arm(format!(
                "unsupported branch resistance pair ({:.3}/{:.3} Ohm): expected qualified 44/22 Ohm or 50/25 Ohm 2:1 fixture",
                cfg.r_branch_a_ohm, cfg.r_branch_b_ohm
            ));
        }
        let (exp_a, exp_b) = profile.nominal_ohms();
        if (cfg.r_branch_a_ohm - exp_a).abs() > 1e-6 || (cfg.r_branch_b_ohm - exp_b).abs() > 1e-6 {
            return self.reject_arm(format!(
                "fixture_profile ({exp_a:.0}/{exp_b:.0} Ohm) mismatches branch resistances ({:.3}/{:.3} Ohm)",
                cfg.r_branch_a_ohm, cfg.r_branch_b_ohm
            ));
        }
        let env_max_w =
            max_ab_equal_current_power_w(cfg.r_branch_a_ohm, cfg.r_branch_b_ohm, cfg.k_v, cfg.k_i);
        if !cfg.p_max_w.is_finite() || cfg.p_max_w <= 0.0 || cfg.p_max_w > env_max_w + 1e-9 {
            return self.reject_arm(format!(
                "p_max_w ({:.3} W) must be finite within (0, {env_max_w:.2}] W for {:.0}/{:.0} Ohm (k_v={:.2}, k_i={:.2})",
                cfg.p_max_w, cfg.r_branch_a_ohm, cfg.r_branch_b_ohm, cfg.k_v, cfg.k_i
            ));
        }
        if !cfg.body_heat_w.is_finite()
            || cfg.body_heat_w < 0.0
            || cfg.body_heat_w > env_max_w + 1e-9
        {
            return self.reject_arm(format!(
                "body_heat_w ({:.3} W) must be finite within [0, {env_max_w:.2}] W for {:.0}/{:.0} Ohm (k_v={:.2}, k_i={:.2})",
                cfg.body_heat_w, cfg.r_branch_a_ohm, cfg.r_branch_b_ohm, cfg.k_v, cfg.k_i
            ));
        }
        if !cfg.cold_q_finish_w.is_finite()
            || cfg.cold_q_finish_w < 0.0
            || cfg.cold_q_finish_w > env_max_w + 1e-9
        {
            return self.reject_arm(format!(
                "cold_q_finish_w ({:.3} W) must be finite within [0, {env_max_w:.2}] W",
                cfg.cold_q_finish_w
            ));
        }
        let masses = [
            cfg.fixture_masses.cu_hot_kg,
            cfg.fixture_masses.cu_mid_kg,
            cfg.fixture_masses.cu_tail_kg,
            cfg.fixture_masses.ss304_fasteners_kg,
        ];
        if masses.iter().any(|m| !m.is_finite() || *m < 0.0)
            || cfg.fixture_masses.cu_mid_kg <= 0.0
            || masses.iter().sum::<f64>() > 500.0
        {
            return self.reject_arm(
                "fixture_masses must be non-negative finite with cu_mid_kg > 0 and total <= 500 kg",
            );
        }
        // Enforce strictly descending cold confirmation points (NO upward reversal!)
        cfg.cold_confirm_points_w
            .retain(|p| p.is_finite() && *p >= 0.0 && *p <= cfg.p_max_w);
        cfg.cold_confirm_points_w.sort_by(|a, b| b.total_cmp(a));
        cfg.cold_confirm_points_w
            .dedup_by(|a, b| (*a - *b).abs() < 1e-4);

        let receipt = EffectiveArmConfig::from_config(&cfg, profile);
        self.cfg = cfg;
        self.accepted_arm_receipt = Some(receipt);
        self.last_arm_error = None;
        self.state = CvtlState::Armed;
        self.p_cmd_w = 0.0;
        self.monotone_p_ceiling_w = self.cfg.p_max_w;
        self.confirm_idx = 0;
        self.confirm_zero_stop_sent = false;
        self.reset_confirm_accumulators();
        self.calibration_points.clear();
        self.skipped_confirm_points_w.clear();
        self.dyn_bins.fill(TempBin::default());
        // Reset balance and slope history on arm/re-arm so prior channel/run history cannot bias dH/dt or trigger Running.
        self.last_t2_utc_us = None;
        self.last_t1_utc_us = None;
        self.last_balance_sample_s = None;
        self.reset_power_integrator();
        self.last_t1_sample_s = None;
        self.last_t1_fresh_s = None;
        self.t2_ring.clear();
        self.t1_ring.clear();
        self.balance_ring.clear();
        self.e_a_cum_j = 0.0;
        self.e_a_t_s = 0.0;
        self.e_b_cum_j = 0.0;
        self.e_b_t_s = 0.0;
        self.t2_cum_ks = 0.0;
        self.t1_cum_ks = 0.0;
        self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
        self.t1_gap_epoch = self.t1_gap_epoch.saturating_add(1);
        self.last_fixture_coverage = None;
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

    fn reset_confirm_accumulators(&mut self) {
        self.confirm_stable_since_s = None;
        self.confirm_t1_start_epoch = None;
        self.confirm_power_epoch = None;
        self.confirm_e_a_start_j = None;
        self.confirm_e_a_start_t_s = None;
        self.confirm_e_b_start_j = None;
        self.confirm_e_b_start_t_s = None;
        self.confirm_t2_sum_k = 0.0;
        self.confirm_t2_count = 0;
        self.confirm_t1_sum_k = 0.0;
        self.confirm_t1_count = 0;
    }

    fn record_dynamic_bin(&mut self, t2_k: f64, qc_w: f64, t1_k: Option<f64>) {
        if !t2_k.is_finite() || !qc_w.is_finite() || t2_k < TEMP_BIN_MIN_K {
            return;
        }
        let idx = ((t2_k - TEMP_BIN_MIN_K) / TEMP_BIN_STEP_K).floor() as isize;
        if idx >= 0 && (idx as usize) < TEMP_BIN_COUNT {
            let b = &mut self.dyn_bins[idx as usize];
            if b.count < u32::MAX {
                b.count += 1;
                b.sum_t2_k += t2_k;
                b.sum_qc_w += qc_w;
            }
            if let Some(t1) = t1_k.filter(|v| v.is_finite() && *v > 1.5) {
                if b.t1_count < u32::MAX {
                    b.t1_count += 1;
                    b.t1_sum_t2_k += t2_k;
                    b.sum_t1_k += t1;
                }
            }
        }
    }

    /// Linearly interpolate a binned dynamic series at exact temperature `t2_k` using each
    /// populated bin's actual recorded `mean_t2`. Returns `None` if `t2_k` lies strictly outside
    /// actual recorded `mean_t2` coverage (never extrapolates!) or if the tightest local bracket
    /// spans more than `MAX_DYNAMIC_BRACKET_K`.
    fn interpolate_bins<F>(&self, t2_k: f64, extract: F) -> Option<f64>
    where
        F: Fn(&TempBin) -> Option<(f64, f64)>,
    {
        if !t2_k.is_finite() {
            return None;
        }
        let mut exact: Option<(f64, f64)> = None;
        let mut lo: Option<(f64, f64)> = None;
        let mut hi: Option<(f64, f64)> = None;
        for bin in self.dyn_bins.iter() {
            let Some((mean_t2, mean_val)) = extract(bin) else {
                continue;
            };
            let dist = (mean_t2 - t2_k).abs();
            if dist <= EXACT_T2_MATCH_TOL_K && exact.is_none_or(|(best_d, _)| dist < best_d) {
                exact = Some((dist, mean_val));
            }
            if mean_t2 <= t2_k && lo.is_none_or(|(prev_t2, _)| mean_t2 > prev_t2) {
                lo = Some((mean_t2, mean_val));
            }
            if mean_t2 >= t2_k && hi.is_none_or(|(prev_t2, _)| mean_t2 < prev_t2) {
                hi = Some((mean_t2, mean_val));
            }
        }
        if let Some((_, val)) = exact {
            return Some(val);
        }
        let ((lo_t2, lo_val), (hi_t2, hi_val)) = (lo?, hi?);
        let span = hi_t2 - lo_t2;
        if span > MAX_DYNAMIC_BRACKET_K {
            return None;
        }
        if span.abs() < EXACT_T2_MATCH_TOL_K {
            Some(lo_val)
        } else {
            let alpha = (t2_k - lo_t2) / span;
            Some(lo_val + alpha * (hi_val - lo_val))
        }
    }

    /// Interpolate recorded non-stationary online balance at exact `t2_k` from bracketing
    /// bin `mean_t2` values (span <= `MAX_DYNAMIC_BRACKET_K`). Returns `None` outside coverage.
    pub fn dynamic_qc_at_t2(&self, t2_k: f64) -> Option<f64> {
        self.interpolate_bins(t2_k, |b| {
            if b.count > 0 {
                let n = f64::from(b.count);
                Some((b.sum_t2_k / n, b.sum_qc_w / n))
            } else {
                None
            }
        })
    }

    /// Interpolate recorded non-stationary Stage-1 temperature `T1` at exact `t2_k` from
    /// bracketing bin `mean_t2` values (span <= `MAX_DYNAMIC_BRACKET_K`). Returns `None` outside coverage.
    pub fn dynamic_t1_at_t2(&self, t2_k: f64) -> Option<f64> {
        self.interpolate_bins(t2_k, |b| {
            if b.t1_count > 0 {
                let n = f64::from(b.t1_count);
                Some((b.t1_sum_t2_k / n, b.sum_t1_k / n))
            } else {
                None
            }
        })
    }

    /// Returns `(dH_CuSS_dt_W, q_online_W, mean_T2_K, mean_T1_K)` over `window_s`,
    /// or `None` if any balance gap or fixture-sensor coverage change occurred.
    ///
    /// **Online balance scope:** `dH_CuSS_dt_W` covers only the 3-zone instrumented Cu+SS304
    /// fixture body (`C1FixtureMasses::enthalpy_j`), so `q_online_W = (E_h - dH_Cu+SS) / L`
    /// equals `q_c - B_obj + dH_heater / L` (omitting heater-core enthalpy because no dedicated
    /// heater-core thermometer exists online). At steady `ColdConfirm` shelves `dH_heater = 0`;
    /// full electrical-to-contact balance with qualified passport parts is computed offline.
    /// `mean_T1_K` is `Some` only when `T1` stayed fresh with zero gaps across the entire window.
    fn window_balance(&self, window_s: f64) -> Option<(f64, f64, f64, Option<f64>)> {
        let last = self.balance_ring.back()?;
        let max_balance_dt_s = MAX_BALANCE_DT_S.min(self.cfg.max_sensor_age_s);
        if self
            .last_tick_s
            .is_some_and(|now_s| (now_s - last.t_s) > max_balance_dt_s)
        {
            return None;
        }
        let target_t = last.t_s - window_s;
        let first_idx = self.balance_ring.iter().position(|s| s.t_s >= target_t)?;
        let first = &self.balance_ring[first_idx];
        let dt = last.t_s - first.t_s;
        if dt < window_s * 0.75 || dt <= 1.0 {
            return None;
        }
        if last.gap_epoch != self.balance_gap_epoch || first.gap_epoch != last.gap_epoch {
            return None;
        }
        #[derive(Default)]
        struct EdgeSums {
            h: f64,
            t: f64,
            ea: f64,
            eb: f64,
            n: usize,
        }
        impl EdgeSums {
            fn push(&mut self, s: &BalanceSample) {
                self.h += s.h_c1_j;
                self.t += s.t_s;
                self.ea += s.e_a_cum_j;
                self.eb += s.e_b_cum_j;
                self.n += 1;
            }
            fn from_sample(s: &BalanceSample) -> EdgePoint {
                EdgePoint {
                    h: s.h_c1_j,
                    t: s.t_s,
                    ea: s.e_a_cum_j,
                    eb: s.e_b_cum_j,
                }
            }
            fn mean(&self) -> EdgePoint {
                let n = self.n as f64;
                EdgePoint {
                    h: self.h / n,
                    t: self.t / n,
                    ea: self.ea / n,
                    eb: self.eb / n,
                }
            }
        }
        struct EdgePoint {
            h: f64,
            t: f64,
            ea: f64,
            eb: f64,
        }

        let win_len = self.balance_ring.len() - first_idx;
        let (start_pt, end_pt) = if win_len >= 6 && dt >= 12.0 {
            // Short 3.0 s edge averages suppress 1.0-1.2 Hz GM thermal ripple in bal15/bal60
            // while remaining exact for linear enthalpy ramps when divided by (t_end_mean - t_start_mean).
            // Each BalanceSample aligns e_a_cum_j and e_b_cum_j to s.t_s so edge-set averages
            // of electrical energy and enthalpy cover the exact same physical intervals.
            let start_cutoff = first.t_s + BALANCE_EDGE_AVG_S - 1e-6;
            let end_cutoff = last.t_s - BALANCE_EDGE_AVG_S + 1e-6;
            let mut s_edge = EdgeSums::default();
            let mut e_edge = EdgeSums::default();
            for s in self.balance_ring.iter().skip(first_idx) {
                if s.t_s < start_cutoff {
                    s_edge.push(s);
                }
                if s.t_s > end_cutoff {
                    e_edge.push(s);
                }
            }
            if s_edge.n > 0 && e_edge.n > 0 {
                (s_edge.mean(), e_edge.mean())
            } else {
                (EdgeSums::from_sample(first), EdgeSums::from_sample(last))
            }
        } else {
            (EdgeSums::from_sample(first), EdgeSums::from_sample(last))
        };
        let span = end_pt.t - start_pt.t;
        if span <= 1.0 {
            return None;
        }
        let dh_dt = (end_pt.h - start_pt.h) / span;
        let p_avg = (((end_pt.ea - start_pt.ea) + (end_pt.eb - start_pt.eb)) / span).max(0.0);
        let t2_mean = (last.t2_cum_ks - first.t2_cum_ks) / dt;
        let t1_mean =
            if last.t1_gap_epoch == self.t1_gap_epoch && first.t1_gap_epoch == last.t1_gap_epoch {
                Some((last.t1_cum_ks - first.t1_cum_ks) / dt)
            } else {
                None
            };
        // Online Cu+SS304-only balance: (E_h - dH_Cu+SS) / L = q_c - B_obj + dH_heater / L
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
        // Fail-closed: never report one branch as total measured power P_total.
        let p_meas = p_meas_both;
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
        let tf_hot_stale = frame.tf_hot_k.is_some() && fresh_tf_hot.is_none();
        let tf_tail_stale = frame.tf_tail_k.is_some() && fresh_tf_tail.is_none();

        let t2_utc_rollback = matches!(
            (frame.t2_utc_us, self.last_t2_utc_us),
            (Some(ts), Some(prev)) if ts < prev
        );
        let t1_utc_rollback = matches!(
            (frame.t1_utc_us, self.last_t1_utc_us),
            (Some(ts), Some(prev)) if ts < prev
        );
        if t2_utc_rollback {
            self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
            self.last_balance_sample_s = None;
            self.reset_power_integrator();
            self.t2_ring.clear();
            self.last_t2_utc_us = None;
        }
        if t1_utc_rollback {
            self.t1_gap_epoch = self.t1_gap_epoch.saturating_add(1);
            self.last_t1_sample_s = None;
            self.last_t1_fresh_s = None;
            self.t1_ring.clear();
            self.last_t1_utc_us = None;
        }

        let is_fresh_t2_poll = match (frame.t2_utc_us, self.last_t2_utc_us) {
            (Some(ts), Some(prev)) => ts > prev,
            _ => true,
        };
        let is_fresh_t1_poll = match (frame.t1_utc_us, self.last_t1_utc_us) {
            (Some(ts), Some(prev)) => ts > prev,
            _ => true,
        };

        // Any tick delay > min(10 s, max_sensor_age_s), missing/stale power, or missing/stale fixture temp
        // invalidates balance windows spanning this gap (never silently integrate 0 W or cached T!).
        let max_balance_dt_s = MAX_BALANCE_DT_S.min(self.cfg.max_sensor_age_s);
        let tick_gap = dt_raw_s > max_balance_dt_s;
        let t1_held_too_long = fresh_t1.is_some()
            && (frame.t1_age_s > max_balance_dt_s
                || self
                    .last_t1_fresh_s
                    .is_some_and(|prev_s| (frame.now_s - prev_s) > max_balance_dt_s)
                || self
                    .t1_ring
                    .back()
                    .is_some_and(|&(prev_t, _)| (frame.now_s - prev_t) > max_balance_dt_s));
        // Accumulate fresh T1 over the same balance windows with an independent gap epoch and
        // reset T1 OLS history cleanly on any T1 dropout, tick gap, or held/frozen T1 conversion > 10 s.
        if tick_gap || fresh_t1.is_none() || t1_held_too_long {
            self.t1_gap_epoch = self.t1_gap_epoch.saturating_add(1);
            self.last_t1_sample_s = None;
            self.last_t1_fresh_s = None;
            self.t1_ring.clear();
        }
        let mut power_cadence_ok = false;
        let max_power_dt_s = MAX_POWER_SAMPLE_INTERVAL_S.min(max_balance_dt_s);
        if let (false, false, false, Some(pa), Some(pb), Some(t2), Some(tf_mid)) = (
            tick_gap,
            tf_hot_stale,
            tf_tail_stale,
            fresh_pa,
            fresh_pb,
            fresh_t2,
            fresh_tf_mid,
        ) {
            // Invalidate balance windows if Tf_hot or Tf_tail availability changes mid-window
            // (e.g., dropping from Some to None would cause enthalpy_j fallback to invent a dH step).
            let coverage = (fresh_tf_hot.is_some(), fresh_tf_tail.is_some());
            if let Some(prev_cov) = self.last_fixture_coverage {
                if prev_cov != coverage {
                    self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
                    self.last_balance_sample_s = None;
                    self.reset_power_integrator();
                }
            }
            self.last_fixture_coverage = Some(coverage);

            // Integrate measured electrical energy (smua_P, smub_P) using A/B event timestamps
            // (zero-order hold of previous power level up to the new event timestamp) and reject
            // balance windows whenever cadence > MAX_POWER_SAMPLE_INTERVAL_S, UTC rolls back,
            // or A/B epochs mismatch.
            power_cadence_ok = true;
            let poll_dt_bad = self
                .last_power_sample_s
                .is_some_and(|prev| (frame.now_s - prev) > max_power_dt_s);
            let age_bad =
                frame.p_meas_a_age_s > max_power_dt_s || frame.p_meas_b_age_s > max_power_dt_s;

            match (frame.p_meas_a_utc_us, frame.p_meas_b_utc_us) {
                (Some(ua), Some(ub)) => {
                    let ab_skew_bad = (ua - ub).abs() > MAX_AB_UTC_SKEW_US;
                    let rollback = self.last_power_a_utc_us.is_some_and(|p| ua < p)
                        || self.last_power_b_utc_us.is_some_and(|p| ub < p);
                    if ab_skew_bad || rollback || age_bad || poll_dt_bad {
                        self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
                        self.last_balance_sample_s = None;
                        self.reset_power_integrator();
                        power_cadence_ok = false;
                        if !ab_skew_bad && !age_bad {
                            self.init_power_integrator_state(
                                frame.now_s - frame.p_meas_a_age_s.max(0.0),
                                frame.now_s - frame.p_meas_b_age_s.max(0.0),
                                Some(ua),
                                Some(ub),
                                pa,
                                pb,
                                frame.now_s,
                            );
                        }
                    } else if self.last_power_a_utc_us.is_none()
                        || self.last_power_b_utc_us.is_none()
                    {
                        self.init_power_integrator_state(
                            frame.now_s - frame.p_meas_a_age_s.max(0.0),
                            frame.now_s - frame.p_meas_b_age_s.max(0.0),
                            Some(ua),
                            Some(ub),
                            pa,
                            pb,
                            frame.now_s,
                        );
                    } else {
                        let prev_ua = self.last_power_a_utc_us.unwrap();
                        let prev_ub = self.last_power_b_utc_us.unwrap();
                        let dt_a = ((ua - prev_ua) as f64) / 1_000_000.0;
                        let dt_b = ((ub - prev_ub) as f64) / 1_000_000.0;
                        // For advancing timestamps (ua > prev_ua), validate continuity via source
                        // conversion interval (dt <= max_power_dt_s) and sample age (checked above).
                        // Reserve arrival-silence detection for unchanged timestamps so ordinary
                        // delivery jitter on 1 Hz power polled at 5 Hz never triggers false gaps.
                        let silence_a = ua == prev_ua
                            && self
                                .last_power_fresh_a_s
                                .is_some_and(|s| (frame.now_s - s) > max_power_dt_s);
                        let silence_b = ub == prev_ub
                            && self
                                .last_power_fresh_b_s
                                .is_some_and(|s| (frame.now_s - s) > max_power_dt_s);
                        if dt_a > max_power_dt_s || dt_b > max_power_dt_s || silence_a || silence_b
                        {
                            self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
                            self.last_balance_sample_s = None;
                            self.reset_power_integrator();
                            power_cadence_ok = false;
                            self.init_power_integrator_state(
                                frame.now_s - frame.p_meas_a_age_s.max(0.0),
                                frame.now_s - frame.p_meas_b_age_s.max(0.0),
                                Some(ua),
                                Some(ub),
                                pa,
                                pb,
                                frame.now_s,
                            );
                        } else {
                            if ua > prev_ua {
                                self.e_a_cum_j += self.last_power_a_w.unwrap_or(pa) * dt_a;
                                self.e_a_t_s = match self.e_a_origin {
                                    Some((u0, t0)) => t0 + ((ua - u0) as f64) / 1_000_000.0,
                                    None => self.e_a_t_s + dt_a,
                                };
                                self.last_power_a_utc_us = Some(ua);
                                self.last_power_a_w = Some(pa);
                                self.last_power_fresh_a_s = Some(frame.now_s);
                                Self::push_energy_knot(
                                    &mut self.e_a_knots,
                                    self.e_a_t_s,
                                    self.e_a_cum_j,
                                );
                            }
                            if ub > prev_ub {
                                self.e_b_cum_j += self.last_power_b_w.unwrap_or(pb) * dt_b;
                                self.e_b_t_s = match self.e_b_origin {
                                    Some((u0, t0)) => t0 + ((ub - u0) as f64) / 1_000_000.0,
                                    None => self.e_b_t_s + dt_b,
                                };
                                self.last_power_b_utc_us = Some(ub);
                                self.last_power_b_w = Some(pb);
                                self.last_power_fresh_b_s = Some(frame.now_s);
                                Self::push_energy_knot(
                                    &mut self.e_b_knots,
                                    self.e_b_t_s,
                                    self.e_b_cum_j,
                                );
                            }
                            self.last_power_sample_s = Some(frame.now_s);
                        }
                    }
                }
                (Some(_), None) | (None, Some(_)) => {
                    // Mismatched A/B epoch metadata (one branch timestamped, other missing)
                    self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
                    self.last_balance_sample_s = None;
                    self.reset_power_integrator();
                    power_cadence_ok = false;
                }
                (None, None) => {
                    if age_bad || poll_dt_bad {
                        self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
                        self.last_balance_sample_s = None;
                        self.reset_power_integrator();
                        power_cadence_ok = false;
                        if !age_bad {
                            self.init_power_integrator_state(
                                frame.now_s,
                                frame.now_s,
                                None,
                                None,
                                pa,
                                pb,
                                frame.now_s,
                            );
                        }
                    } else if let Some(prev) = self.last_power_sample_s {
                        let dt_pow = (frame.now_s - prev).max(0.0);
                        if dt_pow > 0.0 {
                            self.e_a_cum_j += self.last_power_a_w.unwrap_or(pa) * dt_pow;
                            self.e_b_cum_j += self.last_power_b_w.unwrap_or(pb) * dt_pow;
                            self.e_a_t_s += dt_pow;
                            self.e_b_t_s += dt_pow;
                            Self::push_energy_knot(
                                &mut self.e_a_knots,
                                self.e_a_t_s,
                                self.e_a_cum_j,
                            );
                            Self::push_energy_knot(
                                &mut self.e_b_knots,
                                self.e_b_t_s,
                                self.e_b_cum_j,
                            );
                        }
                        self.last_power_sample_s = Some(frame.now_s);
                        self.last_power_fresh_a_s = Some(frame.now_s);
                        self.last_power_fresh_b_s = Some(frame.now_s);
                        self.last_power_a_w = Some(pa);
                        self.last_power_b_w = Some(pb);
                    } else {
                        self.init_power_integrator_state(
                            frame.now_s,
                            frame.now_s,
                            None,
                            None,
                            pa,
                            pb,
                            frame.now_s,
                        );
                    }
                }
            }

            if is_fresh_t2_poll && power_cadence_ok {
                let dt_bal_raw = self
                    .last_balance_sample_s
                    .map(|prev| (frame.now_s - prev).max(0.0))
                    .unwrap_or(0.0);
                let dt_bal = if dt_bal_raw > max_balance_dt_s {
                    self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
                    self.pending_balance.clear();
                    0.0
                } else {
                    dt_bal_raw.clamp(0.0, MAX_BALANCE_DT_S)
                };
                self.last_balance_sample_s = Some(frame.now_s);
                if dt_bal > 0.0 {
                    self.t2_cum_ks += t2 * dt_bal;
                }
                if let Some(t1) = fresh_t1 {
                    let dt_t1_raw = self
                        .last_t1_sample_s
                        .map(|prev| (frame.now_s - prev).max(0.0))
                        .unwrap_or(0.0);
                    let dt_t1 = if self.last_t1_sample_s.is_none() || dt_t1_raw > max_balance_dt_s {
                        // Bump t1_gap_epoch on first valid sample after a gap so no missing-T1
                        // BalanceSample shares an epoch with recovered samples.
                        self.t1_gap_epoch = self.t1_gap_epoch.saturating_add(1);
                        0.0
                    } else {
                        dt_t1_raw.clamp(0.0, MAX_BALANCE_DT_S)
                    };
                    self.last_t1_sample_s = Some(frame.now_s);
                    if dt_t1 > 0.0 {
                        self.t1_cum_ks += t1 * dt_t1;
                    }
                }
                // Strictly 3-zone enthalpy H_C1(Tf_hot, Tf_mid, Tf_tail): Tf_check is NEVER used here!
                let h_j = self
                    .cfg
                    .fixture_masses
                    .enthalpy_j(fresh_tf_hot, tf_mid, fresh_tf_tail);
                if self.pending_balance.len() >= MAX_BALANCE_RING {
                    self.pending_balance.pop_front();
                }
                self.pending_balance.push_back(PendingBalanceSample {
                    t_s: frame.now_s,
                    h_c1_j: h_j,
                    t2_cum_ks: self.t2_cum_ks,
                    t1_cum_ks: self.t1_cum_ks,
                    gap_epoch: self.balance_gap_epoch,
                    t1_gap_epoch: self.t1_gap_epoch,
                });
            }
            if power_cadence_ok {
                self.flush_pending_balance();
            }
        } else {
            self.balance_gap_epoch = self.balance_gap_epoch.saturating_add(1);
            self.last_balance_sample_s = None;
            self.reset_power_integrator();
        }

        // Track T2 and T1 rolling rings for OLS slope, deduplicating repeated /latest polls by each channel's own source timestamp.
        if is_fresh_t2_poll {
            if fresh_t2.is_some() && frame.t2_utc_us.is_some() {
                self.last_t2_utc_us = frame.t2_utc_us;
            }
            if let Some(t2) = fresh_t2 {
                if self.t2_ring.len() >= MAX_SLOPE_RING {
                    self.t2_ring.pop_front();
                }
                self.t2_ring.push_back((frame.now_s, t2));
            }
        }
        if is_fresh_t1_poll {
            if let Some(t1) = fresh_t1 {
                if self
                    .t1_ring
                    .back()
                    .is_some_and(|&(prev_t, _)| (frame.now_s - prev_t) > max_balance_dt_s)
                {
                    self.t1_ring.clear();
                    self.t1_gap_epoch = self.t1_gap_epoch.saturating_add(1);
                }
                if frame.t1_utc_us.is_some() {
                    self.last_t1_utc_us = frame.t1_utc_us;
                }
                self.last_t1_fresh_s = Some(frame.now_s);
                if self.t1_ring.len() >= MAX_SLOPE_RING {
                    self.t1_ring.pop_front();
                }
                self.t1_ring.push_back((frame.now_s, t1));
            }
        }

        let t2_slope = ols_slope_k_per_min(&self.t2_ring, 60.0);
        let t1_slope = ols_slope_k_per_min(&self.t1_ring, 60.0);
        let bal60 = self.window_balance(60.0);
        let bal90 = self.window_balance(90.0);
        let tf_check_asym_mk = match (frame.tf_check_k, fresh_tf_mid) {
            (Some(chk), Some(mid))
                if chk.is_finite() && frame.tf_check_age_s <= self.cfg.max_sensor_age_s =>
            {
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
                        let raw_start_t = if self.cfg.t_engage_k > 0.0 {
                            self.armed_baseline_t_k
                                .unwrap_or(tp)
                                .min(self.cfg.t_engage_k + self.cfg.trigger_drop_k)
                        } else {
                            self.armed_baseline_t_k.unwrap_or(tp)
                        };
                        let start_body_t = raw_start_t
                            .min(tp + self.cfg.trigger_drop_k.max(0.0))
                            .max(tp);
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

                    // Dynamic bins were already recorded per finalized BalanceSample in flush_pending_balance().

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
                            if start_idx > 0 {
                                self.skipped_confirm_points_w.extend_from_slice(
                                    &self.cfg.cold_confirm_points_w[..start_idx],
                                );
                            }
                            self.monotone_p_ceiling_w = self.p_cmd_w;
                            self.state = CvtlState::ColdConfirm;
                            self.confirm_idx = start_idx;
                            self.confirm_zero_stop_sent = false;
                            self.reset_confirm_accumulators();
                            self.last_reason = if start_idx > 0 {
                                format!(
                                    "холодная калибровка: пропущено {start_idx} недостижимых полок выше {:.2} Вт (запрет реверса)",
                                    self.monotone_p_ceiling_w
                                )
                            } else {
                                "холодная калибровка отклика (полки строго по убыванию)".into()
                            };
                        } else {
                            let n_skipped = self.cfg.cold_confirm_points_w.len();
                            if n_skipped > 0 {
                                self.skipped_confirm_points_w
                                    .extend_from_slice(&self.cfg.cold_confirm_points_w);
                            }
                            self.state = CvtlState::Done;
                            self.p_cmd_w = 0.0;
                            self.last_reason = if n_skipped > 0 {
                                format!(
                                    "нестационарный проход КВТН завершён (все {n_skipped} заказанных полок пропущены запретом реверса)"
                                )
                            } else {
                                "нестационарный проход КВТН завершён".into()
                            };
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
                    self.skipped_confirm_points_w.push(p);
                    self.confirm_idx += 1;
                    self.confirm_zero_stop_sent = false;
                    self.reset_confirm_accumulators();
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
                    let target_allocated_p = if capped_target <= 1e-6 {
                        0.0
                    } else {
                        let (ta, tb) = allocate_ab_equal_current(
                            capped_target,
                            self.cfg.r_branch_a_ohm,
                            self.cfg.r_branch_b_ohm,
                            self.cfg.k_v,
                            self.cfg.k_i,
                        );
                        ta + tb
                    };
                    let cmd_settled = if capped_target <= 1e-6 {
                        self.p_cmd_w <= 1e-6 && self.confirm_zero_stop_sent
                    } else {
                        (self.p_cmd_w - target_allocated_p).abs()
                            <= 1e-3_f64.max(0.02 * target_allocated_p)
                    };
                    let meas_settled = power_cadence_ok
                        && p_meas_both.is_some_and(|pm| {
                            (pm - target_allocated_p).abs()
                                <= 0.02_f64.max(0.05 * target_allocated_p)
                        });
                    let t1_ols_ok = fresh_t1.is_some()
                        && t1_slope
                            .is_some_and(|s| s.abs() <= self.cfg.confirm_t1_slope_limit_k_per_min);
                    let t1_steady = if self.cfg.require_t1_confirmation {
                        t1_ols_ok
                    } else {
                        match (fresh_t1, t1_slope) {
                            (Some(_), Some(s)) => {
                                s.abs() <= self.cfg.confirm_t1_slope_limit_k_per_min
                            }
                            // When T1 IS present/fresh, wait for its OLS slope instead of passing prematurely.
                            (Some(_), None) => false,
                            (None, _) => true,
                        }
                    };
                    let stable = cmd_settled
                        && meas_settled
                        && t2_slope
                            .is_some_and(|s| s.abs() <= self.cfg.confirm_slope_limit_k_per_min)
                        && t1_steady
                        && fixture_steady;
                    if stable {
                        let since = *self.confirm_stable_since_s.get_or_insert(frame.now_s);
                        let t1_start_epoch =
                            *self.confirm_t1_start_epoch.get_or_insert(self.t1_gap_epoch);
                        let power_start_epoch =
                            *self.confirm_power_epoch.get_or_insert(self.power_epoch);
                        let e_a_start_j = *self.confirm_e_a_start_j.get_or_insert(self.e_a_cum_j);
                        let e_a_start_t_s = *self.confirm_e_a_start_t_s.get_or_insert(self.e_a_t_s);
                        let e_b_start_j = *self.confirm_e_b_start_j.get_or_insert(self.e_b_cum_j);
                        let e_b_start_t_s = *self.confirm_e_b_start_t_s.get_or_insert(self.e_b_t_s);
                        // Accept shelf ONLY from actual measured power on BOTH branches (never substitute p_cmd!),
                        // integrated continuously across all power ticks independently of T2 arrivals,
                        // and dwell-averaged T2/T1 deduplicated by each channel's own source timestamp.
                        if is_fresh_t2_poll {
                            if let Some(t2) = fresh_t2 {
                                self.confirm_t2_sum_k += t2;
                                self.confirm_t2_count = self.confirm_t2_count.saturating_add(1);
                            }
                        }
                        if is_fresh_t1_poll {
                            if let Some(t1) = fresh_t1 {
                                self.confirm_t1_sum_k += t1;
                                self.confirm_t1_count = self.confirm_t1_count.saturating_add(1);
                            }
                        }
                        let t1_fresh_at_completion = fresh_t1.is_some()
                            && frame.t1_age_s <= max_balance_dt_s
                            && self
                                .last_t1_fresh_s
                                .is_some_and(|s| (frame.now_s - s) <= max_balance_dt_s);
                        let t1_dwell_proven = t1_ols_ok
                            && t1_fresh_at_completion
                            && self.confirm_t1_count > 0
                            && self.t1_gap_epoch == t1_start_epoch;
                        let dt_p_a = self.e_a_t_s - e_a_start_t_s;
                        let dt_p_b = self.e_b_t_s - e_b_start_t_s;
                        let power_dwell_valid = power_cadence_ok
                            && self.power_epoch == power_start_epoch
                            && dt_p_a > 0.0
                            && dt_p_b > 0.0;
                        if is_fresh_t2_poll
                            && frame.now_s - since >= self.cfg.confirm_dwell_s
                            && self.confirm_t2_count > 0
                            && power_dwell_valid
                            && (!self.cfg.require_t1_confirmation || t1_dwell_proven)
                        {
                            let t2_shelf = self.confirm_t2_sum_k / f64::from(self.confirm_t2_count);
                            let p_shelf_a = (self.e_a_cum_j - e_a_start_j) / dt_p_a;
                            let p_shelf_b = (self.e_b_cum_j - e_b_start_j) / dt_p_b;
                            let p_shelf = (p_shelf_a + p_shelf_b).max(0.0);
                            let q_dyn = self.dynamic_qc_at_t2(t2_shelf);
                            let delta_mw = q_dyn.map(|qd| (qd - p_shelf) * 1000.0);
                            let t1_dyn_k = self.dynamic_t1_at_t2(t2_shelf);
                            let t1_shelf_k = if self.confirm_t1_count > 0 {
                                Some(self.confirm_t1_sum_k / f64::from(self.confirm_t1_count))
                            } else {
                                None
                            };
                            let t1_mismatch_k = match (t1_dyn_k, t1_shelf_k) {
                                (Some(td), Some(ts)) => Some(td - ts),
                                _ => None,
                            };
                            self.calibration_points.push(CalibrationPoint {
                                t2_k: t2_shelf,
                                p_shelf_w: p_shelf,
                                q_dyn_w: q_dyn,
                                delta_resp_mw: delta_mw,
                                t1_dyn_k,
                                t1_shelf_k,
                                t1_mismatch_k,
                                t1_confirmed: t1_dwell_proven,
                            });
                            if !t1_dwell_proven {
                                self.last_reason = format!(
                                    "полка {p_shelf:.2} Вт завершена: внимание — стабильность T1 не подтверждена"
                                );
                            }
                            if let (Some(td), Some(ts), Some(diff)) =
                                (t1_dyn_k, t1_shelf_k, t1_mismatch_k)
                            {
                                if diff.abs() > T1_MISMATCH_WARN_K {
                                    self.last_reason =
                                        Self::format_t1_mismatch_warning(td, ts, diff);
                                }
                            }
                            self.confirm_idx += 1;
                            self.confirm_zero_stop_sent = false;
                            self.reset_confirm_accumulators();
                            if self.confirm_idx >= self.cfg.cold_confirm_points_w.len() {
                                self.state = CvtlState::Done;
                                self.p_cmd_w = 0.0;
                                self.last_reason = self.format_cold_confirm_completion_reason(
                                    "проход КВТН и калибровка отклика завершены",
                                );
                                action = CvtlAction::Stop {
                                    reason: self.last_reason.clone(),
                                };
                            }
                        }
                    } else {
                        self.reset_confirm_accumulators();
                        if self.cfg.require_t1_confirmation
                            && cmd_settled
                            && meas_settled
                            && fixture_steady
                            && t2_slope
                                .is_some_and(|s| s.abs() <= self.cfg.confirm_slope_limit_k_per_min)
                            && !t1_steady
                        {
                            self.last_reason =
                                "холодная калибровка: ожидание подтверждения свежего T1 и |dT1/dt|"
                                    .into();
                        }
                    }
                } else {
                    self.state = CvtlState::Done;
                    self.p_cmd_w = 0.0;
                    self.last_reason =
                        self.format_cold_confirm_completion_reason("холодная калибровка завершена");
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
        let cal_t1_worst_mismatch_k = self.cal_t1_worst_mismatch_k();
        let cal_t1_coverage_status = self.cal_t1_coverage_status();
        let (cal_shelves_ordered, cal_shelves_completed, cal_shelves_skipped) =
            if self.accepted_arm_receipt.is_some() {
                (
                    Some(self.cfg.cold_confirm_points_w.len() as f64),
                    Some(self.calibration_points.len() as f64),
                    Some(self.skipped_confirm_points_w.len() as f64),
                )
            } else {
                (None, None, None)
            };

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
            cal_t1_worst_mismatch_k,
            cal_t1_coverage_status,
            cal_shelves_ordered,
            cal_shelves_completed,
            cal_shelves_skipped,
            status_reason: self.last_reason.clone(),
        };
        (action, telemetry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_run_cfg() -> CvtlRunConfig {
        CvtlRunConfig {
            fixture_profile: Some(FixtureResistanceProfile::Legacy44_22),
            ..Default::default()
        }
    }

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
            ..test_run_cfg()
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
            ..test_run_cfg()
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
        for step in 0..220 {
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
        let mut eng = CvtlEngine::new(test_run_cfg());
        eng.arm(test_run_cfg(), Some(25.0)).unwrap();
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
            ..test_run_cfg()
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
        let mut eng = CvtlEngine::new(test_run_cfg());
        eng.arm(test_run_cfg(), Some(20.0)).unwrap();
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
        let mut eng = CvtlEngine::new(test_run_cfg());
        eng.arm(test_run_cfg(), Some(20.0)).unwrap();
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
        let mut cfg2 = test_run_cfg();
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
            ..test_run_cfg()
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
            ..test_run_cfg()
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
            ..test_run_cfg()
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
            ..test_run_cfg()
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

        // 3. Slow slew-down toward 0.0 W shelf must NOT start dwell while p_cmd_w <= 0.05 W is still ramping down
        let slow_zero_cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            slew_up_w_per_s: 5.0,
            slew_down_w_per_s: 0.001,
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..test_run_cfg()
        };
        let mut sz_eng = CvtlEngine::new(slow_zero_cfg.clone());
        sz_eng.arm(slow_zero_cfg, Some(22.0)).unwrap();
        let mut st = 0.0;
        for step in 0..180 {
            st += 1.0;
            let temp = (22.0 - 0.15 * (step as f64)).max(8.0);
            let p_now = sz_eng.p_cmd_w;
            sz_eng.tick(&SensorFrame {
                now_s: st,
                t2_k: Some(temp),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_now * 0.6667),
                p_meas_b_w: Some(p_now * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if sz_eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(sz_eng.state(), CvtlState::ColdConfirm);
        // Feed flat 8.0 K while p_cmd_w is <= 0.05 W but still > 0 (e.g. ramping down slowly):
        // dwell MUST NOT complete until p_cmd_w == 0 and Stop has fired!
        for _ in 0..40 {
            st += 1.0;
            let p_now = sz_eng.p_cmd_w;
            if p_now <= 1e-6 {
                break;
            }
            sz_eng.tick(&SensorFrame {
                now_s: st,
                t2_k: Some(8.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(
                sz_eng.state(),
                CvtlState::ColdConfirm,
                "zero-watt shelf must NOT complete while p_cmd_w={p_now} > 0"
            );
        }
        assert!(sz_eng.calibration_points().is_empty());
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
            ..test_run_cfg()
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
        let mut eng = CvtlEngine::new(test_run_cfg());
        let bad_dn = CvtlRunConfig {
            slew_down_w_per_s: -1.0,
            ..test_run_cfg()
        };
        assert!(eng.arm(bad_dn, Some(20.0)).is_err());
        let bad_up = CvtlRunConfig {
            slew_up_w_per_s: -0.5,
            ..test_run_cfg()
        };
        assert!(eng.arm(bad_up, Some(20.0)).is_err());
        let bad_ki = CvtlRunConfig {
            k_i: -0.9,
            ..test_run_cfg()
        };
        assert!(eng.arm(bad_ki, Some(20.0)).is_err());
        let bad_kv = CvtlRunConfig {
            k_v: 1.5,
            ..test_run_cfg()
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
            ..test_run_cfg()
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
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        let mut t = 0.0;
        // Dynamic descent with Stage-1 T1 = 36.1 K passing below 8.0 K (to 7.8 K) so recorded
        // dynamic mean_T2 genuinely brackets the 8.0 K confirmation shelf without extrapolation.
        for step in 0..220 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(7.8);
            let p_sim = if temp > 7.85 { 1.05 } else { 0.0 };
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
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        let mut t = 0.0;
        for step in 0..220 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(7.8);
            let p_sim = if temp > 7.85 { 1.05 } else { 0.0 };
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
            ..test_run_cfg()
        };

        // Case 1: Fresh T1 during dynamic descent (36.1 K), frozen/stale T1 during shelf (age 30 s > 15 s)
        let mut eng1 = CvtlEngine::new(cfg.clone());
        eng1.arm(cfg.clone(), Some(22.0)).unwrap();
        let mut t = 0.0;
        for step in 0..220 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(7.8);
            let p_sim = if temp > 7.85 { 1.05 } else { 0.0 };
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
            let temp = (22.0 - 0.14 * (step as f64)).max(7.8);
            let p_sim = if temp > 7.85 { 1.05 } else { 0.0 };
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
            ..test_run_cfg()
        };

        // 1. Clean descent: T2(t) = 25 - 0.1*t, T1(t) = 42 - 0.1*t (-6 K/min), so T1(T2) = T2 + 17.
        // With exact mean_t2 registration and local linear interpolation, lookup at T2 = 16.0 K
        // recovers exact window-mean T1 = 33.00 K (neither +0.25 K bin-center bias nor -3 K endpoint lag).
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
            .expect("window-mean T1 must be interpolated at T2=16 K");
        assert!(
            (t1_at_16 - 33.0).abs() < 1e-6,
            "expected exact window-mean T1 (33.00 K, NOT +0.25 K bin bias or -3 K endpoint lag), got {t1_at_16:.6} K"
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
    fn bad_stale_or_open_circuit_tf_check_never_halts_run() {
        let mut cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            t_max_k: 315.0,
            max_sensor_age_s: 15.0,
            ..test_run_cfg()
        };
        cfg.cold_confirm_points_w.clear();

        let mut eng_clean = CvtlEngine::new(cfg.clone());
        let mut eng_faulty_chk = CvtlEngine::new(cfg.clone());
        eng_clean.arm(cfg.clone(), Some(25.0)).unwrap();
        eng_faulty_chk.arm(cfg, Some(25.0)).unwrap();

        let mut last_clean_tel = None;
        let mut last_faulty_tel = None;
        for step in 0..100 {
            let t_s = step as f64;
            let temp = (25.0 - 0.12 * (step as f64)).max(13.0);
            // Faulty Tf_check alternates: Quality::Bad/missing (None), stale (120s),
            // open-circuit rail (380 K > t_max_k), and NaN.
            let (chk_val, chk_age) = match step % 4 {
                0 => (None, f64::INFINITY),
                1 => (Some(temp + 0.1), 120.0),
                2 => (Some(380.0), 0.2),
                _ => (Some(f64::NAN), 0.2),
            };
            let (act_clean, tel_clean) = eng_clean.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(temp),
                t2_age_s: 0.2,
                tf_hot_k: Some(temp + 0.2),
                tf_mid_k: Some(temp + 0.1),
                tf_mid_age_s: 0.2,
                tf_tail_k: Some(temp + 0.05),
                tf_check_k: Some(temp + 0.1),
                tf_check_age_s: 0.2,
                p_meas_a_w: Some(1.5),
                p_meas_a_age_s: 0.2,
                p_meas_b_w: Some(0.75),
                p_meas_b_age_s: 0.2,
                grant_valid: true,
                ..Default::default()
            });
            let (act_faulty, tel_faulty) = eng_faulty_chk.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(temp),
                t2_age_s: 0.2,
                tf_hot_k: Some(temp + 0.2),
                tf_mid_k: Some(temp + 0.1),
                tf_mid_age_s: 0.2,
                tf_tail_k: Some(temp + 0.05),
                tf_check_k: chk_val,
                tf_check_age_s: chk_age,
                p_meas_a_w: Some(1.5),
                p_meas_a_age_s: 0.2,
                p_meas_b_w: Some(0.75),
                p_meas_b_age_s: 0.2,
                grant_valid: true,
                ..Default::default()
            });
            assert_ne!(
                eng_faulty_chk.state(),
                CvtlState::Fault,
                "bad/stale/open-circuit Tf_check must NEVER fault the run at step {step}"
            );
            assert!(
                !matches!(act_faulty, CvtlAction::Stop { .. }),
                "bad/stale/open-circuit Tf_check must NEVER emit Stop at step {step}"
            );
            assert_eq!(act_faulty, act_clean);
            assert_eq!(tel_faulty.p_cmd_w, tel_clean.p_cmd_w);
            assert_eq!(tel_faulty.dh_dt_60s_w, tel_clean.dh_dt_60s_w);
            assert_eq!(tel_faulty.qc_minus_b_60s_w, tel_clean.qc_minus_b_60s_w);
            assert_eq!(tel_faulty.qc_minus_b_90s_w, tel_clean.qc_minus_b_90s_w);
            // When Tf_check is None, stale, or NaN, diagnostic asym must be None;
            // when open-circuit 380 K is fresh, only diagnostic asym reflects it.
            match step % 4 {
                0 | 1 | 3 => assert!(tel_faulty.tf_check_asym_mk.is_none()),
                _ => assert!(tel_faulty.tf_check_asym_mk.is_some()),
            }
            last_clean_tel = Some(tel_clean);
            last_faulty_tel = Some(tel_faulty);
        }
        assert_eq!(eng_clean.state(), CvtlState::Running);
        assert_eq!(eng_faulty_chk.state(), CvtlState::Running);
        assert!(last_clean_tel.unwrap().p_cmd_w > 0.0);
        assert!(last_faulty_tel.unwrap().qc_minus_b_60s_w.is_some());
    }

    #[test]
    fn stale_fixture_temperature_invalidates_balance_window_without_halting() {
        let mut cfg = test_run_cfg();
        cfg.cold_confirm_points_w.clear();
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(25.0)).unwrap();

        for s in 0..95 {
            let t = 25.0 - 0.1 * (s as f64);
            let stale_hot = s == 70;
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_hot_k: Some(t + 0.2),
                tf_hot_age_s: if stale_hot { 30.0 } else { 0.2 },
                tf_mid_k: Some(t),
                tf_mid_age_s: 0.2,
                tf_tail_k: Some(t),
                tf_tail_age_s: 0.2,
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            if s >= 70 {
                assert_eq!(eng.state(), CvtlState::Running);
                assert!(
                    tel.dh_dt_60s_w.is_none(),
                    "dh_dt_60s_w must be None when window spans stale fixture sensor at s={s}"
                );
                assert!(tel.qc_minus_b_60s_w.is_none());
            }
        }
    }

    #[test]
    fn virtual_body_energy_matches_slew_limited_heater_output() {
        let mut cfg = CvtlRunConfig {
            body_mass_kg: 1.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            slew_up_w_per_s: 0.001,
            slew_down_w_per_s: 2.0,
            ..test_run_cfg()
        };
        cfg.cold_confirm_points_w.clear();
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(20.0)).unwrap();

        let mut h_start = None;
        let mut e_cmd_j = 0.0;
        for s in 0..120 {
            let t = (20.0 - 0.1 * (s as f64)).max(18.0);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_mid_k: Some(t),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::Running {
                if h_start.is_none() {
                    h_start = Some(eng.body.as_ref().unwrap().enthalpy_j());
                    assert_eq!(tel.p_cmd_w, 0.0);
                } else {
                    e_cmd_j += tel.p_cmd_w * 1.0;
                }
            }
        }
        assert_eq!(eng.state(), CvtlState::Running);
        let h_start = h_start.expect("engine must enter Running");
        let h_end = eng.body.as_ref().unwrap().enthalpy_j();
        let dh = h_start - h_end;
        assert!(
            (dh - e_cmd_j).abs() < 1e-3,
            "virtual body enthalpy change ({dh} J) must match delivered heater energy ({e_cmd_j} J)"
        );
    }

    #[test]
    fn missing_tf_mid_immediately_invalidates_active_balance_and_long_stall_invalidates_qc() {
        let mut cfg = CvtlRunConfig {
            max_sensor_age_s: 15.0,
            ..test_run_cfg()
        };
        cfg.cold_confirm_points_w.clear();
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(25.0)).unwrap();

        for s in 0..90 {
            let t = 25.0 - 0.1 * (s as f64);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t),
                tf_hot_k: Some(t + 0.1),
                tf_mid_k: Some(t),
                tf_tail_k: Some(t),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            if s == 89 {
                assert!(tel.dh_dt_60s_w.is_some());
                assert!(tel.qc_minus_b_60s_w.is_some());
            }
        }

        // 1. Dropping Tf_mid to None/Bad immediately invalidates dh_dt_60s_w and qc_minus_b_60s_w.
        let (_, tel_missing) = eng.tick(&SensorFrame {
            now_s: 90.0,
            t2_k: Some(16.0),
            tf_hot_k: Some(16.1),
            tf_mid_k: None,
            tf_tail_k: Some(16.0),
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(eng.state(), CvtlState::Running);
        assert!(tel_missing.dh_dt_60s_w.is_none());
        assert!(tel_missing.qc_minus_b_60s_w.is_none());

        // 2. A <= 1.05 s step preserves exact energy integration;
        // any power cadence > 1.05 s (e.g., 2.0 s polling) or > 10 s stall invalidates qc_minus_b.
        let mut cfg2 = CvtlRunConfig {
            max_sensor_age_s: 15.0,
            ..test_run_cfg()
        };
        cfg2.cold_confirm_points_w.clear();
        let mut eng2 = CvtlEngine::new(cfg2.clone());
        eng2.arm(cfg2, Some(25.0)).unwrap();
        for s in 0..=90 {
            eng2.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(20.0),
                tf_hot_k: Some(20.0),
                tf_mid_k: Some(20.0),
                tf_tail_k: Some(20.0),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
        }
        // 1 s step (<= 1.05 s): constant 3 W on constant 20 K fixture MUST equal 3.0 W!
        let (_, tel_1s) = eng2.tick(&SensorFrame {
            now_s: 91.0,
            t2_k: Some(20.0),
            tf_hot_k: Some(20.0),
            tf_mid_k: Some(20.0),
            tf_tail_k: Some(20.0),
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(
            (tel_1s.qc_minus_b_60s_w.unwrap() - 3.0).abs() < 1e-6,
            "1 s interval must integrate full 3 W, got {:?}",
            tel_1s.qc_minus_b_60s_w
        );
        // 2 s cadence (> 1.05 s power resolution limit): must invalidate qc_minus_b_60s_w!
        let (_, tel_2s) = eng2.tick(&SensorFrame {
            now_s: 93.0,
            t2_k: Some(20.0),
            tf_hot_k: Some(20.0),
            tf_mid_k: Some(20.0),
            tf_tail_k: Some(20.0),
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(tel_2s.qc_minus_b_60s_w.is_none());
        // 12 s stall (> 10 s balance clamp): must invalidate qc_minus_b_60s_w rather than underestimating E_h.
        let (_, tel_12s) = eng2.tick(&SensorFrame {
            now_s: 105.0,
            t2_k: Some(20.0),
            tf_hot_k: Some(20.0),
            tf_mid_k: Some(20.0),
            tf_tail_k: Some(20.0),
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(tel_12s.qc_minus_b_60s_w.is_none());
        // 20 s stall (> max_sensor_age_s=15 s): must also invalidate qc_minus_b_60s_w.
        let (_, tel_20s) = eng2.tick(&SensorFrame {
            now_s: 131.0,
            t2_k: Some(20.0),
            tf_hot_k: Some(20.0),
            tf_mid_k: Some(20.0),
            tf_tail_k: Some(20.0),
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(tel_20s.qc_minus_b_60s_w.is_none());
    }

    #[test]
    fn fixture_coverage_drop_invalidates_balance_window() {
        let mut cfg = test_run_cfg();
        cfg.cold_confirm_points_w.clear();
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(25.0)).unwrap();

        for s in 0..80 {
            let t2 = 25.0 - 0.1 * (s as f64);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t2),
                tf_hot_k: Some(30.0),
                tf_mid_k: Some(20.0),
                tf_tail_k: Some(20.0),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            if s == 79 {
                assert!(tel.dh_dt_60s_w.is_some());
                assert!(tel.qc_minus_b_60s_w.is_some());
            }
        }

        // Tf_hot drops to None (Bad/Missing): fallback to Tf_mid would invent an ~18.7 J enthalpy
        // drop unless coverage change invalidates the spanning window.
        let (_, tel_drop) = eng.tick(&SensorFrame {
            now_s: 80.0,
            t2_k: Some(17.0),
            tf_hot_k: None,
            tf_mid_k: Some(20.0),
            tf_tail_k: Some(20.0),
            p_meas_a_w: Some(2.0),
            p_meas_b_w: Some(1.0),
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(eng.state(), CvtlState::Running);
        assert!(tel_drop.dh_dt_60s_w.is_none());
        assert!(tel_drop.qc_minus_b_60s_w.is_none());
    }

    #[test]
    fn arm_resets_t2_slope_history_on_channel_change_or_rearm() {
        let mut eng = CvtlEngine::new(test_run_cfg());
        eng.arm(test_run_cfg(), Some(30.0)).unwrap();

        // Fill T2 slope ring with a -6 K/min cooldown ramp on channel "T2"
        for s in 0..50 {
            let t2 = 30.0 - 0.1 * (s as f64);
            eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t2),
                t2_utc_us: Some((s as i64 + 1) * 1_000_000),
                tf_mid_k: Some(t2),
                grant_valid: true,
                ..Default::default()
            });
        }

        // Stop and re-arm on a different T2 channel ("T7") at 20 K with a single 19 K sample
        // (even with an earlier timestamp than the prior channel's last sample).
        let _ = eng.request_stop("switch channel");
        let cfg_t7 = CvtlRunConfig {
            t2_channel: "T7".into(),
            ..test_run_cfg()
        };
        eng.arm(cfg_t7, Some(20.0)).unwrap();
        let (act, tel) = eng.tick(&SensorFrame {
            now_s: 51.0,
            t2_k: Some(19.0),
            t2_utc_us: Some(500_000),
            tf_mid_k: Some(19.0),
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(
            eng.state(),
            CvtlState::Armed,
            "single sample after re-arm must NOT trigger Running from stale prior-channel slope"
        );
        assert_eq!(act, CvtlAction::None);
        assert!(tel.t2_slope_k_per_min.is_none());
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

    #[test]
    fn dynamic_qc_and_t1_exact_linear_interpolation_across_uneven_bin_densities() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        let a_q = -2.35;
        let b_q = 0.958_128;
        let a_t1 = 29.1;
        let b_t1 = 0.42;

        // Heavily uneven sample counts & off-center placement across bins [7.5, 8.0), [8.0, 8.5), [8.5, 9.0), [9.5, 10.0)
        // plus a wide gap up to [14.0, 14.5) (> 2.5 K span).
        let clusters: &[(&[f64], usize)] = &[
            (&[7.52, 7.55, 7.58], 12),
            (&[8.04, 8.06], 1),
            (&[8.91, 8.95, 8.98, 8.99], 40),
            (&[9.60, 9.65], 3),
            (&[14.10, 14.20], 5),
        ];
        for &(temps, reps) in clusters {
            for _ in 0..reps {
                for &t2 in temps {
                    eng.record_dynamic_bin(t2, a_q + b_q * t2, Some(a_t1 + b_t1 * t2));
                }
            }
        }

        for &t_star in &[7.55, 7.80, 8.05, 8.37, 8.9575, 9.20, 9.625] {
            let expected_q = a_q + b_q * t_star;
            let got_q = eng
                .dynamic_qc_at_t2(t_star)
                .expect("interior t_star within <= 2.5 K bracket must interpolate");
            assert!(
                (got_q - expected_q).abs() < 1e-9,
                "dynamic_qc_at_t2({t_star}) = {got_q}, expected {expected_q} (err={})",
                (got_q - expected_q).abs()
            );

            let expected_t1 = a_t1 + b_t1 * t_star;
            let got_t1 = eng
                .dynamic_t1_at_t2(t_star)
                .expect("interior t_star T1 within <= 2.5 K bracket must interpolate");
            assert!(
                (got_t1 - expected_t1).abs() < 1e-9,
                "dynamic_t1_at_t2({t_star}) = {got_t1}, expected {expected_t1} (err={})",
                (got_t1 - expected_t1).abs()
            );
        }

        // Across a gap wider than MAX_DYNAMIC_BRACKET_K (9.625 K .. 14.15 K -> 4.525 K > 2.5 K),
        // lookup MUST return None rather than linearly bridging across missing data.
        assert!(eng.dynamic_qc_at_t2(11.5).is_none());
        assert!(eng.dynamic_t1_at_t2(11.5).is_none());
    }

    #[test]
    fn dynamic_lookup_returns_none_outside_recorded_t2_coverage() {
        // Reproduces Astra Ultra Cycle-1 finding 2.1:
        // dynamic data exists ONLY on [8.25..9.0 K], while shelf is at T_star = 7.53 K.
        // Old 5-bin round() average returned +691 mW fake bias; new lookup MUST return None!
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        for i in 0..571 {
            let frac = (i as f64) / 570.0;
            let t2 = 8.25 + frac * (8.999 - 8.25);
            let qc = 5.2 + 0.958_128 * (t2 - 7.528);
            eng.record_dynamic_bin(t2, qc, Some(35.0));
        }

        assert!(
            eng.dynamic_qc_at_t2(7.53).is_none(),
            "one-sided cold boundary 7.53 K below [8.25..9.0 K] coverage MUST return None"
        );
        assert!(
            eng.dynamic_t1_at_t2(7.53).is_none(),
            "one-sided cold boundary T1 lookup MUST return None"
        );
        // Even slightly below lowest bin mean (~8.37 K) or above highest bin mean (~8.75 K)
        assert!(eng.dynamic_qc_at_t2(8.20).is_none());
        assert!(eng.dynamic_qc_at_t2(9.10).is_none());
        // Strictly inside recorded bin-mean span still works cleanly
        assert!(eng.dynamic_qc_at_t2(8.60).is_some());
    }

    #[test]
    fn cold_confirm_shelf_t2_uses_dwell_mean_under_gm_ripple() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 20.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        // Dynamic cooldown passes cleanly BELOW 8.0 K (down to 7.6 K) and settles around 8.0 K
        // so dynamic coverage brackets 8.0 K, then enters ColdConfirm.
        let mut t = 0.0;
        for step in 0..240 {
            t += 1.0;
            let temp = if step < 105 {
                (22.0 - 0.14 * (step as f64)).max(7.6)
            } else {
                8.0
            };
            let p_sim = if step < 105 { 1.05 } else { 0.0 };
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t1_k: Some(35.0),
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

        // Hold shelf at mean 8.000 K with alternating ±75 mK GM ripple (7.925 K / 8.075 K).
        // Dwell completion will land on one of the ±75 mK extremes; CalibrationPoint.t2_k MUST
        // equal the dwell-mean (~8.000 K within < 5 mK), NOT the last instantaneous ripple value!
        let mut last_instant_t2 = 8.0;
        for step in 0..120 {
            t += 1.0;
            let ripple = if step % 2 == 0 { 0.075 } else { -0.075 };
            let t2_inst = 8.0 + ripple;
            last_instant_t2 = t2_inst;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(t2_inst),
                t1_k: Some(35.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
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
        let cp = eng.calibration_points()[0];
        assert!(
            (last_instant_t2 - 8.0).abs() > 0.07,
            "test setup must end on a ±75 mK ripple extreme, got {last_instant_t2}"
        );
        assert!(
            (cp.t2_k - 8.0).abs() < 0.005,
            "shelf T2 ({:.4} K) must match dwell-mean 8.000 K within < 5 mK, not last instantaneous ripple ({:.4} K)",
            cp.t2_k,
            last_instant_t2
        );
    }

    #[test]
    fn fixture_hot_dropout_at_30k_vs_20k_produces_zero_artificial_311mw_jump() {
        // Exact regression for Astra Ultra Cycle-1 finding 2.2:
        // With default C1FixtureMasses (cu_hot_kg = 0.117859 kg), T_hot = 30 K, T_mid = 20 K,
        // T_tail = 20 K, dropping Tf_hot to None would invent ΔH ≈ -18.668 J (+311.132 mW over 60 s)
        // if fallback to Tf_mid were allowed inside a spanning balance window.
        let mut cfg = test_run_cfg();
        cfg.cold_confirm_points_w.clear();
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(25.0)).unwrap();

        for s in 0..100 {
            let t2 = 25.0 - 0.08 * (s as f64);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t2),
                tf_hot_k: Some(30.0),
                tf_mid_k: Some(20.0),
                tf_tail_k: Some(20.0),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            if s == 99 {
                assert!((tel.dh_dt_60s_w.unwrap() - 0.0).abs() < 1e-9);
                assert!((tel.qc_minus_b_60s_w.unwrap() - 3.0).abs() < 1e-9);
                assert!((tel.qc_minus_b_90s_w.unwrap() - 3.0).abs() < 1e-9);
            }
        }

        // Drop Tf_hot to None at s = 100 and hold T_mid = T_tail = 20 K:
        // Across the coverage transition (s = 100..144), balance windows MUST be None (ZERO +311 mW jump!),
        // and once a clean post-dropout 60 s window forms (s >= 160), balance returns cleanly to 0 W / 3.0 W.
        for s in 100..=165 {
            let t2 = 17.0;
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t2),
                tf_hot_k: None,
                tf_mid_k: Some(20.0),
                tf_tail_k: Some(20.0),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(eng.state(), CvtlState::Running);
            if s < 145 {
                assert!(
                    tel.dh_dt_60s_w.is_none(),
                    "spanning 60 s window at s={s} must be None, got {:?}",
                    tel.dh_dt_60s_w
                );
                assert!(
                    tel.qc_minus_b_60s_w.is_none(),
                    "spanning 60 s balance at s={s} must NOT emit artificial +311 mW jump, got {:?}",
                    tel.qc_minus_b_60s_w
                );
                assert!(
                    tel.qc_minus_b_90s_w.is_none(),
                    "spanning 90 s balance at s={s} must be None, got {:?}",
                    tel.qc_minus_b_90s_w
                );
            }
            if s == 165 {
                assert!((tel.dh_dt_60s_w.unwrap() - 0.0).abs() < 1e-9);
                assert!((tel.qc_minus_b_60s_w.unwrap() - 3.0).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn stale_tf_mid_yields_none_for_asymmetry_not_false_1000mk() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        let (_, tel_stale) = eng.tick(&SensorFrame {
            now_s: 1.0,
            t2_k: Some(20.0),
            tf_check_k: Some(20.0),
            tf_check_age_s: 0.2,
            tf_mid_k: Some(19.0),
            tf_mid_age_s: 30.0, // strictly stale (> max_sensor_age_s = 15 s)
            ..Default::default()
        });
        assert!(
            tel_stale.tf_check_asym_mk.is_none(),
            "stale Tf_mid must yield None for tf_check_asym_mk, got {:?}",
            tel_stale.tf_check_asym_mk
        );

        let (_, tel_fresh) = eng.tick(&SensorFrame {
            now_s: 2.0,
            t2_k: Some(20.0),
            tf_check_k: Some(20.2),
            tf_check_age_s: 0.2,
            tf_mid_k: Some(20.0),
            tf_mid_age_s: 0.2,
            ..Default::default()
        });
        assert!((tel_fresh.tf_check_asym_mk.unwrap() - 200.0).abs() < 1e-9);
    }

    #[test]
    fn deduplicates_balance_ring_and_cold_confirm_when_polling_faster_than_sensor_rate() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 20.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        // Poll at 5 Hz (dt = 0.2 s) while LS218 sensor timestamp updates at 2 Hz (every 0.5 s).
        // Verify balance ring deduplication keeps exact power integration and ColdConfirm dwell
        // accumulators do not over-weight samples that happened to be polled more often.
        let mut last_qc = None;
        let mut last_t1_win = None;
        for step in 0..=450 {
            let now_s = (step as f64) * 0.2;
            let sensor_slot = (now_s / 0.5 + 1e-9).floor() as i64;
            let sensor_t_s = (sensor_slot as f64) * 0.5;
            let t2_utc_us = 1_000_000 + sensor_slot * 500_000;
            let temp = (22.0 - 0.16 * sensor_t_s).max(7.8);
            let p_sim = if temp > 7.85 { 3.0 } else { 0.0 };
            let (_, tel) = eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(temp),
                t2_utc_us: Some(t2_utc_us),
                t1_k: Some(34.0),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if step == 350 {
                last_qc = tel.qc_minus_b_60s_w;
                last_t1_win = eng.window_balance(60.0).and_then(|b| b.3);
            }
        }
        assert!(last_qc.is_some());
        assert!((last_t1_win.unwrap() - 34.0).abs() < 1e-6);

        // Hold constant temperature at 20.0 K and constant 3.0 W on a fresh engine at 5 Hz poll / 2 Hz sensor
        // to verify exact 3.000 W balance (no 2x/5x overcounting or 1/2.5 undercounting).
        let mut bal_cfg = test_run_cfg();
        bal_cfg.cold_confirm_points_w.clear();
        let mut bal_eng = CvtlEngine::new(bal_cfg.clone());
        bal_eng.arm(bal_cfg, Some(20.0)).unwrap();
        let mut qc_5hz = None;
        for step in 0..=400 {
            let now_s = (step as f64) * 0.2;
            let sensor_slot = (now_s / 0.5 + 1e-9).floor() as i64;
            let t2_utc_us = 2_000_000 + sensor_slot * 500_000;
            let (_, tel) = bal_eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_utc_us: Some(t2_utc_us),
                t1_k: Some(35.0),
                tf_hot_k: Some(20.0),
                tf_mid_k: Some(20.0),
                tf_tail_k: Some(20.0),
                p_meas_a_w: Some(2.0),
                p_meas_b_w: Some(1.0),
                grant_valid: true,
                ..Default::default()
            });
            qc_5hz = tel.qc_minus_b_60s_w;
        }
        assert!(
            (qc_5hz.unwrap() - 3.0).abs() < 1e-6,
            "5 Hz polling of 2 Hz sensor must yield exact 3.0 W, got {:?}",
            qc_5hz
        );
        // balance_ring should contain only unique sensor updates (~161), NOT all 401 polls
        assert!(
            bal_eng.balance_ring.len() <= 170,
            "expected deduplicated balance_ring (<= 170), got {}",
            bal_eng.balance_ring.len()
        );

        // In ColdConfirm with 5 Hz polling and repeated polls per sensor sample, deduplicated dwell
        // accumulators must ignore stale repeated polls and average each fresh sample once.
        let cc_cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 20.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..test_run_cfg()
        };
        let mut cc_eng = CvtlEngine::new(cc_cfg.clone());
        cc_eng.arm(cc_cfg, Some(22.0)).unwrap();
        let mut t = 0.0;
        let mut utc_us = 10_000_000_i64;
        for step in 0..220 {
            t += 1.0;
            utc_us += 1_000_000;
            let temp = (22.0 - 0.14 * (step as f64)).max(7.8);
            let p_sim = if temp > 7.85 { 1.05 } else { 0.0 };
            cc_eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t2_utc_us: Some(utc_us),
                t1_k: Some(35.0),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if cc_eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(cc_eng.state(), CvtlState::ColdConfirm);
        for k in 0..500 {
            t += 0.2;
            if k % 3 == 0 {
                utc_us += 600_000;
            }
            let sample_idx = k / 3;
            let t2_val = if sample_idx % 2 == 0 { 8.05 } else { 7.95 };
            // Duplicate polls carry a perturbed reading (8.05) that must NOT enter dwell accumulators.
            let reported_t2 = if k % 3 == 0 { t2_val } else { 8.05 };
            cc_eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(reported_t2),
                t2_utc_us: Some(utc_us),
                t1_k: Some(35.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            if cc_eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(cc_eng.state(), CvtlState::Done);
        let cp = cc_eng.calibration_points()[0];
        assert!(
            (cp.t2_k - 8.0).abs() < 0.005,
            "deduplicated ColdConfirm mean T2 should be ~8.000 K, got {:.4} K",
            cp.t2_k
        );
    }

    #[test]
    fn window_balance_edge_average_rejects_gm_ripple_in_15s_confirm_window() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 26.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 20.0,
            confirm_slope_limit_k_per_min: 0.05,
            confirm_dh_dt_limit_w: 0.02,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(28.0)).unwrap();

        let mut t = 0.0_f64;
        for _ in 0..300 {
            t += 0.5;
            let temp = (28.0 - 0.08 * t).max(24.0);
            let p_sim = if temp > 24.05 { 1.0 } else { 0.0 };
            eng.tick(&SensorFrame {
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
            if eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::ColdConfirm);

        // At 24 K, C_C1 ~ 12.6 J/K; a +/- 20 mK 1.2 Hz GM ripple gives raw endpoint
        // jumps of ~0.50 J -> ~0.033 W > 0.02 W on a 15 s window. With 3.0 s edge averaging
        // at 5 Hz, bal15 |dH/dt| stays well below 0.02 W and ColdConfirm completes cleanly.
        for _ in 0..500 {
            t += 0.2;
            let ripple = 0.020 * (2.0 * std::f64::consts::PI * 1.2 * t).sin();
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(24.0 + ripple),
                tf_hot_k: Some(24.0 + ripple),
                tf_mid_k: Some(24.0 + ripple),
                tf_tail_k: Some(24.0 + ripple),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(
            eng.state(),
            CvtlState::Done,
            "1.2 Hz GM ripple at 24 K must not trip bal15 confirm_dh_dt_limit_w=0.02 W"
        );
    }

    #[test]
    fn cold_confirm_enforces_t1_slope_limit_without_deadlocking_when_t1_absent() {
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
            confirm_t1_slope_limit_k_per_min: 0.02,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg.clone(), Some(22.0)).unwrap();

        let mut t = 0.0;
        let mut t1 = 40.0;
        for step in 0..200 {
            t += 1.0;
            t1 -= 0.002; // -0.12 K/min drift
            let temp = (22.0 - 0.15 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.0 } else { 0.0 };
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t1_k: Some(t1),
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

        // Hold T2 and fixture flat at 8.0 K while T1 keeps cooling at -0.09 K/min
        // (|dT1/dt| = 0.09 > 0.02 K/min): ColdConfirm MUST NOT finish!
        for _ in 0..90 {
            t += 1.0;
            t1 -= 0.0015;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: Some(t1),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(
                eng.state(),
                CvtlState::ColdConfirm,
                "ColdConfirm must wait while |dT1/dt| exceeds confirm_t1_slope_limit_k_per_min"
            );
        }
        assert!(eng.calibration_points().is_empty());

        // Stabilize T1 -> once T1 60 s OLS slope settles <= 0.02 K/min + 15 s dwell, ColdConfirm finishes!
        for _ in 0..100 {
            t += 1.0;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: Some(t1),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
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

        // When T1 is completely absent (None), ColdConfirm must NOT deadlock.
        let mut no_t1_eng = CvtlEngine::new(cfg.clone());
        no_t1_eng.arm(cfg, Some(22.0)).unwrap();
        let mut nt = 0.0;
        for step in 0..240 {
            nt += 1.0;
            let temp = (22.0 - 0.15 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.0 } else { 0.0 };
            no_t1_eng.tick(&SensorFrame {
                now_s: nt,
                t2_k: Some(temp),
                t1_k: None,
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if no_t1_eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(no_t1_eng.state(), CvtlState::Done);
        // Must NEVER silently mark T1 as confirmed when T1 was absent!
        assert!(!no_t1_eng.calibration_points()[0].t1_confirmed);
        assert_eq!(no_t1_eng.cal_t1_coverage_status(), Some(2.0));
        assert!(
            no_t1_eng
                .status_reason()
                .contains("стабильность T1 не подтверждена"),
            "expected explicit T1 unconfirmed note, got: {}",
            no_t1_eng.status_reason()
        );
    }

    #[test]
    fn r3_power_integration_replay_slot_1_and_slot_5_preserve_2_4_joule_pulse() {
        // Exact 03_code_plugin_bench.md replay: 301 frames at 5 Hz (now_s = i/5),
        // T2 = Tf_mid = 20 K, 2 W on each branch for 101 <= i < 104 (0.6 s -> 2.4 J), else 0 W.
        // Sparse T2 timestamps (slot=5 -> 1 Hz T2 updates) must still integrate ~2.4 J (NOT 0 J!).
        for &slot in &[1_i64, 5_i64] {
            let mut cfg = test_run_cfg();
            cfg.cold_confirm_points_w.clear();
            let mut eng = CvtlEngine::new(cfg.clone());
            eng.arm(cfg, Some(20.0)).unwrap();

            let mut last_qc = None;
            for i in 0..=300_i64 {
                let p_branch = if (101..104).contains(&i) { 2.0 } else { 0.0 };
                let t2_utc_us = 1_000_000 + (i / slot) * slot * 200_000;
                let t2_age_s = ((i % slot) as f64) / 5.0;
                let (_, tel) = eng.tick(&SensorFrame {
                    now_s: (i as f64) / 5.0,
                    t2_k: Some(20.0),
                    t2_age_s,
                    t2_utc_us: Some(t2_utc_us),
                    tf_mid_k: Some(20.0),
                    p_meas_a_w: Some(p_branch),
                    p_meas_b_w: Some(p_branch),
                    grant_valid: true,
                    ..Default::default()
                });
                last_qc = tel.qc_minus_b_60s_w;
            }
            let span = if slot == 1 { 57.2 } else { 58.0 };
            let total_e_j = eng.e_a_cum_j + eng.e_b_cum_j;
            assert!(
                (total_e_j - 2.4).abs() < 1e-9,
                "slot={slot}: expected 2.4 J cumulative electrical energy, got {total_e_j}"
            );
            let e_win_j = span * last_qc.expect("60 s balance must exist at t=60 s");
            assert!(
                (e_win_j - 2.4).abs() < 1e-9,
                "slot={slot}: expected 2.4 J over {span} s edge-averaged span, got {e_win_j}"
            );
        }

        // Also verify 0 -> 3 W step at t = 1.9 s between sparse 0.5 Hz T2 updates (0 s and 2 s):
        // previously attributed 3 W * 2 s = 6.0 J (+95 mW error); with per-poll integration at 5 Hz
        // it integrates only the 2.0 s poll tick (0.6 J, never 6.0 J).
        let mut step_cfg = test_run_cfg();
        step_cfg.cold_confirm_points_w.clear();
        let mut step_eng = CvtlEngine::new(step_cfg.clone());
        step_eng.arm(step_cfg, Some(20.0)).unwrap();
        let mut step_qc = None;
        for i in 0..=300_i64 {
            let now_s = (i as f64) / 5.0;
            let slot = 10_i64; // T2 updates every 2.0 s
            let t2_utc_us = 1_000_000 + (i / slot) * slot * 200_000;
            let p_tot = if (1.9..=2.1).contains(&now_s) {
                3.0
            } else {
                0.0
            };
            let (_, tel) = step_eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_age_s: ((i % slot) as f64) / 5.0,
                t2_utc_us: Some(t2_utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(p_tot * 0.5),
                p_meas_b_w: Some(p_tot * 0.5),
                grant_valid: true,
                ..Default::default()
            });
            step_qc = tel.qc_minus_b_60s_w;
        }
        let step_total_j = step_eng.e_a_cum_j + step_eng.e_b_cum_j;
        assert!(
            (step_total_j - 0.6).abs() < 1e-9,
            "sparse T2 with 0.2 s 3 W step must integrate 0.6 J (not 6.0 J), got {step_total_j}"
        );
        let step_j = 58.0 * step_qc.unwrap();
        assert!(
            (step_j - 0.6).abs() < 1e-9,
            "sparse T2 58.0 s edge-averaged balance must recover 0.6 J, got {step_j}"
        );
    }

    #[test]
    fn r3_running_temp_bins_deduplicate_repeated_polls_eliminating_hold_time_weighting() {
        // Reproduces 03_code_plugin_bench.md hold-time weighting bug:
        // Two unique balance windows in the same bin (20.0 K) with 1.0 W held for 9 polls
        // and 3.0 W held for 1 poll must average (1 + 3)/2 = 2.00 W, NOT (9*1 + 1*3)/10 = 1.20 W!
        let mut cfg = CvtlRunConfig {
            body_mass_kg: 1.5,
            min_heat_capacity_j_per_k: 250.0,
            t_engage_k: 35.0,
            trigger_drop_k: 0.5,
            trigger_slope_k_per_min: 0.1,
            cold_entry_k: 5.0,
            ..test_run_cfg()
        };
        cfg.cold_confirm_points_w.clear();
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        let mut utc_us = 1_000_000_i64;
        // Engage Running at T2 = 20.0 K
        for s in 0..55 {
            utc_us += 1_000_000;
            let t2 = (22.0 - 0.05 * (s as f64)).max(20.0);
            eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(t2),
                t2_utc_us: Some(utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
        }
        assert_eq!(eng.state(), CvtlState::Running);

        // Hold flat 20.0 K with 1.0 W for 70 s so bal60 settles at exactly 1.0 W on unique tick t=125 s
        let mut t = 55.0;
        for _ in 0..70 {
            t += 1.0;
            utc_us += 1_000_000;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(20.0),
                t2_utc_us: Some(utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(0.5),
                p_meas_b_w: Some(0.5),
                grant_valid: true,
                ..Default::default()
            });
        }
        // Clear bins so ONLY the next two unique windows (1.0 W held 9x vs 3.0 W held 1x) enter!
        eng.dyn_bins.fill(TempBin::default());

        // Window 1: 1.0 W unique T2 update, then repeated 8 more times with SAME t2_utc_us (9 ticks total!)
        utc_us += 1_000_000;
        for rep in 0..9 {
            t += 0.2;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(20.0),
                t2_age_s: (rep as f64) * 0.2,
                t2_utc_us: Some(utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(0.5),
                p_meas_b_w: Some(0.5),
                grant_valid: true,
                ..Default::default()
            });
        }
        // Advance 65 s at 3.0 W with fresh T2 updates until bal60 reaches 3.0 W, then clear and emit 1 unique 3.0 W window
        for _ in 0..70 {
            t += 1.0;
            utc_us += 1_000_000;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(20.0),
                t2_utc_us: Some(utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(1.5),
                p_meas_b_w: Some(1.5),
                grant_valid: true,
                ..Default::default()
            });
        }
        // Keep only first 1.0 W sample and add one fresh 3.0 W sample
        let idx = ((20.0 - TEMP_BIN_MIN_K) / TEMP_BIN_STEP_K).floor() as usize;
        // Re-verify: during the 9 repeated polls above, count increased by ONLY 1 (not 9)!
        eng.dyn_bins.fill(TempBin::default());
        utc_us += 1_000_000;
        for rep in 0..9 {
            t += 0.2;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(20.0),
                t2_age_s: (rep as f64) * 0.2,
                t2_utc_us: Some(utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(1.5),
                p_meas_b_w: Some(1.5),
                grant_valid: true,
                ..Default::default()
            });
        }
        assert_eq!(
            eng.dyn_bins[idx].count, 1,
            "9 repeated /latest polls with identical t2_utc_us must record only 1 bin sample, got {}",
            eng.dyn_bins[idx].count
        );

        // Now verify exact 1.0 W (held 9 polls) + 3.0 W (held 1 poll) via tick() -> 2.00 W (not 1.20 W)
        let mut e2 = CvtlEngine::new(eng.config().clone());
        e2.state = CvtlState::Running;
        e2.body = Some(e2.make_virtual_body(20.0));
        let mut u2 = 10_000_000_i64;
        let mut now = 0.0;
        for _ in 0..65 {
            now += 1.0;
            u2 += 1_000_000;
            e2.tick(&SensorFrame {
                now_s: now,
                t2_k: Some(20.0),
                t2_utc_us: Some(u2),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(0.5),
                p_meas_b_w: Some(0.5),
                grant_valid: true,
                ..Default::default()
            });
        }
        e2.dyn_bins.fill(TempBin::default());
        // 1 unique 1.0 W window held for 9 polls
        u2 += 1_000_000;
        for rep in 0..9 {
            now += 0.2;
            e2.tick(&SensorFrame {
                now_s: now,
                t2_k: Some(20.0),
                t2_age_s: (rep as f64) * 0.2,
                t2_utc_us: Some(u2),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(0.5),
                p_meas_b_w: Some(0.5),
                grant_valid: true,
                ..Default::default()
            });
        }
        // Settle 65 s at 3.0 W without polluting bins (e.g. while Armed), then enter Running for 1 unique poll
        e2.state = CvtlState::Armed;
        for _ in 0..65 {
            now += 1.0;
            u2 += 1_000_000;
            e2.tick(&SensorFrame {
                now_s: now,
                t2_k: Some(20.0),
                t2_utc_us: Some(u2),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(1.5),
                p_meas_b_w: Some(1.5),
                grant_valid: true,
                ..Default::default()
            });
        }
        e2.state = CvtlState::Running;
        now += 0.2;
        u2 += 1_000_000;
        e2.tick(&SensorFrame {
            now_s: now,
            t2_k: Some(20.0),
            t2_utc_us: Some(u2),
            tf_mid_k: Some(20.0),
            p_meas_a_w: Some(1.5),
            p_meas_b_w: Some(1.5),
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(e2.dyn_bins[idx].count, 2);
        let qc_mean = e2.dynamic_qc_at_t2(20.0).unwrap();
        assert!(
            (qc_mean - 2.0).abs() < 1e-9,
            "expected deduplicated mean 2.00 W (not hold-weighted 1.20 W), got {qc_mean}"
        );
    }

    #[test]
    fn r3_cold_confirm_requires_t1_proof_resets_t1_ring_on_gaps_and_needs_fresh_dwell_end() {
        // 1. require_t1_confirmation = true rejects completion when T1 is absent or drops mid-dwell
        let strict_cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.05,
            confirm_t1_slope_limit_k_per_min: 0.02,
            require_t1_confirmation: true,
            ..test_run_cfg()
        };
        let mut strict_eng = CvtlEngine::new(strict_cfg.clone());
        strict_eng.arm(strict_cfg.clone(), Some(22.0)).unwrap();
        let mut t = 0.0;
        for step in 0..160 {
            t += 1.0;
            let temp = (22.0 - 0.15 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.0 } else { 0.0 };
            strict_eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t1_k: None,
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if strict_eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(strict_eng.state(), CvtlState::ColdConfirm);
        for _ in 0..80 {
            t += 1.0;
            strict_eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: None,
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(
                strict_eng.state(),
                CvtlState::ColdConfirm,
                "require_t1_confirmation=true must NEVER complete without T1"
            );
        }

        // 2. T1 gap resets t1_ring OLS cleanly: recovering T1 at the end of dwell must wait for a fresh OLS window
        let mut gap_eng = CvtlEngine::new(strict_cfg.clone());
        gap_eng.arm(strict_cfg.clone(), Some(22.0)).unwrap();
        let mut gt = 0.0;
        let mut t2_utc = 1_000_000_i64;
        let mut t1_utc = 1_000_000_i64;
        for step in 0..160 {
            gt += 1.0;
            t2_utc += 1_000_000;
            t1_utc += 1_000_000;
            let temp = (22.0 - 0.15 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.0 } else { 0.0 };
            gap_eng.tick(&SensorFrame {
                now_s: gt,
                t2_k: Some(temp),
                t2_utc_us: Some(t2_utc),
                t1_k: Some(35.0),
                t1_utc_us: Some(t1_utc),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if gap_eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(gap_eng.state(), CvtlState::ColdConfirm);
        // Settle for 10 s (less than 15 s dwell), then drop T1 for 2 s -> t1_ring MUST clear!
        for _ in 0..10 {
            gt += 1.0;
            t2_utc += 1_000_000;
            t1_utc += 1_000_000;
            gap_eng.tick(&SensorFrame {
                now_s: gt,
                t2_k: Some(8.0),
                t2_utc_us: Some(t2_utc),
                t1_k: Some(35.0),
                t1_utc_us: Some(t1_utc),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
        }
        // Drop T1
        gt += 1.0;
        t2_utc += 1_000_000;
        gap_eng.tick(&SensorFrame {
            now_s: gt,
            t2_k: Some(8.0),
            t2_utc_us: Some(t2_utc),
            t1_k: None,
            tf_hot_k: Some(8.0),
            tf_mid_k: Some(8.0),
            tf_tail_k: Some(8.0),
            p_meas_a_w: Some(0.0),
            p_meas_b_w: Some(0.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(
            gap_eng.t1_ring.is_empty(),
            "T1 gap must clear t1_ring OLS history cleanly"
        );
        // Recover T1: for the next 44 s (< 45 s OLS span), dwell CANNOT start/complete!
        for k in 0..40 {
            gt += 1.0;
            t2_utc += 1_000_000;
            t1_utc += 1_000_000;
            gap_eng.tick(&SensorFrame {
                now_s: gt,
                t2_k: Some(8.0),
                t2_utc_us: Some(t2_utc),
                t1_k: Some(35.0),
                t1_utc_us: Some(t1_utc),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            assert_eq!(
                gap_eng.state(),
                CvtlState::ColdConfirm,
                "must wait for fresh >=45 s T1 OLS span after gap (step {k})"
            );
        }
        // Continue until OLS settles + 15 s dwell completes, pausing T2 timestamp at exact dwell boundary
        // to prove duplicate poll does NOT complete dwell until fresh T2 arrives!
        let mut saw_dup_hold = false;
        for _ in 0..40 {
            gt += 1.0;
            t1_utc += 1_000_000;
            let elapsed = gap_eng
                .confirm_stable_since_s
                .map(|s| gt - s)
                .unwrap_or(0.0);
            // Freeze t2_utc_us on the first tick where elapsed >= 15.0 s
            let use_dup = !saw_dup_hold && elapsed >= 15.0;
            if use_dup {
                saw_dup_hold = true;
            } else {
                t2_utc += 1_000_000;
            }
            gap_eng.tick(&SensorFrame {
                now_s: gt,
                t2_k: Some(8.0),
                t2_utc_us: Some(t2_utc),
                t1_k: Some(35.0),
                t1_utc_us: Some(t1_utc),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            if use_dup {
                assert_eq!(
                    gap_eng.state(),
                    CvtlState::ColdConfirm,
                    "duplicate poll at end of dwell must NOT transition to Done"
                );
            }
            if gap_eng.state() == CvtlState::Done {
                break;
            }
        }
        assert!(saw_dup_hold);
        assert_eq!(gap_eng.state(), CvtlState::Done);
        assert!(gap_eng.calibration_points()[0].t1_confirmed);
        // Dynamic descent ended at 8.0 K (so window-mean T2 did not bracket 8.0 K):
        // shelf T1 IS confirmed, while dynamic T1 coverage is missing -> status 1.0!
        assert_eq!(gap_eng.cal_t1_coverage_status(), Some(1.0));
    }

    #[test]
    fn r3_earlier_3k_t1_mismatch_not_masked_by_later_1k_shelf() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            body_heat_w: 3.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![2.0, 0.0],
            confirm_dwell_s: 10.0,
            confirm_slope_limit_k_per_min: 0.05,
            confirm_t1_slope_limit_k_per_min: 0.02,
            require_t1_confirmation: true,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();

        let mut t = 0.0;
        // Dynamic descent with T1 = 35.0 K down to 7.8 K
        for step in 0..220 {
            t += 1.0;
            let temp = (22.0 - 0.14 * (step as f64)).max(7.8);
            let p_sim = if temp > 7.85 { 3.0 } else { 2.0 };
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(temp),
                t1_k: Some(35.0),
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

        // Shelf 1 (2.0 W): T1 = 32.0 K -> ΔT1 = +3.0 K (> 2.0 K)
        for _ in 0..120 {
            t += 1.0;
            eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: Some(32.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(2.0 * 0.6667),
                p_meas_b_w: Some(2.0 * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            if eng.calibration_points().len() == 1 {
                break;
            }
        }
        assert_eq!(eng.calibration_points().len(), 1);

        // Shelf 2 (0.0 W): T1 = 34.0 K -> ΔT1 = +1.0 K (<= 2.0 K)
        let mut last_tel = None;
        for _ in 0..120 {
            t += 1.0;
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                t1_k: Some(34.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(0.0),
                p_meas_b_w: Some(0.0),
                grant_valid: true,
                ..Default::default()
            });
            last_tel = Some(tel);
            if eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::Done);
        assert_eq!(eng.calibration_points().len(), 2);
        let tel = last_tel.unwrap();
        assert!((tel.cal_t1_mismatch_k.unwrap() - 1.0).abs() < 1e-6);
        assert!(
            (tel.cal_t1_worst_mismatch_k.unwrap() - 3.0).abs() < 1e-6,
            "worst |ΔT1| (+3.0 K) must NOT be masked by later +1.0 K shelf: {:?}",
            tel.cal_t1_worst_mismatch_k
        );
        assert_eq!(tel.cal_t1_coverage_status, Some(0.0));
        assert!(tel.status_reason.contains("расхождение T1"));
    }

    #[test]
    fn r3_arm_validates_body_heat_envelope_and_44_22_vs_50_25_profiles() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());

        // 1. Legacy 44/22 Ohm (k_v=k_i=0.9 -> max 44.18 W): rejects body_heat_w > envelope and p_max_w > envelope
        let ok_44 = CvtlRunConfig {
            fixture_profile: Some(FixtureResistanceProfile::Legacy44_22),
            r_branch_a_ohm: 44.0,
            r_branch_b_ohm: 22.0,
            p_max_w: 44.0,
            body_heat_w: 44.0,
            ..Default::default()
        };
        assert!(eng.arm(ok_44, Some(20.0)).is_ok());

        let bad_body_hi = CvtlRunConfig {
            r_branch_a_ohm: 44.0,
            r_branch_b_ohm: 22.0,
            p_max_w: 22.0,
            body_heat_w: 45.0,
            ..Default::default()
        };
        assert!(eng.arm(bad_body_hi, Some(20.0)).is_err());

        let bad_pmax_44 = CvtlRunConfig {
            r_branch_a_ohm: 44.0,
            r_branch_b_ohm: 22.0,
            p_max_w: 45.0,
            ..Default::default()
        };
        assert!(eng.arm(bad_pmax_44, Some(20.0)).is_err());

        // 2. New 50/25 Ohm (2:1, k_v=k_i=0.9 -> max 38.88 W): accepts <= 38.88 W, rejects 39 W / 44 W / 48 W
        let ok_50 = CvtlRunConfig {
            fixture_profile: Some(FixtureResistanceProfile::New50_25),
            r_branch_a_ohm: 50.0,
            r_branch_b_ohm: 25.0,
            p_max_w: 38.88,
            body_heat_w: 38.88,
            ..Default::default()
        };
        assert!(eng.arm(ok_50, Some(20.0)).is_ok());

        for &too_high in &[39.0, 44.0, 48.0] {
            let bad_50 = CvtlRunConfig {
                fixture_profile: Some(FixtureResistanceProfile::New50_25),
                r_branch_a_ohm: 50.0,
                r_branch_b_ohm: 25.0,
                p_max_w: too_high,
                ..Default::default()
            };
            assert!(
                eng.arm(bad_50, Some(20.0)).is_err(),
                "50/25 Ohm with 0.9 margin must reject p_max_w={too_high} W"
            );
        }

        // Mandatory 0.9 margin rejects k_v = 1.0 or k_i = 1.0 (48.0 W raw corner is NEVER allowed)
        let bad_50_unmargined = CvtlRunConfig {
            fixture_profile: Some(FixtureResistanceProfile::New50_25),
            r_branch_a_ohm: 50.0,
            r_branch_b_ohm: 25.0,
            k_v: 1.0,
            k_i: 1.0,
            p_max_w: 48.0,
            ..Default::default()
        };
        assert!(eng.arm(bad_50_unmargined, Some(20.0)).is_err());
        let bad_50_kv_gt_09 = CvtlRunConfig {
            fixture_profile: Some(FixtureResistanceProfile::New50_25),
            r_branch_a_ohm: 50.0,
            r_branch_b_ohm: 25.0,
            k_v: 0.95,
            k_i: 0.9,
            p_max_w: 38.0,
            ..Default::default()
        };
        assert!(eng.arm(bad_50_kv_gt_09, Some(20.0)).is_err());

        // 3. Reject mismatched, series (37.5/37.5), swapped (22/44), or missing fixture_profile topologies
        for &(ra, rb, prof) in &[
            (44.0, 22.0, None),
            (50.0, 25.0, None),
            (37.5, 37.5, Some(FixtureResistanceProfile::New50_25)),
            (50.0, 22.0, Some(FixtureResistanceProfile::New50_25)),
            (22.0, 44.0, Some(FixtureResistanceProfile::Legacy44_22)),
            (50.0, 25.0, Some(FixtureResistanceProfile::Legacy44_22)),
            (44.0, 22.0, Some(FixtureResistanceProfile::New50_25)),
        ] {
            let bad_topo = CvtlRunConfig {
                fixture_profile: prof,
                r_branch_a_ohm: ra,
                r_branch_b_ohm: rb,
                ..Default::default()
            };
            assert!(
                eng.arm(bad_topo, Some(20.0)).is_err(),
                "must reject topology ({ra}/{rb}, {prof:?})"
            );
        }

        // 4. Reject invalid fixture_masses and cold_q_finish_w
        let mut bad_mass = CvtlRunConfig::default();
        bad_mass.fixture_masses.cu_mid_kg = 0.0;
        assert!(eng.arm(bad_mass, Some(20.0)).is_err());

        let bad_q_fin = CvtlRunConfig {
            cold_q_finish_w: -0.1,
            ..Default::default()
        };
        assert!(eng.arm(bad_q_fin, Some(20.0)).is_err());
    }

    #[test]
    fn r4_arm_rejects_bare_json_and_unmargined_50_25_and_preserves_armed_state_with_receipt() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());

        // 1. Bare {"command": "arm"} with no fixture_profile MUST fail closed
        let bare_cfg: CvtlRunConfig = serde_json::from_str(r#"{"command":"arm"}"#).unwrap();
        let err_bare = eng.arm(bare_cfg, Some(20.0)).unwrap_err();
        assert!(err_bare.contains("fixture_profile"));
        assert_eq!(eng.state(), CvtlState::Idle);
        assert!(!eng.arm_accepted());
        assert!(eng.effective_config_receipt().is_none());

        // 2. Valid 50/25 Ohm arm at 0.9 margin succeeds and populates full effective receipt
        let valid_50 = CvtlRunConfig {
            command: "arm".into(),
            arm_nonce: Some("nonce-50-ok".into()),
            grant_id: Some("grant-50-ok".into()),
            fixture_profile: Some(FixtureResistanceProfile::New50_25),
            r_branch_a_ohm: 50.0,
            r_branch_b_ohm: 25.0,
            k_v: 0.9,
            k_i: 0.9,
            p_max_w: 38.88,
            body_heat_w: 2.25,
            cold_q_finish_w: 5.6,
            cold_confirm_points_w: vec![5.2, 1.5, 0.0],
            require_t1_confirmation: true,
            ..Default::default()
        };
        eng.arm(valid_50, Some(20.0)).unwrap();
        assert_eq!(eng.state(), CvtlState::Armed);
        assert!(eng.arm_accepted());
        assert!(eng.last_arm_error().is_none());
        let receipt = eng.effective_config_receipt().unwrap().clone();
        assert_eq!(receipt.fixture_profile, FixtureResistanceProfile::New50_25);
        assert!((receipt.r_branch_a_ohm - 50.0).abs() < 1e-9);
        assert!((receipt.r_branch_b_ohm - 25.0).abs() < 1e-9);
        assert!((receipt.p_max_w - 38.88).abs() < 1e-9);
        assert!((receipt.body_heat_w - 2.25).abs() < 1e-9);
        assert!((receipt.cold_q_finish_w - 5.6).abs() < 1e-9);
        assert_eq!(receipt.cold_confirm_points_w, vec![5.2, 1.5, 0.0]);
        assert!(receipt.require_t1_confirmation);

        // 3. Rejected re-arm from Armed (k_v=1.0 / 48 W or missing profile) preserves prior Armed config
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
        let err_rearm = eng.arm(bad_rearm, Some(20.0)).unwrap_err();
        assert!(err_rearm.contains("0.9"));
        assert_eq!(eng.state(), CvtlState::Armed);
        assert_eq!(eng.effective_config_receipt(), Some(&receipt));
        assert_eq!(eng.last_arm_error(), Some(err_rearm.as_str()));
        assert!(eng.status_reason().contains("отказ Arm"));
    }

    #[test]
    fn r4_cold_confirm_strict_rejects_held_t1_freeze_158_to_169s_replay() {
        // Exact 01_plugin_verify.md §4 (line 48) replay:
        // T2 = Tf = max(22 - 0.15*(s - 1), 8) K, T1 = 35 K, P = 1 W until T2 <= 8.05 K, then 0 W.
        // Without T1 freeze, strict mode completes Done at s = 169 s.
        let strict_cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![0.0],
            confirm_dwell_s: 15.0,
            confirm_slope_limit_k_per_min: 0.05,
            confirm_t1_slope_limit_k_per_min: 0.02,
            require_t1_confirmation: true,
            ..test_run_cfg()
        };

        // Case A: freeze T1 UTC after 158 s while increasing t1_age_s honestly and advancing T2 to 180 s.
        // Strict mode MUST NOT reach Done with t1_confirmed=true at 169 s (or thereafter while frozen)!
        let mut frozen_eng = CvtlEngine::new(strict_cfg.clone());
        frozen_eng.arm(strict_cfg.clone(), Some(22.0)).unwrap();
        for s in 1..=180_i64 {
            let temp = (22.0 - 0.15 * ((s - 1) as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.0 } else { 0.0 };
            let (t1_utc_s, t1_age_s) = if s <= 158 {
                (s, 0.0)
            } else {
                (158, (s - 158) as f64)
            };
            frozen_eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(temp),
                t2_age_s: 0.0,
                t2_utc_us: Some(s * 1_000_000),
                t1_k: Some(35.0),
                t1_age_s,
                t1_utc_us: Some(t1_utc_s * 1_000_000),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                p_meas_a_utc_us: Some(s * 1_000_000),
                p_meas_b_utc_us: Some(s * 1_000_000),
                grant_valid: true,
                ..Default::default()
            });
            if s >= 154 {
                assert_ne!(
                    frozen_eng.state(),
                    CvtlState::Done,
                    "held/frozen T1 after 158 s must NEVER allow strict Done at s={s}"
                );
            }
        }
        assert_eq!(frozen_eng.state(), CvtlState::ColdConfirm);
        assert!(frozen_eng.calibration_points().is_empty());

        // Case B: paired recovery test — fresh T1 resumes at s = 169 s -> waits for fresh 45 s OLS + 15 s dwell -> Done at s = 229 s!
        let mut rec_eng = CvtlEngine::new(strict_cfg.clone());
        rec_eng.arm(strict_cfg, Some(22.0)).unwrap();
        let mut done_at = None;
        for s in 1..=240_i64 {
            let temp = (22.0 - 0.15 * ((s - 1) as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.0 } else { 0.0 };
            let (t1_utc_s, t1_age_s) = if s <= 158 || s >= 169 {
                (s, 0.0)
            } else {
                (158, (s - 158) as f64)
            };
            rec_eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(temp),
                t2_age_s: 0.0,
                t2_utc_us: Some(s * 1_000_000),
                t1_k: Some(35.0),
                t1_age_s,
                t1_utc_us: Some(t1_utc_s * 1_000_000),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                p_meas_a_utc_us: Some(s * 1_000_000),
                p_meas_b_utc_us: Some(s * 1_000_000),
                grant_valid: true,
                ..Default::default()
            });
            if rec_eng.state() == CvtlState::Done {
                done_at = Some(s);
                break;
            }
        }
        assert_eq!(done_at, Some(229));
        assert!(rec_eng.calibration_points()[0].t1_confirmed);
    }

    #[test]
    fn r4_power_step_0_to_3w_at_1_9s_exact_at_5hz_and_invalidated_at_2s_cadence() {
        // Exact 01_plugin_verify.md §2 replay:
        // 1. 0 -> 3 W step at t = 1.9 s (p_utc = 2_900_000 at i=10, age=0.1 s), 0.2 s polling, T2 every 2 s:
        //    must integrate EXACTLY 174.3 J (0 mW error, never 174.6 J!).
        let mut cfg = test_run_cfg();
        cfg.cold_confirm_points_w.clear();
        let mut fast_eng = CvtlEngine::new(cfg.clone());
        fast_eng.arm(cfg.clone(), Some(20.0)).unwrap();

        let mut fast_qc = None;
        for i in 0..=300_i64 {
            let now_s = (i as f64) / 5.0;
            let slot = 10_i64;
            let t2_utc_us = 1_000_000 + (i / slot) * slot * 200_000;
            let t2_age_s = ((i % slot) as f64) / 5.0;
            let (p_branch, p_utc_us, p_age_s) = if i < 10 {
                (0.0, 1_000_000 + i * 200_000, 0.0)
            } else if i == 10 {
                (1.5, 2_900_000, 0.1)
            } else {
                (1.5, 1_000_000 + i * 200_000, 0.0)
            };
            let (_, tel) = fast_eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_age_s,
                t2_utc_us: Some(t2_utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(p_branch),
                p_meas_a_age_s: p_age_s,
                p_meas_a_utc_us: Some(p_utc_us),
                p_meas_b_w: Some(p_branch),
                p_meas_b_age_s: p_age_s,
                p_meas_b_utc_us: Some(p_utc_us),
                grant_valid: true,
                ..Default::default()
            });
            fast_qc = tel.qc_minus_b_60s_w;
        }
        let total_fast_j = fast_eng.e_a_cum_j + fast_eng.e_b_cum_j;
        assert!(
            (total_fast_j - 174.3).abs() < 1e-9,
            "0->3 W step at 1.9 s with 5 Hz polling must integrate exact 174.3 J, got {total_fast_j}"
        );
        // With 3 s edge averaging on both H and E over [0, 60] sampled at 2 s T2 intervals
        // and E aligned to frame.now_s:
        // start edge [0, 2] has e=(0.0, 0.30) -> mean_e=0.15 at mean_t=1.0;
        // end edge [58, 60] has e=(168.3, 174.3) -> mean_e=171.3 at mean_t=59.0.
        let expected_edge_qc = (171.3 - 0.15) / (59.0 - 1.0);
        let actual_fast_qc = fast_qc.expect("5 Hz power polling must produce valid 60 s balance");
        assert!(
            (actual_fast_qc - expected_edge_qc).abs() < 1e-9,
            "expected edge-averaged qc={expected_edge_qc}, got {actual_fast_qc}"
        );

        // 2. Same 0 -> 3 W step with 2 s polling (i = 0, 10, 20, ..., 300):
        //    power cadence violates resolution threshold (> 1.05 s) -> explicit None (NEVER +95 mW / 180.0 J!).
        let mut slow_eng = CvtlEngine::new(cfg.clone());
        slow_eng.arm(cfg.clone(), Some(20.0)).unwrap();
        for step in 0..=30_i64 {
            let i = step * 10;
            let now_s = (i as f64) / 5.0;
            let t2_utc_us = 1_000_000 + i * 200_000;
            let (p_branch, p_utc_us, p_age_s) = if i < 10 {
                (0.0, 1_000_000 + i * 200_000, 0.0)
            } else if i == 10 {
                (1.5, 2_900_000, 0.1)
            } else {
                (1.5, 1_000_000 + i * 200_000, 0.0)
            };
            let (_, tel) = slow_eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_age_s: 0.0,
                t2_utc_us: Some(t2_utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(p_branch),
                p_meas_a_age_s: p_age_s,
                p_meas_a_utc_us: Some(p_utc_us),
                p_meas_b_w: Some(p_branch),
                p_meas_b_age_s: p_age_s,
                p_meas_b_utc_us: Some(p_utc_us),
                grant_valid: true,
                ..Default::default()
            });
            assert!(
                tel.qc_minus_b_60s_w.is_none(),
                "2 s power polling at step={step} must return None (Missing), got {:?}",
                tel.qc_minus_b_60s_w
            );
        }

        // 3. Preserve exact 2.4 J pulse on slot=1 and slot=5 WITH explicit A/B UTC timestamps
        for &slot in &[1_i64, 5_i64] {
            let mut pulse_eng = CvtlEngine::new(cfg.clone());
            pulse_eng.arm(cfg.clone(), Some(20.0)).unwrap();
            let mut last_qc = None;
            for i in 0..=300_i64 {
                let p_branch = if (101..104).contains(&i) { 2.0 } else { 0.0 };
                let t2_utc_us = 1_000_000 + (i / slot) * slot * 200_000;
                let t2_age_s = ((i % slot) as f64) / 5.0;
                let p_utc_us = 1_000_000 + i * 200_000;
                let (_, tel) = pulse_eng.tick(&SensorFrame {
                    now_s: (i as f64) / 5.0,
                    t2_k: Some(20.0),
                    t2_age_s,
                    t2_utc_us: Some(t2_utc_us),
                    tf_mid_k: Some(20.0),
                    p_meas_a_w: Some(p_branch),
                    p_meas_a_utc_us: Some(p_utc_us),
                    p_meas_b_w: Some(p_branch),
                    p_meas_b_utc_us: Some(p_utc_us),
                    grant_valid: true,
                    ..Default::default()
                });
                last_qc = tel.qc_minus_b_60s_w;
            }
            let span = if slot == 1 { 57.2 } else { 58.0 };
            let total_pulse_j = pulse_eng.e_a_cum_j + pulse_eng.e_b_cum_j;
            assert!(
                (total_pulse_j - 2.4).abs() < 1e-9,
                "slot={slot} with explicit UTCs must integrate exact 2.4 J, got {total_pulse_j}"
            );
            let e_pulse = span * last_qc.unwrap();
            assert!(
                (e_pulse - 2.4).abs() < 1e-9,
                "slot={slot} with explicit UTCs must yield exact 2.4 J over {span} s span, got {e_pulse}"
            );
        }

        // 4. Mismatched A/B UTC skew (> 1.0 s) and T2 UTC rollback invalidate balance window
        let mut skew_eng = CvtlEngine::new(cfg.clone());
        skew_eng.arm(cfg, Some(20.0)).unwrap();
        for s in 0..=70_i64 {
            let skew_us = if s == 70 { 2_000_000 } else { 0 };
            let (_, tel) = skew_eng.tick(&SensorFrame {
                now_s: s as f64,
                t2_k: Some(20.0),
                t2_utc_us: Some(1_000_000 + s * 1_000_000),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(1.5),
                p_meas_a_utc_us: Some(1_000_000 + s * 1_000_000),
                p_meas_b_w: Some(1.5),
                p_meas_b_utc_us: Some(1_000_000 + s * 1_000_000 - skew_us),
                grant_valid: true,
                ..Default::default()
            });
            if s == 69 {
                assert!((tel.qc_minus_b_60s_w.unwrap() - 3.0).abs() < 1e-9);
            }
            if s == 70 {
                assert!(
                    tel.qc_minus_b_60s_w.is_none(),
                    "mismatched A/B UTC epoch (2 s skew) must invalidate balance window"
                );
            }
        }
    }

    #[test]
    fn r4_tracks_ordered_completed_and_skipped_shelves_separately() {
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 5.0,
            cold_confirm_points_w: vec![5.2, 1.5, 0.0],
            confirm_dwell_s: 10.0,
            confirm_slope_limit_k_per_min: 0.05,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(22.0)).unwrap();
        let mut last_tel = None;
        for step in 1..=250_i64 {
            let temp = (22.0 - 0.15 * ((step - 1) as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 1.0 } else { 0.0 };
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: step as f64,
                t2_k: Some(temp),
                t1_k: Some(35.0),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(p_sim * 0.6667),
                p_meas_b_w: Some(p_sim * 0.3333),
                grant_valid: true,
                ..Default::default()
            });
            last_tel = Some(tel);
            if eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::Done);
        let tel = last_tel.unwrap();
        assert_eq!(tel.cal_shelves_ordered, Some(3.0));
        assert_eq!(tel.cal_shelves_completed, Some(1.0));
        assert_eq!(tel.cal_shelves_skipped, Some(2.0));
        assert_eq!(eng.skipped_shelves_w(), &[5.2, 1.5]);
        assert!(tel.status_reason.contains("пройдено 1 из 3 полок"));
    }

    fn tel_dummy_a(p: f64) -> f64 {
        p * (44.0 / 66.0)
    }
    fn tel_dummy_b(p: f64) -> f64 {
        p * (22.0 / 66.0)
    }

    #[test]
    fn window_balance_edge_step_59s_stored_in_fixture_returns_zero_qc() {
        // Exact Codex Finding 1 counterexample:
        // Fresh 5 Hz samples over 0..=60 s, 3 W step at 59 s whose energy is 100% stored
        // in the fixture (ΔH = 3 J, zero outgoing heat) must give qc_minus_b_60s_w == 0.0 W.
        let mut cfg = test_run_cfg();
        cfg.cold_confirm_points_w.clear();
        let masses = cfg.fixture_masses;
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(20.0)).unwrap();

        let h0_j = masses.enthalpy_j(Some(20.0), 20.0, Some(20.0));
        let solve_tf_for_enthalpy = |target_h_j: f64| -> f64 {
            let mut lo = 15.0_f64;
            let mut hi = 30.0_f64;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if masses.enthalpy_j(Some(mid), mid, Some(mid)) < target_h_j {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };

        let mut last_tel = None;
        for i in 0..=300_i64 {
            let now_s = (i as f64) / 5.0;
            let utc_us = 1_000_000 + i * 200_000;
            let p_tot = if now_s >= 59.0 - 1e-9 { 3.0 } else { 0.0 };
            let e_stored_j = 3.0 * (now_s - 59.0).max(0.0);
            let tf_k = solve_tf_for_enthalpy(h0_j + e_stored_j);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_utc_us: Some(utc_us),
                tf_hot_k: Some(tf_k),
                tf_mid_k: Some(tf_k),
                tf_tail_k: Some(tf_k),
                p_meas_a_w: Some(tel_dummy_a(p_tot)),
                p_meas_a_utc_us: Some(utc_us),
                p_meas_b_w: Some(tel_dummy_b(p_tot)),
                p_meas_b_utc_us: Some(utc_us),
                grant_valid: true,
                ..Default::default()
            });
            last_tel = Some(tel);
        }

        let tel = last_tel.unwrap();
        let dh_dt = tel.dh_dt_60s_w.expect("60 s dH/dt must be present");
        let qc = tel
            .qc_minus_b_60s_w
            .expect("60 s qc_minus_b must be present");
        assert!(
            (dh_dt - 0.6 / 57.2).abs() < 1e-9,
            "expected edge-averaged dH/dt = 0.6/57.2 W during 59 s step, got {dh_dt}"
        );
        assert!(
            qc.abs() < 1e-9,
            "100% fixture-stored 3 W step at 59 s must yield qc_minus_b == 0.0 W, got {qc}"
        );
    }

    #[test]
    fn cold_confirm_shelf_power_averages_5hz_ripple_independently_of_2s_t2() {
        // Exact Codex Finding 2 counterexample:
        // Fresh 5 Hz power measurements `5.2 + 0.1*cos(2πt)` W with unique T2 conversions every 2 s
        // and constant fixture temperatures must average to p_shelf_w = 5.200 ± 1e-3 W (NOT 5.3 W!).
        let make_cfg = || CvtlRunConfig {
            body_mass_kg: 0.5,
            body_heat_w: 6.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 7.0,
            cold_confirm_points_w: vec![5.2],
            confirm_dwell_s: 40.0,
            confirm_slope_limit_k_per_min: 0.05,
            confirm_t1_slope_limit_k_per_min: 0.02,
            confirm_dh_dt_limit_w: 0.02,
            require_t1_confirmation: true,
            ..test_run_cfg()
        };

        let run_replay = |ripple_fn: fn(f64) -> f64, max_steps: i64| -> CvtlEngine {
            let cfg = make_cfg();
            let mut eng = CvtlEngine::new(cfg.clone());
            eng.arm(cfg, Some(22.0)).unwrap();

            // Cool down at 1 Hz into ColdConfirm with steady T2=8.0 K, T1=35.0 K
            let mut t_s = 0.0_f64;
            for step in 0..200_i64 {
                t_s = step as f64;
                let utc_us = 1_000_000 + step * 1_000_000;
                let temp = (22.0 - 0.15 * t_s).max(8.0);
                let p_sim = if temp > 8.05 { 6.5 } else { 5.2 };
                eng.tick(&SensorFrame {
                    now_s: t_s,
                    t2_k: Some(temp),
                    t2_utc_us: Some(utc_us),
                    t1_k: Some(35.0),
                    t1_utc_us: Some(utc_us),
                    tf_hot_k: Some(temp),
                    tf_mid_k: Some(temp),
                    tf_tail_k: Some(temp),
                    p_meas_a_w: Some(tel_dummy_a(p_sim)),
                    p_meas_a_utc_us: Some(utc_us),
                    p_meas_b_w: Some(tel_dummy_b(p_sim)),
                    p_meas_b_utc_us: Some(utc_us),
                    grant_valid: true,
                    ..Default::default()
                });
                if eng.state() == CvtlState::ColdConfirm {
                    break;
                }
            }
            assert_eq!(eng.state(), CvtlState::ColdConfirm);

            // Replay at 5 Hz power (0.2 s) and 0.5 Hz unique T2 conversions (every 2.0 s).
            let t_base = t_s;
            let slot = 10_i64;
            for k in 1..=max_steps {
                let now_s = t_base + (k as f64) * 0.2;
                let p_utc_us = 1_000_000 + (now_s * 1_000_000.0).round() as i64;
                let t2_slot = (k / slot) * slot;
                let t2_s = t_base + (t2_slot as f64) * 0.2;
                let t2_utc_us = 1_000_000 + (t2_s * 1_000_000.0).round() as i64;
                let t2_age_s = ((k % slot) as f64) * 0.2;
                let p_tot = 5.2 + ripple_fn(now_s);
                eng.tick(&SensorFrame {
                    now_s,
                    t2_k: Some(8.0),
                    t2_age_s,
                    t2_utc_us: Some(t2_utc_us),
                    t1_k: Some(35.0),
                    t1_utc_us: Some(p_utc_us),
                    tf_hot_k: Some(8.0),
                    tf_mid_k: Some(8.0),
                    tf_tail_k: Some(8.0),
                    p_meas_a_w: Some(tel_dummy_a(p_tot)),
                    p_meas_a_utc_us: Some(p_utc_us),
                    p_meas_b_w: Some(tel_dummy_b(p_tot)),
                    p_meas_b_utc_us: Some(p_utc_us),
                    grant_valid: true,
                    ..Default::default()
                });
                if eng.state() == CvtlState::Done {
                    break;
                }
            }
            eng
        };

        // Case A: 5.2 + 0.1*cos(2πt) W -> T2-aligned sampling would read 5.300 W; continuous power
        // accumulation must yield 5.200 ± 1e-3 W.
        let eng = run_replay(|t| 0.1 * (2.0 * std::f64::consts::PI * t).cos(), 400);
        assert_eq!(eng.state(), CvtlState::Done);
        assert_eq!(eng.calibration_points().len(), 1);
        let p_shelf_w = eng.calibration_points()[0].p_shelf_w;
        assert!(
            (p_shelf_w - 5.2).abs() < 1e-3,
            "5 Hz power 5.2 + 0.1*cos(2πt) with 2 s T2 must yield p_shelf_w = 5.200 ± 1e-3 W, got {p_shelf_w}"
        );

        // Case B: 5.2 + 0.35*sin(2πt) W -> zero at every 2 s T2 tick, but >5% tolerance (0.26 W) at
        // intervening 5 Hz power samples -> meas_settled must catch it and never complete shelf!
        let unaligned_eng = run_replay(|t| 0.35 * (2.0 * std::f64::consts::PI * t).sin(), 250);
        assert_eq!(
            unaligned_eng.state(),
            CvtlState::ColdConfirm,
            "5 Hz power oscillation exceeding 5% between 2 s T2 arrivals must prevent premature shelf completion"
        );
        assert!(unaligned_eng.calibration_points().is_empty());
    }

    #[test]
    fn power_1hz_with_200ms_polling_and_delivery_jitter_keeps_balance_and_completes_shelf() {
        // Exact Codex P2 scenario:
        // 1 Hz power conversions (t_conv = 0 s, 1 s, 2 s, ...) polled at 200 ms with ordinary
        // 0.2 s delivery jitter: t_conv = 0 s arrives at 0.0 s (age 0.0 s), t_conv = 1 s arrives
        // at 1.2 s (age 0.2 s), and subsequent 1 Hz conversions keep 0.2 s jitter.
        // Source cadence is continuous (dt = 1.0 s <= 1.05 s), so balance windows must stay valid
        // and ColdConfirm must complete cleanly; only a genuine stall (dt == 0 for > 1.05 s) fails closed.
        let cfg = CvtlRunConfig {
            body_mass_kg: 0.5,
            body_heat_w: 6.0,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            cold_entry_k: 12.0,
            cold_q_finish_w: 7.0,
            cold_confirm_points_w: vec![5.2],
            confirm_dwell_s: 20.0,
            confirm_slope_limit_k_per_min: 0.05,
            confirm_t1_slope_limit_k_per_min: 0.02,
            confirm_dh_dt_limit_w: 0.02,
            require_t1_confirmation: true,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg.clone(), Some(22.0)).unwrap();

        // Cooldown at 1 Hz into ColdConfirm with steady T2 = 8.0 K, T1 = 35.0 K
        let mut t_s = 0.0_f64;
        let mut last_utc_s = 0_i64;
        for step in 0..200_i64 {
            t_s = step as f64;
            last_utc_s = 1 + step;
            let utc_us = last_utc_s * 1_000_000;
            let temp = (22.0 - 0.15 * t_s).max(8.0);
            let p_sim = if temp > 8.05 { 6.5 } else { 5.2 };
            eng.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(temp),
                t2_utc_us: Some(utc_us),
                t1_k: Some(35.0),
                t1_utc_us: Some(utc_us),
                tf_hot_k: Some(temp),
                tf_mid_k: Some(temp),
                tf_tail_k: Some(temp),
                p_meas_a_w: Some(tel_dummy_a(p_sim)),
                p_meas_a_utc_us: Some(utc_us),
                p_meas_b_w: Some(tel_dummy_b(p_sim)),
                p_meas_b_utc_us: Some(utc_us),
                grant_valid: true,
                ..Default::default()
            });
            if eng.state() == CvtlState::ColdConfirm {
                break;
            }
        }
        assert_eq!(eng.state(), CvtlState::ColdConfirm);

        // Now switch to 200 ms polling (k = 1..=300) with 1 Hz power conversions delivered with jitter:
        // conv_offset_s = 0 was observed at t_s (age 0.0 s), conv_offset_s >= 1 arrives at conv_offset_s + 0.2 s
        // (so t_conv=1 arrives at 1.2 s with age=0.2 s, t_conv=2 arrives at 2.2 s with age=0.2 s, etc.).
        let t_base = t_s;
        let mut bal_valid_count = 0_usize;
        for k in 1..=300_i64 {
            let now_s = t_base + (k as f64) * 0.2;
            let elapsed_ticks = k; // 5 ticks = 1.0 s
                                   // Latest published 1 Hz conversion with 1-tick (0.2 s) delivery delay for >= 1 s:
            let p_conv_offset_s = if elapsed_ticks < 6 {
                0_i64
            } else {
                (elapsed_ticks - 1) / 5
            };
            let p_utc_us = (last_utc_s + p_conv_offset_s) * 1_000_000;
            let p_age_s = now_s - (t_base + p_conv_offset_s as f64);
            let t2_utc_us = (last_utc_s + (elapsed_ticks / 5)) * 1_000_000;
            let t2_age_s = ((elapsed_ticks % 5) as f64) * 0.2;
            let (_, tel) = eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(8.0),
                t2_age_s,
                t2_utc_us: Some(t2_utc_us),
                t1_k: Some(35.0),
                t1_utc_us: Some(t2_utc_us),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(tel_dummy_a(5.2)),
                p_meas_a_age_s: p_age_s,
                p_meas_a_utc_us: Some(p_utc_us),
                p_meas_b_w: Some(tel_dummy_b(5.2)),
                p_meas_b_age_s: p_age_s,
                p_meas_b_utc_us: Some(p_utc_us),
                grant_valid: true,
                ..Default::default()
            });
            assert!(
                tel.qc_minus_b_60s_w.is_some(),
                "1 Hz power with 0.2 s jitter at k={k} (now={now_s:.1}, age={p_age_s:.1}) must NOT drop balance window"
            );
            bal_valid_count += 1;
            if eng.state() == CvtlState::Done {
                break;
            }
        }
        assert!(bal_valid_count >= 100);
        assert_eq!(
            eng.state(),
            CvtlState::Done,
            "1 Hz power with 0.2 s delivery jitter must complete ColdConfirm cleanly"
        );
        assert_eq!(eng.calibration_points().len(), 1);
        assert!((eng.calibration_points()[0].p_shelf_w - 5.2).abs() < 1e-6);

        // Negative control: genuine stall (power UTC stays frozen for > 1.05 s) MUST fail closed!
        let mut stall_cfg = cfg;
        stall_cfg.cold_confirm_points_w.clear();
        let mut stall_eng = CvtlEngine::new(stall_cfg.clone());
        stall_eng.arm(stall_cfg, Some(20.0)).unwrap();
        for k in 0..=305_i64 {
            let now_s = (k as f64) * 0.2;
            let utc_us = 1_000_000 + (k / 5) * 1_000_000;
            stall_eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_utc_us: Some(utc_us),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(tel_dummy_a(3.0)),
                p_meas_a_utc_us: Some(utc_us),
                p_meas_b_w: Some(tel_dummy_b(3.0)),
                p_meas_b_utc_us: Some(utc_us),
                grant_valid: true,
                ..Default::default()
            });
        }
        // Freeze p_meas_a_utc_us at the last conversion while advancing now_s past 1.05 s
        let frozen_p_utc = 1_000_000 + 61 * 1_000_000;
        let mut stalled_qc = Some(0.0);
        for extra in 1..=7_i64 {
            let now_s = 61.0 + (extra as f64) * 0.2;
            let t2_utc = 1_000_000 + (61 + extra / 5) * 1_000_000;
            let (_, tel) = stall_eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_utc_us: Some(t2_utc),
                tf_mid_k: Some(20.0),
                p_meas_a_w: Some(tel_dummy_a(3.0)),
                p_meas_a_age_s: 0.0,
                p_meas_a_utc_us: Some(frozen_p_utc),
                p_meas_b_w: Some(tel_dummy_b(3.0)),
                p_meas_b_age_s: 0.0,
                p_meas_b_utc_us: Some(t2_utc),
                grant_valid: true,
                ..Default::default()
            });
            stalled_qc = tel.qc_minus_b_60s_w;
        }
        assert!(
            stalled_qc.is_none(),
            "frozen power UTC for 1.4 s (> 1.05 s) must fail closed to None, got {stalled_qc:?}"
        );
    }

    #[test]
    fn window_balance_5hz_temp_1hz_power_58_to_59s_pulse_stored_in_fixture_returns_zero_qc() {
        // Exact Codex P2 counterexample:
        // 5 Hz temperatures/fixture (0..60 s), valid 1 Hz A/B power, and a 3 W pulse over 58..59 s
        // entirely stored in the fixture (ΔH = 3 J, zero outgoing heat) must give
        // qc_minus_b_60s_w == 0.0 W (NOT -6.993 mW!).
        let mut cfg = test_run_cfg();
        cfg.cold_confirm_points_w.clear();
        let masses = cfg.fixture_masses;
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(20.0)).unwrap();

        let h0_j = masses.enthalpy_j(Some(20.0), 20.0, Some(20.0));
        let solve_tf_for_enthalpy = |target_h_j: f64| -> f64 {
            let mut lo = 15.0_f64;
            let mut hi = 30.0_f64;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if masses.enthalpy_j(Some(mid), mid, Some(mid)) < target_h_j {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };

        let mut last_tel = None;
        for i in 0..=300_i64 {
            let now_s = (i as f64) / 5.0;
            let t2_utc_us = 1_000_000 + i * 200_000;
            let p_conv_s = i / 5;
            let p_utc_us = 1_000_000 + p_conv_s * 1_000_000;
            let p_age_s = ((i % 5) as f64) * 0.2;
            let p_tot = if p_conv_s == 58 { 3.0 } else { 0.0 };
            let e_stored_j = 3.0 * (now_s.clamp(58.0, 59.0) - 58.0);
            let tf_k = solve_tf_for_enthalpy(h0_j + e_stored_j);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_utc_us: Some(t2_utc_us),
                tf_hot_k: Some(tf_k),
                tf_mid_k: Some(tf_k),
                tf_tail_k: Some(tf_k),
                p_meas_a_w: Some(tel_dummy_a(p_tot)),
                p_meas_a_age_s: p_age_s,
                p_meas_a_utc_us: Some(p_utc_us),
                p_meas_b_w: Some(tel_dummy_b(p_tot)),
                p_meas_b_age_s: p_age_s,
                p_meas_b_utc_us: Some(p_utc_us),
                grant_valid: true,
                ..Default::default()
            });
            last_tel = Some(tel);
        }

        let tel = last_tel.unwrap();
        let dh_dt = tel.dh_dt_60s_w.expect("60 s dH/dt must be present");
        let qc = tel
            .qc_minus_b_60s_w
            .expect("60 s qc_minus_b must be present");
        assert!(
            (dh_dt - 1.6 / 57.2).abs() < 1e-9,
            "expected edge-averaged dH/dt = 1.6/57.2 W for 58..59 s pulse, got {dh_dt}"
        );
        assert!(
            qc.abs() < 1e-9,
            "5 Hz temp + 1 Hz power 58..59 s pulse stored in fixture must yield qc_minus_b == 0.0 W, got {qc}"
        );
    }

    #[test]
    fn window_balance_5hz_temp_delayed_400ms_power_59s_step_returns_zero_qc() {
        // Exact Codex P2 counterexample:
        // 5 Hz temperatures/fixture (0..60 s), 5 Hz A/B power delivered 400 ms late (age=0.4 s),
        // and a 3 W step at t_conv = 59.0 s stored 100% in H_C1 must give qc_minus_b_60s_w == 0.0 W
        // (NEVER -0.6993 mW from unrevised predicted energies!).
        let mut cfg = test_run_cfg();
        cfg.cold_confirm_points_w.clear();
        let masses = cfg.fixture_masses;
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg, Some(20.0)).unwrap();

        let h0_j = masses.enthalpy_j(Some(20.0), 20.0, Some(20.0));
        let solve_tf_for_enthalpy = |target_h_j: f64| -> f64 {
            let mut lo = 15.0_f64;
            let mut hi = 30.0_f64;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if masses.enthalpy_j(Some(mid), mid, Some(mid)) < target_h_j {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };

        let mut qc_at_60 = None;
        let mut qc_at_60_4 = None;
        for i in 0..=302_i64 {
            let now_s = (i as f64) / 5.0;
            let t2_utc_us = 1_000_000 + i * 200_000;
            let p_conv_s = ((i - 2) as f64) / 5.0;
            let p_utc_us = 1_000_000 + (i - 2) * 200_000;
            let p_tot = if p_conv_s >= 59.0 - 1e-9 { 3.0 } else { 0.0 };
            let e_stored_j = 3.0 * (now_s - 59.0).max(0.0);
            let tf_k = solve_tf_for_enthalpy(h0_j + e_stored_j);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s,
                t2_k: Some(20.0),
                t2_utc_us: Some(t2_utc_us),
                tf_hot_k: Some(tf_k),
                tf_mid_k: Some(tf_k),
                tf_tail_k: Some(tf_k),
                p_meas_a_w: Some(tel_dummy_a(p_tot)),
                p_meas_a_age_s: 0.4,
                p_meas_a_utc_us: Some(p_utc_us),
                p_meas_b_w: Some(tel_dummy_b(p_tot)),
                p_meas_b_age_s: 0.4,
                p_meas_b_utc_us: Some(p_utc_us),
                grant_valid: true,
                ..Default::default()
            });
            if i == 300 {
                qc_at_60 = tel.qc_minus_b_60s_w;
            }
            if i == 302 {
                qc_at_60_4 = tel.qc_minus_b_60s_w;
            }
        }

        let qc60 = qc_at_60.expect("60 s qc_minus_b must be present at t=60.0 s");
        let qc60_4 = qc_at_60_4.expect("60 s qc_minus_b must be present at t=60.4 s");
        assert!(
            qc60.abs() < 1e-9,
            "5 Hz temp + 400 ms delayed 5 Hz power 59 s step stored in fixture must yield qc==0 at 60 s, got {qc60}"
        );
        assert!(
            qc60_4.abs() < 1e-9,
            "5 Hz temp + 400 ms delayed 5 Hz power 59 s step stored in fixture must yield qc==0 at 60.4 s, got {qc60_4}"
        );
    }

    #[test]
    fn late_start_below_engage_clamps_body_temp_for_soft_start() {
        // Armed at 40 K with t_engage_k = 35 K, but T2 already reaches 8 K by the time the 60 s OLS
        // window fills (45 s). VirtualBody must start softly at <= 8 K + trigger_drop_k (NOT 36 K),
        // preventing a 28 K thermal jump and upward reversal.
        let cfg = CvtlRunConfig {
            body_mass_kg: 1.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 35.0,
            trigger_drop_k: 1.0,
            trigger_slope_k_per_min: 0.15,
            p_max_w: 22.0,
            slew_up_w_per_s: 50.0, // high slew so any 36 K -> 8 K jump would immediately show in q_bridge
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg.clone(), Some(40.0)).unwrap();
        assert_eq!(eng.state(), CvtlState::Armed);

        let mut triggered_tel = None;
        for step in 0..=45 {
            let t_s = step as f64;
            let t2_k = 40.0 - 32.0 * (t_s / 45.0);
            let (_, tel) = eng.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(t2_k),
                tf_mid_k: Some(t2_k),
                grant_valid: true,
                ..Default::default()
            });
            if step < 45 {
                assert_eq!(eng.state(), CvtlState::Armed);
            } else {
                triggered_tel = Some(tel);
            }
        }

        assert_eq!(eng.state(), CvtlState::Running);
        let body_t = eng
            .body
            .as_ref()
            .expect("VirtualBody must be initialized on Armed -> Running")
            .temperature_k();
        assert!(
            body_t >= 8.0 - 1e-6 && body_t <= 8.0 + cfg.trigger_drop_k + 1e-6,
            "late start at T2=8 K must clamp T_body to [8, 9] K, got {body_t} K"
        );
        assert_eq!(triggered_tel.unwrap().t_body_k, Some(body_t));

        // First Running tick at T2 = 8.0 K: q_bridge must stay soft (<= G * trigger_drop_k = 2 W),
        // never slamming to p_max_w = 22 W from a 36 K start.
        let (act, run_tel) = eng.tick(&SensorFrame {
            now_s: 46.0,
            t2_k: Some(8.0),
            tf_mid_k: Some(8.0),
            grant_valid: true,
            ..Default::default()
        });
        assert!(
            matches!(act, CvtlAction::DriveAb { .. }),
            "expected DriveAb on first Running tick, got {act:?}"
        );
        assert!(
            run_tel.q_bridge_w > 0.0 && run_tel.q_bridge_w <= 2.0 * cfg.trigger_drop_k + 1e-6,
            "initial q_bridge on late start must be soft (<= 2.0 W), got {} W",
            run_tel.q_bridge_w
        );
    }

    #[test]
    fn zero_t_engage_starts_immediately_from_room_temperature() {
        // With t_engage_k = 0.0, cooling 300 -> 298.5 K must engage Running immediately at room
        // temperature without waiting for 35 K, with start_body_t clamped to <= tp + trigger_drop_k.
        let cfg = CvtlRunConfig {
            body_mass_kg: 1.5,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            t_engage_k: 0.0,
            trigger_drop_k: 1.0,
            trigger_slope_k_per_min: 0.15,
            p_max_w: 22.0,
            ..test_run_cfg()
        };
        let mut eng = CvtlEngine::new(cfg.clone());
        eng.arm(cfg.clone(), Some(300.0)).unwrap();
        assert_eq!(eng.state(), CvtlState::Armed);

        for step in 0..=45 {
            let t_s = step as f64;
            let t2_k = 300.0 - 1.5 * (t_s / 45.0);
            eng.tick(&SensorFrame {
                now_s: t_s,
                t2_k: Some(t2_k),
                tf_mid_k: Some(t2_k),
                grant_valid: true,
                ..Default::default()
            });
            if step < 45 {
                assert_eq!(eng.state(), CvtlState::Armed);
            }
        }

        assert_eq!(
            eng.state(),
            CvtlState::Running,
            "t_engage_k = 0.0 must transition to Running at room temperature (298.5 K)"
        );
        let body_t = eng
            .body
            .as_ref()
            .expect("VirtualBody must exist in Running")
            .temperature_k();
        assert!(
            body_t >= 298.5 - 1e-6 && body_t <= 298.5 + cfg.trigger_drop_k + 1e-6,
            "start_body_t at T2=298.5 K must be clamped to [298.5, 299.5] K, got {body_t} K"
        );

        let (act, run_tel) = eng.tick(&SensorFrame {
            now_s: 46.0,
            t2_k: Some(298.47),
            tf_mid_k: Some(298.47),
            grant_valid: true,
            ..Default::default()
        });
        assert!(
            matches!(act, CvtlAction::DriveAb { .. }),
            "expected DriveAb immediately at room temperature, got {act:?}"
        );
        assert!(run_tel.p_cmd_w > 0.0);
    }
}
