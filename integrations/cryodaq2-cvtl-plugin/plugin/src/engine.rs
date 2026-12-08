// START_MODULE_CONTRACT
//   PURPOSE: One-button CVTL Virtual Thermal Load (КВТН) state machine, 3-zone enthalpy balance, and dynamic-vs-shelf response calibration.
//   SCOPE: O(1) bounded rings and bins, strictly non-stationary cooldown drive, optional descending cold-end confirmation without reversal, fail-closed active heating safety.
//   DEPENDS: serde, crate::physics
// END_MODULE_CONTRACT

use crate::physics::{
    allocate_ab_equal_current, BridgeModel, C1FixtureMasses, MaterialKind, VirtualBody,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MAX_BALANCE_RING: usize = 600; // >= 10 min at 1 Hz (covers 60 s and 90 s windows in O(1) RAM)
const MAX_SLOPE_RING: usize = 360; // >= 6 min at 1 Hz for OLS dT2/dt
const TEMP_BIN_MIN_K: f64 = 3.0;
const TEMP_BIN_STEP_K: f64 = 0.5;
const TEMP_BIN_COUNT: usize = 600; // 3.0..303.0 K in 0.5 K bins -> fixed O(1) array!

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
    pub max_sensor_age_s: f64,
    /// Cooldown auto-trigger: T_port dropped by >= trigger_drop_k AND slope <= -trigger_slope_k_per_min
    pub trigger_drop_k: f64,
    pub trigger_slope_k_per_min: f64,
    /// Cold-end entry threshold: once T_port <= cold_entry_k and q_bridge <= cold_q_finish_w, finish or enter optional cold confirmation.
    pub cold_entry_k: f64,
    pub cold_q_finish_w: f64,
    /// Optional descending cold-end confirmation points in W (NO upward reversal!). Empty by default = pure non-stationary run.
    pub cold_confirm_points_w: Vec<f64>,
    pub confirm_dwell_s: f64,
    pub confirm_slope_limit_k_per_min: f64,
}

impl Default for CvtlRunConfig {
    fn default() -> Self {
        Self {
            command: "idle".into(),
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
            max_sensor_age_s: 15.0,
            trigger_drop_k: 1.0,
            trigger_slope_k_per_min: 0.15,
            cold_entry_k: 12.0,
            cold_q_finish_w: 0.25,
            cold_confirm_points_w: Vec::new(),
            confirm_dwell_s: 300.0,
            confirm_slope_limit_k_per_min: 0.008,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SensorFrame {
    pub now_s: f64,
    pub t2_k: Option<f64>,
    pub t2_age_s: f64,
    pub t1_k: Option<f64>,
    pub tf_hot_k: Option<f64>,
    pub tf_mid_k: Option<f64>,
    pub tf_mid_age_s: f64,
    pub tf_tail_k: Option<f64>,
    /// Strictly held-out symmetry diagnostic sensor — NEVER enters H_C1 or q_c calculation!
    pub tf_check_k: Option<f64>,
    pub p_meas_a_w: Option<f64>,
    pub p_meas_b_w: Option<f64>,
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
    pub t2_slope_k_per_min: Option<f64>,
    pub tf_check_asym_mk: Option<f64>,
    pub cal_delta_mw: Option<f64>,
    pub status_reason: String,
}

#[derive(Debug, Clone, Copy)]
struct BalanceSample {
    t_s: f64,
    h_c1_j: f64,
    e_h_cum_j: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct TempBin {
    count: u32,
    sum_qc_w: f64,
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
    if n < 3.0 || (t_last - t_first) < 5.0 {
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
    p_cmd_w: f64,
    e_h_cum_j: f64,
    balance_ring: VecDeque<BalanceSample>,
    t2_ring: VecDeque<(f64, f64)>,
    dyn_bins: Box<[TempBin; TEMP_BIN_COUNT]>,
    confirm_idx: usize,
    confirm_stable_since_s: Option<f64>,
    calibration_points: Vec<CalibrationPoint>,
    last_reason: String,
}

impl CvtlEngine {
    pub fn new(cfg: CvtlRunConfig) -> Self {
        Self {
            cfg,
            state: CvtlState::Idle,
            body: None,
            armed_baseline_t_k: None,
            last_tick_s: None,
            p_cmd_w: 0.0,
            e_h_cum_j: 0.0,
            balance_ring: VecDeque::with_capacity(MAX_BALANCE_RING),
            t2_ring: VecDeque::with_capacity(MAX_SLOPE_RING),
            dyn_bins: Box::new([TempBin::default(); TEMP_BIN_COUNT]),
            confirm_idx: 0,
            confirm_stable_since_s: None,
            calibration_points: Vec::new(),
            last_reason: "ожидание взведения".into(),
        }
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

    /// Arm the one-button CVTL state machine: validates config, resets VirtualBody to live port temp,
    /// keeps heater OFF, and waits for cryocooler cooldown trigger.
    pub fn arm(&mut self, mut cfg: CvtlRunConfig, port_temp_k: Option<f64>) -> Result<(), String> {
        if !cfg.body_mass_kg.is_finite() || cfg.body_mass_kg <= 0.0 {
            return Err("body_mass_kg must be positive finite".into());
        }
        if !cfg.p_max_w.is_finite() || cfg.p_max_w <= 0.0 {
            return Err("p_max_w must be positive finite".into());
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
        self.confirm_idx = 0;
        self.confirm_stable_since_s = None;
        self.calibration_points.clear();
        self.dyn_bins.fill(TempBin::default());
        self.armed_baseline_t_k = port_temp_k;
        self.body = port_temp_k.map(|t0| {
            VirtualBody::new(
                self.cfg.body_material,
                self.cfg.body_mass_kg,
                self.cfg.body_heat_w,
                self.cfg.bridge,
                t0,
            )
        });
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

    fn record_dynamic_bin(&mut self, t2_k: f64, qc_w: f64) {
        if !t2_k.is_finite() || !qc_w.is_finite() || t2_k < TEMP_BIN_MIN_K {
            return;
        }
        let idx = ((t2_k - TEMP_BIN_MIN_K) / TEMP_BIN_STEP_K).floor() as isize;
        if idx >= 0 && (idx as usize) < TEMP_BIN_COUNT {
            let b = &mut self.dyn_bins[idx as usize];
            b.count = b.count.saturating_add(1);
            b.sum_qc_w += qc_w;
        }
    }

    /// Interpolate/lookup recorded non-stationary `q_c - B_obj` near `t2_k` (±1.0 K neighborhood).
    pub fn dynamic_qc_at_t2(&self, t2_k: f64) -> Option<f64> {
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

    fn window_balance(&self, window_s: f64) -> Option<(f64, f64)> {
        let last = self.balance_ring.back()?;
        let target_t = last.t_s - window_s;
        let first = self
            .balance_ring
            .iter()
            .find(|s| s.t_s >= target_t)
            .filter(|s| (last.t_s - s.t_s) >= window_s * 0.75)?;
        let dt = last.t_s - first.t_s;
        if dt <= 1.0 {
            return None;
        }
        let dh_dt = (last.h_c1_j - first.h_c1_j) / dt;
        let p_avg = (last.e_h_cum_j - first.e_h_cum_j) / dt;
        // q_c - B_obj = (E_h - dH_C1) / L
        Some((dh_dt, p_avg - dh_dt))
    }

    /// Advance the CVTL engine by one telemetry tick.
    pub fn tick(&mut self, frame: &SensorFrame) -> (CvtlAction, CvtlTelemetry) {
        let dt_s = self
            .last_tick_s
            .map(|prev| (frame.now_s - prev).clamp(0.0, 10.0))
            .unwrap_or(0.0);
        self.last_tick_s = Some(frame.now_s);

        let p_meas = match (frame.p_meas_a_w, frame.p_meas_b_w) {
            (Some(a), Some(b)) => Some((a + b).max(0.0)),
            (Some(a), None) => Some(a.max(0.0)),
            (None, Some(b)) => Some(b.max(0.0)),
            (None, None) => None,
        };
        if let Some(pm) = p_meas {
            if dt_s > 0.0 {
                self.e_h_cum_j += pm * dt_s;
            }
        }

        // Track T2 rolling ring for OLS slope (cryocooler trigger + cold confirmation stability)
        if let Some(t2) = frame.t2_k.filter(|t| t.is_finite() && *t > 1.5) {
            if self.t2_ring.len() >= MAX_SLOPE_RING {
                self.t2_ring.pop_front();
            }
            self.t2_ring.push_back((frame.now_s, t2));
        }

        // Strictly 3-zone enthalpy H_C1(Tf_hot, Tf_mid, Tf_tail): Tf_check is NEVER used here!
        if let Some(tf_mid) = frame.tf_mid_k.filter(|t| t.is_finite() && *t > 1.5) {
            let h_j = self
                .cfg
                .fixture_masses
                .enthalpy_j(frame.tf_hot_k, tf_mid, frame.tf_tail_k);
            if self.balance_ring.len() >= MAX_BALANCE_RING {
                self.balance_ring.pop_front();
            }
            self.balance_ring.push_back(BalanceSample {
                t_s: frame.now_s,
                h_c1_j: h_j,
                e_h_cum_j: self.e_h_cum_j,
            });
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

        // Port temperature uses T2 (cold flange) with fallback to Tf_mid
        let (port_t, port_age) = match frame.t2_k {
            Some(t) if t.is_finite() && t > 1.5 => (Some(t), frame.t2_age_s),
            _ => (
                frame.tf_mid_k.filter(|t| t.is_finite() && *t > 1.5),
                frame.tf_mid_age_s,
            ),
        };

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
                        self.body = Some(VirtualBody::new(
                            self.cfg.body_material,
                            self.cfg.body_mass_kg,
                            self.cfg.body_heat_w,
                            self.cfg.bridge,
                            tp,
                        ));
                    }
                    let drop = self.armed_baseline_t_k.unwrap_or(tp) - tp;
                    let slope_ok = t2_slope.is_some_and(|s| s <= -self.cfg.trigger_slope_k_per_min);
                    if drop >= self.cfg.trigger_drop_k && slope_ok {
                        self.body = Some(VirtualBody::new(
                            self.cfg.body_material,
                            self.cfg.body_mass_kg,
                            self.cfg.body_heat_w,
                            self.cfg.bridge,
                            self.armed_baseline_t_k.unwrap_or(tp),
                        ));
                        self.state = CvtlState::Running;
                        self.last_reason = format!(
                            "захолаживание поймано (ΔT=-{drop:.2} К, dT/dt={:.2} К/мин) → КВТН активен",
                            t2_slope.unwrap_or(0.0)
                        );
                    }
                }
            }
            CvtlState::Running => {
                if let (Some(tp), Some(body)) = (port_t, self.body.as_mut()) {
                    q_bridge_w = body.step(tp, dt_s);
                    let mut p_req = q_bridge_w.max(0.0);
                    if self.cfg.enable_fixture_compensation {
                        if let Some((dh_dt, _)) = bal60 {
                            p_req = (p_req + dh_dt - self.cfg.fixture_parasitic_w).max(0.0);
                        }
                    }
                    let p_cap = p_req.min(self.cfg.p_max_w);
                    // Apply slew-rate limits
                    let max_up = self.p_cmd_w + self.cfg.slew_up_w_per_s * dt_s.max(0.1);
                    let min_dn =
                        (self.p_cmd_w - self.cfg.slew_down_w_per_s * dt_s.max(0.1)).max(0.0);
                    let p_slewed = p_cap.clamp(min_dn, max_up);
                    let (pa, pb) = allocate_ab_equal_current(
                        p_slewed,
                        self.cfg.r_branch_a_ohm,
                        self.cfg.r_branch_b_ohm,
                        self.cfg.k_v,
                        self.cfg.k_i,
                    );
                    self.p_cmd_w = pa + pb;
                    action = CvtlAction::DriveAb {
                        p_a_w: pa,
                        p_b_w: pb,
                    };

                    // Record non-stationary dynamic curve bin q_c - B_obj(T2) for cold-end response calibration
                    if let (Some(t2), Some((_, qc60))) = (frame.t2_k, bal60) {
                        self.record_dynamic_bin(t2, qc60);
                    }

                    // Transition at cold end (NO upward reversal!)
                    if tp <= self.cfg.cold_entry_k
                        && q_bridge_w <= self.cfg.cold_q_finish_w
                        && t2_slope.is_some_and(|s| s.abs() <= 0.05)
                    {
                        if !self.cfg.cold_confirm_points_w.is_empty() {
                            self.state = CvtlState::ColdConfirm;
                            self.confirm_idx = 0;
                            self.confirm_stable_since_s = None;
                            self.last_reason =
                                "холодная калибровка отклика (полки без реверса)".into();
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
                if let Some(&target_p) = self.cfg.cold_confirm_points_w.get(self.confirm_idx) {
                    let max_up = self.p_cmd_w + self.cfg.slew_up_w_per_s * dt_s.max(0.1);
                    let min_dn =
                        (self.p_cmd_w - self.cfg.slew_down_w_per_s * dt_s.max(0.1)).max(0.0);
                    let p_slewed = target_p.min(self.cfg.p_max_w).clamp(min_dn, max_up);
                    let (pa, pb) = allocate_ab_equal_current(
                        p_slewed,
                        self.cfg.r_branch_a_ohm,
                        self.cfg.r_branch_b_ohm,
                        self.cfg.k_v,
                        self.cfg.k_i,
                    );
                    self.p_cmd_w = pa + pb;
                    action = CvtlAction::DriveAb {
                        p_a_w: pa,
                        p_b_w: pb,
                    };

                    let stable =
                        t2_slope.is_some_and(|s| s.abs() <= self.cfg.confirm_slope_limit_k_per_min);
                    if stable {
                        let since = *self.confirm_stable_since_s.get_or_insert(frame.now_s);
                        if frame.now_s - since >= self.cfg.confirm_dwell_s {
                            if let Some(t2) = frame.t2_k {
                                let p_shelf = p_meas.unwrap_or(self.p_cmd_w);
                                let q_dyn = self.dynamic_qc_at_t2(t2);
                                let delta_mw = q_dyn.map(|qd| (qd - p_shelf) * 1000.0);
                                self.calibration_points.push(CalibrationPoint {
                                    t2_k: t2,
                                    p_shelf_w: p_shelf,
                                    q_dyn_w: q_dyn,
                                    delta_resp_mw: delta_mw,
                                });
                            }
                            self.confirm_idx += 1;
                            self.confirm_stable_since_s = None;
                            if self.confirm_idx >= self.cfg.cold_confirm_points_w.len() {
                                self.state = CvtlState::Done;
                                self.p_cmd_w = 0.0;
                                self.last_reason =
                                    "проход КВТН и калибровка отклика завершены".into();
                                action = CvtlAction::Stop {
                                    reason: self.last_reason.clone(),
                                };
                            }
                        }
                    } else {
                        self.confirm_stable_since_s = None;
                    }
                } else {
                    self.state = CvtlState::Done;
                    self.p_cmd_w = 0.0;
                    action = CvtlAction::Stop {
                        reason: "холодная калибровка завершена".into(),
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

        let telemetry = CvtlTelemetry {
            state: self.state,
            t_body_k: self.body.as_ref().map(VirtualBody::temperature_k),
            q_bridge_w,
            p_cmd_w: self.p_cmd_w,
            p_cmd_a_w,
            p_cmd_b_w,
            p_meas_w: p_meas,
            dh_dt_60s_w: bal60.map(|(dh, _)| dh),
            qc_minus_b_60s_w: bal60.map(|(_, qc)| qc),
            qc_minus_b_90s_w: bal90.map(|(_, qc)| qc),
            t2_slope_k_per_min: t2_slope,
            tf_check_asym_mk,
            cal_delta_mw,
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

        // 2. Cryocooler ON: temperature drops at -12 K/min (-0.2 K/s) -> auto-triggers RUNNING and drives!
        let mut drove_active = false;
        let mut t_cur: f64 = 300.0;
        let mut t_s = 20.0;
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
            "should auto-trigger RUNNING and emit DriveAb on cryocooler cooldown"
        );

        // 3. Cold-end response calibration: dynamic q_c - B_obj vs stationary shelf P_h (no reversal!)
        let mut cal_cfg = CvtlRunConfig {
            body_mass_kg: 0.05,
            bridge: BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            cold_entry_k: 10.0,
            cold_q_finish_w: 0.5,
            cold_confirm_points_w: vec![2.0],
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
        cal_eng.arm(cal_cfg, Some(15.0)).unwrap();
        let mut t = 0.0;
        // Cool down from 15 K -> 8.0 K with P_meas = 2.05 W + dH/dt (so dynamic q_c ~ 2.05 W near 8 K)
        for step in 0..100 {
            t += 1.0;
            let temp = (15.0 - 0.12 * (step as f64)).max(8.0);
            let p_sim = if temp > 8.05 { 2.05 } else { 2.00 };
            cal_eng.tick(&SensorFrame {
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
        }
        // Hold flat at 8.0 K with stationary shelf P_h = 2.00 W -> completes ColdConfirm -> Done
        for _ in 0..80 {
            t += 1.0;
            cal_eng.tick(&SensorFrame {
                now_s: t,
                t2_k: Some(8.0),
                tf_hot_k: Some(8.0),
                tf_mid_k: Some(8.0),
                tf_tail_k: Some(8.0),
                p_meas_a_w: Some(2.00 * (44.0 / 66.0)),
                p_meas_b_w: Some(2.00 * (22.0 / 66.0)),
                grant_valid: true,
                ..Default::default()
            });
            if cal_eng.state() == CvtlState::Done {
                break;
            }
        }
        assert_eq!(cal_eng.state(), CvtlState::Done);
        assert_eq!(cal_eng.calibration_points().len(), 1);
        let cp = cal_eng.calibration_points()[0];
        assert!((cp.t2_k - 8.0).abs() < 1e-6);
        assert!(
            cp.delta_resp_mw.is_some(),
            "expected dynamic vs shelf response calibration delta"
        );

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
    fn stale_sensor_during_active_heating_fails_closed_to_stop() {
        let mut eng = CvtlEngine::new(CvtlRunConfig::default());
        eng.arm(CvtlRunConfig::default(), Some(20.0)).unwrap();
        for s in 0..30 {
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
            now_s: 31.0,
            t2_k: Some(17.0),
            t2_age_s: 25.0, // exceeds max_sensor_age_s=15
            tf_mid_k: Some(17.0),
            tf_mid_age_s: 25.0,
            grant_valid: true,
            ..Default::default()
        });
        assert_eq!(eng.state(), CvtlState::Fault);
        assert!(matches!(act, CvtlAction::Stop { .. }));
        assert_eq!(tel.p_cmd_w, 0.0);
    }

    fn tel_dummy_a(p: f64) -> f64 {
        p * (44.0 / 66.0)
    }
    fn tel_dummy_b(p: f64) -> f64 {
        p * (22.0 / 66.0)
    }
}
