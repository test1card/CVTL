// START_MODULE_CONTRACT
//   PURPOSE: Cryogenic NIST material enthalpy, VirtualBody thermal load model, 3-zone C1 balance, and Keithley 2604B DC envelope clamping.
//   SCOPE: Pure deterministic physics with zero I/O or global state; O(1) memory per call.
//   DEPENDS: serde
// END_MODULE_CONTRACT

use serde::{Deserialize, Serialize};

/// Supported cryogenic structural materials with NIST log-polynomial specific heat fits (4..300 K).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialKind {
    #[default]
    CopperOfhc,
    Ss304,
    Aluminum6061,
}

/// NIST Cryogenic Technologies Group log10(cp) = sum_k a_k * (log10(T))^k coefficients (J/(kg*K), 4..300 K).
const CU_OFHC_COEFFS: [f64; 9] = [
    -1.91844, -0.15973, 8.61013, -18.996, 21.9661, -12.7328, 3.54322, -0.3797, 0.0,
];
const SS304_COEFFS: [f64; 9] = [
    22.0061, -127.5528, 303.647, -381.0098, 274.0328, -112.9212, 24.7593, -2.239153, 0.0,
];
const AL6061_COEFFS: [f64; 9] = [
    46.6467, -314.292, 866.662, -1298.3, 1162.27, -637.795, 210.351, -38.3094, 2.96344,
];

fn eval_nist_log10_poly(t_k: f64, coeffs: &[f64; 9]) -> f64 {
    let t = t_k.clamp(4.0, 300.0);
    let lt = t.log10();
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * lt + c;
    }
    10.0_f64.powf(acc)
}

/// Smooth specific heat capacity `cp(T)` in J/(kg*K) across 2..320 K.
/// Uses exact NIST log-polynomial in [4, 300] K, Debye T^3 continuation below 4 K, and flat clamp above 300 K.
pub fn specific_heat_j_kg_k(material: MaterialKind, temp_k: f64) -> f64 {
    let coeffs = match material {
        MaterialKind::CopperOfhc => &CU_OFHC_COEFFS,
        MaterialKind::Ss304 => &SS304_COEFFS,
        MaterialKind::Aluminum6061 => &AL6061_COEFFS,
    };
    let t = temp_k.clamp(2.0, 320.0);
    if t < 4.0 {
        let cp4 = eval_nist_log10_poly(4.0, coeffs);
        cp4 * (t / 4.0).powi(3)
    } else if t > 300.0 {
        eval_nist_log10_poly(300.0, coeffs)
    } else {
        eval_nist_log10_poly(t, coeffs)
    }
}

/// 8-point Gauss-Legendre nodes/weights on [0, 1] for sub-microjoule specific enthalpy integration.
const GL8_X: [f64; 8] = [
    0.019_855_071_751_231_884,
    0.101_666_761_293_186_63,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_825,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_1,
];
const GL8_W: [f64; 8] = [
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_24,
    0.156_853_322_938_943_64,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_64,
    0.111_190_517_226_687_24,
    0.050_614_268_145_188_13,
];

/// Piecewise log-spaced temperature knots (K) for 8-point Gauss-Legendre enthalpy quadrature.
const ENTHALPY_SEGMENTS: [f64; 8] = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 140.0, 320.0];

fn sanitize_min_heat_capacity(min_heat_capacity_j_per_k: f64) -> f64 {
    if min_heat_capacity_j_per_k.is_finite() && min_heat_capacity_j_per_k > 0.0 {
        min_heat_capacity_j_per_k
    } else {
        0.0
    }
}

/// Specific enthalpy H(T) - H(2 K) in J/kg using piecewise log-spaced 8-point Gauss-Legendre quadrature.
pub fn specific_enthalpy_j_kg(material: MaterialKind, temp_k: f64) -> f64 {
    let t_hi = temp_k.clamp(2.0, 320.0);
    if t_hi <= 2.0 {
        return 0.0;
    }
    let mut total = 0.0;
    for pair in ENTHALPY_SEGMENTS.windows(2) {
        let a = pair[0];
        let b = pair[1].min(t_hi);
        if b <= a {
            break;
        }
        let span = b - a;
        let mut seg = 0.0;
        for (&x, &w) in GL8_X.iter().zip(GL8_W.iter()) {
            seg += w * specific_heat_j_kg_k(material, a + span * x);
        }
        total += span * seg;
    }
    total
}

/// Effective heat capacity `C_eff(T) = max(m * c_p(T), min_heat_capacity_j_per_k)` in J/K.
/// When `min_heat_capacity_j_per_k <= 0.0`, reduces identically to pure NIST `m * c_p(T)`.
pub fn effective_heat_capacity_j_per_k(
    material: MaterialKind,
    mass_kg: f64,
    min_heat_capacity_j_per_k: f64,
    temp_k: f64,
) -> f64 {
    let c_phys = mass_kg.max(0.0) * specific_heat_j_kg_k(material, temp_k);
    let c_min = sanitize_min_heat_capacity(min_heat_capacity_j_per_k);
    c_phys.max(c_min)
}

fn gl8_integrate_effective_c(
    material: MaterialKind,
    mass_kg: f64,
    min_c: f64,
    a: f64,
    b: f64,
) -> f64 {
    if b <= a {
        return 0.0;
    }
    let span = b - a;
    let mut seg = 0.0;
    for (&x, &w) in GL8_X.iter().zip(GL8_W.iter()) {
        let c_eff = (mass_kg * specific_heat_j_kg_k(material, a + span * x)).max(min_c);
        seg += w * c_eff;
    }
    span * seg
}

/// Exact strictly-monotone effective enthalpy `H_eff(T) = integral_{2 K}^{T} max(m * c_p(tau), C_min) dtau` in J.
/// Splits any segment where `m * c_p(T)` crosses `C_min` at the exact crossover knot so `H_eff(T)`
/// remains C^1-smooth, strictly increasing, and free of kink quadrature error.
pub fn effective_enthalpy_j(
    material: MaterialKind,
    mass_kg: f64,
    min_heat_capacity_j_per_k: f64,
    temp_k: f64,
) -> f64 {
    let mass = mass_kg.max(0.0);
    let c_min = sanitize_min_heat_capacity(min_heat_capacity_j_per_k);
    if c_min <= 0.0 {
        return mass * specific_enthalpy_j_kg(material, temp_k);
    }
    let t_hi = temp_k.clamp(2.0, 320.0);
    if t_hi <= 2.0 {
        return 0.0;
    }
    let mut total = 0.0;
    for pair in ENTHALPY_SEGMENTS.windows(2) {
        let a = pair[0];
        let seg_end = pair[1];
        let b = seg_end.min(t_hi);
        if b <= a {
            break;
        }
        let ca = mass * specific_heat_j_kg_k(material, a);
        let cb = mass * specific_heat_j_kg_k(material, seg_end);
        if (ca < c_min && cb > c_min) || (ca > c_min && cb < c_min) {
            let rising = cb > ca;
            let mut lo = a;
            let mut hi = seg_end;
            for _ in 0..32 {
                let mid = 0.5 * (lo + hi);
                let cm = mass * specific_heat_j_kg_k(material, mid);
                if (rising && cm < c_min) || (!rising && cm > c_min) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let knot = 0.5 * (lo + hi);
            if b <= knot {
                total += gl8_integrate_effective_c(material, mass, c_min, a, b);
            } else {
                total += gl8_integrate_effective_c(material, mass, c_min, a, knot);
                total += gl8_integrate_effective_c(material, mass, c_min, knot, b);
            }
        } else {
            total += gl8_integrate_effective_c(material, mass, c_min, a, b);
        }
    }
    total
}

/// Invert specific enthalpy H(T) -> T in K via bracketed Newton-bisection (< 1e-9 K accuracy).
pub fn temperature_from_enthalpy_k(material: MaterialKind, enthalpy_j_kg: f64) -> f64 {
    let h_max = specific_enthalpy_j_kg(material, 320.0);
    let target = enthalpy_j_kg.clamp(0.0, h_max);
    if target <= 0.0 {
        return 2.0;
    }
    let mut lo = 2.0_f64;
    let mut hi = 320.0_f64;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if specific_enthalpy_j_kg(material, mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut t = 0.5 * (lo + hi);
    for _ in 0..4 {
        let err = specific_enthalpy_j_kg(material, t) - target;
        let cp = specific_heat_j_kg_k(material, t).max(1e-9);
        t = (t - err / cp).clamp(lo, hi);
    }
    t
}

/// Thermal bridge conductance model connecting VirtualBody to live port temperature T_port.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BridgeModel {
    /// Constant thermal conductance G in W/K.
    Constant { conductance_w_per_k: f64 },
    /// Cryogenic contact power law G(T_mid) = g_at_20k * (T_mid / 20 K)^exponent.
    CryogenicContact {
        g_at_20k_w_per_k: f64,
        exponent: f64,
    },
}

impl Default for BridgeModel {
    fn default() -> Self {
        Self::Constant {
            conductance_w_per_k: 2.0,
        }
    }
}

impl BridgeModel {
    pub fn conductance_w_per_k(&self, t_body_k: f64, t_port_k: f64) -> f64 {
        match *self {
            Self::Constant {
                conductance_w_per_k,
            } => conductance_w_per_k.max(0.0),
            Self::CryogenicContact {
                g_at_20k_w_per_k,
                exponent,
            } => {
                let t_mid = (0.5 * (t_body_k + t_port_k)).clamp(2.0, 320.0);
                g_at_20k_w_per_k.max(0.0) * (t_mid / 20.0).powf(exponent)
            }
        }
    }

    pub fn flow_w(&self, t_body_k: f64, t_port_k: f64) -> f64 {
        self.conductance_w_per_k(t_body_k, t_port_k) * (t_body_k - t_port_k)
    }
}

/// Stateful VirtualBody integrator (Cryogenic Virtual Thermal Load / КВТН).
#[derive(Debug, Clone)]
pub struct VirtualBody {
    pub material: MaterialKind,
    pub mass_kg: f64,
    pub body_heat_w: f64,
    pub bridge: BridgeModel,
    /// Optional cold-end effective heat capacity floor (J/K). `0.0` = pure physical NIST material.
    pub min_heat_capacity_j_per_k: f64,
    enthalpy_j: f64,
    temp_k: f64,
}

impl VirtualBody {
    pub fn new(
        material: MaterialKind,
        mass_kg: f64,
        body_heat_w: f64,
        bridge: BridgeModel,
        initial_temp_k: f64,
    ) -> Self {
        Self::with_min_heat_capacity(material, mass_kg, body_heat_w, bridge, initial_temp_k, 0.0)
    }

    pub fn with_min_heat_capacity(
        material: MaterialKind,
        mass_kg: f64,
        body_heat_w: f64,
        bridge: BridgeModel,
        initial_temp_k: f64,
        min_heat_capacity_j_per_k: f64,
    ) -> Self {
        let t0 = initial_temp_k.clamp(2.0, 320.0);
        let mass = mass_kg.max(1e-6);
        let min_c = sanitize_min_heat_capacity(min_heat_capacity_j_per_k);
        let enthalpy_j = effective_enthalpy_j(material, mass, min_c, t0);
        Self {
            material,
            mass_kg: mass,
            body_heat_w,
            bridge,
            min_heat_capacity_j_per_k: min_c,
            enthalpy_j,
            temp_k: t0,
        }
    }

    pub fn temperature_k(&self) -> f64 {
        self.temp_k
    }

    pub fn enthalpy_j(&self) -> f64 {
        self.enthalpy_j
    }

    pub fn heat_capacity_j_per_k(&self) -> f64 {
        effective_heat_capacity_j_per_k(
            self.material,
            self.mass_kg,
            self.min_heat_capacity_j_per_k,
            self.temp_k,
        )
    }

    /// Advance the virtual body across `dt_s` using an unconditionally stable implicit
    /// (backward-Euler) enthalpy step solved by monotone bisection, optionally capped at `p_max_w`.
    /// Returns the step-average heat flow `q_bridge_w` (W) transferred from the virtual body.
    pub fn step(&mut self, t_port_k: f64, dt_s: f64) -> f64 {
        self.step_capped(t_port_k, dt_s, f64::INFINITY)
    }

    pub fn step_capped(&mut self, t_port_k: f64, dt_s: f64, p_max_w: f64) -> f64 {
        let p_cap = if p_max_w.is_finite() && p_max_w >= 0.0 {
            p_max_w
        } else {
            f64::INFINITY
        };
        self.step_bounded(t_port_k, dt_s, f64::NEG_INFINITY, p_cap)
    }

    /// Advance the virtual body across `dt_s` with BOTH lower (`q_min_w`) and upper (`q_max_w`)
    /// actuator bounds applied inside the implicit backward-Euler step so the virtual body's
    /// enthalpy stays strictly consistent with both up-slew/envelope caps and down-slew floors.
    pub fn step_bounded(&mut self, t_port_k: f64, dt_s: f64, q_min_w: f64, q_max_w: f64) -> f64 {
        let t_port = t_port_k.clamp(2.0, 320.0);
        let q_hi = if q_max_w.is_nan() {
            f64::INFINITY
        } else {
            q_max_w
        };
        let q_lo = if q_min_w.is_nan() {
            f64::NEG_INFINITY
        } else {
            q_min_w.min(q_hi)
        };
        let q_eval = |t: f64| -> f64 { self.bridge.flow_w(t, t_port).clamp(q_lo, q_hi) };
        let q_now = q_eval(self.temp_k);
        if !dt_s.is_finite()
            || dt_s <= 0.0
            || !t_port_k.is_finite()
            || (q_lo == 0.0 && q_hi == 0.0 && self.body_heat_w == 0.0)
        {
            return q_now;
        }
        let min_c = sanitize_min_heat_capacity(self.min_heat_capacity_j_per_k);
        let h_max = effective_enthalpy_j(self.material, self.mass_kg, min_c, 320.0);
        let h_old = self.enthalpy_j;
        // Residual f(T) = H_eff(T) - H_old - dt * (body_heat - q(T)) is strictly increasing in T
        // because H_eff(T) is strictly increasing and clamped q(T, T_port) is non-decreasing in T.
        let resid = |t: f64| -> f64 {
            let h_t = effective_enthalpy_j(self.material, self.mass_kg, min_c, t);
            h_t - h_old - dt_s * (self.body_heat_w - q_eval(t))
        };
        let t_new = if resid(2.0) >= 0.0 {
            2.0
        } else if resid(320.0) <= 0.0 {
            320.0
        } else {
            let mut lo = 2.0_f64;
            let mut hi = 320.0_f64;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if resid(mid) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };
        let h_new =
            effective_enthalpy_j(self.material, self.mass_kg, min_c, t_new).clamp(0.0, h_max);
        let q_avg = self.body_heat_w - (h_new - h_old) / dt_s;
        self.enthalpy_j = h_new;
        self.temp_k = t_new;
        q_avg
    }
}

/// 3-zone C1 fixture mass inventory for real-time enthalpy balance (excluding held-out Tf_check).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct C1FixtureMasses {
    pub cu_hot_kg: f64,
    pub cu_mid_kg: f64,
    pub cu_tail_kg: f64,
    pub ss304_fasteners_kg: f64,
}

impl Default for C1FixtureMasses {
    fn default() -> Self {
        // Verified CAD masses for C1 without 61.4 g bottom lid (total Cu = 974.51 g) + 20 g SS304 screws
        Self {
            cu_hot_kg: 0.117_859,
            cu_mid_kg: 0.704_568,
            cu_tail_kg: 0.152_085,
            ss304_fasteners_kg: 0.020,
        }
    }
}

impl C1FixtureMasses {
    /// Total C1 fixture enthalpy H_C1(Tf_hot, Tf_mid, Tf_tail) in Joules.
    /// Falls back gracefully to Tf_mid if Tf_hot or Tf_tail is absent.
    pub fn enthalpy_j(&self, tf_hot_k: Option<f64>, tf_mid_k: f64, tf_tail_k: Option<f64>) -> f64 {
        let th = tf_hot_k.unwrap_or(tf_mid_k);
        let tt = tf_tail_k.unwrap_or(tf_mid_k);
        self.cu_hot_kg * specific_enthalpy_j_kg(MaterialKind::CopperOfhc, th)
            + self.cu_mid_kg * specific_enthalpy_j_kg(MaterialKind::CopperOfhc, tf_mid_k)
            + self.cu_tail_kg * specific_enthalpy_j_kg(MaterialKind::CopperOfhc, tt)
            + self.ss304_fasteners_kg * specific_enthalpy_j_kg(MaterialKind::Ss304, tf_mid_k)
    }

    pub fn heat_capacity_j_per_k(&self, tf_mid_k: f64) -> f64 {
        let cu_tot = self.cu_hot_kg + self.cu_mid_kg + self.cu_tail_kg;
        cu_tot * specific_heat_j_kg_k(MaterialKind::CopperOfhc, tf_mid_k)
            + self.ss304_fasteners_kg * specific_heat_j_kg_k(MaterialKind::Ss304, tf_mid_k)
    }
}

/// Keithley 2604B continuous DC envelope (6 V / 3 A and 40 V / 1 A) with safety margins `k_v`, `k_i`.
pub fn max_2604b_branch_power_w(resistance_ohm: f64, k_v: f64, k_i: f64) -> f64 {
    if !resistance_ohm.is_finite()
        || resistance_ohm <= 0.0
        || !k_v.is_finite()
        || !(0.0..=1.0).contains(&k_v)
        || !k_i.is_finite()
        || !(0.0..=1.0).contains(&k_i)
    {
        return 0.0;
    }
    let r = resistance_ohm;
    // Region 1: 6 V / 3 A
    let i1 = (3.0 * k_i).min((6.0 * k_v) / r);
    let p1 = i1 * i1 * r;
    // Region 2: 40 V / 1 A
    let i2 = (1.0 * k_i).min((40.0 * k_v) / r);
    let p2 = i2 * i2 * r;
    p1.max(p2)
}

/// Minimum per-branch power (W) required to actively drive BOTH Keithley A/B branches.
/// If either branch would fall at or below this threshold, both branches map jointly to `(0.0, 0.0)`
/// (explicit `Stop`) so one branch is never silently skipped while still holding a prior setpoint.
pub const MIN_BRANCH_DRIVE_W: f64 = 1e-6;

/// Maximum total A+B power (W) deliverable at equal cartridge current `I_A = I_B`
/// inside the Keithley 2604B continuous DC envelope scaled by `k_v`, `k_i`.
pub fn max_ab_equal_current_power_w(r_a_ohm: f64, r_b_ohm: f64, k_v: f64, k_i: f64) -> f64 {
    if !r_a_ohm.is_finite()
        || r_a_ohm <= 0.0
        || !r_b_ohm.is_finite()
        || r_b_ohm <= 0.0
        || !k_v.is_finite()
        || k_v <= 0.0
        || k_v > 1.0
        || !k_i.is_finite()
        || k_i <= 0.0
        || k_i > 1.0
    {
        return 0.0;
    }
    let p_a_max = max_2604b_branch_power_w(r_a_ohm, k_v, k_i);
    let p_b_max = max_2604b_branch_power_w(r_b_ohm, k_v, k_i);
    let frac_a = r_a_ohm / (r_a_ohm + r_b_ohm);
    let frac_b = r_b_ohm / (r_a_ohm + r_b_ohm);
    (p_a_max / frac_a).min(p_b_max / frac_b)
}

/// Split total requested heater power across Branch A (e.g. 2x22=44 Ohm or 2x25=50 Ohm) and
/// Branch B (1x22=22 Ohm or 1x25=25 Ohm) at equal cartridge current `I_A = I_B`, clamped strictly
/// inside Keithley 2604B DC envelope.
/// Enforces joint A/B semantics: returns `(0.0, 0.0)` whenever either branch is `<= MIN_BRANCH_DRIVE_W`.
pub fn allocate_ab_equal_current(
    p_total_req_w: f64,
    r_a_ohm: f64,
    r_b_ohm: f64,
    k_v: f64,
    k_i: f64,
) -> (f64, f64) {
    if !p_total_req_w.is_finite() || p_total_req_w <= 0.0 {
        return (0.0, 0.0);
    }
    let p_max_eq = max_ab_equal_current_power_w(r_a_ohm, r_b_ohm, k_v, k_i);
    if p_max_eq <= 0.0 {
        return (0.0, 0.0);
    }
    let frac_a = r_a_ohm / (r_a_ohm + r_b_ohm);
    let frac_b = r_b_ohm / (r_a_ohm + r_b_ohm);
    let p_clamped = p_total_req_w.min(p_max_eq).max(0.0);
    let p_a = p_clamped * frac_a;
    let p_b = p_clamped * frac_b;
    if p_a <= MIN_BRANCH_DRIVE_W || p_b <= MIN_BRANCH_DRIVE_W {
        return (0.0, 0.0);
    }
    (p_a, p_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nist_copper_and_ss304_specific_heat_and_roundtrip() {
        // NIST Cu OFHC at 5 K ~ 0.155 J/(kg*K), at 20 K ~ 7.5 J/(kg*K), at 300 K ~ 389 J/(kg*K)
        let cp5 = specific_heat_j_kg_k(MaterialKind::CopperOfhc, 5.0);
        let cp20 = specific_heat_j_kg_k(MaterialKind::CopperOfhc, 20.0);
        let cp300 = specific_heat_j_kg_k(MaterialKind::CopperOfhc, 300.0);
        assert!((cp5 - 0.155).abs() < 0.02, "cp5={cp5}");
        assert!((cp20 - 7.51).abs() < 0.3, "cp20={cp20}");
        assert!((cp300 - 389.0).abs() < 5.0, "cp300={cp300}");

        // SS304 at 5 K is ~15x higher than Cu!
        let cp_ss5 = specific_heat_j_kg_k(MaterialKind::Ss304, 5.0);
        assert!(cp_ss5 / cp5 > 12.0, "ss5/cu5={}", cp_ss5 / cp5);

        for &t in &[3.5, 5.0, 12.3, 45.0, 180.0, 295.0] {
            let h = specific_enthalpy_j_kg(MaterialKind::CopperOfhc, t);
            let t_back = temperature_from_enthalpy_k(MaterialKind::CopperOfhc, h);
            assert!((t_back - t).abs() < 1e-6, "t={t} back={t_back}");
        }
    }

    #[test]
    fn virtual_body_conserves_energy_strictly() {
        let mut vb = VirtualBody::new(
            MaterialKind::CopperOfhc,
            1.0,
            0.0,
            BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            20.0,
        );
        let h0 = vb.enthalpy_j();
        let mut e_out = 0.0;
        for _ in 0..8 {
            let q = vb.step(10.0, 0.25);
            e_out += q * 0.25;
        }
        let dh = h0 - vb.enthalpy_j();
        assert!((dh - e_out).abs() < 1e-6, "dh={dh} e_out={e_out}");
        assert!(vb.temperature_k() < 20.0 && vb.temperature_k() > 10.0);
    }

    #[test]
    fn virtual_body_stays_strictly_stable_at_5k_stiff_regime() {
        // Reproduces reviewer stiff-regime test: 1.5 kg Cu, T0 = 5.1 K, T_port = 5.0 K, G = 2 W/K, dt = 0.5 s.
        let mut vb = VirtualBody::new(
            MaterialKind::CopperOfhc,
            1.5,
            0.0,
            BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            5.1,
        );
        for _ in 0..80 {
            let q = vb.step_capped(5.0, 0.5, 22.0);
            assert!(q >= -1e-9, "flow must remain non-negative, got {q}");
            assert!(
                vb.temperature_k() >= 5.0 - 1e-6 && vb.temperature_k() <= 5.1 + 1e-6,
                "stiff implicit step must stay bounded in [5.0, 5.1], got {}",
                vb.temperature_k()
            );
        }
        assert!(
            (vb.temperature_k() - 5.0).abs() < 1e-4,
            "expected convergence to 5.0 K, got {}",
            vb.temperature_k()
        );
    }

    #[test]
    fn keithley_2604b_equal_current_allocation_respects_envelope() {
        // 44 Ohm + 22 Ohm with k_v=k_i=0.9:
        // Branch A: 40*0.9=36 V -> I_max=36/44=0.818 A -> P_A_max=29.45 W
        // Branch B: 1*0.9=0.9 A -> P_B_max=17.82 W; equal-current limit at I=0.818 A -> P_B=14.73 W -> total 44.18 W!
        let (pa, pb) = allocate_ab_equal_current(22.0, 44.0, 22.0, 0.9, 0.9);
        assert!((pa + pb - 22.0).abs() < 1e-9);
        assert!((pa / 44.0 - pb / 22.0).abs() < 1e-9);
        let (pa_hi, pb_hi) = allocate_ab_equal_current(100.0, 44.0, 22.0, 0.9, 0.9);
        assert!(pa_hi + pb_hi > 40.0 && pa_hi + pb_hi < 45.0);

        // Negative or > 1.0 envelope margins must be rejected (0 W), never squared into positive limits
        assert_eq!(
            allocate_ab_equal_current(100.0, 44.0, 22.0, 0.9, -0.9),
            (0.0, 0.0)
        );
        assert_eq!(
            allocate_ab_equal_current(100.0, 44.0, 22.0, -0.9, 0.9),
            (0.0, 0.0)
        );
        assert_eq!(
            allocate_ab_equal_current(100.0, 44.0, 22.0, 1.2, 0.9),
            (0.0, 0.0)
        );
        assert_eq!(
            allocate_ab_equal_current(100.0, 44.0, 22.0, 0.9, f64::NAN),
            (0.0, 0.0)
        );
    }

    #[test]
    fn effective_enthalpy_floor_matches_derivative_and_is_strictly_monotone() {
        let mass = 1.5;
        let c_min = 250.0;
        // Zero floor reproduces exact pure NIST enthalpy
        for &t in &[4.0, 15.0, 50.0, 200.0] {
            let h_zero = effective_enthalpy_j(MaterialKind::CopperOfhc, mass, 0.0, t);
            let h_pure = mass * specific_enthalpy_j_kg(MaterialKind::CopperOfhc, t);
            assert!((h_zero - h_pure).abs() < 1e-12);
        }
        // Strict monotonicity and exact C_eff(T) derivative below, near, and above crossover (~66 K)
        let eps = 1e-4;
        for &mat in &[
            MaterialKind::CopperOfhc,
            MaterialKind::Ss304,
            MaterialKind::Aluminum6061,
        ] {
            let mut prev = effective_enthalpy_j(mat, mass, c_min, 2.0);
            assert_eq!(prev, 0.0);
            for step in 1..=318 {
                let t = 2.0 + f64::from(step);
                let cur = effective_enthalpy_j(mat, mass, c_min, t);
                assert!(
                    cur > prev,
                    "{mat:?} H_eff not monotone at T={t}: {cur} <= {prev}"
                );
                prev = cur;
            }
        }
        for &t in &[5.0, 15.0, 30.0, 66.0, 120.0, 260.0] {
            let dh_dt = (effective_enthalpy_j(MaterialKind::CopperOfhc, mass, c_min, t + eps)
                - effective_enthalpy_j(MaterialKind::CopperOfhc, mass, c_min, t - eps))
                / (2.0 * eps);
            let c_eff = effective_heat_capacity_j_per_k(MaterialKind::CopperOfhc, mass, c_min, t);
            assert!(
                (dh_dt - c_eff).abs() < 1e-2,
                "at T={t}: dH_eff/dT={dh_dt} vs C_eff={c_eff}"
            );
        }
        // Pure linear region below crossover (5..30 K): H_eff(30) - H_eff(5) == 250 * 25 J
        let h_span = effective_enthalpy_j(MaterialKind::CopperOfhc, mass, c_min, 30.0)
            - effective_enthalpy_j(MaterialKind::CopperOfhc, mass, c_min, 5.0);
        assert!((h_span - 250.0 * 25.0).abs() < 1e-6, "h_span={h_span}");
    }

    #[test]
    fn virtual_body_with_cold_floor_conserves_energy_and_is_stable_at_5k() {
        let mut vb = VirtualBody::with_min_heat_capacity(
            MaterialKind::CopperOfhc,
            1.5,
            0.0,
            BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            80.0, // starts ABOVE the ~66 K crossover and cools through it toward 5 K
            250.0,
        );
        let h0 = vb.enthalpy_j();
        let mut e_out = 0.0;
        for _ in 0..400 {
            let q = vb.step_capped(5.0, 1.0, 22.0);
            assert!((-1e-9..=22.0 + 1e-9).contains(&q), "q={q}");
            e_out += q * 1.0;
        }
        let dh = h0 - vb.enthalpy_j();
        assert!((dh - e_out).abs() < 1e-6, "dh={dh} e_out={e_out}");
        assert!(vb.temperature_k() > 5.0 && vb.temperature_k() < 80.0);

        // Stiff 5 K stability check with cold floor enabled
        let mut vb5 = VirtualBody::with_min_heat_capacity(
            MaterialKind::CopperOfhc,
            1.5,
            0.0,
            BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            5.1,
            250.0,
        );
        assert!((vb5.heat_capacity_j_per_k() - 250.0).abs() < 1e-9);
        let h5_0 = vb5.enthalpy_j();
        let mut e5_out = 0.0;
        for _ in 0..200 {
            let q = vb5.step_capped(5.0, 5.0, 22.0);
            assert!(q >= -1e-9, "flow must remain non-negative, got {q}");
            assert!(
                vb5.temperature_k() >= 5.0 - 1e-6 && vb5.temperature_k() <= 5.1 + 1e-6,
                "5 K floored step must stay bounded in [5.0, 5.1], got {}",
                vb5.temperature_k()
            );
            e5_out += q * 5.0;
        }
        assert!(((h5_0 - vb5.enthalpy_j()) - e5_out).abs() < 1e-6);
        assert!(
            (vb5.temperature_k() - 5.0).abs() < 1e-2,
            "expected smooth convergence to 5.0 K, got {}",
            vb5.temperature_k()
        );
    }

    #[test]
    fn virtual_body_cold_floor_extends_discharge_vs_pure_debye_copper() {
        let mut pure_cu = VirtualBody::new(
            MaterialKind::CopperOfhc,
            1.5,
            0.0,
            BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            25.0,
        );
        let mut floored_cu = VirtualBody::with_min_heat_capacity(
            MaterialKind::CopperOfhc,
            1.5,
            0.0,
            BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            25.0,
            250.0,
        );
        let mut q_pure = 0.0;
        let mut q_floor = 0.0;
        for _ in 0..300 {
            q_pure = pure_cu.step_capped(5.0, 1.0, 22.0);
            q_floor = floored_cu.step_capped(5.0, 1.0, 22.0);
        }
        // Pure Debye 1.5 kg Cu is already exhausted within 300 s (T ~ 5 K, q ~ 0 W)
        assert!(
            pure_cu.temperature_k() < 5.5 && q_pure < 1.0,
            "expected pure Cu to exhaust within 300 s: T={} q={}",
            pure_cu.temperature_k(),
            q_pure
        );
        // Floored 250 J/K VirtualBody sustains active smooth discharge well past 300 s
        assert!(
            floored_cu.temperature_k() > 6.5 && q_floor > 3.0,
            "expected floored Cu to sustain slow cold scan past 300 s: T={} q={}",
            floored_cu.temperature_k(),
            q_floor
        );
    }

    #[test]
    fn allocate_ab_enforces_joint_minimum_branch_threshold_for_tiny_power() {
        // P1-1a regression: 2.4 uW across 44/22 Ohm yields A=1.6 uW (> 1 uW), B=0.8 uW (<= 1 uW).
        // Must collapse jointly to (0.0, 0.0) so branch B is NEVER silently omitted.
        assert_eq!(
            allocate_ab_equal_current(2.4e-6, 44.0, 22.0, 0.9, 0.9),
            (0.0, 0.0)
        );
        // Exact boundary where branch B == 1.0 uW also collapses jointly to (0.0, 0.0)
        assert_eq!(
            allocate_ab_equal_current(3.0e-6, 44.0, 22.0, 0.9, 0.9),
            (0.0, 0.0)
        );
        // Slightly above threshold (3.3 uW -> A=2.2 uW, B=1.1 uW): both branches driven at equal current
        let (pa, pb) = allocate_ab_equal_current(3.3e-6, 44.0, 22.0, 0.9, 0.9);
        assert!(pa > MIN_BRANCH_DRIVE_W && pb > MIN_BRANCH_DRIVE_W);
        assert!((pa + pb - 3.3e-6).abs() < 1e-12);
        assert!((pa / 44.0 - pb / 22.0).abs() < 1e-12);
    }

    #[test]
    fn virtual_body_step_bounded_enforces_lower_slew_bound_and_conserves_energy() {
        let mut vb = VirtualBody::new(
            MaterialKind::CopperOfhc,
            1.5,
            0.0,
            BridgeModel::Constant {
                conductance_w_per_k: 2.0,
            },
            20.0,
        );
        let h0 = vb.enthalpy_j();
        // Forced lower bound 9.9 W at T_body == T_port == 20 K removes exactly 9.9 J over 1 s
        let q = vb.step_bounded(20.0, 1.0, 9.9, 10.5);
        let dh = h0 - vb.enthalpy_j();
        assert!((q - 9.9).abs() < 1e-9, "q={q}");
        assert!((dh - 9.9).abs() < 1e-6, "dh={dh}");
        assert!(vb.temperature_k() < 20.0);

        // Reverse thermal gradient (T_body < T_port) with unipolar heater lower bound 0.0 W:
        // body does not gain phantom energy that a heater cannot absorb from the port.
        let h1 = vb.enthalpy_j();
        let q_rev = vb.step_bounded(25.0, 1.0, 0.0, 22.0);
        assert!(q_rev.abs() < 1e-9, "q_rev={q_rev}");
        assert!((vb.enthalpy_j() - h1).abs() < 1e-9);
    }

    #[test]
    fn keithley_2604b_equal_current_allocation_for_50_25_ohm_fixture() {
        // 50 Ohm + 25 Ohm (2:1) with k_v=k_i=0.9:
        // Branch A: 40*0.9=36 V -> I_max=36/50=0.72 A -> P_A_max=25.92 W
        // Branch B: 1*0.9=0.9 A -> P_B_max=20.25 W; equal-current limit at I=0.72 A -> P_B=12.96 W -> total 38.88 W!
        let max_safe = max_ab_equal_current_power_w(50.0, 25.0, 0.9, 0.9);
        assert!((max_safe - 38.88).abs() < 1e-9, "max_safe={max_safe}");
        let (pa, pb) = allocate_ab_equal_current(30.0, 50.0, 25.0, 0.9, 0.9);
        assert!((pa - 20.0).abs() < 1e-9);
        assert!((pb - 10.0).abs() < 1e-9);
        assert!((pa / 50.0 - pb / 25.0).abs() < 1e-9);

        // Requesting 48 W under 0.9 margin must clamp strictly to 38.88 W (25.92 + 12.96), never bypass margin!
        let (pa_hi, pb_hi) = allocate_ab_equal_current(48.0, 50.0, 25.0, 0.9, 0.9);
        assert!((pa_hi - 25.92).abs() < 1e-9);
        assert!((pb_hi - 12.96).abs() < 1e-9);

        // Unmargined 40 V / 1 A raw corner (k_v=k_i=1.0) hits exactly 32 W + 16 W = 48 W.
        let max_raw = max_ab_equal_current_power_w(50.0, 25.0, 1.0, 1.0);
        assert!((max_raw - 48.0).abs() < 1e-9, "max_raw={max_raw}");
        let (pa_raw, pb_raw) = allocate_ab_equal_current(60.0, 50.0, 25.0, 1.0, 1.0);
        assert!((pa_raw - 32.0).abs() < 1e-9);
        assert!((pb_raw - 16.0).abs() < 1e-9);
    }
}
