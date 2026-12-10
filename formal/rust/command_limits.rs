//! Offline checks of the command monitor, linked to the original Rust modules.
#![allow(dead_code, unused_imports)]

extern crate self as cvtl_control;
extern crate self as cvtl_core;
extern crate self as cvtl_envelope;

#[path = "../../crates/cvtl-control/src/lib.rs"]
mod control;
#[path = "../../crates/cvtl-envelope/src/lib.rs"]
mod envelope;
#[path = "../../crates/cvtl-safety/src/lib.rs"]
mod safety;
#[path = "../../crates/cvtl-core/src/units.rs"]
pub mod units;

pub use control::*;
pub use envelope::*;
pub use safety::{machine, monitor, Branch, FaultReason};

use monitor::{ProtectionProfile, SafetyMonitor};
use units::{Amperes, Volts, Watts};

fn finite_nonnegative() -> f64 {
    let value = kani::any::<f64>();
    kani::assume(value.is_finite() && value >= 0.0);
    value
}

fn positive_limit() -> f64 {
    let value = finite_nonnegative();
    kani::assume(value > 0.0);
    value
}

fn command_bound() -> CommandBound {
    CommandBound {
        current: Amperes::new(finite_nonnegative()).unwrap(),
        sense_voltage: Volts::new(finite_nonnegative()).unwrap(),
        heater_power: Watts::new(finite_nonnegative()).unwrap(),
    }
}

#[kani::proof]
#[kani::unwind(20)]
fn command_monitor_uses_each_branch_and_rounds_the_sum_outward() {
    let commands = [command_bound(), command_bound()];
    let max_i = [positive_limit(), positive_limit()];
    let max_v = [positive_limit(), positive_limit()];
    let max_p = [positive_limit(), positive_limit()];
    let hard = positive_limit();
    let mut profile = ProtectionProfile::test_only_example();
    profile.max_current_a = max_i.map(|x| Amperes::new(x).unwrap());
    profile.max_voltage_v = max_v.map(|x| Volts::new(x).unwrap());
    profile.max_branch_power_w = max_p.map(|x| Watts::new(x).unwrap());
    let monitor = SafetyMonitor::new(profile).unwrap();
    let actual = monitor.command_violation(commands, Watts::new(hard).unwrap());

    use Branch::{A, B};
    use FaultReason::{BranchCurrent, BranchPower, BranchVoltage, TotalPower};
    let [a, b] = commands;
    let rounded = a.heater_power.get() + b.heater_power.get();
    let rejects_total = rounded != 0.0 && rounded >= hard;
    let checks = [
        (a.current.get() > max_i[0], BranchCurrent(A)),
        (a.sense_voltage.get() > max_v[0], BranchVoltage(A)),
        (a.heater_power.get() > max_p[0], BranchPower(A)),
        (b.current.get() > max_i[1], BranchCurrent(B)),
        (b.sense_voltage.get() > max_v[1], BranchVoltage(B)),
        (b.heater_power.get() > max_p[1], BranchPower(B)),
        (rejects_total, TotalPower),
    ];
    let expected = checks
        .into_iter()
        .find_map(|(exceeds, reason)| exceeds.then_some(reason));
    assert_eq!(actual, expected);

    // For nonnegative binary64 components, a sum rounding to zero has
    // two zero components. The sign of a zero input is immaterial here.
    if rounded == 0.0 {
        assert!(a.heater_power.get() == 0.0 && b.heater_power.get() == 0.0);
    }
    if actual.is_none() {
        assert!(rounded == 0.0 || rounded < hard);
    }
    kani::cover!(actual.is_none() && rounded == 0.0);
    kani::cover!(actual.is_none() && rounded > 0.0);
    kani::cover!(actual == Some(TotalPower) && rounded.is_infinite());
}
