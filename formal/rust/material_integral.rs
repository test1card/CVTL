//! FORM-02. Check all sixteen binary64 successors of 2 K on one synthetic cp table.
//! On [2, 3] K the exact cp is constant at 1 J/(kg K). The prefix at 2 K is
//! exactly 50.5 J/kg. One ULP at this prefix is sixteen times one ULP at 2 K.
//! The eighth successor gives a halfway sum that rounds to the even prefix.
//!
//! The crate alias resolves the original materials module's cvtl_core::units import.
//! All reachable unit, constructor, lookup and integration code comes from production.
//! The unwinding assertions stay enabled for this three-row table.
//!
//! Checked source SHA-256:
//! - cvtl-core/src/units.rs: d13479abb44c6e71de584fc275813b49e1423ffce8d9969eea076899afa6b477
//! - cvtl-materials/src/lib.rs: af7db1b24b62b7a3abbc978d85ec6ead1f1d38d96c757c9506756fb295accacf
//! - cvtl-materials/src/lakeshore.rs: a89735664ce774028d80b4fda7a8642702f379e897b4bdb1a2fa4199c9700722
//!
//! From the repository root with Kani 0.68.0 on PATH:
//! RUSTFLAGS=--edition=2021 kani formal/rust/material_integral.rs --target-dir /tmp/cvtl-material-kani
#![allow(dead_code, unused_imports)]

extern crate self as cvtl_core;

#[path = "../../crates/cvtl-core/src/units.rs"]
pub mod units;
#[path = "../../crates/cvtl-materials/src/lib.rs"]
mod materials;

use materials::HeatCapacityCurve;
use units::{JoulesPerKilogramKelvin, Kelvin};

#[kani::proof]
#[kani::unwind(12)]
fn quantized_enthalpy_near_two_kelvin() {
    let point = |t, cp| (Kelvin::new(t).unwrap(), JoulesPerKilogramKelvin::new(cp).unwrap());
    let curve = HeatCapacityCurve::new(vec![point(1.0, 100.0), point(2.0, 1.0), point(3.0, 1.0)])
        .unwrap();
    let offset = u64::from((kani::any::<u8>() & 15) + 1);
    let a = Kelvin::new(2.0).unwrap();
    let b = Kelvin::new(f64::from_bits(a.get().to_bits() + offset)).unwrap();
    let exact = b.get() - a.get();
    assert_eq!(exact, offset as f64 / (1_u64 << 51) as f64);
    assert!(exact > 0.0);
    assert_eq!(curve.value(a).unwrap().get(), 1.0);
    assert_eq!(curve.value(b).unwrap().get(), 1.0);
    let returned = curve.integral(a, b).unwrap().get();
    let prefix_ulp = 1.0 / (1_u64 << 47) as f64;
    let expected: f64 = if offset <= 8 { 0.0 } else { prefix_ulp };
    assert_eq!(returned.to_bits(), expected.to_bits());
}
