//! FORM-02. Exits successfully when the public API reproduces the lost increment.
use cvtl_core::units::{JoulesPerKilogramKelvin, Kelvin};
use cvtl_materials::HeatCapacityCurve;

fn main() {
    let points = [(1.0, 100.0), (2.0, 1.0), (3.0, 1.0)];
    let curve = HeatCapacityCurve::new(
        points
            .into_iter()
            .map(|(t, cp)| {
                (
                    Kelvin::new(t).unwrap(),
                    JoulesPerKilogramKelvin::new(cp).unwrap(),
                )
            })
            .collect(),
    )
    .expect("valid synthetic heat capacity table");

    let a = Kelvin::new(2.0).unwrap();
    let b = Kelvin::new(a.get().next_up()).unwrap();
    assert_eq!(curve.value(a).unwrap().get(), 1.0);
    assert_eq!(curve.value(b).unwrap().get(), 1.0);

    // On [2, 3] K the entire segment has cp = 1. Two adjacent binary64
    // numbers starting at 2 K differ by exactly 2^-51 K.
    let expected = b.get() - a.get();
    assert_eq!(expected.to_bits(), 0x3cc0_0000_0000_0000);
    let h_a = curve.integral(curve.bounds().0, a).unwrap().get();
    let h_b = curve.integral(curve.bounds().0, b).unwrap().get();
    let returned = curve.integral(a, b).unwrap().get();

    println!("T = [{:?}, {:?}] K, cp = 1 J/(kg K)", a.get(), b.get());
    println!("h(a) = {h_a:?} J/kg, h(b) = {h_b:?} J/kg");
    println!(
        "expected = {expected:e} J/kg (bits {:#018x})",
        expected.to_bits()
    );
    println!(
        "returned = {returned:e} J/kg (bits {:#018x})",
        returned.to_bits()
    );
    assert_eq!(h_a, 50.5);
    assert_eq!(h_b, 50.5);
    assert_eq!(returned.to_bits(), 0, "FORM-02 behavior has changed");
}
