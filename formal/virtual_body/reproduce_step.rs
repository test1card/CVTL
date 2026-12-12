//! Offline witnesses from the integration's pure thermal solver.
//! Each assertion describes the observed implementation on the tested toolchain.
#[allow(dead_code)]
#[path = "../../integrations/cryodaq2-cvtl-plugin/plugin/src/physics.rs"]
mod physics;

use physics::{effective_enthalpy_j, BridgeModel, MaterialKind, VirtualBody};

fn upper_endpoint() {
    let power = 2.0;
    let cap = 1.0;
    let bridge = BridgeModel::Constant {
        conductance_w_per_k: 1.0,
    };
    let mut body = VirtualBody::new(MaterialKind::CopperOfhc, 1.0, power, bridge, 320.0);
    let h_before = body.enthalpy_j();
    let flow = body.step_bounded(319.0, 1.0, 0.0, cap);
    let dh = body.enthalpy_j() - h_before;
    println!(
        "T = {} K, enthalpy change = {dh} J, q_max = {cap} W, returned = {flow} W",
        body.temperature_k()
    );
    assert_eq!(body.temperature_k(), 320.0);
    assert_eq!(dh, 0.0);
    assert_eq!(flow, power);
    assert!(flow > cap);
}

fn decreasing_bridge_flow() {
    // The UI's exponent on signed flow, then a negative exponent on positive flow.
    let cases = [(1.8, 320.0, 10.0, 20.0), (-2.0, 10.0, 50.0, 60.0)];
    for (exponent, port, first, second) in cases {
        let bridge = BridgeModel::CryogenicContact {
            g_at_20k_w_per_k: 1.0,
            exponent,
        };
        let q1 = bridge.flow_w(first, port);
        let q2 = bridge.flow_w(second, port);
        println!(
            "bridge exponent {exponent}, port {port} K: q({first}) = {q1} W, q({second}) = {q2} W"
        );
        assert!(q2 < q1);
        if exponent < 0.0 {
            assert!(q2 > 0.0);
        }
    }
}

fn decreasing_enthalpy() {
    // Positive capacity floor and allowed body mass; use two adjacent binary64 temperatures.
    let t = 5.0_f64;
    let next = t.next_up();
    let h = |temperature| effective_enthalpy_j(MaterialKind::Aluminum6061, 1.0, 0.001, temperature);
    let (h1, h2) = (h(t), h(next));
    println!(
        "Al6061 H({t:?} K) = {h1:?} J, H({next:?} K) = {h2:?} J, change = {:e} J",
        h2 - h1
    );
    assert!(h2 < h1);
}

fn main() {
    upper_endpoint();
    decreasing_bridge_flow();
    decreasing_enthalpy();
}
