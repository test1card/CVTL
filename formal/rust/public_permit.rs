// Reuse the repository's synthetic controller, profiles, frames and state transitions.
include!("../../crates/cvtl-safety/tests/supervisor.rs");

#[derive(Default)]
struct ControlAudit {
    reject: bool,
    candidates: Vec<(Duration, [Amperes; 2])>,
}

impl SafetyJournal for ControlAudit {
    fn record(&mut self, record: SafetyRecord<'_>) -> Result<(), JournalError> {
        if let SafetyRecord::Control { at, output, .. } = record {
            assert!(output.fault.is_none());
            let cvtl_control::Actuation::Drive(candidate) = output.action else {
                panic!("fixture must reach a nonzero Drive candidate");
            };
            assert!(candidate.iter().all(|i| i.get() > 0.0));
            self.candidates.push((at, candidate));
            if self.reject {
                return Err(JournalError);
            }
        }
        Ok(())
    }
}

#[test]
fn public_permit_checks_each_branch_boundary() {
    use std::cmp::Ordering;

    let input = frame(2);
    let base = ProtectionProfile::test_only_example();
    let mut baseline = running(&mut Journal::default());
    let mut audit = ControlAudit::default();
    baseline.observe(&input, &mut audit);
    let mut ctrl = controller();
    let tick = control_tick(&input, input.monotonic);
    let candidate = baseline
        .regulate(input.monotonic, &mut ctrl, tick, &mut audit)
        .currents
        .expect("baseline must issue a Drive pair");
    assert_eq!(audit.candidates, [(input.monotonic, candidate)]);
    let bounds = ctrl.command_bounds(candidate).unwrap();

    for (i, branch) in [Branch::A, Branch::B].into_iter().enumerate() {
        let bound = bounds[i];
        for (value, reason) in [
            (bound.current.get(), FaultReason::BranchCurrent(branch)),
            (bound.sense_voltage.get(), FaultReason::BranchVoltage(branch)),
            (bound.heater_power.get(), FaultReason::BranchPower(branch)),
        ] {
            for (limit, ordering) in [
                (value.next_down(), Ordering::Less),
                (value, Ordering::Equal),
                (value.next_up(), Ordering::Greater),
            ] {
                for reject_record in [false, true] {
                    let mut profile = base.clone();
                    match reason {
                        FaultReason::BranchCurrent(_) => profile.max_current_a[i] = a(limit),
                        FaultReason::BranchVoltage(_) => {
                            profile.max_voltage_v[i] = Volts::new(limit).unwrap()
                        }
                        FaultReason::BranchPower(_) => profile.max_branch_power_w[i] = w(limit),
                        _ => unreachable!(),
                    }
                    let mut s = running_with_profile(&mut Journal::default(), profile);
                    let mut audit = ControlAudit {
                        reject: reject_record,
                        ..Default::default()
                    };
                    assert!(matches!(
                        s.observe(&input, &mut audit).permit,
                        HeatPermit::Limit(_)
                    ));
                    let mut ctrl = controller();
                    let decision = s.regulate(input.monotonic, &mut ctrl, tick, &mut audit);
                    assert_eq!(audit.candidates, [(input.monotonic, candidate)]);
                    let fault = if reject_record {
                        Some(FaultReason::JournalFailure)
                    } else if ordering == Ordering::Less {
                        Some(reason)
                    } else {
                        None
                    };
                    assert_eq!(s.fault_reason(), fault);
                    if fault.is_some() {
                        assert_eq!(s.state(), MachineState::FaultLatched);
                        assert!(matches!(decision.effect, Some(Effect::DisableBoth(_))));
                        assert_eq!(decision.currents, None);
                    } else {
                        assert_eq!(s.state(), MachineState::Running);
                        assert_eq!(decision.effect, None);
                        assert_eq!(decision.currents, Some(candidate));
                    }
                    let repeat = s.regulate(input.monotonic, &mut ctrl, tick, &mut audit);
                    assert_eq!(repeat.currents, None);
                    assert_eq!(audit.candidates.len(), 1);
                    assert_eq!(s.state(), MachineState::FaultLatched);
                    if fault.is_none() {
                        assert!(matches!(repeat.effect, Some(Effect::DisableBoth(_))));
                        assert_eq!(s.fault_reason(), Some(FaultReason::ControllerFailure));
                    } else {
                        assert_eq!(repeat.effect, None);
                        assert_eq!(s.fault_reason(), fault);
                    }
                }
            }
        }
    }
}

#[test]
fn public_permit_uses_current_observation_time_and_phase_limit() {
    let profile = ProtectionProfile {
        phase_power_limits_w: [w(0.25), w(0.75), w(3.0)],
        ..ProtectionProfile::test_only_example()
    };
    let mut by_phase = Vec::new();
    for (phase, expected) in [
        (CoolingPhase::Cooling, w(0.25)),
        (CoolingPhase::Stable, w(0.75)),
        (CoolingPhase::Warming, w(3.0)),
    ] {
        let mut pair = None;
        for caller_permit in [HeatPermit::Inhibit, HeatPermit::Limit(w(30.0))] {
            let mut s = running_with_profile(&mut Journal::default(), profile.clone());
            let mut audit = ControlAudit::default();
            let mut input = frame(2);
            input.cooling_phase = phase;
            let decision = s.observe(&input, &mut audit);
            assert!(matches!(decision.permit, HeatPermit::Limit(w) if w == expected));
            let mut ctrl = controller();
            let tick = Tick {
                permit: caller_permit,
                ..control_tick(&input, input.monotonic)
            };
            let issued = s.regulate(input.monotonic, &mut ctrl, tick, &mut audit)
                .currents
                .unwrap();
            assert_eq!(audit.candidates, [(input.monotonic, issued)]);
            let [a, b] = ctrl.command_bounds(issued).unwrap();
            assert!((a.heater_power.get() + b.heater_power.get()).next_up() <= expected.get());
            if let Some(first) = pair.replace(issued) {
                assert_eq!(issued, first);
            }
        }
        by_phase.push(pair.unwrap());
    }
    // At least the tightest cap changed the currents at this demand.
    assert_ne!(by_phase[0], by_phase[2]);

    // A replacement observation one nanosecond later revokes the first permit.
    let mut s = running_with_profile(&mut Journal::default(), profile);
    let mut audit = ControlAudit::default();
    let old = frame(2);
    let mut replacement = old.clone();
    replacement.monotonic += Duration::from_nanos(1);
    replacement.temperatures.as_mut().unwrap().measured_at = replacement.monotonic;
    for input in [&old, &replacement] {
        assert!(matches!(
            s.observe(input, &mut audit).permit,
            HeatPermit::Limit(_)
        ));
    }
    let mut ctrl = controller();
    let stale = s.regulate(
        old.monotonic,
        &mut ctrl,
        control_tick(&old, old.monotonic),
        &mut audit,
    );
    assert_eq!(stale.currents, None);
    assert!(matches!(stale.effect, Some(Effect::DisableBoth(_))));
    assert_eq!(s.fault_reason(), Some(FaultReason::ControllerFailure));
    let latest = s.regulate(
        replacement.monotonic,
        &mut ctrl,
        control_tick(&replacement, replacement.monotonic),
        &mut audit,
    );
    assert_eq!(latest.currents, None);
    assert_eq!(latest.effect, None);
    assert!(audit.candidates.is_empty());
}

#[test]
fn sense_voltage_can_round_down() {
    // The existing controller fixture uses 11 ohms as the upper resistance.
    // The exact product is 5.5 + 11 * 2^-53. The adjacent binary64 value
    // above 5.5 is 5.5 + 8 * 2^-53, below the exact product.
    let current = a(0.5_f64.next_up());
    let [bound, _] = controller().command_bounds([current, a(0.0)]).unwrap();
    assert_eq!(bound.current, current);
    assert_eq!(bound.sense_voltage.get(), 5.5_f64.next_up());
}
