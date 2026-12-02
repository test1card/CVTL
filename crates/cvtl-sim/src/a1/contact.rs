//! Scenario-only model of the pressed OFHC/304 fixture joint.

use cvtl_core::units::Kelvin;
use cvtl_materials::{nist_conductivity_from_catalog, ThermalConductivityCurve};

use super::{CATALOG, MATERIAL};

const PRELOAD_N: f64 = 2500.0;
const REFERENCE_K: f64 = 300.0;
const REFERENCE_COMPLIANCE_UM_PER_N: f64 = 0.018265828;

// Temperature, differential axial contraction D (µm), compliance S (µm/N).
// D is referenced to 300 K, with 20 mm of copper. S uses a 24 mm M4 elastic
// length, 8.78 mm² thread area, and a package/bolt stiffness ratio of 3 at 300 K.
// Sources: NIST OFHC Copper (integrated expansion coefficient), NIST 304
// Stainless (linear expansion and Young's modulus), and NIST Monograph 177
// §6 (OFHC modulus). The steel modulus is held at E(5 K) below 5 K and E(293 K)
// above 293 K. Settlement is zero. The nominal area and bolt count cancel in
// the pressure ratio because they are fixed.
const JOINT: [[f64; 3]; 11] = [
    [4.2, 5.254415, 0.017191026],
    [20.0, 5.228072, 0.017199780],
    [40.0, 5.227474, 0.017105011],
    [57.0, 5.257010, 0.016945448],
    [77.0, 5.019092, 0.016957586],
    [100.0, 4.475484, 0.017013720],
    [150.0, 3.200264, 0.017239027],
    [200.0, 2.202812, 0.017542299],
    [250.0, 1.180121, 0.017891294],
    [293.0, 0.164704, 0.018246737],
    [REFERENCE_K, 0.0, REFERENCE_COMPLIANCE_UM_PER_N],
];

/// Shared temperature/pressure shape for the synthetic contact. The plant
/// and estimator each supply their own resistance normalization.
pub struct A1Contact {
    conductivity: ThermalConductivityCurve,
    reference_conductivity: f64,
}

pub(super) struct ContactSample {
    pub(super) force_n_per_bolt: f64,
    pub(super) shape: f64,
}

impl A1Contact {
    pub fn new() -> Result<Self, String> {
        let conductivity = nist_conductivity_from_catalog(MATERIAL, CATALOG)
            .map_err(|error| format!("Нет теплопроводности меди для стыка: {error:?}"))?
            .curve;
        let reference_conductivity = conductivity
            .value(Kelvin::new(REFERENCE_K).unwrap())
            .map_err(|error| format!("Не вычислена теплопроводность меди при 300 К: {error:?}"))?
            .get();
        Ok(Self {
            conductivity,
            reference_conductivity,
        })
    }

    pub fn shape(&self, stage2_k: f64, tf_k: f64) -> Result<f64, String> {
        Ok(self.sample(stage2_k, tf_k)?.shape)
    }

    pub(super) fn sample(&self, stage2_k: f64, tf_k: f64) -> Result<ContactSample, String> {
        if [stage2_k, tf_k]
            .iter()
            .any(|t| !(4.0..=REFERENCE_K).contains(t))
        {
            return Err("Температура стороны стыка вне диапазона 4–300 К".into());
        }
        let joint_k = stage2_k.midpoint(tf_k);
        let force_n_per_bolt = bolt_force_n(joint_k, PRELOAD_N)?;
        let conductivity = self
            .conductivity
            .value(Kelvin::new(joint_k).unwrap())
            .map_err(|error| {
                format!("Не вычислена теплопроводность меди при {joint_k} К: {error:?}")
            })?
            .get();
        Ok(ContactSample {
            force_n_per_bolt,
            shape: conductivity / self.reference_conductivity
                * (force_n_per_bolt / PRELOAD_N).sqrt(),
        })
    }
}

fn bolt_force_n(temperature_k: f64, preload_n: f64) -> Result<f64, String> {
    if !(JOINT[0][0]..=REFERENCE_K).contains(&temperature_k) {
        return Err("Температура модели стыка вне диапазона 4,2–300 К".into());
    }
    let upper = JOINT.partition_point(|row| row[0] <= temperature_k);
    let lower = (upper - 1).min(JOINT.len() - 2);
    let [t0, d0, s0] = JOINT[lower];
    let [t1, d1, s1] = JOINT[lower + 1];
    let fraction = (temperature_k - t0) / (t1 - t0);
    let contraction_um = d0 + fraction * (d1 - d0);
    let compliance_um_per_n = s0 + fraction * (s1 - s0);
    let force_n =
        (preload_n * REFERENCE_COMPLIANCE_UM_PER_N - contraction_um) / compliance_um_per_n;
    if !force_n.is_finite() || force_n <= 0.0 {
        return Err("Потерян прижим синтетического стыка".into());
    }
    Ok(force_n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preload_and_contact_shape_are_referenced_to_300_k() {
        let model = A1Contact::new().unwrap();
        assert!((bolt_force_n(300.0, PRELOAD_N).unwrap() - 2500.0).abs() < 1e-9);
        assert!((bolt_force_n(4.2, PRELOAD_N).unwrap() - 2351.0).abs() < 1.0);
        assert_eq!(model.shape(300.0, 300.0).unwrap(), 1.0);
        let shape = model.shape(70.0, 84.0).unwrap();
        assert!(shape > 1.0);
        assert_eq!(shape, model.shape(84.0, 70.0).unwrap());
    }

    #[test]
    fn invalid_temperature_and_loss_of_preload_are_rejected() {
        let model = A1Contact::new().unwrap();
        assert!(bolt_force_n(4.2, 100.0).is_err());
        assert!(bolt_force_n(4.0, PRELOAD_N).is_err());
        assert!(model.shape(300.1, 299.0).is_err());
        assert!(model.shape(f64::NAN, 200.0).is_err());
    }
}
