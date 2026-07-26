use crate::PinMap;
use crate::nodal_matrix::NodalMatrix;
use crate::topology::{ElementKind, LargeSignalStampable};
use nalgebra::DVector;

#[derive(Default)]
pub struct Capacitor {
    pub label: String,
    pub pins: PinMap,
    pub capacitance: f64,
    pub previous_voltage: f64,
}

impl Capacitor {
    fn get_pins(&self) -> (usize, usize) {
        let start = self
            .pins
            .get("start")
            .expect("Capacitor must have a start pin");
        let end = self
            .pins
            .get("end")
            .expect("Capacitor must have an end pin");
        (*start, *end)
    }

    fn get_voltage_drop(&self, rhs: &DVector<f64>) -> f64 {
        let (start, end) = self.get_pins();
        let (mut start_voltage, mut end_voltage) = (0.0, 0.0);

        if start != 0 {
            start_voltage = rhs[start - 1];
        }

        if end != 0 {
            end_voltage = rhs[end - 1];
        }

        (start_voltage - end_voltage).abs()
    }

    fn get_conductance_equivalent(&self, dt: f64) -> Result<f64, &'static str> {
        if self.capacitance == 0.0 {
            return Err("Capacitor has zero capacitance");
        } else if dt == 0.0 {
            return Err("Time step must be non-zero");
        }
        Ok(self.capacitance / dt)
    }

    fn get_current_equivalent(&self, dt: f64) -> f64 {
        self.get_conductance_equivalent(dt).unwrap() * self.previous_voltage
    }
}

impl LargeSignalStampable for Capacitor {
    fn transient_stamp(&mut self, nodal_matrix: &mut NodalMatrix, delta_t: f64) {
        let (start, end) = self.get_pins();
        let conductance = self.get_conductance_equivalent(delta_t).unwrap();
        let current = self.get_current_equivalent(delta_t);

        nodal_matrix.new_conductance_equation(start, end, conductance);
        nodal_matrix.new_current_equation(start, end, current);
    }

    fn initial_stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        let (start, end) = self.get_pins();
        nodal_matrix.new_short_circuit_equation(start, end);
    }

    fn update_state(&mut self, _nodal_matrix: &mut NodalMatrix, solution: &DVector<f64>) {
        self.previous_voltage = self.get_voltage_drop(solution);
    }

    fn get_kind(&self) -> &ElementKind {
        &ElementKind::Capacitor
    }

    fn get_label(&self) -> &String {
        &self.label
    }

    fn get_pin_map(&self) -> &PinMap {
        &self.pins
    }
}
