use crate::PinMap;
use crate::nodal_matrix::NodalMatrix;
use crate::topology::{ElementKind, LargeSignalStampable};
use nalgebra::DVector;

#[derive(Default)]
pub struct Inductor {
    pub label: String,
    pub pins: PinMap,
    pub inductance: f64,
    pub previous_current: f64,
}

impl Inductor {
    fn get_pins(&self) -> (usize, usize) {
        let start = self
            .pins
            .get("start")
            .expect("Inductor must have a start pin");
        let end = self.pins.get("end").expect("Inductor must have an end pin");
        (*start, *end)
    }

    fn get_voltage_equivalent(&self, dt: f64) -> f64 {
        -self.get_resistance_equivalent(dt).unwrap() * self.previous_current
    }

    fn get_resistance_equivalent(&self, dt: f64) -> Result<f64, &'static str> {
        if self.inductance == 0.0 {
            return Err("Inductor has zero inductance");
        } else if dt == 0.0 {
            return Err("Time step must be non-zero");
        }
        Ok(self.inductance / dt)
    }
}

impl LargeSignalStampable for Inductor {
    fn transient_stamp(&mut self, nodal_matrix: &mut NodalMatrix, delta_t: f64) {
        let (start, end) = self.get_pins();
        let voltage = self.get_voltage_equivalent(delta_t);
        let resistance = self.get_resistance_equivalent(delta_t).unwrap();

        nodal_matrix.new_voltage_equation(self.get_label(), start, end, voltage);
        nodal_matrix.new_controlling_equation(self.get_label(), -resistance);
    }

    fn initial_stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        let (start, end) = self.get_pins();
        nodal_matrix.new_voltage_equation_with_fixed_current(self.get_label(), end, start);
    }

    fn update_state(&mut self, nodal_matrix: &mut NodalMatrix, solution: &DVector<f64>) {
        let currents = solution.rows_range(nodal_matrix.dim_of_nodes..);
        let index: usize = nodal_matrix.get_voltage_source_index(self.get_label());
        self.previous_current = currents[index];
    }

    fn get_kind(&self) -> &ElementKind {
        &ElementKind::Inductor
    }

    fn get_label(&self) -> &String {
        &self.label
    }

    fn get_pin_map(&self) -> &PinMap {
        &self.pins
    }
}
