use crate::PinMap;
use crate::nodal_matrix::NodalMatrix;
use crate::topology::{ElementKind, LargeSignalStampable};

#[derive(Default)]
pub struct Resistor {
    pub label: String,
    pub pins: PinMap,
    pub resistance: f64,
}

impl Resistor {
    fn get_pins(&self) -> (usize, usize) {
        let start = self
            .pins
            .get("start")
            .expect("Resistor must have a start pin");
        let end = self.pins.get("end").expect("Resistor must have an end pin");
        (*start, *end)
    }

    fn stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        let (start, end) = self.get_pins();
        let conductance: f64 = 1.0 / self.resistance;
        nodal_matrix.new_conductance_equation(start, end, conductance);
    }
}

impl LargeSignalStampable for Resistor {
    fn transient_stamp(&mut self, nodal_matrix: &mut NodalMatrix, _delta_t: f64) {
        self.stamp(nodal_matrix);
    }

    fn initial_stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        self.stamp(nodal_matrix);
    }

    fn get_kind(&self) -> &ElementKind {
        &ElementKind::Resistor
    }

    fn get_label(&self) -> &String {
        &self.label
    }

    fn get_pin_map(&self) -> &PinMap {
        &self.pins
    }
}
