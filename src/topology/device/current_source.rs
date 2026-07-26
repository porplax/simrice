use crate::PinMap;
use crate::nodal_matrix::NodalMatrix;
use crate::topology::{ElementKind, LargeSignalStampable};

#[derive(Default)]
pub struct CurrentSource {
    pub label: String,
    pub pins: PinMap,
    pub current: f64,
}

impl CurrentSource {
    fn get_pins(&self) -> (usize, usize) {
        let positive = self
            .pins
            .get("positive")
            .expect("Current source must have a positive pin");
        let negative = self
            .pins
            .get("negative")
            .expect("Current source must have a negative pin");
        (*positive, *negative)
    }

    fn stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        let (positive, negative) = self.get_pins();
        nodal_matrix.new_current_equation(positive, negative, self.current);
    }
}

impl LargeSignalStampable for CurrentSource {
    fn transient_stamp(&mut self, nodal_matrix: &mut NodalMatrix, _delta_t: f64) {
        self.stamp(nodal_matrix);
    }

    fn initial_stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        self.stamp(nodal_matrix);
    }

    fn get_kind(&self) -> &ElementKind {
        &ElementKind::CurrentSource
    }

    fn get_label(&self) -> &String {
        &self.label
    }

    fn get_pin_map(&self) -> &PinMap {
        &self.pins
    }
}
