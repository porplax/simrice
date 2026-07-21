use crate::PinMap;
use crate::nodal_matrix::NodalMatrix;
use crate::stampable::{ElementKind, Stampable};
use nalgebra::DVector;

pub struct PNJunctionDiode {
    pub label: String,
    pub pins: PinMap,
    pub emission_coefficient: f64,
    pub saturation_current: f64,
    /// Conductance stamped in parallel with the nonlinear P-N junction.
    pub gmin: f64,
    pub previous_voltage: f64,
    pub(crate) iteration_voltage: f64,
}

impl PNJunctionDiode {
    /// A small shunt that prevents a floating, reverse-biased junction from
    /// making the nodal matrix singular.
    pub const DEFAULT_GMIN: f64 = 1e-12;
    const MAX_EXPONENT: f64 = 40.0;
    const MAX_NEWTON_VOLTAGE_STEP: f64 = 0.1;
}

impl Default for PNJunctionDiode {
    fn default() -> Self {
        Self {
            label: String::new(),
            pins: PinMap::default(),
            emission_coefficient: 0.0,
            saturation_current: 0.0,
            gmin: Self::DEFAULT_GMIN,
            previous_voltage: 0.0,
            iteration_voltage: 0.0,
        }
    }
}

impl PNJunctionDiode {
    fn get_pins(&self) -> (usize, usize) {
        let anode = self
            .pins
            .get("anode")
            .expect("PN junction diode must have an anode pin");
        let cathode = self
            .pins
            .get("cathode")
            .expect("PN junction diode must have a cathode pin");
        (*anode, *cathode)
    }

    fn get_voltage_drop(&self, rhs: &DVector<f64>) -> f64 {
        let (anode, cathode) = self.get_pins();

        let anode_voltage = if anode == 0 { 0.0 } else { rhs[anode - 1] };
        let cathode_voltage = if cathode == 0 { 0.0 } else { rhs[cathode - 1] };

        anode_voltage - cathode_voltage
    }

    fn get_thermal_voltage(&self) -> f64 {
        0.025865
    }

    fn limit_iteration_voltage(&self, proposed_voltage: f64, nvt: f64) -> f64 {
        // Limit the Newton step first, then cap the exponential argument.
        // This replaces the artificial 0.1 V initial bias and prevents both
        // overflow and a large first Newton step from destabilizing the solution.
        let step = (proposed_voltage - self.iteration_voltage).clamp(
            -Self::MAX_NEWTON_VOLTAGE_STEP,
            Self::MAX_NEWTON_VOLTAGE_STEP,
        );
        (self.iteration_voltage + step).min(Self::MAX_EXPONENT * nvt)
    }
}

impl Stampable for PNJunctionDiode {
    fn transient_stamp(&mut self, nodal_matrix: &mut NodalMatrix, _delta_t: f64) {
        let (anode, cathode) = self.get_pins();
        let nvt = self.emission_coefficient * self.get_thermal_voltage();

        if nvt == 0.0 {
            return;
        }

        let exp_term = f64::exp(self.iteration_voltage / nvt);
        let current = self.saturation_current * (exp_term - 1.0);
        let conductance = self.saturation_current / nvt * exp_term;
        let current_equivalent = current - conductance * self.iteration_voltage;

        // gmin is a resistor, so it changes only the matrix conductance; it
        // has no current-source intercept in the linearized equation.
        nodal_matrix.new_conductance_equation(anode, cathode, conductance + self.gmin);
        nodal_matrix.new_current_equation(anode, cathode, -current_equivalent);
    }

    fn initial_stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        let (anode, cathode) = self.get_pins();
        nodal_matrix.new_short_circuit_equation(anode, cathode);
    }

    fn update_state(&mut self, _nodal_matrix: &mut NodalMatrix, solution: &DVector<f64>) {
        self.previous_voltage = self.get_voltage_drop(solution);
        self.iteration_voltage = self.previous_voltage;
    }

    fn update_nonlinear_state(&mut self, solution: &DVector<f64>) {
        let nvt = self.emission_coefficient * self.get_thermal_voltage();
        if nvt > 0.0 && nvt.is_finite() {
            self.iteration_voltage =
                self.limit_iteration_voltage(self.get_voltage_drop(solution), nvt);
        }
    }

    fn get_kind(&self) -> &ElementKind {
        &ElementKind::PNJunctionDiode
    }

    fn get_label(&self) -> &String {
        &self.label
    }

    fn get_pin_map(&self) -> &PinMap {
        &self.pins
    }
}
