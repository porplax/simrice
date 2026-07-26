use crate::topology::{ElementKind, LargeSignalStampable};
use crate::{NodalMatrix, PinMap};
use nalgebra::DVector;

pub struct NChannelJFETTransistor {
    pub label: String,
    pub pins: PinMap,
    pub emission_coefficient: f64,
    pub saturation_current: f64,
    pub lsr_emission_coefficient: f64,
    pub recombination_current_parameter: f64,
    /// Channel coefficient in amperes per volt squared.
    pub beta: f64,
    /// Gate-source cutoff voltage. This is normally negative for an N-JFET.
    pub pinch_off_voltage: f64,
    /// Channel-length modulation coefficient in inverse volts.
    pub channel_length_modulation: f64,
    /// Small conductance in parallel with each gate P-N junction.
    pub gmin: f64,
    pub(crate) gate_source_iteration_voltage: f64,
    pub(crate) gate_drain_iteration_voltage: f64,
    pub(crate) drain_source_iteration_voltage: f64,
}

impl Default for NChannelJFETTransistor {
    fn default() -> Self {
        Self {
            label: String::new(),
            pins: PinMap::default(),
            emission_coefficient: 1.0,
            saturation_current: 1e-14,
            lsr_emission_coefficient: 2.0,
            recombination_current_parameter: 0.0,
            beta: 0.0,
            pinch_off_voltage: -2.0,
            channel_length_modulation: 0.0,
            gmin: Self::DEFAULT_GMIN,
            gate_source_iteration_voltage: 0.0,
            gate_drain_iteration_voltage: 0.0,
            drain_source_iteration_voltage: 0.0,
        }
    }
}

impl NChannelJFETTransistor {
    pub const DEFAULT_GMIN: f64 = 1e-12;
    const MAX_EXPONENT: f64 = 40.0;
    const MAX_NEWTON_VOLTAGE_STEP: f64 = 0.1;
    const THERMAL_VOLTAGE: f64 = 0.025865;

    fn get_pins(&self) -> (usize, usize, usize) {
        let gate = self
            .pins
            .get("gate")
            .expect("JFET Transistor must have a gate pin");
        let drain = self
            .pins
            .get("drain")
            .expect("JFET Transistor must have a drain pin");
        let source = self
            .pins
            .get("source")
            .expect("JFET Transistor must have a source pin");
        (*gate, *drain, *source)
    }

    fn get_gate_drain_voltage_drop(&self, rhs: &DVector<f64>) -> f64 {
        let (gate, drain, _) = self.get_pins();

        let gate_voltage = if gate == 0 { 0.0 } else { rhs[gate - 1] };
        let drain_voltage = if drain == 0 { 0.0 } else { rhs[drain - 1] };

        gate_voltage - drain_voltage
    }

    fn get_gate_source_voltage_drop(&self, rhs: &DVector<f64>) -> f64 {
        let (gate, _, source) = self.get_pins();

        let gate_voltage = if gate == 0 { 0.0 } else { rhs[gate - 1] };
        let source_voltage = if source == 0 { 0.0 } else { rhs[source - 1] };

        gate_voltage - source_voltage
    }

    fn get_drain_source_voltage_drop(&self, rhs: &DVector<f64>) -> f64 {
        let (_, drain, source) = self.get_pins();
        let drain_voltage = if drain == 0 { 0.0 } else { rhs[drain - 1] };
        let source_voltage = if source == 0 { 0.0 } else { rhs[source - 1] };

        drain_voltage - source_voltage
    }

    /// Returns `(Id, gm, gds)` for the N-channel Shockley JFET model.
    /// `Id` is positive from drain to source; the model assumes `Vds >= 0`.
    fn channel_linearization(&self) -> (f64, f64, f64) {
        let vgs = self.gate_source_iteration_voltage;
        let vds = self.drain_source_iteration_voltage;
        let beta = self.beta.max(0.0);
        let lambda = self.channel_length_modulation.max(0.0);
        let overdrive = vgs - self.pinch_off_voltage;

        if !beta.is_finite() || !lambda.is_finite() || overdrive <= 0.0 {
            return (0.0, 0.0, 0.0);
        }

        if vds < overdrive {
            // Ohmic/linear region: Id = beta(2*Vov*Vds - Vds^2)(1 + lambda*Vds)
            let base_current = beta * (2.0 * overdrive * vds - vds * vds);
            let base_gm = 2.0 * beta * vds;
            let base_gds = 2.0 * beta * (overdrive - vds);
            (
                base_current * (1.0 + lambda * vds),
                base_gm * (1.0 + lambda * vds),
                base_gds * (1.0 + lambda * vds) + lambda * base_current,
            )
        } else {
            // Pinch-off/saturation region: Id = beta*Vov^2(1 + lambda*Vds)
            let base_current = beta * overdrive * overdrive;
            (
                base_current * (1.0 + lambda * vds),
                2.0 * beta * overdrive * (1.0 + lambda * vds),
                lambda * base_current,
            )
        }
    }

    fn limit_iteration_voltage(
        &self,
        current_voltage: f64,
        proposed_voltage: f64,
        nvt: f64,
    ) -> f64 {
        // Limit the Newton step first, then cap the exponential argument.
        // This replaces the artificial 0.1 V initial bias and prevents both
        // overflow and a large first Newton step from destabilizing the solution.
        let step = (proposed_voltage - current_voltage).clamp(
            -Self::MAX_NEWTON_VOLTAGE_STEP,
            Self::MAX_NEWTON_VOLTAGE_STEP,
        );
        (current_voltage + step).min(Self::MAX_EXPONENT * nvt)
    }
}

impl LargeSignalStampable for NChannelJFETTransistor {
    fn transient_stamp(&mut self, nodal_matrix: &mut NodalMatrix, _delta_t: f64) {
        let (gate, drain, source) = self.get_pins();
        let nvt = self.emission_coefficient * Self::THERMAL_VOLTAGE;

        if nvt > 0.0 && nvt.is_finite() {
            let gate_source_exp_term = f64::exp(self.gate_source_iteration_voltage / nvt);
            let gate_source_current = self.saturation_current * (gate_source_exp_term - 1.0);
            let gate_source_conductance = self.saturation_current / nvt * gate_source_exp_term;
            let gate_source_current_equivalent =
                gate_source_current - gate_source_conductance * self.gate_source_iteration_voltage;

            let gate_drain_exp_term = f64::exp(self.gate_drain_iteration_voltage / nvt);
            let gate_drain_current = self.saturation_current * (gate_drain_exp_term - 1.0);
            let gate_drain_conductance = self.saturation_current / nvt * gate_drain_exp_term;
            let gate_drain_current_equivalent =
                gate_drain_current - gate_drain_conductance * self.gate_drain_iteration_voltage;

            nodal_matrix.new_conductance_equation(
                gate,
                source,
                gate_source_conductance + self.gmin,
            );
            nodal_matrix.new_current_equation(gate, source, -gate_source_current_equivalent);
            nodal_matrix.new_conductance_equation(gate, drain, gate_drain_conductance + self.gmin);
            nodal_matrix.new_current_equation(gate, drain, -gate_drain_current_equivalent);
        } else {
            // Preserve the DC path provided by gmin even when the junction
            // parameters are disabled or invalid.
            nodal_matrix.new_conductance_equation(gate, source, self.gmin);
            nodal_matrix.new_conductance_equation(gate, drain, self.gmin);
        }

        let (drain_current, transconductance, output_conductance) = self.channel_linearization();
        let current_equivalent = drain_current
            - transconductance * self.gate_source_iteration_voltage
            - output_conductance * self.drain_source_iteration_voltage;

        // Id = gm*Vgs + gds*Vds + Ieq. The first term is a VCCS,
        // the second a drain-source conductance, and Ieq is the Newton
        // intercept represented by an independent current source.
        nodal_matrix.new_conductance_equation(drain, source, output_conductance);
        nodal_matrix.new_voltage_controlled_current_equation(
            drain,
            source,
            gate,
            source,
            transconductance,
        );
        nodal_matrix.new_current_equation(drain, source, -current_equivalent);
    }

    fn initial_stamp(&mut self, nodal_matrix: &mut NodalMatrix) {
        // At the initial zero-bias guess both gate junctions are reverse/off
        // and the channel is cut off. Stamp those finite shunts rather than
        // shorting all three terminals together.
        self.transient_stamp(nodal_matrix, 0.0);
    }

    fn update_state(&mut self, _nodal_matrix: &mut NodalMatrix, solution: &DVector<f64>) {
        self.gate_source_iteration_voltage = self.get_gate_source_voltage_drop(solution);
        self.gate_drain_iteration_voltage = self.get_gate_drain_voltage_drop(solution);
        self.drain_source_iteration_voltage = self.get_drain_source_voltage_drop(solution);
    }

    fn update_nonlinear_state(&mut self, solution: &DVector<f64>) {
        let nvt = self.emission_coefficient * Self::THERMAL_VOLTAGE;
        if nvt > 0.0 && nvt.is_finite() {
            self.gate_source_iteration_voltage = self.limit_iteration_voltage(
                self.gate_source_iteration_voltage,
                self.get_gate_source_voltage_drop(solution),
                nvt,
            );
            self.gate_drain_iteration_voltage = self.limit_iteration_voltage(
                self.gate_drain_iteration_voltage,
                self.get_gate_drain_voltage_drop(solution),
                nvt,
            );
            self.drain_source_iteration_voltage = self.get_drain_source_voltage_drop(solution);
        }
    }

    fn get_kind(&self) -> &ElementKind {
        &ElementKind::JFETTransistor
    }

    fn get_label(&self) -> &String {
        &self.label
    }

    fn get_pin_map(&self) -> &PinMap {
        &self.pins
    }
}
