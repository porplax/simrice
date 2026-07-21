#![allow(clippy::needless_update)]
#![allow(clippy::toplevel_ref_arg)]

pub mod circuit;
pub mod nodal_matrix;
pub mod stampable;

use ahash::AHashMap;
use circuit::Circuit;
use nalgebra::DVector;
pub use nodal_matrix::NodalMatrix;

#[derive(Default)]
/// A [`AHashMap`](AHashMap) of pins to their labels. Performant and effective due to weak hashing.
/// (Does not assert correctness of names or retain a direction)
pub struct PinMap {
    map: AHashMap<String, usize>,
}

impl PinMap {
    /// Generates a new [`PinMap`] from a list of `(label, pin)` pairs.
    pub fn from_pairs(pairs: Vec<(String, usize)>) -> Self {
        Self {
            map: pairs.into_iter().collect(),
        }
    }

    /// Inserts a new `(label, pin)` pair into the [`PinMap`].
    pub fn insert(&mut self, label: String, pin: usize) {
        self.map.insert(label, pin);
    }

    /// Returns a pin associated with a given label.
    pub fn get(&self, label: &str) -> Option<&usize> {
        self.map.get(label)
    }

    /// Returns true if the [`PinMap`] contains a pin associated with a given label.
    pub fn contains(&self, label: &str) -> bool {
        self.map.contains_key(label)
    }
}

#[derive(Default)]
pub struct PinMapBuilder {
    map: PinMap,
}

impl PinMapBuilder {
    pub fn new() -> Self {
        Self {
            map: PinMap::default(),
        }
    }

    pub fn insert(mut self, label: &str, pin: usize) -> Self {
        self.map.insert(label.to_string(), pin);
        self
    }

    pub fn build(self) -> PinMap {
        self.map
    }
}

pub struct NewtonRaphsonOptions {
    tolerance: f64,
    max_iterations: usize,
}

pub fn solve(nodal_matrix: &mut NodalMatrix, circuit: &mut Circuit) -> DVector<f64> {
    let solution = nodal_matrix
        .variables()
        .lu()
        .solve(&nodal_matrix.constants())
        .unwrap();
    nodal_matrix.clear();
    circuit.update_state(nodal_matrix, &solution);
    solution
}

pub fn newton_raphson_solve(
    nodal_matrix: &mut NodalMatrix,
    circuit: &mut Circuit,
    newton_raphson_options: &NewtonRaphsonOptions,
    delta_t: f64,
) -> DVector<f64> {
    let mut x = DVector::zeros(nodal_matrix.dim_of_nodes + nodal_matrix.dim_of_voltage_sources);
    let mut has_previous_iteration = false;

    for _ in 0..newton_raphson_options.max_iterations {
        nodal_matrix.clear();
        for element in circuit.get_elements_mut() {
            element.transient_stamp(nodal_matrix, delta_t);
        }

        let x_next = nodal_matrix
            .variables()
            .lu()
            .solve(&nodal_matrix.constants())
            .unwrap();
        let max_change = (&x_next - &x).abs().max();

        // Only nonlinear devices consume this. Dynamic elements must retain
        // their previous-timestep state until the step has converged.
        circuit.update_nonlinear_state(&x_next);
        x = x_next;

        // `x` starts as a placeholder, not necessarily the previous
        // operating point. Always perform a second stamp so convergence is
        // measured between two real Newton solutions.
        if has_previous_iteration && max_change < newton_raphson_options.tolerance {
            break;
        }
        has_previous_iteration = true;
    }

    circuit.update_state(nodal_matrix, &x);
    nodal_matrix.clear();
    x
}

pub fn initial_state_solve(circuit: &mut Circuit, nodal_matrix: &mut NodalMatrix) -> DVector<f64> {
    for element in circuit.get_elements_mut() {
        element.initial_stamp(nodal_matrix);
    }
    solve(nodal_matrix, circuit)
}

pub fn transient_step(
    circuit: &mut Circuit,
    nodal_matrix: &mut NodalMatrix,
    newton_raphson_options: &NewtonRaphsonOptions,
    delta: f64,
) -> DVector<f64> {
    for element in circuit.get_elements_mut() {
        element.transient_stamp(nodal_matrix, delta);
    }
    newton_raphson_solve(nodal_matrix, circuit, newton_raphson_options, delta)
}

pub fn transient_span(
    circuit: &mut Circuit,
    nodal_matrix: &mut NodalMatrix,
    newton_raphson_options: &NewtonRaphsonOptions,
    seconds: f64,
    delta: f64,
) -> Vec<DVector<f64>> {
    let mut time_series: Vec<DVector<f64>> = Vec::new();
    let mut time = 0.0;

    time_series.push(initial_state_solve(circuit, nodal_matrix));

    while time < seconds {
        let x = transient_step(circuit, nodal_matrix, newton_raphson_options, delta);
        time_series.push(x);
        time += delta;
    }

    time_series
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_hundred_volts_circuit() {
        let mut circuit = Circuit::new();
        circuit.add_current_source("IS1", 0.5, 1, 0);
        circuit.add_resistor("R1", 1000.0, 1, 0);
        let mut nodal_matrix = NodalMatrix::new(&circuit);
        let initial_state = initial_state_solve(&mut circuit, &mut nodal_matrix);
        assert_eq!(circuit.size_of_nodes(), 2);
        assert_eq!(circuit.size_of_elements(), 2);
        assert_eq!(initial_state[0], 500.0);
    }

    #[test]
    fn complex_capacitor_circuit() {
        let mut circuit = Circuit::new();
        circuit.add_voltage_source("V1", 5.0, 1, 0);
        circuit.add_resistor("R1", 1000.0, 1, 2);
        circuit.add_capacitor("C1", 1e-5, 2, 0);
        circuit.add_current_source("IS1", 0.01, 3, 2);
        circuit.add_resistor("R2", 5100.0, 3, 0);
        let mut nodal_matrix = NodalMatrix::new(&circuit);
        let initial_state = initial_state_solve(&mut circuit, &mut nodal_matrix);
        assert_eq!(circuit.size_of_nodes(), 4);
        assert_eq!(circuit.size_of_elements(), 5);
        assert_eq!(
            &initial_state,
            &DVector::from_vec(vec![5.0, 0.0, 51.0, -0.005, -0.005])
        );
    }

    #[test]
    fn dc_rlc_circuit() {
        let mut circuit = Circuit::new();
        circuit.add_voltage_source("V1", 12.0, 1, 0);
        circuit.add_resistor("R1", 250.0, 1, 2);
        circuit.add_inductor("L1", 1.0, 2, 3);
        circuit.add_capacitor("C1", 1e-5, 3, 0);

        let mut nodal_matrix = NodalMatrix::new(&circuit);
        let time_series = transient_span(
            &mut circuit,
            &mut nodal_matrix,
            &NewtonRaphsonOptions {
                tolerance: 1e-1,
                max_iterations: 1,
            },
            0.002935,
            0.000005,
        );
        assert_eq!(circuit.size_of_nodes(), 4);
        assert_eq!(circuit.size_of_elements(), 4);
        assert_eq!(
            time_series.first().unwrap(),
            &DVector::from_vec(vec![12.0, 12.0, 0.0, 0.0, 0.0, 0.0])
        );
        assert_eq!(
            time_series.last().unwrap(),
            &DVector::from_vec(vec![
                12.0,
                6.61347015550964,
                3.8469466967457273,
                -0.02154611937796247,
                0.021546119377961297
            ])
        );
    }

    #[test]
    fn simple_diode_circuit() {
        let mut circuit = Circuit::new();
        circuit.add_voltage_source("V1", 5.0, 1, 0);
        circuit.add_resistor("R1", 100.0, 1, 2);
        circuit.add_inductor("L1", 0.01, 2, 3);
        circuit.add_capacitor("C1", 0.0001, 3, 0);
        circuit.add_pn_junction_diode("D1", 0.000173, 2.0, 2, 0);
        let mut nodal_matrix = NodalMatrix::new(&circuit);
        let time_series = transient_span(
            &mut circuit,
            &mut nodal_matrix,
            &NewtonRaphsonOptions {
                tolerance: 1e-9,
                max_iterations: 250,
            },
            0.00572,
            0.000005,
        );
        println!("{:?}", time_series.last().unwrap());
        //assert_eq!(circuit.size_of_nodes(), 3);
        //assert_eq!(circuit.size_of_elements(), 3);
        //assert_eq!(&initial_state, &DVector::from_vec(vec![5.0, 0.0, -0.005, 0.005]));
        //assert_eq!(
        //    time_series.last().unwrap(),
        //    &DVector::from_vec(vec![5.0, 0.31819063439564316, -0.004681809365604357,])
    }
}
