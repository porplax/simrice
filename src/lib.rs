use ahash::AHashMap;
use indexmap::IndexMap;
use nalgebra::{
    stack, Const, DMatrix, DVector, Dyn, Matrix, MatrixViewMut, RowDVector, VecStorage,
    U1,
};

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

/// [`ElementKind`](ElementKind) stores the type of element in the network.
/// Only used internally to differentiate between structs.
pub enum ElementKind {
    Resistor,
    Capacitor,
    Inductor,
    PNJunctionDiode,
    VoltageSource,
    CurrentSource,
}

/// [`Stampable`](Stampable) trait defines the required method for stamping elements
/// onto the nodal matrices.
pub trait Stampable {
    fn transient_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem, delta_t: f64);
    fn initial_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem);
    fn update_state(
        &mut self,
        algebraic_nodal_system: &mut AlgebraicNodalSystem,
        solution: &DVector<f64>,
    ) {
    }
    fn get_kind(&self) -> &ElementKind;
    fn get_label(&self) -> &String;
    fn get_pin_map(&self) -> &PinMap;
}

#[derive(Default)]
pub struct Resistor {
    label: String,
    pins: PinMap,
    resistance: f64,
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

    fn stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        let (start, end) = self.get_pins();
        let conductance: f64 = 1.0 / self.resistance;
        algebraic_nodal_system.new_conductance_equation(start, end, conductance);
    }
}

impl Stampable for Resistor {
    fn transient_stamp(
        &mut self,
        algebraic_nodal_system: &mut AlgebraicNodalSystem,
        _delta_t: f64,
    ) {
        self.stamp(algebraic_nodal_system);
    }

    fn initial_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        self.stamp(algebraic_nodal_system);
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

#[derive(Default)]
pub struct Capacitor {
    label: String,
    pins: PinMap,
    capacitance: f64,
    previous_voltage: f64,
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

impl Stampable for Capacitor {
    fn transient_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem, delta_t: f64) {
        let (start, end) = self.get_pins();
        let conductance = self.get_conductance_equivalent(delta_t).unwrap();
        let current = self.get_current_equivalent(delta_t);

        algebraic_nodal_system.new_conductance_equation(start, end, conductance);
        algebraic_nodal_system.new_current_equation(start, end, current);
    }

    fn initial_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        let (start, end) = self.get_pins();
        algebraic_nodal_system.new_short_circuit_equation(start, end);
    }

    fn update_state(
        &mut self,
        _algebraic_nodal_system: &mut AlgebraicNodalSystem,
        solution: &DVector<f64>,
    ) {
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

#[derive(Default)]
pub struct Inductor {
    label: String,
    pins: PinMap,
    inductance: f64,
    previous_current: f64,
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

impl Stampable for Inductor {
    fn transient_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem, delta_t: f64) {
        let (start, end) = self.get_pins();
        let voltage = self.get_voltage_equivalent(delta_t);
        let resistance = self.get_resistance_equivalent(delta_t).unwrap();

        algebraic_nodal_system.new_voltage_equation(self.get_label(), start, end, voltage);
        algebraic_nodal_system.new_controlling_equation(self.get_label(), -resistance);
    }

    fn initial_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        let (start, end) = self.get_pins();
        algebraic_nodal_system.new_voltage_equation_with_fixed_current(
            self.get_label(),
            end,
            start,
        );
    }

    fn update_state(
        &mut self,
        algebraic_nodal_system: &mut AlgebraicNodalSystem,
        solution: &DVector<f64>,
    ) {
        let currents = solution.rows_range(algebraic_nodal_system.dim_of_nodes..);
        let index: usize = algebraic_nodal_system.get_voltage_source_index(self.get_label());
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

#[derive(Default)]
pub struct VoltageSource {
    label: String,
    pins: PinMap,
    voltage: f64,
}

impl VoltageSource {
    fn get_pins(&self) -> (usize, usize) {
        let positive = self
            .pins
            .get("positive")
            .expect("Voltage source must have a positive pin");
        let negative = self
            .pins
            .get("negative")
            .expect("Voltage source must have a negative pin");
        (*positive, *negative)
    }

    fn stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        let (positive, negative) = self.get_pins();
        algebraic_nodal_system.new_voltage_equation(
            self.get_label(),
            positive,
            negative,
            self.voltage,
        );
    }
}

impl Stampable for VoltageSource {
    fn transient_stamp(
        &mut self,
        algebraic_nodal_system: &mut AlgebraicNodalSystem,
        _delta_t: f64,
    ) {
        self.stamp(algebraic_nodal_system);
    }

    fn initial_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        self.stamp(algebraic_nodal_system);
    }

    fn get_kind(&self) -> &ElementKind {
        &ElementKind::VoltageSource
    }

    fn get_label(&self) -> &String {
        &self.label
    }

    fn get_pin_map(&self) -> &PinMap {
        &self.pins
    }
}

#[derive(Default)]
pub struct CurrentSource {
    label: String,
    pins: PinMap,
    current: f64,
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

    fn stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        let (positive, negative) = self.get_pins();
        algebraic_nodal_system.new_current_equation(positive, negative, self.current);
    }
}

impl Stampable for CurrentSource {
    fn transient_stamp(
        &mut self,
        algebraic_nodal_system: &mut AlgebraicNodalSystem,
        _delta_t: f64,
    ) {
        self.stamp(algebraic_nodal_system);
    }

    fn initial_stamp(&mut self, algebraic_nodal_system: &mut AlgebraicNodalSystem) {
        self.stamp(algebraic_nodal_system);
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

pub struct NetworkTopology {
    elements: IndexMap<String, Box<dyn Stampable>>,
    nodes: Vec<usize>,
}

impl NetworkTopology {
    pub fn new() -> Self {
        Self {
            elements: IndexMap::new(),
            nodes: Vec::new(),
        }
    }

    pub fn from_elements(elements: Vec<Box<dyn Stampable>>) -> Self {
        let mut topology = Self::new();
        for element in elements {
            topology.add(element);
        }
        topology
    }

    fn is_node_present(&self, node: usize) -> bool {
        self.nodes.contains(&node)
    }

    fn safely_add_node(&mut self, node: usize) {
        if !self.is_node_present(node) {
            self.nodes.push(node);
        }
    }

    fn add_nodes_from_pins(&mut self, pins: &PinMap) {
        for pin in pins.map.values() {
            self.safely_add_node(*pin);
        }
    }

    fn is_element_present(&self, label: &str) -> bool {
        self.elements.contains_key(label)
    }

    fn safely_add_element(&mut self, element: Box<dyn Stampable>) {
        assert!(
            !self.is_element_present(&element.get_label()),
            "Element with label {} already exists",
            &element.get_label()
        );
        self.add_nodes_from_pins(&element.get_pin_map());
        self.elements.insert(element.get_label().clone(), element);
    }

    pub fn add(&mut self, element: Box<dyn Stampable>) {
        self.safely_add_element(element);
    }

    pub fn get(&self, label: &str) -> Option<&Box<dyn Stampable>> {
        self.elements.get(label)
    }

    pub fn get_elements(&self) -> impl Iterator<Item = &Box<dyn Stampable>> {
        self.elements.values()
    }

    pub fn get_elements_mut(&mut self) -> impl Iterator<Item = &mut Box<dyn Stampable>> {
        self.elements.values_mut()
    }

    pub fn size_of_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn size_of_elements(&self) -> usize {
        self.elements.len()
    }

    pub fn size_where<F>(&self, f: F) -> usize
    where
        F: Fn(&ElementKind) -> bool,
    {
        // let n_of_sources = n.size_where(|k| matches!(k, ElementKind::CurrentSource { .. }));
        self.elements.values().filter(|x| f(&x.get_kind())).count()
    }
}

pub struct NewtonRaphsonOptions {
    tolerance: f64,
    max_iterations: usize,
}

impl NewtonRaphsonOptions {
    pub fn new(tolerance: f64, max_iterations: usize) -> Self {
        Self {
            tolerance,
            max_iterations,
        }
    }

    pub fn approximate(
        &self,
        x: DVector<f64>,
        a: DMatrix<f64>,
        guess: DVector<f64>,
        current_iter: usize,
    ) {
        let dx = &a.clone().lu().solve(&x.clone()).unwrap();
        let new_guess = guess + dx;
        dbg!(&new_guess);
        if self.max_iterations <= current_iter {
            return;
        }
        self.approximate(x, a, dx.clone(), current_iter + 1);
    }
}

pub struct AlgebraicNodalSystem {
    newton_raphson_options: NewtonRaphsonOptions,
    dim_of_nodes: usize,
    dim_of_voltage_sources: usize,
    conductances: DMatrix<f64>,
    source_incidences: DMatrix<f64>,
    source_constraints: DMatrix<f64>,
    source_currents: DMatrix<f64>,
    known_currents: DVector<f64>,
    known_voltages: DVector<f64>,
    voltage_source_indices: AHashMap<String, usize>,
    voltage_source_index: usize,
}

impl AlgebraicNodalSystem {
    pub fn new(network: &NetworkTopology, newton_raphson_options: NewtonRaphsonOptions) -> Self {
        let dim_of_nodes = network.size_of_nodes() - 1;
        let dim_of_voltage_sources = network.size_where(|k| {
            matches!(k, ElementKind::VoltageSource) || matches!(k, ElementKind::Inductor)
        });

        Self {
            newton_raphson_options,
            dim_of_nodes,
            dim_of_voltage_sources,
            conductances: DMatrix::zeros(dim_of_nodes, dim_of_nodes),
            source_incidences: DMatrix::zeros(dim_of_nodes, dim_of_voltage_sources),
            source_constraints: DMatrix::zeros(dim_of_voltage_sources, dim_of_nodes),
            source_currents: DMatrix::zeros(dim_of_voltage_sources, dim_of_voltage_sources),
            known_currents: DVector::zeros(dim_of_nodes),
            known_voltages: DVector::zeros(dim_of_voltage_sources),
            voltage_source_indices: AHashMap::new(),
            voltage_source_index: 0,
        }
    }

    pub fn clear(&mut self) {
        self.conductances.fill(0.0);
        self.source_incidences = DMatrix::zeros(self.dim_of_nodes, self.dim_of_voltage_sources);
        self.source_constraints = DMatrix::zeros(self.dim_of_voltage_sources, self.dim_of_nodes);
        self.source_currents =
            DMatrix::zeros(self.dim_of_voltage_sources, self.dim_of_voltage_sources);
        self.known_currents.fill(0.0);
        self.known_voltages = DVector::zeros(self.dim_of_voltage_sources);
    }

    fn get_voltage_source_index(&mut self, label: &str) -> usize {
        if self.voltage_source_indices.contains_key(label) {
            *self
                .voltage_source_indices
                .entry(label.to_string())
                .or_insert(self.voltage_source_index)
        } else {
            let tmp = self.voltage_source_index;
            self.voltage_source_indices
                .insert(label.to_string(), self.voltage_source_index);
            self.voltage_source_index += 1;
            tmp
        }
    }

    fn get_source_incidence_col_mut(&mut self, index: usize) -> MatrixViewMut<'_, f64, Dyn, U1> {
        self.source_incidences.column_mut(index)
    }

    fn get_source_constraint_row_mut(
        &mut self,
        index: usize,
    ) -> MatrixViewMut<'_, f64, U1, Dyn, U1, Dyn> {
        self.source_constraints.row_mut(index)
    }

    fn insert_source_incidence(&mut self, index: usize, positive: usize, negative: usize) {
        let mut column = self.get_source_incidence_col_mut(index);

        if positive != 0 {
            column[positive - 1] = 1.0;
        }
        if negative != 0 {
            column[negative - 1] = -1.0;
        }
    }

    fn insert_source_constraint(&mut self, index: usize, positive: usize, negative: usize) {
        let mut row = self.get_source_constraint_row_mut(index);
        if positive != 0 {
            row[positive - 1] = 1.0;
        }
        if negative != 0 {
            row[negative - 1] = -1.0;
        }
    }

    pub fn new_voltage_equation(
        &mut self,
        label: &str,
        positive: usize,
        negative: usize,
        voltage: f64,
    ) {
        let index = self.get_voltage_source_index(label);
        self.insert_source_incidence(index, positive, negative);
        self.insert_source_constraint(index, positive, negative);
        self.known_voltages[index] += voltage;
    }

    pub fn new_voltage_equation_with_fixed_current(
        &mut self,
        label: &str,
        positive: usize,
        negative: usize,
    ) {
        let index = self.get_voltage_source_index(label);
        self.insert_source_incidence(index, positive, negative);
        self.source_currents[(index, index)] += 1.0;
    }

    pub fn new_controlling_equation(&mut self, label: &str, value: f64) {
        let index = self.get_voltage_source_index(label);
        self.source_currents[(index, index)] += value;
    }

    pub fn new_conductance_equation(&mut self, start: usize, end: usize, conductance: f64) {
        if start != 0 {
            self.conductances[(start - 1, start - 1)] += conductance;
        }
        if end != 0 {
            self.conductances[(end - 1, end - 1)] += conductance;
        }
        if start != 0 && end != 0 {
            self.conductances[(start - 1, end - 1)] -= conductance;
            self.conductances[(end - 1, start - 1)] -= conductance;
        }
    }

    pub fn new_current_equation(&mut self, positive: usize, negative: usize, current: f64) {
        if positive != 0 {
            self.known_currents[positive - 1] += current;
        }
        if negative != 0 {
            self.known_currents[negative - 1] -= current;
        }
    }

    pub fn new_short_circuit_equation(&mut self, positive: usize, negative: usize) {
        let mut new_row: RowDVector<f64> = RowDVector::zeros(self.dim_of_nodes);
        let mut new_col: DVector<f64> = DVector::zeros(self.dim_of_nodes);
        let zeroed_row_of_sources: RowDVector<f64> = RowDVector::zeros(self.dim_of_voltage_sources);
        let zeroed_col_of_sources: DVector<f64> = DVector::zeros(self.dim_of_voltage_sources);
        let zeroed_current: DVector<f64> = DVector::zeros(1);

        if positive != 0 {
            new_row[positive - 1] = 1.0;
            new_col[positive - 1] = 1.0;
        }
        if negative != 0 {
            new_row[negative - 1] = -1.0;
            new_col[negative - 1] = -1.0;
        }

        self.source_incidences = stack![self.source_incidences, new_col];
        self.source_constraints = stack![self.source_constraints; new_row];
        self.source_currents = stack![self.source_currents, zeroed_col_of_sources;
                                        zeroed_row_of_sources, zeroed_current];
        self.known_voltages = stack![self.known_voltages; zeroed_current];
    }

    pub fn jacobian(&self) -> Matrix<f64, Dyn, Dyn, VecStorage<f64, Dyn, Dyn>> {
        stack![
            self.conductances, self.source_incidences;
            self.source_constraints, self.source_currents
        ]
    }

    pub fn constants(&self) -> Matrix<f64, Dyn, Const<1>, VecStorage<f64, Dyn, Const<1>>> {
        stack![self.known_currents; self.known_voltages]
    }

    pub fn solve(&mut self, network: &mut NetworkTopology) -> DVector<f64> {
        let solution = self.jacobian().lu().solve(&self.constants()).unwrap();
        self.clear();
        for element in network.get_elements_mut() {
            element.update_state(self, &solution);
        }
        solution
    }
}

pub fn initial_state_solve(
    network_topology: &mut NetworkTopology,
    algebraic_nodal_system: &mut AlgebraicNodalSystem
) -> DVector<f64> {
    for element in network_topology.get_elements_mut() {
        element.initial_stamp(algebraic_nodal_system);
    }
    let x = algebraic_nodal_system.solve(network_topology);
    x
}

pub fn transient_step(
    network_topology: &mut NetworkTopology,
    algebraic_nodal_system: &mut AlgebraicNodalSystem,
    delta: f64,
) -> DVector<f64> {
    for element in network_topology.get_elements_mut() {
        element.transient_stamp(algebraic_nodal_system, delta);
    }
    let x = algebraic_nodal_system.solve(network_topology);
    x
}

pub fn transient_span(
    network_topology: &mut NetworkTopology,
    algebraic_nodal_system: &mut AlgebraicNodalSystem,
    seconds: f64,
    delta: f64,
) -> Vec<DVector<f64>> {
    let mut time_series: Vec<DVector<f64>> = Vec::new();
    let mut time = 0.0;

    while time < seconds {
        let x = transient_step(network_topology, algebraic_nodal_system, delta);
        time_series.push(x);
        time += delta;
    }

    time_series
}

macro_rules! element {
    (
        $kind:ident,
        $label:expr,
        ($( $key:ident : $value:expr ),* $(,)?),
        ($( ($pin:expr , $node:expr)  ),* $(,)?)
    ) => {
        Box::new(
            $kind {
                label: String::from($label),
                pins: PinMap::from_pairs(vec![$( ($pin.to_string(), $node), )*]),
                $( $key : $value, )*
                ..Default::default()
            }
        )
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_hundred_volts_circuit() {
        let mut network = NetworkTopology::from_elements(vec![
            element!(
                CurrentSource,
                "IS1",
                (current : 0.5),
                (("positive", 1), ("negative", 0))
            ),
            element!(
                Resistor,
                "R1",
                (resistance: 1000.0),
                (("start", 1), ("end", 0))
            ),
        ]);

        let mut algebraic_nodal_system = AlgebraicNodalSystem::new(
            &network,
            NewtonRaphsonOptions {
                tolerance: 1e-6,
                max_iterations: 100,
            }
        );
        let initial_state = initial_state_solve(&mut network, &mut algebraic_nodal_system);
        assert_eq!(network.size_of_nodes(), 2);
        assert_eq!(network.size_of_elements(), 2);
        assert_eq!(initial_state[0], 500.0);
    }

    #[test]
    fn complex_capacitor_circuit() {
        let mut network = NetworkTopology::from_elements(vec![
            element!(
                VoltageSource,
                "V1",
                (voltage : 5.0),
                (("positive", 1), ("negative", 0))
            ),
            element!(
                Resistor,
                "R1",
                (resistance : 1000.0),
                (("start", 1), ("end", 2))
            ),
            element!(
                Capacitor,
                "C1",
                (capacitance : 1e-5),
                (("start", 2), ("end", 0))
            ),
            element!(
                CurrentSource,
                "IS1",
                (current : 0.01),
                (("positive", 3), ("negative", 2))
            ),
            element!(
                Resistor,
                "R2",
                (resistance : 5100.0),
                (("start", 3), ("end", 0))
            ),
        ]);
        let mut algebraic_nodal_system = AlgebraicNodalSystem::new(
            &network,
            NewtonRaphsonOptions {
                tolerance: 1e-6,
                max_iterations: 100
            }
        );
        let initial_state = initial_state_solve(&mut network, &mut algebraic_nodal_system);
        assert_eq!(network.size_of_nodes(), 4);
        assert_eq!(network.size_of_elements(), 5);
        assert_eq!(
            &initial_state,
            &DVector::from_vec(vec![5.0, 0.0, 51.0, -0.005, -0.005])
        );
    }

    #[test]
    fn dc_rlc_circuit() {
        let mut network = NetworkTopology::from_elements(vec![
            element!(
                VoltageSource,
                "V1",
                (voltage : 12.0),
                (("positive", 1), ("negative", 0))
            ),
            element!(
                Resistor,
                "R1",
                (resistance : 250.0),
                (("start", 1), ("end", 2))
            ),
            element!(
                Inductor,
                "L1",
                (inductance : 1.0),
                (("start", 2), ("end", 3))
            ),
            element!(
                Capacitor,
                "C1",
                (capacitance : 1e-5),
                (("start", 3), ("end", 0))
            ),
        ]);
        let mut algebraic_nodal_system = AlgebraicNodalSystem::new(
            &network,
            NewtonRaphsonOptions {
                tolerance: 1e-6,
                max_iterations: 100
            }
        );
        let initial_state = initial_state_solve(&mut network, &mut algebraic_nodal_system);
        let time_series = transient_span(&mut network, &mut algebraic_nodal_system, 1.0, 0.1);
        assert_eq!(network.size_of_nodes(), 4);
        assert_eq!(network.size_of_elements(), 4);
        assert_eq!(&initial_state, &DVector::from_vec(
            vec![12.0, 12.0, 0.0, 0.0, 0.0, 0.0]
            )
        );
        assert_eq!(time_series.first().unwrap(), &DVector::from_vec(
            vec![
                12.0,
                11.707602339181285,
                11.695906432748536,
                -0.001169590643274854,
                0.001169590643274854

            ]
            )
        );
        assert_eq!(time_series.last().unwrap(), &DVector::from_vec(
            vec![12.0, 12.0, 12.0, 0.0, 0.0]
            )
        );
    }
}
