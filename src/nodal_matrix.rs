use crate::topology::circuit::Circuit;
use crate::topology::ElementKind;
use ahash::AHashMap;
use nalgebra::{
    Const, DMatrix, DVector, Dyn, Matrix, MatrixViewMut, RowDVector, U1, VecStorage, stack,
};

pub struct NodalMatrix {
    pub(crate) dim_of_nodes: usize,
    pub(crate) dim_of_voltage_sources: usize,
    conductances: DMatrix<f64>,
    source_incidences: DMatrix<f64>,
    source_constraints: DMatrix<f64>,
    source_currents: DMatrix<f64>,
    known_currents: DVector<f64>,
    known_voltages: DVector<f64>,
    voltage_source_indices: AHashMap<String, usize>,
    voltage_source_index: usize,
}

impl NodalMatrix {
    pub fn new(circuit: &Circuit) -> Self {
        let dim_of_nodes = circuit.size_of_nodes() - 1;
        let dim_of_voltage_sources = circuit.size_where(|k| {
            matches!(k, ElementKind::VoltageSource) || matches!(k, ElementKind::Inductor)
        });

        Self {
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

    pub(crate) fn clear(&mut self) {
        self.conductances.fill(0.0);
        self.source_incidences = DMatrix::zeros(self.dim_of_nodes, self.dim_of_voltage_sources);
        self.source_constraints = DMatrix::zeros(self.dim_of_voltage_sources, self.dim_of_nodes);
        self.source_currents =
            DMatrix::zeros(self.dim_of_voltage_sources, self.dim_of_voltage_sources);
        self.known_currents.fill(0.0);
        self.known_voltages = DVector::zeros(self.dim_of_voltage_sources);
    }

    pub(crate) fn get_voltage_source_index(&mut self, label: &str) -> usize {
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

    pub(crate) fn get_source_incidence_column_mut(
        &mut self,
        index: usize,
    ) -> MatrixViewMut<'_, f64, Dyn, U1> {
        self.source_incidences.column_mut(index)
    }

    pub(crate) fn get_source_constraint_row_mut(
        &mut self,
        index: usize,
    ) -> MatrixViewMut<'_, f64, U1, Dyn, U1, Dyn> {
        self.source_constraints.row_mut(index)
    }

    pub(crate) fn insert_source_incidence(
        &mut self,
        index: usize,
        positive: usize,
        negative: usize,
    ) {
        let mut column = self.get_source_incidence_column_mut(index);
        if positive != 0 {
            column[positive - 1] = 1.0;
        }
        if negative != 0 {
            column[negative - 1] = -1.0;
        }
    }

    pub(crate) fn insert_source_constraint(
        &mut self,
        index: usize,
        positive: usize,
        negative: usize,
    ) {
        let mut row = self.get_source_constraint_row_mut(index);
        if positive != 0 {
            row[positive - 1] = 1.0;
        }
        if negative != 0 {
            row[negative - 1] = -1.0;
        }
    }

    pub(crate) fn new_voltage_equation(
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

    pub(crate) fn new_voltage_equation_with_fixed_current(
        &mut self,
        label: &str,
        positive: usize,
        negative: usize,
    ) {
        let index = self.get_voltage_source_index(label);
        self.insert_source_incidence(index, positive, negative);
        self.source_currents[(index, index)] += 1.0;
    }

    pub(crate) fn new_controlling_equation(&mut self, label: &str, value: f64) {
        let index = self.get_voltage_source_index(label);
        self.source_currents[(index, index)] += value;
    }

    pub(crate) fn new_conductance_equation(&mut self, start: usize, end: usize, conductance: f64) {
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

    pub(crate) fn new_current_equation(&mut self, positive: usize, negative: usize, current: f64) {
        if positive != 0 {
            self.known_currents[positive - 1] += current;
        }
        if negative != 0 {
            self.known_currents[negative - 1] -= current;
        }
    }

    /// Stamps a voltage-controlled current source whose current flows from
    /// `positive` to `negative` and equals
    /// `transconductance * (controlling_positive - controlling_negative)`.
    pub(crate) fn new_voltage_controlled_current_equation(
        &mut self,
        positive: usize,
        negative: usize,
        controlling_positive: usize,
        controlling_negative: usize,
        transconductance: f64,
    ) {
        let mut add = |row_node: usize, column_node: usize, value: f64| {
            if row_node != 0 && column_node != 0 {
                self.conductances[(row_node - 1, column_node - 1)] += value;
            }
        };

        add(positive, controlling_positive, transconductance);
        add(positive, controlling_negative, -transconductance);
        add(negative, controlling_positive, -transconductance);
        add(negative, controlling_negative, transconductance);
    }

    pub(crate) fn new_short_circuit_equation(&mut self, positive: usize, negative: usize) {
        let mut new_row: RowDVector<f64> = RowDVector::zeros(self.dim_of_nodes);
        let mut new_col: DVector<f64> = DVector::zeros(self.dim_of_nodes);

        let current_source_dim = self.source_currents.nrows();
        let zeroed_row_of_sources: RowDVector<f64> = RowDVector::zeros(current_source_dim);
        let zeroed_col_of_sources: DVector<f64> = DVector::zeros(current_source_dim);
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

    pub fn variables(&self) -> Matrix<f64, Dyn, Dyn, VecStorage<f64, Dyn, Dyn>> {
        stack![
            self.conductances, self.source_incidences;
            self.source_constraints, self.source_currents
        ]
    }

    pub fn constants(&self) -> Matrix<f64, Dyn, Const<1>, VecStorage<f64, Dyn, Const<1>>> {
        stack![self.known_currents; self.known_voltages]
    }
}
