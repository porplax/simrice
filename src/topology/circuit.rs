use crate::topology::{
    Capacitor, CurrentSource, ElementKind, Inductor, NChannelJFETTransistor, PNJunctionDiode, Resistor,
    LargeSignalStampable, VoltageSource,
};
use crate::{NodalMatrix, PinMap, PinMapBuilder};
use indexmap::IndexMap;
use nalgebra::DVector;

#[derive(Default)]
pub struct Circuit {
    elements: IndexMap<String, Box<dyn LargeSignalStampable>>,
    nodes: Vec<usize>,
}

impl Circuit {
    pub fn new() -> Self {
        Self {
            elements: IndexMap::new(),
            nodes: Vec::new(),
        }
    }

    pub fn from_elements(elements: Vec<Box<dyn LargeSignalStampable>>) -> Self {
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

    fn safely_add_element(&mut self, element: Box<dyn LargeSignalStampable>) {
        assert!(
            !self.is_element_present(element.get_label()),
            "Element with label {} already exists",
            element.get_label()
        );
        self.add_nodes_from_pins(element.get_pin_map());
        self.elements.insert(element.get_label().clone(), element);
    }

    pub fn add(&mut self, element: Box<dyn LargeSignalStampable>) {
        self.safely_add_element(element);
    }

    pub fn add_resistor(&mut self, label: &str, resistance: f64, start: usize, end: usize) {
        self.safely_add_element(Box::new(Resistor {
            label: label.to_string(),
            pins: PinMapBuilder::new()
                .insert("start", start)
                .insert("end", end)
                .build(),
            resistance,
        }))
    }

    pub fn add_capacitor(&mut self, label: &str, capacitance: f64, start: usize, end: usize) {
        self.safely_add_element(Box::new(Capacitor {
            label: label.to_string(),
            pins: PinMapBuilder::new()
                .insert("start", start)
                .insert("end", end)
                .build(),
            capacitance,
            ..Default::default()
        }))
    }

    pub fn add_inductor(&mut self, label: &str, inductance: f64, start: usize, end: usize) {
        self.safely_add_element(Box::new(Inductor {
            label: label.to_string(),
            pins: PinMapBuilder::new()
                .insert("start", start)
                .insert("end", end)
                .build(),
            inductance,
            ..Default::default()
        }))
    }

    pub fn add_pn_junction_diode(
        &mut self,
        label: &str,
        saturation_current: f64,
        emission_coefficient: f64,
        anode: usize,
        cathode: usize,
    ) {
        self.add_pn_junction_diode_with_gmin(
            label,
            saturation_current,
            emission_coefficient,
            PNJunctionDiode::DEFAULT_GMIN,
            anode,
            cathode,
        );
    }

    /// Adds a P-N diode with `gmin` conductance in parallel with its junction.
    pub fn add_pn_junction_diode_with_gmin(
        &mut self,
        label: &str,
        saturation_current: f64,
        emission_coefficient: f64,
        gmin: f64,
        anode: usize,
        cathode: usize,
    ) {
        assert!(
            gmin >= 0.0 && gmin.is_finite(),
            "gmin must be finite and non-negative"
        );
        self.safely_add_element(Box::new(PNJunctionDiode {
            label: label.to_string(),
            pins: PinMapBuilder::new()
                .insert("anode", anode)
                .insert("cathode", cathode)
                .build(),
            emission_coefficient,
            saturation_current,
            gmin,
            ..Default::default()
        }))
    }

    /// Adds an N-channel JFET using the piecewise Shockley channel model.
    pub fn add_n_channel_jfet(
        &mut self,
        label: &str,
        beta: f64,
        pinch_off_voltage: f64,
        channel_length_modulation: f64,
        saturation_current: f64,
        emission_coefficient: f64,
        gate: usize,
        drain: usize,
        source: usize,
    ) {
        assert!(
            beta.is_finite() && beta >= 0.0,
            "beta must be finite and non-negative"
        );
        assert!(
            pinch_off_voltage.is_finite() && pinch_off_voltage <= 0.0,
            "an N-channel JFET pinch-off voltage must be finite and non-positive"
        );
        assert!(
            channel_length_modulation.is_finite() && channel_length_modulation >= 0.0,
            "channel-length modulation must be finite and non-negative"
        );
        self.safely_add_element(Box::new(NChannelJFETTransistor {
            label: label.to_string(),
            pins: PinMapBuilder::new()
                .insert("gate", gate)
                .insert("drain", drain)
                .insert("source", source)
                .build(),
            beta,
            pinch_off_voltage,
            channel_length_modulation,
            saturation_current,
            emission_coefficient,
            ..Default::default()
        }));
    }

    pub fn add_voltage_source(
        &mut self,
        label: &str,
        voltage: f64,
        positive: usize,
        negative: usize,
    ) {
        self.safely_add_element(Box::new(VoltageSource {
            label: label.to_string(),
            pins: PinMapBuilder::new()
                .insert("positive", positive)
                .insert("negative", negative)
                .build(),
            voltage,
        }))
    }

    pub fn add_current_source(
        &mut self,
        label: &str,
        current: f64,
        positive: usize,
        negative: usize,
    ) {
        self.safely_add_element(Box::new(CurrentSource {
            label: label.to_string(),
            pins: PinMapBuilder::new()
                .insert("positive", positive)
                .insert("negative", negative)
                .build(),
            current,
        }))
    }

    pub fn get(&self, label: &str) -> Option<&dyn LargeSignalStampable> {
        self.elements.get(label).map(|v| &**v)
    }

    pub fn get_elements(&self) -> impl Iterator<Item = &Box<dyn LargeSignalStampable>> {
        self.elements.values()
    }

    pub fn get_elements_mut(&mut self) -> impl Iterator<Item = &mut Box<dyn LargeSignalStampable>> {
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
        self.elements.values().filter(|x| f(x.get_kind())).count()
    }

    pub fn update_state(&mut self, nodal_matrix: &mut NodalMatrix, solution: &DVector<f64>) {
        for element in self.elements.values_mut() {
            element.update_state(nodal_matrix, solution);
        }
    }

    pub fn update_nonlinear_state(&mut self, solution: &DVector<f64>) {
        for element in self.elements.values_mut() {
            element.update_nonlinear_state(solution);
        }
    }
}
