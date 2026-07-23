pub mod capacitor;
pub mod current_source;
pub mod diode;
pub mod inductor;
pub mod jfet;
pub mod resistor;
pub mod voltage_source;
pub use capacitor::Capacitor;
pub use current_source::CurrentSource;
pub use diode::PNJunctionDiode;
pub use inductor::Inductor;
pub use jfet::NChannelJFETTransistor;
pub use resistor::Resistor;
pub use voltage_source::VoltageSource;

use crate::PinMap;
use crate::nodal_matrix::NodalMatrix;
use nalgebra::DVector;

/// [`ElementKind`](ElementKind) stores the type of element in the circuit.
/// Only used internally to differentiate between structs.
pub enum ElementKind {
    Resistor,
    Capacitor,
    Inductor,
    PNJunctionDiode,
    JFETTransistor,
    VoltageSource,
    CurrentSource,
}

/// [`Stampable`](Stampable) trait defines the required methods for stamping elements
/// onto the nodal matrices.
pub trait Stampable {
    /// Called every transient step.
    fn transient_stamp(&mut self, nodal_matrix: &mut NodalMatrix, delta_t: f64);
    /// Called at the beginning of the simulation.
    fn initial_stamp(&mut self, nodal_matrix: &mut NodalMatrix);
    /// Updates the state of the element after each step.
    fn update_state(&mut self, _nodal_matrix: &mut NodalMatrix, _solution: &DVector<f64>) {}
    /// Updates the linearization point during a Newton-Raphson iteration.
    ///
    /// This is deliberately separate from [`Self::update_state`]: capacitors
    /// and inductors keep timestep history there, while nonlinear devices
    /// need a new operating-point guess for every Newton iteration.
    fn update_nonlinear_state(&mut self, _solution: &DVector<f64>) {}
    /// Returns the kind of element.
    fn get_kind(&self) -> &ElementKind;
    /// Returns the label of the element.
    fn get_label(&self) -> &String;
    /// Returns the pin map of the element.
    fn get_pin_map(&self) -> &PinMap;
}
