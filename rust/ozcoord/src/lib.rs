use std::sync::Arc;

use smallvec::SmallVec;
#[cfg(test)]
pub(crate) mod tests;

pub mod transforms;

pub(crate) mod traits;
pub use traits::{ArrayProvider, Transformation};
mod matrix;
pub use matrix::{Matrix, MatrixBuilder};
mod graph;
pub use graph::{Edge, TransformGraph};

pub const COORD_SIZE: usize = 6;

pub type AnyTransform = Arc<dyn Transformation>;

/// A short vector type alias for convenience
type ShortVec<T, const D: usize = COORD_SIZE> = SmallVec<[T; D]>;
