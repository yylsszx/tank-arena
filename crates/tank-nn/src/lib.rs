//! tank-nn: minimal neural-network toolkit used by every learning algorithm.
//! Hand-written forward/backward for small MLPs and LSTM, Adam, C51
//! distributional helpers, and gradient-checking utilities. No external
//! dependencies — compiles identically on native and wasm32.

pub mod adam;
pub mod c51;
pub mod dense;
pub mod gradcheck;
pub mod lstm;
pub mod mlp;

pub use adam::Adam;
pub use dense::{Act, Dense, DenseGrads};
pub use lstm::{LstmNet, LstmState};
pub use mlp::Mlp;
