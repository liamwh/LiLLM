//! Model configuration and validation, transformer families, parameter registry,
//! masked loss and the reference scalar autodiff exercise.

#![forbid(unsafe_code)]

pub mod autodiff;
pub mod config;
pub mod loss;
pub mod model;
pub mod ngram;
pub mod reference;
pub mod registry;
pub mod units;
