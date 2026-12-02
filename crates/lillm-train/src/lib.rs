//! Optimisers, schedules, training, post-training, evaluation, checkpoints and the worker.

#![forbid(unsafe_code)]

pub mod averaging;
pub mod benchmark;
pub mod checkpoint;
pub mod config;
pub mod efficiency;
pub mod evaluation;
pub mod matched_quality;
pub mod optim;
pub mod posttrain;
pub mod pretrain;
pub mod qualification;
pub mod scheduler;
pub mod screening;
pub mod stability;
pub mod statistical;
pub mod stress;
pub mod synthetic;
#[cfg(target_os = "linux")]
pub mod worker;
