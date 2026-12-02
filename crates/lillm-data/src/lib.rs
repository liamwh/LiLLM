//! Data: dataset acquisition and provenance, the from-scratch byte-level BPE
//! tokenizer, versioned memory-mapped token shards, reproducible packing and
//! batching, and the deterministic post-training fixture datasets.

#![deny(unsafe_code)]

pub mod batching;
pub mod curriculum;
pub mod dataset;
pub mod fixtures;
pub mod prepared;
pub mod shards;
pub mod tokenizer;
pub mod units;
