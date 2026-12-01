//! Counts shared with model training and inference.

use serde::{Deserialize, Serialize};

/// Number of trainable scalar elements, not the number of tensors.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct ParamCount(u64);

impl ParamCount {
    /// An empty parameter set.
    pub const ZERO: Self = Self(0);

    /// Wrap a count of scalar elements.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Unwrap the scalar element count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Combine disjoint parameter counts, returning `None` on overflow.
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        match self.0.checked_add(other.0) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }

    /// Subtract a subset of parameters, returning `None` on underflow.
    pub const fn checked_sub(self, other: Self) -> Option<Self> {
        match self.0.checked_sub(other.0) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }

    /// Count `factor` equally sized, disjoint parameter sets.
    pub const fn checked_mul(self, factor: u64) -> Option<Self> {
        match self.0.checked_mul(factor) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }
}

impl std::fmt::Display for ParamCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// Number of committed optimiser updates, excluding micro-batches and retries.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct OptimizerStep(u64);

impl OptimizerStep {
    /// No updates have been committed.
    pub const ZERO: Self = Self(0);

    /// Wrap a committed update count, for example when restoring a checkpoint.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Unwrap the committed update count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Advance by one committed optimiser update, returning `None` on overflow.
    pub const fn checked_next(self) -> Option<Self> {
        self.checked_add(1)
    }

    /// Advance by `updates` committed updates, returning `None` on overflow.
    pub const fn checked_add(self, updates: u64) -> Option<Self> {
        match self.0.checked_add(updates) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }

    /// Number of updates strictly after `earlier` and through this step.
    pub const fn checked_since(self, earlier: Self) -> Option<u64> {
        self.0.checked_sub(earlier.0)
    }
}

impl std::fmt::Display for OptimizerStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn counts_overflow_and_serialize_as_integers() {
        assert_eq!(
            ParamCount::new(u64::MAX).checked_add(ParamCount::new(1)),
            None
        );
        assert_eq!(ParamCount::new(u64::MAX).checked_mul(2), None);
        assert_eq!(ParamCount::ZERO.checked_sub(ParamCount::new(1)), None);
        let step = OptimizerStep::new(11).checked_next().unwrap();
        assert_eq!(step.checked_since(OptimizerStep::new(8)), Some(4));
        assert_eq!(OptimizerStep::new(u64::MAX).checked_next(), None);
        assert_eq!(serde_json::to_value(step).unwrap(), 12);
        assert_eq!(
            serde_json::from_value::<ParamCount>(serde_json::json!(47))
                .unwrap()
                .get(),
            47
        );
    }
}
