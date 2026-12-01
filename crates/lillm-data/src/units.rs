//! Checked integer newtypes for quantities owned by `lillm-data`.
//!
//! Token counts flow through shards, samplers, budgets and telemetry. Every
//! arithmetic operation on [`TokenCount`] is checked: an overflow or an
//! underflow is reported as [`CountError`], never as a panic or a silent wrap.

use serde::{Deserialize, Serialize};

/// Errors from checked arithmetic on count newtypes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CountError {
    /// `a + b` exceeded `u64::MAX`.
    #[error("token count overflow: {a} + {b} exceeds u64::MAX")]
    Overflow {
        /// Left operand.
        a: u64,
        /// Right operand.
        b: u64,
    },
    /// `a - b` with `b > a` (counts are never negative).
    #[error("token count underflow: {a} - {b} would be negative")]
    Underflow {
        /// Left operand.
        a: u64,
        /// Right operand.
        b: u64,
    },
    /// `a * n` exceeded `u64::MAX`.
    #[error("token count overflow: {a} * {n} exceeds u64::MAX")]
    MulOverflow {
        /// Left operand.
        a: u64,
        /// Multiplier.
        n: u64,
    },
    /// Division by zero.
    #[error("token count division by zero")]
    DivisionByZero,
}

/// Number of tokens (a non-negative `u64`).
///
/// Serialized as a bare integer. Use [`TokenCount::get`] when a raw `u64` is
/// needed for FFI-free reporting; arithmetic goes through the `checked_*`
/// methods so that inconsistent manifests fail loudly instead of wrapping.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct TokenCount(u64);

impl TokenCount {
    /// The count `0`.
    pub const ZERO: Self = Self(0);
    /// The largest representable count.
    pub const MAX: Self = Self(u64::MAX);

    /// Wraps a raw count.
    pub const fn new(n: u64) -> Self {
        Self(n)
    }

    /// The raw `u64` value.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Checked addition.
    pub fn checked_add(self, other: Self) -> Result<Self, CountError> {
        self.0
            .checked_add(other.0)
            .map(Self)
            .ok_or(CountError::Overflow {
                a: self.0,
                b: other.0,
            })
    }

    /// Checked subtraction (`self - other`, error when `other > self`).
    pub fn checked_sub(self, other: Self) -> Result<Self, CountError> {
        self.0
            .checked_sub(other.0)
            .map(Self)
            .ok_or(CountError::Underflow {
                a: self.0,
                b: other.0,
            })
    }

    /// Checked multiplication by a raw factor.
    pub fn checked_mul(self, n: u64) -> Result<Self, CountError> {
        self.0
            .checked_mul(n)
            .map(Self)
            .ok_or(CountError::MulOverflow { a: self.0, n })
    }

    /// Checked integer division (counts per group, tokens per window, ...).
    pub fn checked_div(self, n: u64) -> Result<Self, CountError> {
        if n == 0 {
            return Err(CountError::DivisionByZero);
        }
        Ok(Self(self.0 / n))
    }

    /// Ratio of two counts in `[0, ∞)`, for telemetry (tokens per second, padding fraction).
    pub fn ratio(self, other: Self) -> f64 {
        if other.0 == 0 {
            return 0.0;
        }
        self.0 as f64 / other.0 as f64
    }
}

impl From<u64> for TokenCount {
    fn from(n: u64) -> Self {
        Self(n)
    }
}

impl From<TokenCount> for u64 {
    fn from(n: TokenCount) -> Self {
        n.0
    }
}

impl std::fmt::Display for TokenCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn checked_arithmetic_reports_instead_of_wrapping() {
        let a = TokenCount::new(5);
        let b = TokenCount::new(3);
        assert_eq!(a.checked_add(b), Ok(TokenCount::new(8)));
        assert_eq!(a.checked_sub(b), Ok(TokenCount::new(2)));
        assert_eq!(b.checked_sub(a), Err(CountError::Underflow { a: 3, b: 5 }));
        assert_eq!(
            TokenCount::MAX.checked_add(TokenCount::new(1)),
            Err(CountError::Overflow { a: u64::MAX, b: 1 })
        );
        assert_eq!(a.checked_mul(0), Ok(TokenCount::ZERO));
        assert!(TokenCount::MAX.checked_mul(2).is_err());
        assert_eq!(a.checked_div(0), Err(CountError::DivisionByZero));
        assert_eq!(a.checked_div(2), Ok(TokenCount::new(2)));
    }

    #[test]
    fn serde_is_a_bare_integer() {
        let json = serde_json::to_string(&TokenCount::new(42)).unwrap();
        assert_eq!(json, "42");
        let back: TokenCount = serde_json::from_str("42").unwrap();
        assert_eq!(back.get(), 42);
    }
}
