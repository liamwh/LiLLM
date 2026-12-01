//! Checked integer units for electricity accounting.

use serde::{Deserialize, Serialize};

/// Invalid quantity or overflow in checked unit arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UnitError {
    /// Negative quantity or multiplier.
    #[error("electricity quantities must be nonnegative")]
    Negative,
    /// Unrepresentable result.
    #[error("electricity quantity is out of range")]
    Overflow,
}

macro_rules! units {
    ($(#[$doc:meta])* $name:ident, $int:ty, $repr:literal, $validate:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(try_from = $repr, into = $repr)]
        pub struct $name($int);

        impl $name {
            /// Zero in this unit.
            pub const ZERO: Self = Self(0);

            /// Validates the integer quantity.
            pub fn new(value: $int) -> Result<Self, UnitError> {
                if ($validate)(value) { Ok(Self(value)) } else { Err(UnitError::Negative) }
            }

            /// Extracts the integer quantity.
            pub const fn get(self) -> $int { self.0 }

            /// Adds quantities of the same unit, rejecting overflow.
            pub fn checked_add(self, rhs: Self) -> Result<Self, UnitError> {
                Self::new(self.0.checked_add(rhs.0).ok_or(UnitError::Overflow)?)
            }

            /// Subtracts quantities of the same unit, rejecting a negative result.
            pub fn checked_sub(self, rhs: Self) -> Result<Self, UnitError> {
                if rhs > self { return Err(UnitError::Negative); }
                Self::new(self.0.checked_sub(rhs.0).ok_or(UnitError::Overflow)?)
            }

            /// Multiplies by an integer, rejecting overflow or a negative factor.
            pub fn checked_mul(self, factor: $int) -> Result<Self, UnitError> {
                if !($validate)(factor) { return Err(UnitError::Negative); }
                Self::new(self.0.checked_mul(factor).ok_or(UnitError::Overflow)?)
            }
        }

        impl TryFrom<$int> for $name {
            type Error = UnitError;
            fn try_from(value: $int) -> Result<Self, Self::Error> { Self::new(value) }
        }

        impl From<$name> for $int {
            fn from(quantity: $name) -> Self { quantity.get() }
        }
    };
}

units!(/// Nonnegative cost or allowance, in millionths of a euro.
    MicroEuros, i64, "i64", |value| value >= 0);
units!(/// Integer energy in joules.
    Joules, u64, "u64", |_: u64| true);
units!(/// Integer power in milli-watts.
    MilliWatts, u64, "u64", |_: u64| true);
units!(/// Nonnegative tariff in millionths of a euro per kilowatt-hour.
    MicroEurosPerKwh, i64, "i64", |value| value >= 0);

impl Joules {
    /// Computes `ceil(joules × tariff / 3,600,000)` in micro-euros.
    /// The `i128` product is exact for all supported operands.
    pub fn cost(self, tariff: MicroEurosPerKwh) -> Result<MicroEuros, UnitError> {
        const JOULES_PER_KWH: i128 = 3_600_000;
        let product = i128::from(self.0) * i128::from(tariff.0);
        let rounded = product / JOULES_PER_KWH + i128::from(product % JOULES_PER_KWH != 0);
        i64::try_from(rounded)
            .map(MicroEuros)
            .map_err(|_| UnitError::Overflow)
    }
}

impl MilliWatts {
    /// Computes `ceil(milliwatts × milliseconds / 1,000,000)` in joules.
    /// Both unsigned operands may span the full `u64` range.
    pub fn energy_bound(self, milliseconds: u64) -> Result<Joules, UnitError> {
        let product = u128::from(self.0) * u128::from(milliseconds);
        u64::try_from(product.div_ceil(1_000_000))
            .map(Joules)
            .map_err(|_| UnitError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn checked_units_reject_overflow_and_negative_values() {
        assert_eq!(MicroEuros::new(-1), Err(UnitError::Negative));
        assert!(serde_json::from_str::<MicroEuros>("-1").is_err());
        assert_eq!(
            MicroEuros::ZERO.checked_sub(MicroEuros::new(1).unwrap()),
            Err(UnitError::Negative)
        );
        assert_eq!(
            Joules::new(u64::MAX)
                .unwrap()
                .checked_add(Joules::new(1).unwrap()),
            Err(UnitError::Overflow)
        );
        assert_eq!(
            Joules::new(u64::MAX)
                .unwrap()
                .cost(MicroEurosPerKwh::new(i64::MAX).unwrap()),
            Err(UnitError::Overflow)
        );
    }

    #[test]
    fn cost_and_energy_round_up_without_floating_point() {
        let tariff = MicroEurosPerKwh::new(300_000).unwrap();
        assert_eq!(Joules::new(1).unwrap().cost(tariff).unwrap().get(), 1);
        assert_eq!(
            Joules::new(3_600_000).unwrap().cost(tariff).unwrap().get(),
            300_000
        );
        assert_eq!(
            MilliWatts::new(450_001)
                .unwrap()
                .energy_bound(1_000)
                .unwrap()
                .get(),
            451
        );
    }
}
