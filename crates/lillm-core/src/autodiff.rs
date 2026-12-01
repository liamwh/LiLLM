//! Scalar reverse-mode autodiff for the learning exercise, not model training.

use std::{
    cell::RefCell,
    collections::HashSet,
    ops::{Add, Div, Mul, Neg, Sub},
    rc::Rc,
};

#[derive(Debug)]
struct Node {
    data: f64,
    grad: f64,
    parents: Vec<(Value, f64)>,
}

/// One scalar in a directed acyclic graph, with shared identity on clone.
#[derive(Clone, Debug)]
pub struct Value(Rc<RefCell<Node>>);

impl Value {
    /// Create a scalar leaf.
    pub fn new(data: f64) -> Self {
        Self::with_parents(data, Vec::new())
    }

    fn with_parents(data: f64, parents: Vec<(Self, f64)>) -> Self {
        Self(Rc::new(RefCell::new(Node {
            data,
            grad: 0.0,
            parents,
        })))
    }

    /// Forward value.
    pub fn data(&self) -> f64 {
        self.0.borrow().data
    }
    /// Derivative produced by the last reverse pass through this scalar.
    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    /// Integer power, with the usual floating-point domain behavior.
    pub fn pow(self, exponent: i32) -> Self {
        let x = self.data();
        let y = x.powi(exponent);
        let derivative = match exponent {
            0 => 0.0,
            i32::MIN => f64::from(exponent) * (y / x),
            n => f64::from(n) * x.powi(n - 1),
        };
        Self::with_parents(y, vec![(self, derivative)])
    }
    /// Natural exponential.
    pub fn exp(self) -> Self {
        let y = self.data().exp();
        Self::with_parents(y, vec![(self, y)])
    }
    /// Natural logarithm, defined for positive inputs.
    pub fn log(self) -> Self {
        let x = self.data();
        Self::with_parents(x.ln(), vec![(self, x.recip())])
    }
    /// Hyperbolic tangent.
    pub fn tanh(self) -> Self {
        let y = self.data().tanh();
        Self::with_parents(y, vec![(self, 1.0 - y * y)])
    }
    /// Rectifier with derivative zero at the kink.
    pub fn relu(self) -> Self {
        let x = self.data();
        Self::with_parents(x.max(0.0), vec![(self, if x > 0.0 { 1.0 } else { 0.0 })])
    }

    /// Compute gradients by the chain rule in reverse topological order [R32].
    ///
    /// Each reachable node is cleared once, then receives contributions from
    /// every outgoing edge, including duplicate edges. Replaying this pass
    /// replaces the previous gradients rather than accumulating stale state.
    pub fn backward(&self) {
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                node.0.borrow_mut().grad = 0.0;
                order.push(node);
            } else if seen.insert(Rc::as_ptr(&node.0)) {
                stack.push((node.clone(), true));
                stack.extend(
                    node.0
                        .borrow()
                        .parents
                        .iter()
                        .map(|(v, _)| (v.clone(), false)),
                );
            }
        }
        self.0.borrow_mut().grad = 1.0;
        for node in order.iter().rev() {
            let current = node.0.borrow();
            for (parent, partial) in &current.parents {
                parent.0.borrow_mut().grad += current.grad * partial;
            }
        }
    }
}

impl Add for Value {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::with_parents(self.data() + rhs.data(), vec![(self, 1.0), (rhs, 1.0)])
    }
}
impl Sub for Value {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::with_parents(self.data() - rhs.data(), vec![(self, 1.0), (rhs, -1.0)])
    }
}
impl Mul for Value {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let (x, y) = (self.data(), rhs.data());
        Self::with_parents(x * y, vec![(self, y), (rhs, x)])
    }
}
impl Neg for Value {
    type Output = Self;
    fn neg(self) -> Self {
        Self::with_parents(-self.data(), vec![(self, -1.0)])
    }
}
impl Div for Value {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let y = rhs.data();
        let quotient = self.data() / y;
        Self::with_parents(quotient, vec![(self, y.recip()), (rhs, -quotient / y)])
    }
}
impl Div<f64> for Value {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::with_parents(self.data() / rhs, vec![(self, rhs.recip())])
    }
}

/// Fixed, deterministic SGD demonstrations using the scalar graph.
pub mod exercise {
    use super::Value;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    /// One loss and gradient snapshot, taken before the SGD update.
    #[derive(Clone, Debug, PartialEq, serde::Serialize)]
    pub struct ExerciseStep {
        /// Zero-based update index.
        pub step: usize,
        /// Mean squared error over the entire grid.
        pub loss: f64,
        /// Tuples of parameter name, value and gradient.
        pub params: Vec<(String, f64, f64)>,
    }

    /// Fit `sin(x)` on a fixed 33-point grid covering `[-π, π]`, using a
    /// 1-16-1 tanh MLP with a linear readout and full-batch SGD.
    pub fn run_sine_fit(steps: usize, lr: f64, seed: u64) -> Vec<ExerciseStep> {
        let grid: Vec<_> = (0..=32)
            .map(|i| {
                let x = (f64::from(i) / 16.0 - 1.0) * std::f64::consts::PI;
                ([x], x.sin())
            })
            .collect();
        fit(steps, lr, seed, 16, &grid)
    }

    /// Fit the four XOR targets with a 2-3-1 tanh MLP and fixed SGD settings.
    pub fn run_xor(steps: usize) -> Vec<ExerciseStep> {
        fit(
            steps,
            0.1,
            7,
            3,
            &[
                ([-1.0, -1.0], 0.0),
                ([-1.0, 1.0], 1.0),
                ([1.0, -1.0], 1.0),
                ([1.0, 1.0], 0.0),
            ],
        )
    }

    fn fit<const INPUTS: usize>(
        steps: usize,
        lr: f64,
        seed: u64,
        hidden: usize,
        data: &[([f64; INPUTS], f64)],
    ) -> Vec<ExerciseStep> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let stride = INPUTS + 2;
        let mut params = Vec::with_capacity(hidden * stride + 1);
        for i in 0..hidden {
            for j in 0..INPUTS {
                params.push((
                    format!("hidden.{i}.weight.{j}"),
                    rng.random_range(-1.0..1.0),
                ));
            }
            params.push((format!("hidden.{i}.bias"), rng.random_range(-0.5..0.5)));
            params.push((
                format!("output.weight.{i}"),
                rng.random_range(-0.5..0.5) / (hidden as f64).sqrt(),
            ));
        }
        params.push(("output.bias".into(), 0.0));
        let mut trace = Vec::with_capacity(steps);
        for step in 0..steps {
            let nodes: Vec<_> = params.iter().map(|(_, v)| Value::new(*v)).collect();
            let mut loss = Value::new(0.0);
            for (x, y) in data {
                let mut prediction = nodes[hidden * stride].clone();
                for group in nodes[..hidden * stride].chunks_exact(stride) {
                    let activation = x
                        .iter()
                        .zip(group)
                        .fold(group[INPUTS].clone(), |sum, (&x, w)| {
                            sum + Value::new(x) * w.clone()
                        });
                    prediction = prediction + activation.tanh() * group[INPUTS + 1].clone();
                }
                loss = loss + (prediction - Value::new(*y)).pow(2);
            }
            let loss = loss / data.len() as f64;
            loss.backward();
            let snapshot = params
                .iter_mut()
                .zip(&nodes)
                .map(|((name, value), node)| {
                    let grad = node.grad();
                    let entry = (name.clone(), *value, grad);
                    *value -= lr * grad;
                    entry
                })
                .collect();
            trace.push(ExerciseStep {
                step,
                loss: loss.data(),
                params: snapshot,
            });
        }
        trace
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn finite_difference_and_shared_edges() {
        let compute = |x: Value| {
            let z = (x.clone().exp() / (x.clone().pow(2) + Value::new(1.0))).log();
            z.clone().tanh() + (-z.clone()).relu() + z.clone() * z + x / 3.0
        };
        let x = Value::new(0.7);
        let result = compute(x.clone());
        result.backward();
        let delta = 1e-5;
        let want = (compute(Value::new(0.7 + delta)).data()
            - compute(Value::new(0.7 - delta)).data())
            / (2.0 * delta);
        assert_abs_diff_eq!(x.grad(), want, epsilon = 1e-8);
        result.backward();
        assert_abs_diff_eq!(x.grad(), want, epsilon = 1e-8);
        let shared = x.clone() * x.clone();
        (shared.clone() + shared).backward();
        assert_abs_diff_eq!(x.grad(), 2.8, epsilon = 1e-8);
    }

    #[test]
    fn exercises_learn() {
        let sine = exercise::run_sine_fit(80, 0.06, 123);
        assert!(sine.last().unwrap().loss < sine.first().unwrap().loss * 0.25);
        let xor = exercise::run_xor(300);
        assert!(xor.last().unwrap().loss < 0.01);
    }
}
