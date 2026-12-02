//! Versioned, evaluation-only algorithmic tasks and exact-answer scoring.

use std::collections::BTreeMap;

use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::Serialize;

mod provenance;
pub use provenance::{DepthEvidence, DepthSupport, ProvenanceError, recorded_depth};

/// Increment this when changing any seed, template, draw order or answer rule.
pub const SUITE_VERSION: u32 = 1;
/// Identifier for the frozen integer parser and its whitespace policy.
pub const ANSWER_POLICY: &str = "canonical_i16_minus99_to_99_trim_ascii_v1";
/// The trivial controls never fit to held-out outcomes.
pub const BASELINE_POLICY: &str = "count_guess_two_pattern_copy_last_arithmetic_copy_left_v1";

const EXAMPLES_PER_TASK: usize = 4;

/// Independent generated sets. Neither set is used to update model weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Development prompts, separate from the reported evaluation.
    Development,
    /// The frozen set used to compare checkpoints and inference depths.
    HeldOut,
}

impl Split {
    /// Frozen ChaCha20 seed for this suite version and split.
    pub const fn seed(self) -> u64 {
        match self {
            Self::Development => 0x4c49_4c53_594e_0101,
            Self::HeldOut => 0x4c49_4c53_594e_0102,
        }
    }
}

/// One task family, scored separately as well as over the full suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    /// Count a specified character in a short sequence.
    Counting,
    /// Give the next term of a constant-step sequence.
    PatternContinuation,
    /// Evaluate a bounded signed integer expression.
    BoundedArithmetic,
}

impl Task {
    const ALL: [Self; 3] = [
        Self::Counting,
        Self::PatternContinuation,
        Self::BoundedArithmetic,
    ];
}

/// Identifies a case within a split and suite version, independent of tokenisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct CaseId {
    /// Task family.
    pub task: Task,
    /// Zero-based index within that family.
    pub index: usize,
}

/// The exact raw prompt and reference answers to reuse at every inference depth.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Example {
    /// Case identity within this suite version and split.
    pub id: CaseId,
    /// Frozen template identifier.
    pub template: &'static str,
    /// Literal base-model continuation prefix, with no answer tokens.
    pub prompt: String,
    /// Canonical answer as a signed integer.
    pub expected: i16,
    /// Trivial task-specific prediction.
    pub baseline: i16,
}

/// Generate the full versioned split in stable order. Development and held-out
/// use different template IDs, character alphabets and numeric input ranges.
pub fn examples(split: Split) -> impl Iterator<Item = Example> {
    let mut rng = ChaCha20Rng::seed_from_u64(split.seed());
    Task::ALL
        .into_iter()
        .flat_map(move |task| (0..EXAMPLES_PER_TASK).map(move |index| CaseId { task, index }))
        .map(move |id| {
            let (template, prompt, expected, baseline) = match id.task {
                Task::Counting => counting(split, id.index, &mut rng),
                Task::PatternContinuation => pattern(split, id.index, &mut rng),
                Task::BoundedArithmetic => arithmetic(split, id.index, &mut rng),
            };
            Example {
                id,
                template,
                prompt,
                expected,
                baseline,
            }
        })
}

// Draw integers in [0, bound) without modulo bias. Keep the mapping from the
// ChaCha stream explicit so rand convenience-distribution changes cannot move
// the frozen examples. Every bound below is a small positive integer.
fn below(rng: &mut ChaCha20Rng, bound: u32) -> i16 {
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let word = rng.next_u32();
        if word >= threshold {
            return (word % bound) as i16;
        }
    }
}

// Uniform Fisher–Yates permutation of seven slots with a predeclared number
// of target characters. Including 0 and 6 prevents a narrow middle-count test.
fn counting(split: Split, index: usize, rng: &mut ChaCha20Rng) -> (&'static str, String, i16, i16) {
    let (target, foil, hits) = match split {
        Split::Development => ('a', 'b', [1, 3, 4, 5][index]),
        Split::HeldOut => ('x', 'y', [0, 2, 3, 6][index]),
    };
    let mut slots = [foil; 7];
    slots[..hits].fill(target);
    for i in (1..slots.len()).rev() {
        slots.swap(i, below(rng, (i + 1) as u32) as usize);
    }
    let sequence: String = slots.into_iter().collect();
    let (template, prompt) = match split {
        Split::Development => ("count_a_v1", format!("Count a in {sequence}:")),
        Split::HeldOut => ("count_x_v1", format!("x count in {sequence} =")),
    };
    (template, prompt, hits as i16, 2)
}

// Four visible terms a, a+d, a+2d, a+3d; the answer is a+4d. The
// development values are <=25 and the held-out values are >=33.
fn pattern(split: Split, index: usize, rng: &mut ChaCha20Rng) -> (&'static str, String, i16, i16) {
    let magnitude = 1 + below(rng, 3);
    let (a, step) = match split {
        Split::Development => (1 + index as i16 * 3 + below(rng, 3), magnitude),
        Split::HeldOut => (45 + index as i16 * 5 + below(rng, 5), -magnitude),
    };
    let (b, c, d) = (a + step, a + 2 * step, a + 3 * step);
    let (template, prompt) = match split {
        Split::Development => ("step_up_v1", format!("Continue {a} {b} {c} {d}:")),
        Split::HeldOut => (
            "step_down_v1",
            format!("Next (same step): {a},{b},{c},{d},"),
        ),
    };
    (template, prompt, d + step, d)
}

// Operands stay disjoint across sets; held-out includes both signs. All
// answers fit in [-99, 99] and need at most three canonical bytes.
fn arithmetic(
    split: Split,
    index: usize,
    rng: &mut ChaCha20Rng,
) -> (&'static str, String, i16, i16) {
    match split {
        Split::Development => {
            let left = 1 + index as i16;
            let right = 1 + below(rng, 4);
            (
                "sum_v1",
                format!("Calculate {left}+{right}:"),
                left + right,
                left,
            )
        }
        Split::HeldOut => {
            let left = 12 + index as i16 * 4 + below(rng, 4);
            let right = 32 + below(rng, 9);
            let (op, answer) = if index.is_multiple_of(2) {
                ('+', left + right)
            } else {
                ('-', left - right)
            };
            (
                "signed_expression_v1",
                format!("{left} {op} {right} ="),
                answer,
                left,
            )
        }
    }
}

/// Mutually exclusive result for a single completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The canonical integer equals the reference answer.
    Correct,
    /// A valid bounded integer differs from the reference answer.
    WrongAnswer,
    /// No text other than optional ASCII whitespace.
    Empty,
    /// The text is not exactly one canonical ASCII decimal integer.
    Malformed,
    /// A canonical integer lies outside the suite's answer domain.
    OutOfRange,
}

/// Score the entire completion, not a number extracted from it. Only leading
/// and trailing ASCII whitespace is ignored; plus signs, leading zeroes,
/// negative zero, punctuation, multiple answers and prose are rejected.
pub fn score_completion(expected: i16, completion: &str) -> Verdict {
    let text = completion.trim_ascii();
    if text.is_empty() {
        return Verdict::Empty;
    }
    let digits = text.strip_prefix('-').unwrap_or(text);
    if digits.is_empty()
        || (digits.starts_with('0') && text != "0")
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Verdict::Malformed;
    }
    match text.parse::<i16>() {
        Ok(number @ -99..=99) => compare(expected, number),
        _ => Verdict::OutOfRange,
    }
}

fn compare(expected: i16, predicted: i16) -> Verdict {
    if expected == predicted {
        Verdict::Correct
    } else {
        Verdict::WrongAnswer
    }
}

/// Baseline scores evaluated on exactly the supplied cases, without decoding.
pub fn baseline(examples: &[Example]) -> Scores {
    summarize(
        examples
            .iter()
            .map(|case| (case.id.task, compare(case.expected, case.baseline))),
    )
}

/// Exact counts by failure category. They sum to `examples - correct`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Failures {
    /// Valid but incorrect numbers.
    pub wrong_answer: usize,
    /// Completions with no non-whitespace content.
    pub empty: usize,
    /// Completions outside the required text grammar.
    pub malformed: usize,
    /// Canonical integers outside the answer domain.
    pub out_of_range: usize,
}

/// Quality and the exact denominator used to determine it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Quality {
    /// All evaluated cases, including malformed and empty completions.
    pub examples: usize,
    /// Number of exact answers.
    pub correct: usize,
    /// `correct / examples`, absent for an empty denominator.
    pub accuracy: Option<f64>,
    /// Breakdown of unsuccessful answers.
    pub failures: Failures,
}

/// Aggregate and task-level quality for one model depth or the trivial control.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Scores {
    /// Micro-average across all examples, not just parsed answers.
    pub overall: Quality,
    /// Separate exact counts and accuracies by task family.
    pub by_task: BTreeMap<Task, Quality>,
}

/// Accumulate all completed cases. An invalid completion never drops a case
/// from the denominator, and each failure increments exactly one count.
pub fn summarize(results: impl IntoIterator<Item = (Task, Verdict)>) -> Scores {
    let mut overall = Counts::default();
    let mut by_task: [Counts; Task::ALL.len()] = Default::default();
    for (task, verdict) in results {
        overall.record(verdict);
        by_task[task as usize].record(verdict);
    }
    Scores {
        overall: overall.finish(),
        by_task: Task::ALL
            .into_iter()
            .zip(by_task.map(Counts::finish))
            .collect(),
    }
}

#[derive(Default)]
struct Counts {
    examples: usize,
    correct: usize,
    failures: Failures,
}

impl Counts {
    fn record(&mut self, verdict: Verdict) {
        self.examples += 1;
        match verdict {
            Verdict::Correct => self.correct += 1,
            Verdict::WrongAnswer => self.failures.wrong_answer += 1,
            Verdict::Empty => self.failures.empty += 1,
            Verdict::Malformed => self.failures.malformed += 1,
            Verdict::OutOfRange => self.failures.out_of_range += 1,
        }
    }

    fn finish(self) -> Quality {
        Quality {
            examples: self.examples,
            correct: self.correct,
            accuracy: (self.examples != 0).then(|| self.correct as f64 / self.examples as f64),
            failures: self.failures,
        }
    }
}

#[cfg(test)]
mod tests;
