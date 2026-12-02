use std::collections::BTreeSet;

use super::*;

#[test]
fn v1_generates_frozen_disjoint_prompts_and_answers() {
    let development: Vec<_> = examples(Split::Development).collect();
    let held_out: Vec<_> = examples(Split::HeldOut).collect();
    let frozen = [
        ("x count in yyyyyyy =", 0),
        ("x count in yxyyyxy =", 2),
        ("x count in xyxyxyy =", 3),
        ("x count in xxxxxxy =", 6),
        ("Next (same step): 45,43,41,39,", 37),
        ("Next (same step): 53,51,49,47,", 45),
        ("Next (same step): 57,54,51,48,", 45),
        ("Next (same step): 61,58,55,52,", 49),
        ("15 + 38 =", 53),
        ("18 - 32 =", -14),
        ("22 + 34 =", 56),
        ("24 - 34 =", -10),
    ];
    assert_eq!(
        held_out
            .iter()
            .map(|case| (case.prompt.as_str(), case.expected))
            .collect::<Vec<_>>(),
        frozen,
        "version 1 held-out bytes or answers changed",
    );
    let frozen_development = [
        ("Count a in abbbbbb:", 1),
        ("Count a in abbabba:", 3),
        ("Count a in aabbaba:", 4),
        ("Count a in aabaaba:", 5),
        ("Continue 3 5 7 9:", 11),
        ("Continue 4 7 10 13:", 16),
        ("Continue 8 10 12 14:", 16),
        ("Continue 11 12 13 14:", 15),
        ("Calculate 1+1:", 2),
        ("Calculate 2+3:", 5),
        ("Calculate 3+1:", 4),
        ("Calculate 4+2:", 6),
    ];
    assert_eq!(
        development
            .iter()
            .map(|case| (case.prompt.as_str(), case.expected))
            .collect::<Vec<_>>(),
        frozen_development,
        "version 1 development bytes or answers changed",
    );
    let held_out_templates: BTreeSet<_> = held_out.iter().map(|case| case.template).collect();
    let development_templates = development.iter().map(|case| case.template).collect();
    assert!(
        held_out_templates.is_disjoint(&development_templates),
        "held-out templates must not be used by the development set",
    );
}

#[test]
fn answer_is_the_entire_canonical_bounded_integer() {
    for (answer, completion, expected) in [
        (2, " 2\r\n", Verdict::Correct),
        (-14, "\t-14 ", Verdict::Correct),
        (0, "0", Verdict::Correct),
        (0, "-0", Verdict::Malformed),
        (2, "+2", Verdict::Malformed),
        (2, "02", Verdict::Malformed),
        (2, "2 and 3", Verdict::Malformed),
        (2, "2\n2", Verdict::Malformed),
        (2, "2.", Verdict::Malformed),
        (2, "２", Verdict::Malformed),
        (2, "\u{a0}2", Verdict::Malformed),
        (-14, "−14", Verdict::Malformed),
        (2, "", Verdict::Empty),
        (2, " \r\t", Verdict::Empty),
        (2, "-99", Verdict::WrongAnswer),
        (2, "99", Verdict::WrongAnswer),
        (2, "100", Verdict::OutOfRange),
        (2, "-100", Verdict::OutOfRange),
        (2, "9999999999999999999999999999", Verdict::OutOfRange),
    ] {
        assert_eq!(
            score_completion(answer, completion),
            expected,
            "completion {completion:?}",
        );
    }
}

#[test]
fn all_failures_count_and_the_baseline_uses_the_same_held_out_denominator() {
    let stats = summarize([
        (Task::Counting, Verdict::Correct),
        (Task::Counting, Verdict::Empty),
        (Task::Counting, Verdict::Malformed),
        (Task::BoundedArithmetic, Verdict::WrongAnswer),
        (Task::BoundedArithmetic, Verdict::OutOfRange),
    ]);
    assert_eq!(
        stats.overall.accuracy,
        Some(0.2),
        "unparseable outputs belong in the denominator",
    );
    assert_eq!(
        stats.overall.failures,
        Failures {
            wrong_answer: 1,
            empty: 1,
            malformed: 1,
            out_of_range: 1,
        },
        "failure classes must not double count",
    );
    assert_eq!(
        stats.by_task[&Task::PatternContinuation].accuracy,
        None,
        "no accuracy is defined without examples",
    );

    let cases: Vec<_> = examples(Split::HeldOut).collect();
    let trivial = baseline(&cases);
    assert_eq!(
        (trivial.overall.correct, trivial.overall.examples),
        (1, 12),
        "only the fixed guess of two wins, and every held-out example is scored",
    );
    for (task, correct) in [
        (Task::Counting, 1),
        (Task::PatternContinuation, 0),
        (Task::BoundedArithmetic, 0),
    ] {
        let quality = &trivial.by_task[&task];
        assert_eq!(
            (quality.correct, quality.examples),
            (correct, 4),
            "baseline denominator and correct counts for {task:?}"
        );
    }
}
