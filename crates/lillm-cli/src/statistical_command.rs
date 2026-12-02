use color_eyre::eyre::{Result, eyre};
use lillm_registry::specs::{
    JobSpec, StatisticalFitLimits, StatisticalGenerationMode, StatisticalOrder, StatisticalSource,
    StatisticalSplit,
};
use lillm_registry::{Db, Page};
use lillm_telemetry::ledger::Ledger;

use crate::args::{BaselineOrder, HeldOut, Statistical};
use crate::{print, request_id, submit};

pub(crate) async fn run(
    db: &Db,
    ledger: &Ledger,
    command: Statistical,
    compact: bool,
) -> Result<()> {
    let (spec, submission) = match command {
        Statistical::Fit {
            dataset,
            tokenizer,
            order,
            alpha,
            rows,
            seed,
            epochs,
            comparator,
            max_valid_tokens,
            max_batches,
            max_elapsed_ms,
            max_entries,
            submission,
        } => (
            JobSpec::StatisticalFit {
                model_id: request_id(&submission),
                dataset_id: dataset,
                tokenizer_id: tokenizer,
                source: StatisticalSource {
                    rows,
                    seed,
                    epochs,
                    comparator_run_id: comparator,
                },
                order: match order {
                    BaselineOrder::Unigram => StatisticalOrder::Unigram,
                    BaselineOrder::Bigram => StatisticalOrder::Bigram,
                    BaselineOrder::Trigram => StatisticalOrder::Trigram,
                },
                alpha,
                limits: StatisticalFitLimits {
                    max_valid_tokens,
                    max_batches,
                    max_elapsed_ms,
                    max_entries,
                },
            },
            submission,
        ),
        Statistical::Evaluate {
            model,
            split,
            max_batches,
            compare_checkpoint,
            submission,
        } => (
            JobSpec::StatisticalEvaluate {
                model_id: model,
                split: match split {
                    HeldOut::Validation => StatisticalSplit::Validation,
                    HeldOut::Test => StatisticalSplit::Test,
                },
                max_batches,
                compare_checkpoint_id: compare_checkpoint,
            },
            submission,
        ),
        Statistical::Generate {
            model,
            prompt,
            sample,
            seed,
            max_new_tokens,
            submission,
        } => (
            JobSpec::StatisticalGenerate {
                model_id: model,
                prompt,
                mode: if sample {
                    StatisticalGenerationMode::Sample
                } else {
                    StatisticalGenerationMode::Greedy
                },
                seed,
                max_new_tokens,
            },
            submission,
        ),
        Statistical::Show { model } => {
            return print(
                &db.registry()
                    .get_statistical_model(model)
                    .await?
                    .ok_or_else(|| eyre!("statistical model {model} not found"))?,
                compact,
            );
        }
        Statistical::List => {
            return print(
                &db.registry()
                    .list_statistical_models(Page::default())
                    .await?,
                compact,
            );
        }
    };
    submit(db, ledger, spec, submission, compact).await
}
