#![allow(clippy::unwrap_used)]

use burn::module::ModuleMapper;

use crate::config::ModelConfig;
use crate::model::{ForwardInput, Model};

use super::*;

const DENSE: &str =
    "schema_version=1\nfamily=\"dense\"\nprofile=\"micro\"\nngram_memory=\"hashed\"\n";

#[test]
fn ngram_bucket_selection_is_causal_across_segments_pad_and_bos() {
    let cfg = ModelConfig::from_toml_str(&format!(
        "{DENSE}[ngram]\nwidth=3\nbuckets=[97,101]\nseed=17"
    ))
    .unwrap();
    let device = Device::flex();
    let positions = Tensor::from_data(TensorData::new((0..11i32).collect(), [1, 11]), &device);
    // Positions deliberately do not reset at the segment boundary. The pad
    // token is deliberately eligible in the attention mask to test both guards.
    let mask_data = (0..11)
        .flat_map(|q| (0..11).map(move |k| (q < 3) == (k < 3)))
        .collect();
    let mask = Tensor::from_data(TensorData::new(mask_data, [1, 1, 11, 11]), &device);
    let run = |values: [i32; 11]| {
        let tokens = Tensor::from_data(TensorData::new(values.to_vec(), [1, 11]), &device);
        bucket_ids(
            cfg.ngram_memory().unwrap(),
            NgramInput {
                tokens: &tokens,
                positions: &positions,
                mask: &mask,
                vocab_size: 512,
            },
            &mut [],
        )
        .unwrap()
    };
    let actual = run([4, 5, 6, 17, 23, 29, 256, 43, 257, 47, 51]);
    assert_eq!(
        actual,
        [
            vec![0, 97, 83, 0, 77, 95, 0, 0, 0, 83, 4],
            vec![0, 0, 67, 0, 0, 2, 0, 0, 0, 0, 43]
        ],
        "independent bucket oracle for both orders with short histories, PAD and BOS",
    );
    let changed = run([100, 101, 102, 17, 23, 29, 256, 43, 257, 47, 51]);
    let future = run([4, 5, 6, 17, 23, 29, 222, 65, 66, 67, 68]);
    for (original, (other_doc, changed_future)) in actual.iter().zip(changed.iter().zip(&future)) {
        assert_eq!(
            &original[3..],
            &other_doc[3..],
            "the previous document cannot affect any later lookup"
        );
        assert_eq!(
            &original[..6],
            &changed_future[..6],
            "future input and padding cannot affect earlier lookups"
        );
    }
}

#[test]
fn ngram_lookup_sums_duplicate_gradients_and_ignores_row_zero() {
    let device = Device::flex().autodiff();
    let table = Param::from_tensor(Tensor::from_data(
        [[11.0f32, 12.0], [2.0, 3.0], [5.0, 7.0], [1.0, 1.0]],
        &device,
    ));
    let ids = Tensor::<1, Int>::from_data([0, 1, 2, 1], &device);
    let out = lookup(&table, ids);
    assert_eq!(
        out.clone().into_data().try_into_vec::<f32>().unwrap(),
        [0.0, 0.0, 2.0, 3.0, 5.0, 7.0, 2.0, 3.0],
        "masked row zero contributes nothing even if a record supplies nonzero values",
    );
    let upstream = Tensor::from_data([[9.0f32, 8.0], [1.0, 2.0], [4.0, 6.0], [7.0, 8.0]], &device);
    let grads = (out * upstream).sum().backward();
    let actual = table
        .val()
        .grad(&grads)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    assert_eq!(
        actual,
        [0.0, 0.0, 8.0, 10.0, 4.0, 6.0, 0.0, 0.0],
        "the two row-one gradients sum; reserved and unused rows have exactly zero gradient",
    );
}

#[derive(Default)]
struct IdentityBlocks(String);

impl ModuleMapper for IdentityBlocks {
    fn enter_module(&mut self, field: &str, _: &str) {
        if !self.0.is_empty() {
            self.0.push('.');
        }
        self.0.push_str(field);
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.0.truncate(self.0.rfind('.').unwrap_or(0));
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.0.starts_with("blocks.")
            && (self.0.ends_with(".attn_output") || self.0.ends_with(".ffn_down"))
        {
            param.map(|tensor| tensor.zeros_like())
        } else {
            param
        }
    }
}

#[test]
fn ngram_loop_injects_once_before_identity_blocks() {
    let base_text = "schema_version=1\nfamily=\"loop\"\nprofile=\"micro\"\nresidual=\"gated_branches\"\nbranches=4\n";
    let loop_text = "[loop]\nprelude_layers=1\ncore_layers=1\ncoda_layers=1\ntrain_loops=1\nmax_inference_loops=3\ninjection=\"none\"\n";
    let cfg = ModelConfig::from_toml_str(&format!(
        "{base_text}ngram_memory=\"hashed\"\n[ngram]\nbuckets=[5,7]\nwidth=3\n{loop_text}"
    ))
    .unwrap();
    let off = ModelConfig::from_toml_str(&format!("{base_text}{loop_text}")).unwrap();
    let device = Device::flex();
    let make = |cfg| {
        Model::new(cfg, &InitConfig::default(), &device)
            .unwrap()
            .map(&mut IdentityBlocks::default())
    };
    let run = |model: &Model, loop_count| {
        model
            .forward(ForwardInput {
                token_ids: Tensor::from_data([[257i32, 5, 7]], &device),
                position_ids: Tensor::from_data([[0i32, 1, 2]], &device),
                attention_mask: Tensor::ones([1, 1, 3, 3], &device),
                loop_count: Some(loop_count),
            })
            .unwrap()
            .logits
            .into_data()
            .try_into_vec::<f32>()
            .unwrap()
    };
    let on = make(&cfg);
    let single = run(&on, 1);
    assert_eq!(
        single,
        run(&on, 3),
        "an identity core cannot apply the input projection again"
    );
    let plain = run(&make(&off), 1);
    let vocab = cfg.shape().vocab_size;
    assert_eq!(&single[..vocab], &plain[..vocab], "no contribution at BOS");
    assert!(
        single[vocab..]
            .iter()
            .zip(&plain[vocab..])
            .any(|(a, b)| (a - b).abs() > 1e-4),
        "valid hashed memory changes the residual before widened loop blocks"
    );
}
