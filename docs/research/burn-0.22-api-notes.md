# Burn 0.22.1 API notes (verified against the pinned crate sources)

These notes record what the LiLLM implementation actually uses from Burn 0.22.1
(`=0.22.1`, features `std`, `optim`, `flex`, `autodiff`; optional `cuda` via
`burn/cuda`). They were verified by reading the crate sources under
`$CARGO_HOME/registry/src/*/burn-*-0.22.1/` and by compiling and running a spike
program (2026-11-30, Rust 1.99.1). Burn 0.22 differs substantially from older
0.1x tutorials: there are **no backend type parameters** any more.

## Devices and backends

| Need | Call |
|---|---|
| CPU (pure Rust, recommended) | `Device::flex()` |
| CPU autodiff | `Device::flex().autodiff()` |
| CUDA (needs the `cuda` feature) | `Device::cuda(0)` then `.autodiff()` |
| Seed the backend RNG | `device.seed(42)` before `Tensor::random` |
| Synchronise | `device.sync()` |
| Capability check | `device.supports_dtype(DType::BF16)` |
| Enumerate | `Device::enumerate(DeviceFilter::new())` |

`burn-ndarray` (`Device::ndarray()`) is deprecated upstream and is not used.
The flex CPU backend reported support for F32, F64, F16 and BF16 on the
development machine; the default float dtype is F32 and the default int dtype
is I32. CUDA was compiled (`--features cuda`) but **not executed**: no GPU job
was run during development (see `framework-qualification.md`).

## Tensors

```rust
use burn::prelude::*;            // Tensor, Device, Shape, Int, Bool, Module, Config, s!
use burn::tensor::{DType, Distribution, TensorData, activation::{softmax, log_softmax}};

let dev = Device::flex().autodiff();
let a: Tensor<2> = Tensor::<2>::from_floats([[1.0f32, 2.0], [3.0, 4.0]], &dev);
let r = Tensor::<2>::random([d, d], Distribution::Normal(0.0, 0.02), &dev);
let ids = Tensor::<1, Int>::from_data(TensorData::from_vec(vec![0i32, 1, 2], [3]), &dev);
let ids = Tensor::<1, Int>::arange(0..12, &dev);
let z = Tensor::<3>::zeros([b, t, d], &dev);
let f64t = Tensor::<2>::from_floats([[1.5f64]], &dev).cast(DType::F64); // from_floats uses the device default dtype!
let v: Vec<f32> = a.to_data().try_to_vec::<f32>()?;    // into_data() consumes
let x: f32 = t.slice(s![0..1]).into_scalar();          // element must be a 1-element tensor
```

Shape and selection operations used by LiLLM:

* Arithmetic operators (`+ - * /`) between same-shape tensors; `mul_scalar`,
  `add_scalar`, `div_scalar` for scalars.
* `matmul` requires **both operands to have the same rank** (leading dims are
  batched). A `[B,T,D] @ [D,D]` projection is written
  `x.reshape([B*T, D]).matmul(w).reshape([B, T, D])`.
* `transpose`, `swap_dims(a, b)`, `permute([..])`, `reshape([..])`,
  `flatten(start, end)`, `squeeze_dim::<D2>(dim)`, `unsqueeze_dim::<D2>(dim)`.
* `slice(s![.., 0..3, ..])`, `slice_assign`, `narrow(dim, start, len)`,
  `split_with_sizes(vec, dim)`, `cat(vec, dim)`, `stack::<D2>(vec, dim)`.
* `select(dim, idx_1d)` (gathers rows), `gather(dim, idx_same_rank)`,
  `scatter`, `expand::<D2>(shape)`, `repeat_dim`.
* `mask_where(mask_bool, value)`, `mask_fill(mask_bool, value)`.
* Reductions keep the dim with `sum_dim`, `mean_dim`, `max_dim`, `min_dim`;
  `sum()`/`mean()`/`max()` return a 1-element `Tensor<1>`; `argmax(dim)`
  returns `Int`. `is_finite()`/`is_nan()` return a same-shape `Bool` tensor
  (`is_finite().all()` is the scalar check).
* Element-wise: `exp log sqrt square powf_scalar abs sign cos sin clamp
  clamp_min clamp_max recip round floor ceil`; `softmax(x, dim)`,
  `log_softmax(x, dim)`, `sigmoid`, `silu`, `relu` are free functions in
  `burn::tensor::activation`.
* `cast(DType::BF16)`, `to_device(&dev)`, `detach()`, `into_scalar::<f32>()`,
  `to_data()`, `into_data()`, `dtype()`, `dims()`, `shape()`.
* Comparisons return `Bool` tensors: `equal`, `not_equal`, `greater`,
  `greater_elem(scalar)`, `lower`, `lower_equal`. `bool()` casts to `Bool`.

## Modules and parameters

```rust
use burn::module::{Module, Param, ParamId, ParamGroup, ModuleVisitor, ModuleMapper};

#[derive(Module, Debug)]
struct Block {
    wq: Param<Tensor<2>>,          // trainable parameter, path "wq"
    scale: Param<Tensor<1>>,
    // plain fields (usize, config structs) are ignored by the derive
    n_heads: usize,
}

#[derive(Module, Debug)]
struct Model {
    embedding: Param<Tensor<2>>,   // tied: used for lookup AND output head
    blocks: Vec<Block>,            // path "blocks.0.wq"
    head: Option<Param<Tensor<2>>,// path "head" (Option keeps the field name)
}
```

* `Param::from_tensor(t)`, `Param::from_data(data, &dev)`; `param.val()` gives
  the tensor; `param.id` is the stable `ParamId` used by optimiser state.
* Weight tying = one `Param` used twice in `forward` (autodiff accumulates both
  contributions; the optimiser and the record see one parameter).
* Shared blocks in the looped model = the same `Vec<Block>` element applied on
  several iterations (no cloning of modules).
* `model.train()`, `model.valid()` (no autodiff), `model.no_grad()`,
  `model.freeze()`, `model.map(&mut mapper)`, `model.visit(&mut visitor)`,
  `model.num_params()`.
* A visitor implements `enter_module`/`exit_module` (path tracking) and
  `visit_float::<D>(&Param<Tensor<D>>)`; `visit_float_with_path` also receives
  the path and id.

## Autodiff and optimisers

```rust
use burn::optim::{GradientsParams, ModuleOptimizer, Optimizer, LearningRate, RecordState, StateSink, StateSource};

let loss: Tensor<1> = ...;                        // on an autodiff device, model.train()
let grads = GradientsParams::from_grads(loss.backward(), &model);
let g: Option<Tensor<2>> = grads.get::<2>(model.embedding.id);

let mut opt = ModuleOptimizer::from(MyAdamW::new(..));          // any `Optimizer` impl
let opt = opt.with_group(ParamGroup::from_ids(vec![model.embedding.id]), MyAdamW::new(..), None);
let model = opt.step(0.01, model, grads);                        // lr: f64
let rec = opt.to_record();                                      // OptimizerRecord
rec.save(path)?;  let rec = OptimizerRecord::load(path)?;
let opt = ModuleOptimizer::from(MyAdamW::new(..)).load_record(rec);
```

A custom optimiser implements `Optimizer` (associated `State<const D: usize>`
with `step(lr, tensor, grad, state) -> (tensor, state)` and `to_device`). The
state type implements `RecordState` manually: `state_flatten(prefix, &mut
StateSink)` with `push_tensor(prefix, "m", tensor.to_data())` and
`push_scalar(prefix, "step", burn_pack::Scalar::from(step))`;
`state_unflatten(prefix, &mut StateSource, &Device)` with `take_tensor` /
`take_scalar`. Burn's native `AdamWConfig` and `MuonConfig` exist and are used
only as parity references in tests.

Gradient clipping is applied by LiLLM before the optimiser step: read every
gradient through the module visitor, compute the global L2 norm, scale, and
`register` the scaled gradient back into the same `GradientsParams`.

## Records (checkpoints)

```rust
let record = model.clone().into_record();      // ModuleRecord (path, ParamId, TensorData)
record.save("model.bp")?;                      // burnpack
let model = fresh_model.try_load_record(ModuleRecord::load("model.bp")?)?;
```

`try_load_record` validates shapes, missing and unused tensors and restores the
persisted `ParamId`s so optimiser state keyed by id survives reload. The
convenience methods `save_file` / `try_load_file` wrap the same path.

## Things that are easy to get wrong

* `from_floats` with `f64` data still produces the device default dtype (F32).
  Cast explicitly for f64 work.
* `is_finite().into_scalar()` panics: `is_finite` is element-wise.
* Batched `matmul` needs equal ranks.
* `Param::uninitialized` is the recommended lazy form; LiLLM uses eager
  `Param::from_tensor` after explicit seeding so that initialisation is
  deterministic and inspectable.
* `#[derive(RecordState)]` only works inside `burn-optim`; implement
  `RecordState` by hand.
