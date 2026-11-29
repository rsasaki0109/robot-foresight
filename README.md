# robot-foresight

Forecasts of future world states and a decision pipeline in which learned and
classical algorithms are interchangeable. It is the shared core of
[robot-navigation](https://github.com/rsasaki0109/robot-navigation) and
[robot-manipulation](https://github.com/rsasaki0109/robot-manipulation).

- **The world as a function of time.** `ForecastSet` holds predicted agents
  with several weighted futures (`TrajectoryMode`) whose position uncertainty
  grows with lookahead, and answers "how likely is this sphere to be hit at
  time `t`?". Forecasters turn observed tracks into a forecast:
  `ConstantVelocityForecaster` (classical), `LearnedForecaster` (any
  `InferenceModel`) and `BlendedForecaster` (a mix, so the physically
  plausible future is never dropped by a model). `ObstacleTracker` turns raw
  detections into the tracks.
- **Learned and classical as peers.** `HybridPipeline` gathers candidates from
  any mix of `Proposer`s, improves them with `Refiner`s, prices them with
  weighted `Critic`s and gates them with `Certifier`s. Every candidate carries
  its `Provenance`; every `Decision` keeps a full trace, including proposers
  that failed. Certifiers are the only gate to execution and see every
  candidate whatever produced it, so a classical proposer is always the
  fallback for a learned one.
- **The boundary to learned models.** `InferenceModel` is a fixed-size `f32`
  vector in and out, checked for shape and finiteness. `MlpModel` loads dense
  networks from JSON; `OnnxModel` (feature `onnx`) runs ONNX files in pure
  Rust; `FnModel` wraps a closure. `LearnedTrajectoryForecaster` decodes a
  whole trajectory per mode.

## Trained pedestrian forecasters (ETH/UCY)

`models/eth_ucy/` holds five multimodal pedestrian forecasters for
`LearnedTrajectoryForecaster::eth_ucy`, each trained on four of the five
ETH/UCY scenes and named after the scene it never saw
(`eth_ucy_traj_wo_<scene>`), as `MlpModel` JSON and as ONNX (feature `onnx`,
pure Rust via tract; both give the same outputs). 3.2 s of history in, three
4.8 s trajectories with probabilities out. On the held-out scene (ADE / FDE in
metres, `cargo run --release --example eth_ucy_eval`):

| scene | windows | constant velocity | learned, most likely mode | learned, best of 3 modes |
|---|---:|---:|---:|---:|
| ETH | 364 | 1.075 / 2.282 | 1.076 / 2.236 | **0.760 / 1.504** |
| HOTEL | 1197 | 0.319 / 0.614 | 0.345 / 0.662 | **0.231 / 0.419** |
| UNIV | 14295 | 0.458 / 1.022 | 0.501 / 1.105 | **0.343 / 0.752** |
| ZARA1 | 2356 | 0.427 / 0.952 | 0.471 / 1.043 | **0.335 / 0.745** |
| ZARA2 | 5910 | 0.324 / 0.724 | 0.337 / 0.750 | **0.234 / 0.514** |

The most likely mode alone is no better than constant velocity, as is usual
for a small multimodal model on these scenes; the three modes together cover
the true future 25-30 % more closely. Planners use every mode with its
probability, and `BlendedForecaster` keeps the constant-velocity future in the
mix.

Reproduce (Python 3, `pip install -r training/requirements.txt`):

```bash
python3 training/download.py     # data/eth_ucy/*.txt (not redistributed here)
python3 training/train.py        # models/eth_ucy/*.json, *.onnx, metrics.json
```

The data are the BIWI (Pellegrini et al., ICCV 2009) and UCY (Lerner et al.,
Eurographics 2007) pedestrian datasets, downloaded from the copies distributed
with [Trajectron++](https://github.com/StanfordASL/Trajectron-plus-plus); they
are not part of this repository, and their use is subject to their authors'
terms. The weights were trained on them.

Everything is deterministic: randomness comes from a seeded `SplitMix64`,
candidates are evaluated in proposer order and ties are broken by that order.

```toml
[dependencies]
robot_foresight = { git = "https://github.com/rsasaki0109/robot-foresight", tag = "v0.1.0" }
```

```bash
cargo test
cargo test --features onnx
```

Dependencies: `glam`, `serde`, `serde_json`, `thiserror`; `tract-onnx` with the
`onnx` feature.

## History

Split out of [RobotNativeEngine](https://github.com/rsasaki0109/RobotNativeEngine)
(`modules/robot-foresight`, ADR 037) with its history. The design notes are in
RobotNativeEngine's
[docs/FORESIGHT.md](https://github.com/rsasaki0109/RobotNativeEngine/blob/main/docs/FORESIGHT.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
