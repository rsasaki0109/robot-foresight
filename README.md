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
  networks from JSON; `FnModel` wraps a closure; ONNX or accelerator runtimes
  belong in an adapter crate.

Everything is deterministic: randomness comes from a seeded `SplitMix64`,
candidates are evaluated in proposer order and ties are broken by that order.

```toml
[dependencies]
robot_foresight = { git = "https://github.com/rsasaki0109/robot-foresight", tag = "v0.1.0" }
```

```bash
cargo test
```

Dependencies: `glam`, `serde`, `serde_json`, `thiserror`.

## History

Split out of [RobotNativeEngine](https://github.com/rsasaki0109/RobotNativeEngine)
(`modules/robot-foresight`, ADR 037) with its history. The design notes are in
RobotNativeEngine's
[docs/FORESIGHT.md](https://github.com/rsasaki0109/RobotNativeEngine/blob/main/docs/FORESIGHT.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
