//! The bundled ETH/UCY models load and behave like pedestrian forecasters.

use robot_foresight::{
    AgentTrack, DVec3, Forecaster, InferenceModel, LearnedTrajectoryForecaster, MlpModel,
    SplitMix64, TimedState,
};

const SCENES: [&str; 5] = ["eth", "hotel", "univ", "zara1", "zara2"];

fn path(scene: &str, ext: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("models/eth_ucy")
        .join(format!("eth_ucy_traj_wo_{scene}.{ext}"))
}

fn json_model(scene: &str) -> MlpModel {
    MlpModel::from_json(&std::fs::read_to_string(path(scene, "json")).unwrap()).unwrap()
}

/// Walking at 1.3 m/s along a heading, observed every 0.4 s for 3.2 s.
fn walker(heading_rad: f64) -> AgentTrack {
    let dir = DVec3::new(heading_rad.cos(), heading_rad.sin(), 0.0);
    AgentTrack {
        agent_id: 1,
        radius_m: 0.3,
        history: (0..8)
            .map(|k| {
                let t = -2.8 + 0.4 * f64::from(k);
                TimedState {
                    t_s: t,
                    position_m: dir * 1.3 * (t + 2.8),
                    velocity_mps: dir * 1.3,
                }
            })
            .collect(),
    }
}

#[test]
fn every_model_forecasts_a_walker_ahead() {
    for scene in SCENES {
        let f = LearnedTrajectoryForecaster::eth_ucy(json_model(scene)).unwrap();
        for heading in [0.0, 1.0, 2.5, -2.0] {
            let w = walker(heading);
            let set = f.forecast(std::slice::from_ref(&w), 0.0, 4.8).unwrap();
            set.validate().unwrap();
            let a = &set.agents[0];
            assert_eq!(a.modes.len(), 3);
            let likely = a
                .modes
                .iter()
                .max_by(|x, y| x.probability.total_cmp(&y.probability))
                .unwrap();
            let end = likely.position_at(4.8).unwrap();
            // A steady walker keeps going: the likely mode ends ahead of it,
            // within 2 m of the constant-velocity point.
            let start = w.history[7].position_m;
            let cv = start + w.history[7].velocity_mps * 4.8;
            assert!(end.distance(cv) < 2.0, "{scene} {heading}: {end} vs {cv}");
            assert!((end - start).dot(cv - start) > 0.0, "{scene} {heading}");
        }
    }
}

#[test]
fn json_models_are_deterministic() {
    let mut rng = SplitMix64::new(7);
    let m = json_model("eth");
    let x: Vec<f32> = (0..27).map(|_| rng.uniform(-3.0, 3.0) as f32).collect();
    assert_eq!(m.infer(&x).unwrap(), m.infer(&x).unwrap());
}

#[cfg(feature = "onnx")]
#[test]
fn onnx_and_json_exports_agree() {
    use robot_foresight::OnnxModel;
    let mut rng = SplitMix64::new(7);
    for scene in SCENES {
        let json = json_model(scene);
        let onnx =
            OnnxModel::from_path(json.spec().model_id.clone(), path(scene, "onnx"), 27).unwrap();
        assert_eq!(onnx.spec().output_dim, json.spec().output_dim);
        for _ in 0..20 {
            let x: Vec<f32> = (0..27).map(|_| rng.uniform(-3.0, 3.0) as f32).collect();
            let (a, b) = (json.infer(&x).unwrap(), onnx.infer(&x).unwrap());
            let diff = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-3, "{scene}: max |json - onnx| = {diff}");
        }
    }
}
