//! ADE/FDE of the bundled ETH/UCY forecasters against constant velocity,
//! computed through `LearnedTrajectoryForecaster` (leave-one-scene-out: each
//! scene is scored with the model that never saw it).
//!
//! ```bash
//! python3 training/download.py            # data/eth_ucy/*.txt
//! cargo run --release --example eth_ucy_eval [data/eth_ucy]
//! ```

use std::collections::BTreeMap;

use robot_foresight::{
    AgentTrack, ConstantVelocityForecaster, DVec3, Forecaster, LearnedTrajectoryForecaster,
    MlpModel, TimedState,
};

const SCENES: [&str; 5] = ["eth", "hotel", "univ", "zara1", "zara2"];
const OBS: usize = 8;
const PRED: usize = 12;
const DT: f64 = 0.4;

/// 20-step windows of consecutive 0.4 s frames, per pedestrian.
fn windows(text: &str) -> Vec<Vec<DVec3>> {
    let mut tracks: BTreeMap<i64, Vec<(f64, DVec3)>> = BTreeMap::new();
    for line in text.lines() {
        let v: Vec<f64> = line
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        if v.len() >= 4 {
            tracks
                .entry(v[1] as i64)
                .or_default()
                .push((v[0], DVec3::new(v[2], v[3], 0.0)));
        }
    }
    let mut out = Vec::new();
    for (_, mut t) in tracks {
        t.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut start = 0;
        for i in 1..=t.len() {
            if i == t.len() || (t[i].0 - t[i - 1].0).round() as i64 != 10 {
                let seg: Vec<DVec3> = t[start..i].iter().map(|p| p.1).collect();
                for k in 0..(seg.len() + 1).saturating_sub(OBS + PRED) {
                    out.push(seg[k..k + OBS + PRED].to_vec());
                }
                start = i;
            }
        }
    }
    out
}

fn track(obs: &[DVec3]) -> AgentTrack {
    AgentTrack {
        agent_id: 0,
        radius_m: 0.3,
        history: obs
            .iter()
            .enumerate()
            .map(|(k, p)| TimedState {
                t_s: (k as f64 - (OBS - 1) as f64) * DT,
                position_m: *p,
                velocity_mps: DVec3::ZERO,
            })
            .collect(),
    }
}

/// (ADE, FDE) of each mode of `f` on one window; returns the most likely and the best.
fn errors(f: &dyn Forecaster, w: &[DVec3]) -> ((f64, f64), (f64, f64)) {
    let set = f
        .forecast(&[track(&w[..OBS])], 0.0, PRED as f64 * DT)
        .expect("forecast");
    let modes = &set.agents[0].modes;
    let score = |m: &robot_foresight::TrajectoryMode| {
        let e: Vec<f64> = (1..=PRED)
            .map(|k| {
                m.position_at(k as f64 * DT)
                    .unwrap()
                    .distance(w[OBS - 1 + k])
            })
            .collect();
        (e.iter().sum::<f64>() / PRED as f64, e[PRED - 1])
    };
    let likely = modes
        .iter()
        .max_by(|a, b| a.probability.total_cmp(&b.probability))
        .unwrap();
    let best = modes
        .iter()
        .map(score)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    (score(likely), best)
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/eth_ucy".into());
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/eth_ucy");
    let cv = ConstantVelocityForecaster {
        dt_s: 0.1,
        sigma0_m: 0.0,
        sigma_growth_mps: 0.0,
    };
    println!(
        "{:6} {:>6}  {:>13}  {:>13}  {:>13}",
        "scene", "n", "CV ADE/FDE", "likely", "best of 3"
    );
    for scene in SCENES {
        let text = std::fs::read_to_string(format!("{dir}/{scene}.txt"))
            .unwrap_or_else(|e| panic!("{dir}/{scene}.txt: {e} (run training/download.py)"));
        let json =
            std::fs::read_to_string(models.join(format!("eth_ucy_traj_wo_{scene}.json"))).unwrap();
        let learned =
            LearnedTrajectoryForecaster::eth_ucy(MlpModel::from_json(&json).unwrap()).unwrap();
        let ws = windows(&text);
        let (mut c, mut l, mut b) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
        for w in &ws {
            let (cv_e, _) = errors(&cv, w);
            let (le, be) = errors(&learned, w);
            c = (c.0 + cv_e.0, c.1 + cv_e.1);
            l = (l.0 + le.0, l.1 + le.1);
            b = (b.0 + be.0, b.1 + be.1);
        }
        let n = ws.len() as f64;
        println!(
            "{scene:6} {:>6}  {:>6.3}/{:<6.3}  {:>6.3}/{:<6.3}  {:>6.3}/{:<6.3}",
            ws.len(),
            c.0 / n,
            c.1 / n,
            l.0 / n,
            l.1 / n,
            b.0 / n,
            b.1 / n
        );
    }
}
