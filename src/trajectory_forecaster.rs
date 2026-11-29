//! A learned forecaster that predicts whole multimodal trajectories.

use glam::DVec3;

use crate::{
    AgentForecast, AgentTrack, ForecastSet, Forecaster, ForesightError, InferenceModel, Provenance,
    TimedState, TrajectoryMode,
};

/// Learned multimodal forecaster that decodes a trajectory per mode.
///
/// Input (`history_len * 3 + 3` values): the track's positions at
/// `t_last - (history_len - 1 - k) * step_dt_s` for `k = 0..history_len`
/// (oldest first, linearly interpolated from the history and held at the
/// oldest observation), relative to the latest position; then the velocity
/// over the last step. Output (`num_modes * (1 + 3 * steps)` values): per mode
/// a logit and `steps` displacements `(x, y, z)` from the latest position at
/// `step_dt_s` intervals. Mode probabilities are the softmax of the logits.
///
/// The ETH/UCY models in `models/eth_ucy` use this layout with
/// `history_len = 8`, `num_modes = 3`, `steps = 12`, `step_dt_s = 0.4`
/// (see `training/train.py`).
#[derive(Clone, Debug)]
pub struct LearnedTrajectoryForecaster<M> {
    /// The model.
    pub model: M,
    /// Number of past positions fed to the model.
    pub history_len: usize,
    /// Number of output modes.
    pub num_modes: usize,
    /// Number of predicted steps per mode.
    pub steps: usize,
    /// Interval (s) between history samples and between predicted steps.
    pub step_dt_s: f64,
    /// Position standard deviation at the forecast time (m).
    pub sigma0_m: f64,
    /// Standard deviation growth per second of lookahead (m/s).
    pub sigma_growth_mps: f64,
}

impl<M: InferenceModel> LearnedTrajectoryForecaster<M> {
    /// Wraps `model`, checking its shape.
    ///
    /// # Errors
    ///
    /// Returns [`ForesightError::InvalidConfig`] for a mismatched shape or a
    /// non-positive step.
    pub fn new(
        model: M,
        history_len: usize,
        num_modes: usize,
        steps: usize,
        step_dt_s: f64,
    ) -> Result<Self, ForesightError> {
        let spec = model.spec();
        if history_len < 2
            || num_modes == 0
            || steps == 0
            || step_dt_s.is_nan()
            || step_dt_s <= 0.0
            || spec.input_dim != history_len * 3 + 3
            || spec.output_dim != num_modes * (1 + 3 * steps)
        {
            return Err(ForesightError::InvalidConfig(format!(
                "model `{}` shape {}->{} does not fit history {history_len}, modes {num_modes}, steps {steps}",
                spec.model_id, spec.input_dim, spec.output_dim
            )));
        }
        Ok(Self {
            model,
            history_len,
            num_modes,
            steps,
            step_dt_s,
            sigma0_m: 0.05,
            sigma_growth_mps: 0.1,
        })
    }

    /// The ETH/UCY layout: 8 history samples, 3 modes, 12 steps of 0.4 s.
    ///
    /// # Errors
    ///
    /// As [`LearnedTrajectoryForecaster::new`].
    pub fn eth_ucy(model: M) -> Result<Self, ForesightError> {
        Self::new(model, 8, 3, 12, 0.4)
    }

    /// Feature vector for one track (see the type docs).
    #[must_use]
    pub fn features(&self, track: &AgentTrack) -> Vec<f32> {
        let last = track.history[track.history.len() - 1];
        let at = |t: f64| position_at(track, t);
        let mut out = Vec::with_capacity(self.history_len * 3 + 3);
        for k in 0..self.history_len {
            let back = (self.history_len - 1 - k) as f64 * self.step_dt_s;
            let rel = at(last.t_s - back) - last.position_m;
            out.extend([rel.x as f32, rel.y as f32, rel.z as f32]);
        }
        let v = if track.history.len() >= 2 {
            (last.position_m - at(last.t_s - self.step_dt_s)) / self.step_dt_s
        } else {
            last.velocity_mps
        };
        out.extend([v.x as f32, v.y as f32, v.z as f32]);
        out
    }

    fn modes(&self, out: &[f32], last: TimedState) -> Vec<TrajectoryMode> {
        let stride = 1 + 3 * self.steps;
        let max_logit = (0..self.num_modes)
            .map(|m| f64::from(out[m * stride]))
            .fold(f64::NEG_INFINITY, f64::max);
        (0..self.num_modes)
            .map(|m| {
                let o = &out[m * stride..(m + 1) * stride];
                let mut states = vec![last];
                for k in 0..self.steps {
                    let d = DVec3::new(
                        f64::from(o[1 + 3 * k]),
                        f64::from(o[2 + 3 * k]),
                        f64::from(o[3 + 3 * k]),
                    );
                    states.push(TimedState {
                        t_s: last.t_s + (k + 1) as f64 * self.step_dt_s,
                        position_m: last.position_m + d,
                        velocity_mps: DVec3::ZERO,
                    });
                }
                // Velocities by finite difference; the last one extrapolates.
                for k in 1..states.len() {
                    let v = (states[k].position_m - states[k - 1].position_m) / self.step_dt_s;
                    states[k].velocity_mps = v;
                }
                TrajectoryMode {
                    probability: (f64::from(o[0]) - max_logit).exp(),
                    states,
                }
            })
            .collect()
    }
}

/// Track position at `t_s`, interpolated linearly and held at the ends.
fn position_at(track: &AgentTrack, t_s: f64) -> DVec3 {
    let h = &track.history;
    if t_s <= h[0].t_s {
        return h[0].position_m;
    }
    let idx = h.partition_point(|s| s.t_s <= t_s);
    if idx >= h.len() {
        return h[h.len() - 1].position_m;
    }
    let (a, b) = (h[idx - 1], h[idx]);
    let span = b.t_s - a.t_s;
    if span <= 0.0 {
        b.position_m
    } else {
        a.position_m.lerp(b.position_m, (t_s - a.t_s) / span)
    }
}

impl<M: InferenceModel> Forecaster for LearnedTrajectoryForecaster<M> {
    fn provenance(&self) -> Provenance {
        Provenance::learned(&self.model.spec().model_id)
    }

    fn forecast(
        &self,
        tracks: &[AgentTrack],
        now_s: f64,
        horizon_s: f64,
    ) -> Result<ForecastSet, ForesightError> {
        if !(now_s.is_finite() && horizon_s.is_finite() && horizon_s >= 0.0) {
            return Err(ForesightError::InvalidConfig("forecast times".into()));
        }
        let mut agents = Vec::with_capacity(tracks.len());
        for track in tracks {
            if track.history.is_empty()
                || track
                    .history
                    .iter()
                    .any(|s| !s.position_m.is_finite() || !s.t_s.is_finite())
            {
                return Err(ForesightError::InvalidInput(format!(
                    "track {}",
                    track.agent_id
                )));
            }
            let out = self.model.infer(&self.features(track))?;
            let last = track.history[track.history.len() - 1];
            agents.push(AgentForecast {
                agent_id: track.agent_id,
                radius_m: track.radius_m,
                half_height_m: 0.0,
                sigma0_m: self.sigma0_m,
                sigma_growth_mps: self.sigma_growth_mps,
                modes: self.modes(&out, last),
            });
        }
        Ok(ForecastSet {
            created_at_s: now_s,
            horizon_s,
            agents,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FnModel, WorldForecast};

    fn walker() -> AgentTrack {
        AgentTrack {
            agent_id: 3,
            radius_m: 0.3,
            // 1 m/s along +x, observed every 0.2 s (twice the model rate).
            history: (0..=10)
                .map(|k| {
                    let t = -2.0 + 0.2 * f64::from(k);
                    TimedState {
                        t_s: t,
                        position_m: DVec3::X * (t + 2.0),
                        velocity_mps: DVec3::X,
                    }
                })
                .collect(),
        }
    }

    /// A constant-velocity "model": one mode, steps from the input velocity.
    fn cv_model(history_len: usize, steps: usize, dt: f64) -> FnModel<impl Fn(&[f32]) -> Vec<f32>> {
        FnModel::new("cv", history_len * 3 + 3, 1 + 3 * steps, move |x| {
            let v = &x[history_len * 3..];
            let mut out = vec![0.0];
            for k in 0..steps {
                let t = (k + 1) as f32 * dt as f32;
                out.extend([v[0] * t, v[1] * t, v[2] * t]);
            }
            out
        })
    }

    #[test]
    fn resamples_history_at_the_model_rate() {
        let f = LearnedTrajectoryForecaster::new(cv_model(4, 3, 0.4), 4, 1, 3, 0.4).unwrap();
        let x = f.features(&walker());
        // Positions at -1.2, -0.8, -0.4, 0.0 s relative to the latest (x = 2).
        let xs: Vec<f32> = (0..4).map(|k| x[3 * k]).collect();
        for (got, want) in xs.iter().zip([-1.2f32, -0.8, -0.4, 0.0]) {
            assert!((got - want).abs() < 1e-6, "{xs:?}");
        }
        assert!((x[12] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_modes_into_timed_trajectories() {
        let f = LearnedTrajectoryForecaster::new(cv_model(4, 3, 0.4), 4, 1, 3, 0.4).unwrap();
        let set = f.forecast(&[walker()], 0.0, 1.2).unwrap();
        set.validate().unwrap();
        let mode = &set.agents[0].modes[0];
        assert_eq!(mode.states.len(), 4);
        let p = mode.position_at(1.2).unwrap();
        assert!((p - DVec3::X * 3.2).length() < 1e-5, "{p}");
        // Beyond the last step it extrapolates with the last velocity.
        assert!((mode.position_at(2.2).unwrap() - DVec3::X * 4.2).length() < 1e-5);
        assert!(set.collision_probability(DVec3::X * 2.8, 0.1, 0.8) > 0.5);
    }

    #[test]
    fn rejects_mismatched_shapes() {
        assert!(LearnedTrajectoryForecaster::new(cv_model(4, 3, 0.4), 4, 2, 3, 0.4).is_err());
        assert!(LearnedTrajectoryForecaster::new(cv_model(4, 3, 0.4), 4, 1, 3, 0.0).is_err());
    }
}
