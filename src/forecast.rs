//! The world as a function of time: predicted agents and collision risk.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::ForesightError;

/// One timed state of a predicted agent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimedState {
    /// Absolute time (s).
    pub t_s: f64,
    /// Position (m).
    pub position_m: DVec3,
    /// Velocity (m/s).
    pub velocity_mps: DVec3,
}

/// One possible future of an agent, with its probability.
///
/// States are sorted by time. Between states the position is interpolated
/// linearly; after the last state it is extrapolated with the last velocity,
/// before the first state it is held.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryMode {
    /// Probability of this mode (the modes of one agent are normalised when
    /// queried, so only ratios matter).
    pub probability: f64,
    /// Timed states, sorted by `t_s`.
    pub states: Vec<TimedState>,
}

impl TrajectoryMode {
    /// Position at absolute time `t_s`, or `None` for an empty mode.
    #[must_use]
    pub fn position_at(&self, t_s: f64) -> Option<DVec3> {
        let first = self.states.first()?;
        if t_s <= first.t_s {
            return Some(first.position_m);
        }
        let idx = self.index_after(t_s);
        if idx >= self.states.len() {
            let last = self.states[self.states.len() - 1];
            return Some(last.position_m + last.velocity_mps * (t_s - last.t_s));
        }
        let a = self.states[idx - 1];
        let b = self.states[idx];
        let span = b.t_s - a.t_s;
        if span <= 0.0 {
            return Some(b.position_m);
        }
        Some(a.position_m.lerp(b.position_m, (t_s - a.t_s) / span))
    }

    /// The first state after `t_s` (at or after the first state), as
    /// `partition_point` finds it. States are usually evenly spaced, so
    /// it tries the index that spacing gives first and searches only if
    /// that is not it.
    fn index_after(&self, t_s: f64) -> usize {
        let s = &self.states;
        let n = s.len();
        // A planner looks far past the forecast's horizon more often than
        // inside it.
        if n == 0 || s[n - 1].t_s <= t_s {
            return n;
        }
        if n >= 2 {
            let step = s[1].t_s - s[0].t_s;
            if step > 0.0 {
                let guess = (t_s - s[0].t_s) / step;
                if guess >= 0.0 && guess < n as f64 {
                    // Truncation is the floor for a non-negative guess.
                    let g = guess as usize + 1;
                    if s[g - 1].t_s <= t_s && (g == n || s[g].t_s > t_s) {
                        return g;
                    }
                }
            }
        }
        s.partition_point(|x| x.t_s <= t_s)
    }
}

/// The multimodal forecast of one agent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentForecast {
    /// Stable agent identifier.
    pub agent_id: u64,
    /// Agent bounding-sphere radius (m).
    pub radius_m: f64,
    /// Position standard deviation at the forecast time (m).
    pub sigma0_m: f64,
    /// Growth of the position standard deviation per second of lookahead (m/s).
    pub sigma_growth_mps: f64,
    /// Possible futures.
    pub modes: Vec<TrajectoryMode>,
    /// Vertical half-length (m) of the agent's body: `0` for a sphere of
    /// `radius_m` around each mode position, otherwise an upright capsule
    /// from `z - half_height_m` to `z + half_height_m` (a person, a
    /// vehicle). A capsule's position uncertainty is horizontal only: it
    /// walks or drives on the ground, and its height is known.
    #[serde(default)]
    pub half_height_m: f64,
}

/// Horizontal and vertical offsets from an upright capsule's axis (a
/// sphere when `half_height` is 0) at `pos` to `center`.
fn capsule_offsets(pos: DVec3, half_height: f64, center: DVec3) -> (f64, f64) {
    let dz = ((center.z - pos.z).abs() - half_height).max(0.0);
    ((center - pos).truncate().length(), dz)
}

impl AgentForecast {
    /// Validates radii, uncertainties, probabilities and state ordering.
    ///
    /// # Errors
    ///
    /// Returns [`ForesightError::InvalidInput`] on a non-finite or negative
    /// value, an empty mode list, or unsorted states.
    pub fn validate(&self) -> Result<(), ForesightError> {
        let bad =
            |what: &str| ForesightError::InvalidInput(format!("agent {}: {what}", self.agent_id));
        if !(self.radius_m.is_finite() && self.radius_m >= 0.0) {
            return Err(bad("radius_m"));
        }
        if !(self.sigma0_m.is_finite() && self.sigma0_m >= 0.0) {
            return Err(bad("sigma0_m"));
        }
        if !(self.sigma_growth_mps.is_finite() && self.sigma_growth_mps >= 0.0) {
            return Err(bad("sigma_growth_mps"));
        }
        if !(self.half_height_m.is_finite() && self.half_height_m >= 0.0) {
            return Err(bad("half_height_m"));
        }
        if self.modes.is_empty() {
            return Err(bad("no modes"));
        }
        for mode in &self.modes {
            if !(mode.probability.is_finite() && mode.probability >= 0.0) || mode.states.is_empty()
            {
                return Err(bad("mode probability or states"));
            }
            let finite = mode.states.iter().all(|s| {
                s.t_s.is_finite() && s.position_m.is_finite() && s.velocity_mps.is_finite()
            });
            let sorted = mode.states.windows(2).all(|w| w[0].t_s <= w[1].t_s);
            if !finite || !sorted {
                return Err(bad("states must be finite and sorted by time"));
            }
        }
        if self.modes.iter().map(|m| m.probability).sum::<f64>() <= 0.0 {
            return Err(bad("mode probabilities sum to zero"));
        }
        Ok(())
    }

    /// Position standard deviation (m) at absolute time `t_s` for a forecast
    /// made at `created_at_s`.
    #[must_use]
    pub fn sigma_at(&self, created_at_s: f64, t_s: f64) -> f64 {
        self.sigma0_m + self.sigma_growth_mps * (t_s - created_at_s).max(0.0)
    }

    /// Probability that a sphere (`center_m`, `radius_m`) overlaps this agent
    /// at `t_s`, summed over the agent's normalised modes.
    ///
    /// Per mode the centre distance `d` is compared with the combined radius
    /// `R` under a Gaussian position error of standard deviation `sigma`:
    /// `p = Phi((R - d) / sigma)`. With `sigma = 0` this is the exact
    /// indicator `d < R`.
    ///
    /// For a capsule (`half_height_m > 0`) the error is horizontal: at a
    /// vertical gap `dz` beyond the capsule's ends, its cross-section has
    /// radius `r = sqrt(R^2 - dz^2)` (none when `dz >= R`), and
    /// `p = Phi((r - d_h) / sigma)` for the horizontal distance `d_h`.
    #[must_use]
    pub fn collision_probability(
        &self,
        created_at_s: f64,
        center_m: DVec3,
        radius_m: f64,
        t_s: f64,
    ) -> f64 {
        let total: f64 = self.modes.iter().map(|m| m.probability).sum();
        if total <= 0.0 {
            return 0.0;
        }
        let shape = (
            self.radius_m,
            self.half_height_m,
            self.sigma_at(created_at_s, t_s),
        );
        let ways = self
            .modes
            .iter()
            .filter_map(|m| Some((m.probability / total, m.position_at(t_s)?)));
        hit_by(shape, ways, center_m, radius_m)
    }

    /// Distance (m) from `center_m` to the surface of this agent (sphere or
    /// capsule) at its nearest mode position at `t_s`, minus `radius_m`
    /// (negative when overlapping).
    #[must_use]
    pub fn clearance(&self, center_m: DVec3, radius_m: f64, t_s: f64) -> f64 {
        self.modes
            .iter()
            .filter_map(|m| m.position_at(t_s))
            .map(|p| {
                let (dh, dz) = capsule_offsets(p, self.half_height_m, center_m);
                dh.hypot(dz) - radius_m - self.radius_m
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// The probability that an agent of (radius, half height, position standard
/// deviation), in one of `ways` (probability, position), hits a sphere at
/// `center_m`: see [`AgentForecast::collision_probability`].
fn hit_by(
    (own_radius_m, half_height_m, sigma): (f64, f64, f64),
    ways: impl Iterator<Item = (f64, DVec3)>,
    center_m: DVec3,
    radius_m: f64,
) -> f64 {
    let reach = radius_m + own_radius_m;
    let hit = |pos: DVec3| {
        let (reach, d) = if half_height_m > 0.0 {
            let (dh, dz) = capsule_offsets(pos, half_height_m, center_m);
            if dz >= reach {
                return 0.0;
            }
            ((reach * reach - dz * dz).sqrt(), dh)
        } else {
            (reach, pos.distance(center_m))
        };
        if sigma <= 1e-12 {
            if d < reach {
                1.0
            } else {
                0.0
            }
        } else if reach - d < FAR_SIGMAS * sigma {
            // normal_cdf is exactly 0 this far out: skip its erf (most
            // agents are far from most places a planner asks about).
            0.0
        } else {
            normal_cdf((reach - d) / sigma)
        }
    };
    let mut p = 0.0;
    // Modes that part only later are in the same place until then.
    let mut last: Option<(DVec3, f64)> = None;
    for (share, pos) in ways {
        let there = last.filter(|(at, _)| *at == pos);
        let (_, h) = *last.insert(there.unwrap_or_else(|| (pos, hit(pos))));
        p += share * h;
    }
    p.clamp(0.0, 1.0)
}

/// A [`ForecastSet`] at one time: where each agent may be then, worked out
/// once for a planner that asks about many places at that time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForecastAt {
    /// Each agent's (radius, half height, position standard deviation) and
    /// where its ways end in `ways`.
    agents: Vec<((f64, f64, f64), usize)>,
    /// The agents' modes in turn: (probability, position).
    ways: Vec<(f64, DVec3)>,
}

impl ForecastAt {
    /// As [`WorldForecast::collision_probability`] of the forecast it was
    /// made from, at its time: the same to the last bit.
    #[must_use]
    pub fn collision_probability(&self, center_m: DVec3, radius_m: f64) -> f64 {
        let mut from = 0;
        let free: f64 = self
            .agents
            .iter()
            .map(|&(shape, to)| {
                let ways = self.ways[from..to].iter().copied();
                from = to;
                1.0 - hit_by(shape, ways, center_m, radius_m)
            })
            .product();
        (1.0 - free).clamp(0.0, 1.0)
    }
}

/// Anything that can say how risky a point in space-time is.
pub trait WorldForecast {
    /// Time (s) the forecast was made.
    fn created_at_s(&self) -> f64;
    /// Lookahead (s) the forecast was produced for. Queries beyond it are
    /// answered by extrapolation with growing uncertainty.
    fn horizon_s(&self) -> f64;
    /// Probability that a sphere at `center_m` with `radius_m` is hit by a
    /// predicted agent at absolute time `t_s`.
    fn collision_probability(&self, center_m: DVec3, radius_m: f64, t_s: f64) -> f64;
    /// Smallest surface distance (m) to any agent's modal positions at `t_s`
    /// (`f64::INFINITY` with no agents).
    fn clearance(&self, center_m: DVec3, radius_m: f64, t_s: f64) -> f64;
}

/// A set of agent forecasts made at one time.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ForecastSet {
    /// Time (s) the forecast was made.
    pub created_at_s: f64,
    /// Lookahead (s) the forecast was produced for.
    pub horizon_s: f64,
    /// Forecast agents, in a stable order.
    pub agents: Vec<AgentForecast>,
}

impl ForecastSet {
    /// An empty forecast: a world with nothing moving.
    #[must_use]
    pub fn empty(created_at_s: f64) -> Self {
        Self {
            created_at_s,
            horizon_s: 0.0,
            agents: Vec::new(),
        }
    }

    /// The forecast at absolute time `t_s`.
    #[must_use]
    pub fn at(&self, t_s: f64) -> ForecastAt {
        let mut at = ForecastAt::default();
        for a in &self.agents {
            let total: f64 = a.modes.iter().map(|m| m.probability).sum();
            if total > 0.0 {
                at.ways.extend(
                    a.modes
                        .iter()
                        .filter_map(|m| Some((m.probability / total, m.position_at(t_s)?))),
                );
            }
            let sigma = a.sigma_at(self.created_at_s, t_s);
            at.agents
                .push(((a.radius_m, a.half_height_m, sigma), at.ways.len()));
        }
        at
    }

    /// Validates every agent.
    ///
    /// # Errors
    ///
    /// Returns the first agent's [`ForesightError`].
    pub fn validate(&self) -> Result<(), ForesightError> {
        if !(self.created_at_s.is_finite() && self.horizon_s.is_finite() && self.horizon_s >= 0.0) {
            return Err(ForesightError::InvalidInput("forecast times".into()));
        }
        self.agents.iter().try_for_each(AgentForecast::validate)
    }
}

impl WorldForecast for ForecastSet {
    fn created_at_s(&self) -> f64 {
        self.created_at_s
    }

    fn horizon_s(&self) -> f64 {
        self.horizon_s
    }

    fn collision_probability(&self, center_m: DVec3, radius_m: f64, t_s: f64) -> f64 {
        let free: f64 = self
            .agents
            .iter()
            .map(|a| 1.0 - a.collision_probability(self.created_at_s, center_m, radius_m, t_s))
            .product();
        (1.0 - free).clamp(0.0, 1.0)
    }

    fn clearance(&self, center_m: DVec3, radius_m: f64, t_s: f64) -> f64 {
        self.agents
            .iter()
            .map(|a| a.clearance(center_m, radius_m, t_s))
            .fold(f64::INFINITY, f64::min)
    }
}

/// Below this many standard deviations `normal_cdf` is exactly 0 (its `erf`
/// rounds to -1, from about -8.375 on), so a mode that far away adds
/// nothing.
const FAR_SIGMAS: f64 = -8.4;

/// Standard normal CDF via `erf` (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7).
fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn erf(x: f64) -> f64 {
    let sign = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-x * x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walker(sigma_growth_mps: f64) -> AgentForecast {
        AgentForecast {
            agent_id: 1,
            radius_m: 0.3,
            half_height_m: 0.0,
            sigma0_m: 0.0,
            sigma_growth_mps,
            modes: vec![TrajectoryMode {
                probability: 1.0,
                states: vec![TimedState {
                    t_s: 0.0,
                    position_m: DVec3::ZERO,
                    velocity_mps: DVec3::X,
                }],
            }],
        }
    }

    #[test]
    fn extrapolates_with_last_velocity() {
        let a = walker(0.0);
        assert_eq!(a.modes[0].position_at(2.0), Some(DVec3::new(2.0, 0.0, 0.0)));
    }

    #[test]
    fn interpolates_between_states() {
        let mode = TrajectoryMode {
            probability: 1.0,
            states: vec![
                TimedState {
                    t_s: 0.0,
                    position_m: DVec3::ZERO,
                    velocity_mps: DVec3::ZERO,
                },
                TimedState {
                    t_s: 2.0,
                    position_m: DVec3::Y * 4.0,
                    velocity_mps: DVec3::ZERO,
                },
            ],
        };
        assert_eq!(mode.position_at(1.0), Some(DVec3::Y * 2.0));
        assert_eq!(mode.position_at(-1.0), Some(DVec3::ZERO));
    }

    #[test]
    fn index_after_matches_a_search() {
        let mode = |times: &[f64]| TrajectoryMode {
            probability: 1.0,
            states: times
                .iter()
                .map(|&t_s| TimedState {
                    t_s,
                    position_m: DVec3::ZERO,
                    velocity_mps: DVec3::ZERO,
                })
                .collect(),
        };
        let even: Vec<f64> = (0..31).map(|k| 3.0 + f64::from(k) * 0.1).collect();
        let mut capped = even.clone();
        capped.extend([6.0, 6.0]);
        for times in [
            even,
            capped,
            vec![0.0, 0.5, 0.6, 2.0, 2.0, 7.5],
            vec![1.0, 1.0, 1.0],
            vec![2.0],
        ] {
            let m = mode(&times);
            let mut t = -1.0;
            while t < 12.0 {
                let want = m.states.partition_point(|s| s.t_s <= t);
                assert_eq!(m.index_after(t), want, "{times:?} at {t}");
                t += 0.0137;
            }
            for &t in &times {
                assert_eq!(m.index_after(t), m.states.partition_point(|s| s.t_s <= t));
            }
        }
    }

    #[test]
    fn normal_cdf_is_exactly_zero_past_the_cutoff() {
        // What lets collision_probability skip modes that far away.
        let mut z = FAR_SIGMAS;
        while z > -60.0 {
            assert_eq!(normal_cdf(z), 0.0, "at {z}");
            z -= if z > -12.0 { 0.0001 } else { 0.01 };
        }
        // And not much further in: the cutoff skips almost all it can.
        assert!(normal_cdf(-8.3) > 0.0);
    }

    #[test]
    fn exact_indicator_without_uncertainty() {
        let set = ForecastSet {
            created_at_s: 0.0,
            horizon_s: 5.0,
            agents: vec![walker(0.0)],
        };
        let at = DVec3::new(2.0, 0.0, 0.0);
        assert_eq!(set.collision_probability(at, 0.2, 2.0), 1.0);
        assert_eq!(set.collision_probability(at, 0.2, 0.0), 0.0);
    }

    #[test]
    fn uncertainty_spreads_risk_with_lookahead() {
        let set = ForecastSet {
            created_at_s: 0.0,
            horizon_s: 5.0,
            agents: vec![walker(0.5)],
        };
        // 1 m beside the predicted position: risk rises as sigma grows.
        let near = set.collision_probability(DVec3::new(1.0, 1.0, 0.0), 0.2, 1.0);
        let far = set.collision_probability(DVec3::new(4.0, 1.0, 0.0), 0.2, 4.0);
        assert!(far > near, "{far} <= {near}");
        assert!(near > 0.0 && far < 0.5);
    }

    #[test]
    fn modes_are_weighted() {
        let mut a = walker(0.0);
        a.modes.push(TrajectoryMode {
            probability: 3.0,
            states: vec![TimedState {
                t_s: 0.0,
                position_m: DVec3::ZERO,
                velocity_mps: -DVec3::X,
            }],
        });
        a.validate().unwrap();
        let p = a.collision_probability(0.0, DVec3::new(2.0, 0.0, 0.0), 0.1, 2.0);
        assert!((p - 0.25).abs() < 1e-12);
    }

    #[test]
    fn rejects_unsorted_states() {
        let mut a = walker(0.0);
        a.modes[0].states.insert(
            0,
            TimedState {
                t_s: 3.0,
                position_m: DVec3::ZERO,
                velocity_mps: DVec3::ZERO,
            },
        );
        assert!(a.validate().is_err());
    }

    #[test]
    fn cdf_matches_reference_points() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-7);
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-3);
        assert!(normal_cdf(-8.0) < 1e-6);
    }

    #[test]
    fn capsules_are_tall_and_uncertain_only_horizontally() {
        // A 1.8 m person: centre 0.9 m, half-height 0.62 m, radius 0.28 m.
        let mut person = walker(0.0);
        person.radius_m = 0.28;
        person.half_height_m = 0.62;
        for m in &mut person.modes {
            for s in &mut m.states {
                s.position_m.z = 0.9;
            }
        }
        let p = |c: DVec3| person.collision_probability(0.0, c, 0.15, 0.0);
        assert_eq!(p(DVec3::new(0.3, 0.0, 0.2)), 1.0, "beside the shins");
        assert_eq!(p(DVec3::new(0.3, 0.0, 1.4)), 1.0, "beside the shoulders");
        assert_eq!(p(DVec3::new(0.5, 0.0, 1.0)), 0.0, "clear to the side");
        assert_eq!(p(DVec3::new(0.0, 0.0, 1.9)), 1.0, "on the head");
        assert_eq!(p(DVec3::new(0.0, 0.0, 2.0)), 0.0, "clear above");
        // Horizontal uncertainty does not reach over the head...
        person.sigma0_m = 0.5;
        assert_eq!(
            person.collision_probability(0.0, DVec3::new(0.0, 0.0, 2.0), 0.15, 0.0),
            0.0
        );
        // ...but does to the side.
        assert!(person.collision_probability(0.0, DVec3::new(0.6, 0.0, 1.0), 0.15, 0.0) > 0.2);
        assert!((person.clearance(DVec3::new(0.0, 0.0, 2.2), 0.15, 0.0) - 0.25).abs() < 1e-9);
        person.half_height_m = -1.0;
        assert!(person.validate().is_err());
    }

    #[test]
    fn the_forecast_at_a_time_answers_as_the_forecast_does() {
        let mode = |probability, velocity_mps: DVec3| TrajectoryMode {
            probability,
            states: (0..5)
                .map(|k| TimedState {
                    t_s: f64::from(k) * 0.3,
                    position_m: velocity_mps * f64::from(k) * 0.3,
                    velocity_mps,
                })
                .collect(),
        };
        let agent = |half_height_m, sigma0_m, modes| AgentForecast {
            half_height_m,
            sigma0_m,
            modes,
            ..walker(0.1)
        };
        let set = ForecastSet {
            created_at_s: 0.0,
            horizon_s: 1.2,
            agents: vec![
                agent(0.0, 0.1, vec![mode(0.6, DVec3::X), mode(0.3, DVec3::NEG_Y)]),
                agent(0.8, 0.0, vec![mode(1.0, DVec3::new(0.5, 0.7, 0.0))]),
                agent(0.0, 0.1, vec![]),
                agent(0.0, 0.1, vec![mode(0.0, DVec3::X)]),
            ],
        };
        for k in 0..40 {
            let t = f64::from(k) * 0.07 - 0.1;
            let at = set.at(t);
            for (x, y, z) in [(0.0, 0.0, 0.0), (0.9, 0.1, 0.4), (0.3, -0.8, 1.2)] {
                let p = DVec3::new(x, y, z);
                let (a, b) = (
                    at.collision_probability(p, 0.2),
                    set.collision_probability(p, 0.2, t),
                );
                assert_eq!(a.to_bits(), b.to_bits(), "{p} at {t}");
            }
        }
    }
}
