"""Train multimodal pedestrian forecasters on ETH/UCY (leave-one-scene-out).

For every scene S, a model is trained on the other four scenes and tested on
S, the standard ETH/UCY protocol: 8 observed steps (3.2 s) predict 12 future
steps (4.8 s) at 0.4 s. Each model is exported twice, as an `MlpModel` JSON
(loaded by robot_foresight with no extra dependency) and as ONNX (loaded with
the `onnx` feature), together with its test metrics.

Model input (27): the last 8 positions relative to the latest one, oldest
first, as (x, y, z) with z = 0, then the latest velocity (finite difference
of the last two positions / 0.4 s). Output (3 modes x 37 = 111): per mode a
logit and 12 displacements (x, y, z) from the latest position. This is the
layout `robot_foresight::LearnedTrajectoryForecaster` reads.

The network learns the residual over constant-velocity extrapolation; the
exported plain MLP folds the constant-velocity term in exactly (see
`plain_mlp`), so the files are ordinary 3-layer ReLU networks.

Usage: python3 training/train.py [data_dir] [out_dir]
       (defaults: data/eth_ucy, models/eth_ucy)
"""

import json
import math
import pathlib
import sys

import numpy as np
import torch
from torch import nn

SCENES = ["eth", "hotel", "univ", "zara1", "zara2"]
DT_S = 0.4
OBS, PRED, MODES, HIDDEN = 8, 12, 3, 128
IN_DIM = OBS * 3 + 3
OUT_DIM = MODES * (1 + PRED * 3)
SEED = 20261129


def load_windows(path: pathlib.Path) -> np.ndarray:
    """All 20-step windows of consecutive frames, shape (N, 20, 2)."""
    rows = np.loadtxt(path)
    windows = []
    for pid in np.unique(rows[:, 1]):
        track = rows[rows[:, 1] == pid]
        track = track[np.argsort(track[:, 0])]
        frames, xy = track[:, 0], track[:, 2:4]
        start = 0
        for i in range(1, len(frames) + 1):
            if i == len(frames) or round(frames[i] - frames[i - 1]) != 10:
                seg = xy[start:i]
                for k in range(len(seg) - OBS - PRED + 1):
                    windows.append(seg[k : k + OBS + PRED])
                start = i
    return np.asarray(windows, dtype=np.float64)


def features(obs_xy: np.ndarray) -> np.ndarray:
    """(N, 8, 2) observed positions -> (N, 27) model input."""
    last = obs_xy[:, -1:, :]
    rel = obs_xy - last
    rel3 = np.concatenate([rel, np.zeros_like(rel[..., :1])], axis=-1).reshape(len(obs_xy), -1)
    v = (obs_xy[:, -1] - obs_xy[:, -2]) / DT_S
    v3 = np.concatenate([v, np.zeros_like(v[:, :1])], axis=-1)
    return np.concatenate([rel3, v3], axis=1)


def rotate(windows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    theta = rng.uniform(0, 2 * math.pi, size=len(windows))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (N, 2, 2)
    return np.einsum("nij,ntj->nti", rot, windows)


def cv_skip() -> torch.Tensor:
    """(27, 111) linear map from the input's velocity to constant-velocity
    offsets for every mode (logit columns zero)."""
    skip = torch.zeros(IN_DIM, OUT_DIM)
    for m in range(MODES):
        for t in range(PRED):
            for axis in range(3):
                skip[OBS * 3 + axis, m * (1 + PRED * 3) + 1 + t * 3 + axis] = DT_S * (t + 1)
    return skip


class Forecaster(nn.Module):
    """An MLP that predicts the residual over constant-velocity extrapolation:
    out = net(x) + x @ cv_skip()."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IN_DIM, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, OUT_DIM),
        )
        self.register_buffer("skip", cv_skip())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + x @ self.skip


def plain_mlp(model: Forecaster) -> nn.Sequential:
    """The same function as a plain 3-layer ReLU MLP (what MlpModel and the
    ONNX file hold): 6 extra hidden units per layer carry relu(+v) and
    relu(-v) through both ReLUs, and the last layer adds v * t."""
    l1, _, l2, _, l3 = model.net
    vin = [OBS * 3 + a for a in range(3)]
    w1 = torch.zeros(HIDDEN + 6, IN_DIM)
    b1 = torch.zeros(HIDDEN + 6)
    w1[:HIDDEN], b1[:HIDDEN] = l1.weight.data, l1.bias.data
    for a in range(3):
        w1[HIDDEN + a, vin[a]] = 1.0
        w1[HIDDEN + 3 + a, vin[a]] = -1.0
    w2 = torch.zeros(HIDDEN + 6, HIDDEN + 6)
    b2 = torch.zeros(HIDDEN + 6)
    w2[:HIDDEN, :HIDDEN], b2[:HIDDEN] = l2.weight.data, l2.bias.data
    for k in range(6):
        w2[HIDDEN + k, HIDDEN + k] = 1.0
    w3 = torch.zeros(OUT_DIM, HIDDEN + 6)
    w3[:, :HIDDEN] = l3.weight.data
    skip = model.skip.T  # (111, 27)
    for a in range(3):
        w3[:, HIDDEN + a] = skip[:, vin[a]]
        w3[:, HIDDEN + 3 + a] = -skip[:, vin[a]]
    seq = nn.Sequential(nn.Linear(IN_DIM, HIDDEN + 6), nn.ReLU(), nn.Linear(HIDDEN + 6, HIDDEN + 6), nn.ReLU(), nn.Linear(HIDDEN + 6, OUT_DIM))
    for lin, (w, b) in zip([seq[0], seq[2], seq[4]], [(w1, b1), (w2, b2), (w3, l3.bias.data)]):
        lin.weight.data, lin.bias.data = w, b.clone()
    return seq


def split(out: torch.Tensor):
    """(N, 111) -> logits (N, K), offsets (N, K, T, 2) (z dropped)."""
    out = out.view(-1, MODES, 1 + PRED * 3)
    return out[:, :, 0], out[:, :, 1:].reshape(-1, MODES, PRED, 3)[..., :2]


def loss_fn(out: torch.Tensor, future_rel: torch.Tensor, z_out: torch.Tensor) -> torch.Tensor:
    logits, offsets = split(out)
    err = (offsets - future_rel[:, None]).norm(dim=-1).mean(-1)  # (N, K) ADE per mode
    best = err.argmin(dim=1)
    reg = err.gather(1, best[:, None]).mean()
    cls = nn.functional.cross_entropy(logits, best)
    return reg + 0.5 * cls + 1e-2 * z_out.pow(2).mean()


def train(windows: np.ndarray, epochs: int = 60) -> Forecaster:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = Forecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        w = rotate(windows, rng)
        perm = rng.permutation(len(w))
        for b in range(0, len(w), 256):
            batch = w[perm[b : b + 256]]
            x = torch.tensor(features(batch[:, :OBS]), dtype=torch.float32)
            fut = torch.tensor(batch[:, OBS:] - batch[:, OBS - 1 : OBS], dtype=torch.float32)
            out = model(x)
            z_out = out.view(-1, MODES, 1 + PRED * 3)[:, :, 1:].reshape(-1, MODES, PRED, 3)[..., 2]
            loss = loss_fn(out, fut, z_out)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model


def evaluate(model: Forecaster, windows: np.ndarray) -> dict:
    obs, fut = windows[:, :OBS], windows[:, OBS:]
    rel = fut - obs[:, -1:]
    v = (obs[:, -1] - obs[:, -2]) / DT_S
    steps = DT_S * np.arange(1, PRED + 1)
    cv = v[:, None, :] * steps[None, :, None]
    cv_err = np.linalg.norm(cv - rel, axis=-1)
    with torch.no_grad():
        logits, offsets = split(model(torch.tensor(features(obs), dtype=torch.float32)))
    offsets, logits = offsets.numpy().astype(np.float64), logits.numpy()
    err = np.linalg.norm(offsets - rel[:, None], axis=-1)  # (N, K, T)
    ade_k = err.mean(-1)
    best = ade_k.argmin(1)
    top = logits.argmax(1)
    idx = np.arange(len(windows))
    return {
        "samples": int(len(windows)),
        "cv_ade_m": float(cv_err.mean()),
        "cv_fde_m": float(cv_err[:, -1].mean()),
        "likely_ade_m": float(err[idx, top].mean()),
        "likely_fde_m": float(err[idx, top, -1].mean()),
        "min3_ade_m": float(ade_k[idx, best].mean()),
        "min3_fde_m": float(err[idx, best, -1].mean()),
    }


def export(model: Forecaster, model_id: str, out: pathlib.Path) -> None:
    mlp = plain_mlp(model)
    x = torch.randn(64, IN_DIM)
    assert torch.allclose(mlp(x), model(x), atol=1e-4), "plain MLP differs from the model"
    layers = []
    linears = [m for m in mlp if isinstance(m, nn.Linear)]
    for i, lin in enumerate(linears):
        layers.append({
            "inputs": lin.in_features,
            "outputs": lin.out_features,
            # 7 significant digits: the weights are f32 in robot_foresight.
            "weights": [float(f"{v:.7g}") for v in lin.weight.detach().numpy().reshape(-1)],
            "bias": [float(f"{v:.7g}") for v in lin.bias.detach().numpy()],
            "activation": "identity" if i == len(linears) - 1 else "relu",
        })
    doc = {"spec": {"model_id": model_id, "input_dim": IN_DIM, "output_dim": OUT_DIM}, "layers": layers}
    (out / f"{model_id}.json").write_text(json.dumps(doc, separators=(",", ":")))
    torch.onnx.export(
        mlp, torch.zeros(1, IN_DIM), str(out / f"{model_id}.onnx"),
        input_names=["features"], output_names=["modes"], opset_version=17, dynamo=False,
    )


def main() -> None:
    data = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/eth_ucy")
    out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "models/eth_ucy")
    out.mkdir(parents=True, exist_ok=True)
    windows = {s: load_windows(data / f"{s}.txt") for s in SCENES}
    metrics = {}
    for held_out in SCENES:
        train_w = np.concatenate([windows[s] for s in SCENES if s != held_out])
        model = train(train_w)
        model_id = f"eth_ucy_traj_wo_{held_out}"
        export(model, model_id, out)
        metrics[held_out] = {"model_id": model_id, "train_samples": int(len(train_w)), **evaluate(model, windows[held_out])}
        print(held_out, json.dumps(metrics[held_out]))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
