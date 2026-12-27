"""Saves the outputs of the released networks on the bundled data and prints the errors."""
import os
import pathlib
import pickle
import tempfile

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import common
from common import DATASETS, ROOT, wrap

common.load_weights_on_cpu()
import reservoir_grid_cells_network as gcn_mod  # noqa: E402
import reservoir_yaw_height_hdc_network as hdc_mod  # noqa: E402

OUT = pathlib.Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp())
CORRECTION = {0: common.NoCorrection()}
LIMIT = 10.0  # degrees, one cell
PASSED = {"C1": [], "C2": [], "C3": []}


def load_esn(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def rms(y, p):
    return float(np.sqrt(((y - p) ** 2).mean()))


def test_esn(name, path, x, y):
    k = int(len(x) * 0.8)
    pred = np.asarray(load_esn(path).run(x[k:]))
    np.save(OUT / f"c1_{name}.npy", pred)
    gain = (x[:k] * y[:k]).sum() / (x[:k] ** 2).sum()
    best_baseline = min(rms(y[k:], gain * x[k:]), rms(y[k:], y[k-1:-1]))
    PASSED["C1"].append(r2(y[k:], pred) >= 0.99 and rms(y[k:], pred) < best_baseline)
    print(f"C1 {name:14s} n={len(y) - k} R2={r2(y[k:], pred):.5f} RMSE={rms(y[k:], pred):.5f} | "
          f"input*gain RMSE={rms(y[k:], gain * x[k:]):.5f} | persistence RMSE={rms(y[k:], y[k-1:-1]):.5f}")


def stats(err):
    err = np.abs(wrap(err))
    return f"median {np.median(err):6.2f} mean {err.mean():6.2f} p95 {np.percentile(err, 95):6.2f} deg"


def angles(sc):
    return np.degrees(np.arctan2(sc[:, 0::2], sc[:, 1::2]))


def test_mlp(name, net, state, target, axes):
    tr, te, ytr, yte = train_test_split(state, target, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(tr)
    truth, train = angles(yte), np.radians(angles(ytr))
    const = np.degrees(np.angle(np.exp(1j * train).mean(0)))
    with torch.no_grad():
        std, raw = (angles(net(torch.tensor(v, dtype=torch.float32)).numpy())
                    for v in (scaler.transform(te), te))
    np.savez(OUT / f"c2_{name}.npz", truth=truth, standardised=std, raw=raw)
    for i, axis in enumerate(axes):
        PASSED["C2"].append(np.median(np.abs(wrap(std[:, i] - truth[:, i]))) <= LIMIT)
        print(f"C2 {name} {axis}: standardised {stats(std[:, i] - truth[:, i])} | "
              f"raw {stats(raw[:, i] - truth[:, i])} | constant {stats(const[i] - truth[:, i])}")


def aligned(out, truth):
    """Median error after the best constant rotation, for both signs of the output."""
    grid = np.arange(0, 360, 1.0)
    best = [(np.median(np.abs(wrap(s * out[:, None] + grid - truth[:, None])), axis=0).min(), s)
            for s in (1, -1)]
    return min(best)


def test_class(name, out_cells, truth_cells):
    out, truth = out_cells * 10.0, truth_cells * 10.0
    k = int(len(out) * 0.8)
    const = aligned(np.zeros_like(truth), truth)[0]
    (full, s), (last, _) = aligned(out, truth), aligned(out[k:], truth[k:])
    PASSED["C3"].append(full <= LIMIT)
    spread = np.unique(np.round(out, 1)).size
    print(f"C3 {name}: raw {stats(out - truth)} | aligned median {full:6.2f} (sign {s:+d}) | constant {const:6.2f} | "
          f"last 20 %: {last:6.2f}, constant {aligned(np.zeros(len(truth) - k), truth[k:])[0]:6.2f} | "
          f"distinct outputs (0.1 deg) {spread}/{len(out)}, range {out.min():.1f}..{out.max():.1f}")


def main():
    for d in DATASETS:
        one, three, mod = ROOT / "Data/1D_data" / d, ROOT / "Data/3D_data" / d, ROOT / "model" / d
        yaw = common.recorded_yaw_rad(d)
        grid = common.recorded_grid(d)
        state = np.loadtxt(one / "hdc_cann_state.txt")
        # input of the training script: CANN1D stimulus (a=10, A=10) of the recorded value
        raw = np.loadtxt(one / "temp_yaw_height.txt").reshape(len(yaw), -1)[:, :1]
        dist = (np.linspace(-180, 180, 36) - raw + 180) % 360 - 180
        test_esn(f"{d}_hdc", mod / "hdc_esn_model.pkl", 10 * np.exp(-0.25 * (dist / 10) ** 2), state)
        for a in "xyz":
            test_esn(f"{d}_gc_{a}", mod / "gc_esn_model.pkl", np.loadtxt(three / f"Iext_encoded_{a}.txt"),
                     np.loadtxt(three / f"cann_state_{a}.txt"))

        hdc = hdc_mod.Yaw_Height_HDC_Reservoir(str(mod / "hdc_esn_model.pkl"), str(mod / "reservoir_mlp_hdc_model.pth"))
        gcn = gcn_mod.GridCellsNetworkReservoir(str(mod / "gc_esn_model.pkl"), str(mod / "reservoir_mlp_gc_model.pth"))
        test_mlp(f"{d}_hdc", hdc.cann_reservoir, state, np.loadtxt(one / "yaw_sum_sin_cos.txt"), ["yaw"])
        xyz = np.hstack([np.loadtxt(three / f"{a}_sum_sin_cos.txt") for a in "xyz"])
        test_mlp(f"{d}_gc", gcn.cann_reservoir, np.loadtxt(three / "cann_state_x.txt"), xyz, "xyz")

        step = np.diff(yaw, prepend=0.0)
        out = np.array([hdc.yaw_height_hdc_iteration(0, v, 0.0, CORRECTION) for v in step])
        move = np.diff(grid, axis=0, prepend=np.zeros((1, 3)))
        pos = np.array([gcn.gc_iteration(0, np.hypot(m[0], m[1]), np.arctan2(m[1], m[0]), m[2], CORRECTION) for m in move])
        true_yaw = np.mod(yaw / (2 * np.pi) * 36, 36)
        true_pos = np.mod(grid + np.array(gcn.get_gc_initial_pos()), 36)
        np.savez(OUT / f"c3_{d}.npz", yaw=out[:, 0], pos=pos, true_yaw=true_yaw, true_pos=true_pos)
        test_class(f"{d} yaw", out[:, 0], true_yaw)
        for i, a in enumerate("xy"):
            test_class(f"{d} grid {a}", pos[:, i], true_pos[:, i])
    print("C1 = R2 >= 0.99 and RMSE below both baselines; C2 (standardised input) and C3 (whole recording, "
          f"after the best rotation) = median error <= {LIMIT:.0f} deg")
    for name, results in PASSED.items():
        common.verdict(name, sum(results), len(results))


if __name__ == "__main__":
    main()
