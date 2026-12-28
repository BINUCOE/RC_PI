"""Which units and which decoder let the released networks follow heading and position? No training.

Part 1 changes one thing at a time for the heading. Part 2 applies docker/suggested_change.patch to a
temporary copy of the code and repeats the test C3 of evaluate.py and the timing with those classes.
"""
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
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
from utils.func import decoder_in_math  # noqa: E402

CORRECTION = {0: common.NoCorrection()}


def encode(value, width):
    dist = wrap(np.linspace(-180, 180, 36) - value[:, None])
    return 10 * np.exp(-0.25 * (dist / width) ** 2)


def median(err):
    return np.median(np.abs(wrap(err)))


def aligned(err):
    return min(median(err + shift) for shift in range(360))


def heading_table():
    print("V1 heading, median error in degrees: whole recording | target angle of the MLP, where its length is > 0.5")
    for d in DATASETS:
        one, mod = ROOT / "Data/1D_data" / d, ROOT / "model" / d
        rad = common.recorded_yaw_rad(d)
        state, target = np.loadtxt(one / "hdc_cann_state.txt"), np.loadtxt(one / "yaw_sum_sin_cos.txt")
        length = np.hypot(*target.T)
        angle, use = np.degrees(np.arctan2(*target.T)), length > 0.5
        print(f"V1 {d}: targets of length < 0.001: {100 * (length < 1e-3).mean():.0f} %; "
              f"angles where > 0.5: {angle[use].min():.0f}..{angle[use].max():.0f} deg")
        scaler = StandardScaler().fit(train_test_split(state, test_size=0.2, random_state=42)[0])
        net = hdc_mod.Yaw_Height_HDC_Reservoir(str(mod / "hdc_esn_model.pkl"),
                                               str(mod / "reservoir_mlp_hdc_model.pth")).cann_reservoir
        for unit, value in (("radians", rad), ("degrees", np.degrees(rad))):
            for width in (0.5, 10):
                with open(mod / "hdc_esn_model.pkl", "rb") as f:
                    out = np.asarray(pickle.load(f).run(encode(value, width)))
                cells = []
                for name, x in (("MLP", out), ("MLP+scaler", scaler.transform(out)), ("decoder_in_math", None)):
                    if x is None:
                        got = np.degrees(decoder_in_math(out))[:, 0]
                    else:
                        with torch.no_grad():
                            got = np.degrees(np.arctan2(*net(torch.tensor(x, dtype=torch.float32)).numpy().T))
                    cells.append(f"{name} {median(got - np.degrees(rad)):5.1f} | {median((got - angle)[use]):5.1f}")
                    if d == "Self" and unit == "radians" and width == 10 and x is None:
                        cells.append(f"same, output read as radians {median(np.degrees(got) - np.degrees(rad)):.1f}")
                print(f"V1 {d:8s} {unit}, width {width:4}: " + "; ".join(cells))


def deployed_classes():
    print("V2 classes from", hdc_mod.__file__)
    for d, m in (("KITTI_00", "KITTI_00"), ("KITTI_07", "KITTI_07"), ("Self", "Self"), ("Self", "KITTI_00")):
        yaw, grid, mod = common.recorded_yaw_rad(d), common.recorded_grid(d), ROOT / "model" / m
        hdc = hdc_mod.Yaw_Height_HDC_Reservoir(str(mod / "hdc_esn_model.pkl"), str(mod / "reservoir_mlp_hdc_model.pth"))
        gcn = gcn_mod.GridCellsNetworkReservoir(str(mod / "gc_esn_model.pkl"), str(mod / "reservoir_mlp_gc_model.pth"))
        move = np.diff(grid, axis=0, prepend=np.zeros((1, 3)))
        out = [np.array([hdc.yaw_height_hdc_iteration(0, v, 0.0, CORRECTION)[0] for v in np.diff(yaw, prepend=0.0)])]
        pos = np.array([gcn.gc_iteration(0, np.hypot(x, y), np.arctan2(y, x), z, CORRECTION) for x, y, z in move])
        out += [pos[:, 0], pos[:, 1]]
        truth = [np.degrees(yaw), 10 * (grid[:, 0] + 17), 10 * (grid[:, 1] + 17)]
        text = (f"{n} {median(10 * o - t):5.1f} ({aligned(10 * o - t):4.1f}; constant {aligned(-t):4.1f})"
                for n, o, t in zip(("heading", "grid x", "grid y"), out, truth))
        print(f"V2 {d:8s} networks of {m:8s}: median error (after the best rotation) " + ", ".join(text))
    course = np.degrees(np.arctan2(move[:, 1], move[:, 0]))
    print(f"V2 direction of motion in the recorded grid positions of {d}: {course.min():.1f}..{course.max():.1f} deg")


def main():
    if len(sys.argv) > 1:
        deployed_classes()
        return
    heading_table()
    deployed_classes()
    copy = pathlib.Path(tempfile.mkdtemp()) / "patched"
    copy.mkdir()
    shutil.copytree(ROOT / "utils", copy / "utils")
    for name in ("reservoir_grid_cells_network.py", "reservoir_yaw_height_hdc_network.py"):
        shutil.copy(ROOT / name, copy)
    subprocess.run(["patch", "-p1", "-d", str(copy), "-i", str(ROOT / "docker/suggested_change.patch")], check=True)
    env = dict(os.environ, RC_PI_CODE=str(copy))
    subprocess.run([sys.executable, __file__, "classes-only"], check=True, env=env)
    subprocess.run([sys.executable, str(ROOT / "docker/timing.py")], check=True, env=env)


if __name__ == "__main__":
    main()
