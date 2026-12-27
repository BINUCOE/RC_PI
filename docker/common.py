"""Shared helpers: paths, CPU loading of the released weights, circular errors."""
import functools
import os
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
# RC_PI_CODE: another copy of the code, used by docker/variants.py for the patched classes
sys.path.insert(0, os.environ.get("RC_PI_CODE", str(ROOT)))
sys.path.insert(0, str(ROOT / "model"))
DATASETS = ("KITTI_00", "KITTI_07", "Self")


def load_weights_on_cpu():
    """The network classes call torch.load without map_location and hide the error."""
    torch.load = functools.partial(torch.load, map_location="cpu")


def verdict(criterion, passed, total):
    print(f"{criterion}: {passed} of {total} pass -> {'MET' if passed == total else 'NOT MET'}")


def wrap(deg):
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def recorded_yaw_rad(dataset):
    """Accumulated yaw. KITTI files are in degrees, Self (column 0) in radians."""
    data = np.loadtxt(ROOT / "Data/1D_data" / dataset / "temp_yaw_height.txt")
    return data[:, 0] if data.ndim == 2 else np.radians(data)


def recorded_grid(dataset):
    return np.loadtxt(ROOT / "Data/3D_data" / dataset / "gird_x_y_z_history.txt")


class NoCorrection:
    """Visual template that never corrects the networks."""
    first = 1
