"""Time per step of the released reservoir classes and of the bundled attractor networks."""
import os
import time

import brainpy as bp
import brainpy.math as bm
import numpy as np

import common
from common import ROOT

common.load_weights_on_cpu()
import reservoir_grid_cells_network as gcn_mod  # noqa: E402
import reservoir_yaw_height_hdc_network as hdc_mod  # noqa: E402
from CANN_model import CANN1D, CANN3D  # noqa: E402

STEPS = 300


def median_ms(step):
    for i in range(5):  # warm-up, includes the compilation
        step(i)
    spent = []
    for i in range(STEPS):
        t0 = time.perf_counter()
        step(i)
        spent.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(spent))


def cann_step(net, encode):
    @bm.jit
    def update(stimulus):
        bp.share.save(t=0.0, dt=0.1)
        net.input[:] = stimulus
        net.update()
        return net.u.value

    return lambda i: np.asarray(update(encode(i)))


def check_bundled_states():
    """The bundled HDC states must come out of CANN1D when fed with the recorded yaw."""
    folder = ROOT / "Data/1D_data/KITTI_07"
    yaw, saved = np.loadtxt(folder / "temp_yaw_height.txt"), np.loadtxt(folder / "hdc_cann_state.txt")
    net = CANN1D(num=36, k=8.1, z_min=-180, z_max=180, a=10, tau=1)
    step = cann_step(net, lambda i: net.get_stimulus_by_pos(yaw[i]))
    states = np.array([step(i) for i in range(len(yaw))])
    print(f"CANN1D regenerates the bundled KITTI_07 states: max abs difference {np.abs(states - saved).max():.2e}")


def main():
    check_bundled_states()
    print("load average at start:", os.getloadavg())
    print("classes from", hdc_mod.__file__)
    mod = ROOT / "model/KITTI_00"
    yaw, grid = common.recorded_yaw_rad("KITTI_00"), common.recorded_grid("KITTI_00")
    vt = {0: common.NoCorrection()}
    hdc = hdc_mod.Yaw_Height_HDC_Reservoir(str(mod / "hdc_esn_model.pkl"), str(mod / "reservoir_mlp_hdc_model.pth"))
    gcn = gcn_mod.GridCellsNetworkReservoir(str(mod / "gc_esn_model.pkl"), str(mod / "reservoir_mlp_gc_model.pth"))
    c1 = CANN1D(num=36, k=8.1, z_min=-180, z_max=180, a=10, tau=1)
    c3 = CANN3D(num=36, k=0.1, z_min=-180, z_max=180, a=10, tau=1)
    res = {
        "reservoir HDC": median_ms(lambda i: hdc.yaw_height_hdc_iteration(0, yaw[i + 1] - yaw[i], 0.0, vt)),
        "reservoir GC": median_ms(lambda i: gcn.gc_iteration(0, 1.0, yaw[i], 0.0, vt)),
        "CANN1D": median_ms(cann_step(c1, lambda i: c1.get_stimulus_by_pos(np.degrees(yaw[i])))),
        "CANN3D": median_ms(cann_step(c3, lambda i: c3.get_stimulus_by_pos(grid[i:i + 1])[0])),
    }
    for name, ms in res.items():
        print(f"C4 {name}: median {ms:.3f} ms/step")
    print(f"C4 ratio reservoir/CANN: HDC {res['reservoir HDC'] / res['CANN1D']:.2f}, "
          f"GC {res['reservoir GC'] / res['CANN3D']:.2f}, both "
          f"{(res['reservoir HDC'] + res['reservoir GC']) / (res['CANN1D'] + res['CANN3D']):.2f}")
    faster = [res["reservoir HDC"] < res["CANN1D"], res["reservoir GC"] < res["CANN3D"],
              res["reservoir HDC"] + res["reservoir GC"] < res["CANN1D"] + res["CANN3D"]]
    common.verdict("C4 reservoir faster than CANN (HDC, GC, both)", sum(faster), 3)
    print("load average at end:", os.getloadavg())


if __name__ == "__main__":
    main()
