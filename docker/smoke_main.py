"""Runs the unmodified main.py on synthetic images. A start-up test, not a result of the paper."""
import builtins
import os
import pathlib
import runpy
import shutil
import tempfile

import numpy as np
from PIL import Image

import common

SETS = {"Dataset/Self_collected": (320, 180), "Dataset/KITTI/sequences/00/image_00": (1241, 376),
        "Dataset/KITTI/sequences/07/image_00": (1226, 370)}
FRAMES = 24


def imresize(image, size):
    """Stand-in for the removed scipy.misc.imresize (bilinear, rescaled to 0..255).

    The upstream modules call imresize without defining or importing it."""
    low, high = float(image.min()), float(image.max())
    scaled = (image - low) * (255.0 / (high - low) if high > low else 0.0)
    picture = Image.fromarray(np.uint8(np.clip(scaled + 0.5, 0, 255)))
    return np.asarray(picture.resize((size[1], size[0]), Image.BILINEAR))


def main():
    if os.environ.get("AS_PUBLISHED") != "1":
        builtins.imresize = imresize
    common.load_weights_on_cpu()
    work = pathlib.Path(tempfile.mkdtemp())
    for item in ("config.yaml", "model"):
        os.symlink(common.ROOT / item, work / item)
    rng = np.random.default_rng(0)
    for folder, (w, h) in SETS.items():
        (work / folder).mkdir(parents=True)
        coarse = Image.fromarray(rng.integers(0, 255, (h // 8, (w + 400) // 8), dtype=np.uint8))
        scene = np.asarray(coarse.resize((w + 400, h), Image.BICUBIC))
        for i in range(FRAMES):
            Image.fromarray(scene[:, 4 * i:4 * i + w]).save(work / folder / f"{i:06d}.png")
    os.chdir(work)
    runpy.run_path(str(common.ROOT / "main.py"), run_name="__main__")
    if os.environ.get("OUT_DIR"):
        shutil.copy(work / "rc_runtime_report.txt", os.environ["OUT_DIR"])
    stand_in = "" if os.environ.get("AS_PUBLISHED") == "1" else ", with our stand-in for imresize"
    print(f"C5 main.py ended by itself on {FRAMES} synthetic images per dataset{stand_in}")


if __name__ == "__main__":
    main()
