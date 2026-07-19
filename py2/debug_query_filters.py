"""Generate per-stage online iDRM filtering diagnostics for every TCP step."""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation


PY2_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PY2_DIR)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PY2_DIR)

import config
from online.idrm import iDRM
from run_online import OBSTACLES_CONFIG, TCP_POSES_CONFIG
from utils.visualization import plot_query_filter_diagnostics


MAX_PLOT_POINTS_PER_LAYER = 30000


def _downsample(points, limit=MAX_PLOT_POINTS_PER_LAYER):
    points = np.asarray(points)
    if len(points) <= limit:
        return points
    indices = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return points[indices]


def _aggregate(query_diagnostics):
    count_keys = ("total", "height", "upright", "arm_clear", "platform_clear")
    point_keys = (
        "height_pass", "upright_pass", "arm_collision",
        "platform_collision", "valid",
    )
    result = {
        "counts": {
            key: sum(item["counts"][key] for item in query_diagnostics)
            for key in count_keys
        }
    }
    for key in point_keys:
        arrays = [item[key] for item in query_diagnostics if len(item[key])]
        combined = np.vstack(arrays) if arrays else np.zeros((0, 3))
        result[key] = _downsample(combined)
    return result


def main():
    model = iDRM(config)
    model.load(config.EXPORT_PKL_PATH)
    step_diagnostics = []

    for step_index, pose in enumerate(TCP_POSES_CONFIG):
        target_rotation = Rotation.from_euler('xyz', pose[3:], degrees=True)
        twist_diagnostics = []

        for twist in range(0, config.BASE_SWEEP_PERIOD_DEG, config.TWIST_STEP):
            target = np.eye(4)
            target[:3, :3] = (
                target_rotation
                * Rotation.from_euler('z', twist, degrees=True)
            ).as_matrix()
            target[:3, 3] = pose[:3]
            model.query(
                target, OBSTACLES_CONFIG, debug=False, collect_debug=True)
            twist_diagnostics.append(model.last_query_debug)

        aggregate = _aggregate(twist_diagnostics)
        step_diagnostics.append(aggregate)
        counts = aggregate["counts"]
        print(
            f"Step {step_index}: total={counts['total']:,}, "
            f"height={counts['height']:,}, upright={counts['upright']:,}, "
            f"arm_clear={counts['arm_clear']:,}, "
            f"platform_clear={counts['platform_clear']:,}")

    output_path = os.path.join(
        config.PIC_DIR, "5_query_filter_diagnostics.png")
    plot_query_filter_diagnostics(
        step_diagnostics, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        save_path=output_path)


if __name__ == "__main__":
    main()
