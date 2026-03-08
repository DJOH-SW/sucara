from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import mujoco
from mujoco import viewer

from robot_utils import RESULTS_DIR, SPEC_PATH, URDF_DIR, load_spec


def load_trajectory_csv(csv_path: Path, nj: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(csv_path, delimiter=",", names=True, encoding="utf-8")
    t = np.array(data["t"], dtype=float)
    q = np.column_stack([np.array(data[f"q{i+1}"], dtype=float) for i in range(nj)])
    return t, q



def main() -> None:
    spec = load_spec(SPEC_PATH)
    model_path = URDF_DIR / f"{spec['robot']['name']}.urdf"
    csv_path = RESULTS_DIR / "trajectory.csv"

    if not model_path.exists():
        raise FileNotFoundError(f"URDF not found: {model_path}")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Trajectory CSV not found: {csv_path}\n먼저 run_full_analysis.py 를 실행해서 trajectory.csv를 만들어 주세요."
        )

    nj = len(spec["chain"]["joint_order"])
    t, q = load_trajectory_csv(csv_path, nj)
    dt = float(np.mean(np.diff(t))) if len(t) > 1 else 0.03

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    print(f"Model loaded: {model_path}")
    print(f"q trajectory shape: {q.shape}")
    print("MuJoCo viewer started. Close the viewer window to stop.")

    with viewer.launch_passive(model, data) as v:
        try:
            while v.is_running():
                for k in range(len(q)):
                    if not v.is_running():
                        break

                    data.qpos[:nj] = q[k]
                    if model.nv >= nj:
                        data.qvel[:nj] = 0.0
                    mujoco.mj_forward(model, data)
                    v.sync()
                    time.sleep(dt)
        except KeyboardInterrupt:
            print("Interrupted by user")


if __name__ == "__main__":
    main()
