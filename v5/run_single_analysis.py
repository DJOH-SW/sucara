
from __future__ import annotations

import numpy as np

from scara_straightness import (
    RESULTS_DIR,
    Planar4RScara,
    animate_candidate,
    baseline_candidate_from_q0,
    ensure_results_dir,
    load_spec,
    plot_candidate_overview,
)


def main() -> None:
    ensure_results_dir()
    spec = load_spec()
    robot = Planar4RScara(spec)

    candidate = baseline_candidate_from_q0(robot, spec)
    if candidate is None:
        raise RuntimeError("analysis.q0 is not compatible with the fixed-X / fixed-yaw family.")

    print("Baseline candidate from analysis.q0")
    print(f"  q_start  : {np.array2string(candidate.q_start, precision=8)}")
    print(f"  start_x  : {candidate.start_x:.9f} m")
    print(f"  q4_const : {candidate.q4_const:.9f} rad")
    print(f"  branch   : {candidate.branch}")
    print(f"  y_rms    : {candidate.metrics['y_rms']*1000.0:.6f} mm")
    print(f"  y_peak   : {candidate.metrics['y_peak']*1000.0:.6f} mm")
    print(f"  yaw_rms  : {np.rad2deg(candidate.metrics['yaw_rms']):.6f} deg")

    plot_candidate_overview(robot, candidate, spec, RESULTS_DIR / "baseline_candidate_overview.png")
    animate_candidate(robot, candidate, spec, RESULTS_DIR / "baseline_animation.gif")


if __name__ == "__main__":
    main()
