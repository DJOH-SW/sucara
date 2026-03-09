
from __future__ import annotations

from pathlib import Path
import numpy as np

from scara_straightness import (
    ROOT,
    RESULTS_DIR,
    Planar4RScara,
    baseline_candidate_from_q0,
    ensure_results_dir,
    load_spec,
    plot_search_summary,
    rank_candidates,
    save_candidates_csv,
    search_candidates,
    summarize_task,
    write_recommendation_text,
)


def main() -> None:
    ensure_results_dir()
    spec = load_spec()
    robot = Planar4RScara(spec)

    print("[1] Task summary")
    for k, v in summarize_task(robot, spec).items():
        print(f"    {k}: {v}")

    print("[2] Building baseline candidate from analysis.q0")
    baseline = baseline_candidate_from_q0(robot, spec)
    if baseline is None:
        print("    baseline q0 could not be represented with the fixed-X / fixed-yaw family.")
    else:
        print(f"    baseline q_start: {np.array2string(baseline.q_start, precision=6)}")
        print(f"    baseline y_rms : {baseline.metrics['y_rms']*1000.0:.4f} mm")

    print("[3] Searching posture candidates")
    candidates = search_candidates(robot, spec)
    print(f"    feasible candidates: {len(candidates)}")

    ranked = rank_candidates(candidates, spec)
    if not ranked:
        raise RuntimeError("No feasible candidates found. Expand q4 scan or start_x offsets.")

    print("[4] Saving CSV and summary plots")
    save_candidates_csv(ranked, RESULTS_DIR / "posture_search_results.csv")
    plot_search_summary(robot, ranked, baseline, spec, RESULTS_DIR / "posture_search_summary.png")
    write_recommendation_text(ranked, baseline, RESULTS_DIR / "recommended_posture.txt")

    best = ranked[0]
    print("[5] Best candidate")
    print(f"    start_x      : {best.start_x:.9f} m")
    print(f"    q4_const     : {best.q4_const:.9f} rad")
    print(f"    branch       : {best.branch}")
    print(f"    q_start      : {np.array2string(best.q_start, precision=8)}")
    print(f"    y_rms        : {best.metrics['y_rms']*1000.0:.6f} mm")
    print(f"    y_peak       : {best.metrics['y_peak']*1000.0:.6f} mm")
    print(f"    yaw_rms      : {np.rad2deg(best.metrics['yaw_rms']):.6f} deg")
    print(f"    x_cap_mean   : {best.metrics['x_capability_mean']:.6f}")
    print(f"    score        : {best.metrics['score']:.6f}")


if __name__ == "__main__":
    main()
