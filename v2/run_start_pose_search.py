from __future__ import annotations

import traceback
import numpy as np

from generate_urdf import generate_urdf_file
from robot_utils import (
    RESULTS_DIR,
    SPEC_PATH,
    create_cartesian_trajectory,
    ensure_results_dir,
    evaluate_start_pose_candidate,
    load_robot,
    load_spec,
    planar_fk_xyyaw,
    planar_same_tcp_candidates,
    save_recommended_q0,
    save_start_pose_search_csv,
    save_start_pose_search_plots,
    save_start_pose_timeseries,
)



def print_top_results(results: list[dict], keep_top_k: int = 5) -> None:
    feasible = [r for r in results if r.get("status") == "ok"]
    if not feasible:
        print("No feasible start pose candidates were found.")
        return

    feasible = sorted(feasible, key=lambda r: r["score"]["score"], reverse=True)
    print("=" * 110)
    print("Rank | Score      | q0 [rad]                                   | min r_parallel | align | cross RMS [mm]")
    print("-" * 110)
    for rank, res in enumerate(feasible[:keep_top_k], start=1):
        q0 = res["q0"]
        s = res["score"]
        print(
            f"{rank:>4d} | {s['score']:>10.6f} | "
            f"[{q0[0]:>8.4f}, {q0[1]:>8.4f}, {q0[2]:>8.4f}, {q0[3]:>8.4f}] | "
            f"{s['min_parallel']:>14.6f} | {s['mean_align']:>5.3f} | {1e3*s['cross_rms']:>13.6f}"
        )
    print("=" * 110)



def main() -> None:
    spec = load_spec(SPEC_PATH)
    ensure_results_dir()

    search_cfg = spec["analysis"].get("search", {})
    keep_top_k = int(search_cfg.get("keep_top_k", 5))

    urdf_path = generate_urdf_file(SPEC_PATH)
    print(f"[1] URDF generated: {urdf_path}")

    robot = load_robot(urdf_path, gravity=spec["robot"]["gravity"])
    end_name = spec["analysis"]["active_hand"]
    q0_ref = np.array(spec["analysis"]["q0"], dtype=float)

    x0, y0, yaw0 = planar_fk_xyyaw(spec, q0_ref)
    print(f"[2] Reference start pose from q0: x={x0:.6f}, y={y0:.6f}, yaw={yaw0:.6f}")

    t, Ts, T_start, T_goal = create_cartesian_trajectory(robot, spec, q0_ref, end_name)
    print(f"[3] Cartesian trajectory prepared: {len(t)} samples")

    candidates = planar_same_tcp_candidates(spec, q0_ref)
    print(f"[4] Generated {len(candidates)} same-TCP start pose candidates")

    results: list[dict] = []
    for idx, q0_candidate in enumerate(candidates, start=1):
        print(f"    evaluating candidate {idx}/{len(candidates)}: q0={np.round(q0_candidate, 5)}")
        try:
            res = evaluate_start_pose_candidate(
                robot=robot,
                spec=spec,
                t=t,
                Ts=Ts,
                q0_candidate=q0_candidate,
                end_name=end_name,
                urdf_path=urdf_path,
            )
            res["status"] = "ok"
            results.append(res)
            print(
                f"      score={res['score']['score']:.6f}, "
                f"min_parallel={res['score']['min_parallel']:.6f}, "
                f"cross_rms={1e3*res['score']['cross_rms']:.4f} mm"
            )
        except Exception as exc:
            results.append(
                {
                    "status": "failed",
                    "q0": np.array(q0_candidate, dtype=float),
                    "failure_reason": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"      FAILED: {exc}")

    feasible = [r for r in results if r.get("status") == "ok"]
    if not feasible:
        print("No feasible start pose candidates. See search_results.csv for failures.")
        csv_path = RESULTS_DIR / "search_results.csv"
        save_start_pose_search_csv(results, csv_path)
        print(f"[5] Search CSV saved: {csv_path}")
        return

    feasible = sorted(feasible, key=lambda r: r["score"]["score"], reverse=True)
    best = feasible[0]

    csv_path = RESULTS_DIR / "search_results.csv"
    summary_png = RESULTS_DIR / "search_summary.png"
    timeseries_png = RESULTS_DIR / "search_top_timeseries.png"
    q0_txt = RESULTS_DIR / "recommended_q0.txt"

    save_start_pose_search_csv(results, csv_path)
    save_start_pose_search_plots(spec, t, q0_ref, results, summary_png, top_k=keep_top_k)
    save_start_pose_timeseries(spec, t, results, timeseries_png, top_k=keep_top_k)
    save_recommended_q0(best, q0_txt)

    print_top_results(results, keep_top_k=keep_top_k)
    print(f"[5] Search CSV saved       : {csv_path}")
    print(f"[6] Search summary saved   : {summary_png}")
    print(f"[7] Top timeseries saved   : {timeseries_png}")
    print(f"[8] Recommended q0 saved   : {q0_txt}")
    print(f"[9] Best q0 recommendation : {np.round(best['q0'], 8)}")


if __name__ == "__main__":
    main()
