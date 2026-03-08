from __future__ import annotations

import traceback
from pathlib import Path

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
    planar_pose_candidates,
    resolve_task_poses,
    save_recommended_q0,
    save_start_pose_search_csv,
    save_start_pose_search_plots,
    save_start_pose_timeseries,
    se3_list_to_xyyaw,
    se3_to_xyyaw,
)


def save_fixed_task_info(path: Path, task_meta: dict, T_start, T_goal, n_start: int, n_goal: int) -> None:
    sx, sy, syaw = se3_to_xyyaw(T_start)
    gx, gy, gyaw = se3_to_xyyaw(T_goal)
    lines = [
        "Fixed TCP task used for posture search",
        f"mode: {task_meta.get('mode', 'unknown')}",
        f"description: {task_meta.get('description', '')}",
        f"start_tcp: x={sx:.8f}, y={sy:.8f}, yaw={syaw:.8f}",
        f"goal_tcp : x={gx:.8f}, y={gy:.8f}, yaw={gyaw:.8f}",
        f"start_candidate_count: {n_start}",
        f"goal_family_count: {n_goal}",
    ]
    if "start_policy" in task_meta:
        lines.append(f"start_policy: {task_meta.get('start_policy')}")
        lines.append(f"goal_policy: {task_meta.get('goal_policy')}")
        lines.append(f"tcp_forward_axis: {task_meta.get('tcp_forward_axis')}")
        lines.append(f"yaw_offset: {task_meta.get('yaw_offset')}")
    if "reference_q0" in task_meta:
        qref = np.asarray(task_meta["reference_q0"], dtype=float)
        lines.append(f"reference_q0: [{qref[0]:.8f}, {qref[1]:.8f}, {qref[2]:.8f}, {qref[3]:.8f}]")
    path.write_text("\n".join(lines), encoding="utf-8")



def print_top_results(results: list[dict], keep_top_k: int = 5) -> None:
    feasible = [r for r in results if r.get("status") == "ok"]
    if not feasible:
        print("No feasible start pose candidates were found.")
        return

    feasible = sorted(feasible, key=lambda r: r["score"]["score"], reverse=True)
    print("=" * 144)
    print("Rank | Score      | q0 [rad]                                   | min r_parallel | align | cross RMS [mm] | goal-family dist")
    print("-" * 144)
    for rank, res in enumerate(feasible[:keep_top_k], start=1):
        q0 = res["q0"]
        s = res["score"]
        gdist = res.get("task", {}).get("goal_family_distance", float("nan"))
        print(
            f"{rank:>4d} | {s['score']:>10.6f} | "
            f"[{q0[0]:>8.4f}, {q0[1]:>8.4f}, {q0[2]:>8.4f}, {q0[3]:>8.4f}] | "
            f"{s['min_parallel']:>14.6f} | {s['mean_align']:>5.3f} | {1e3*s['cross_rms']:>13.6f} | {gdist:>16.6f}"
        )
    print("=" * 144)



def main() -> None:
    spec = load_spec(SPEC_PATH)
    ensure_results_dir()

    search_cfg = spec["analysis"].get("search", {})
    keep_top_k = int(search_cfg.get("keep_top_k", 5))

    urdf_path = generate_urdf_file(SPEC_PATH)
    print(f"[1] URDF generated: {urdf_path}")

    robot = load_robot(urdf_path, gravity=spec["robot"]["gravity"])
    end_name = spec["analysis"]["active_hand"]
    q0_seed = np.array(spec["analysis"].get("q_seed", spec["analysis"].get("q0")), dtype=float)

    T_start, T_goal, task_meta = resolve_task_poses(robot, spec, end_name)
    sx, sy, syaw = se3_to_xyyaw(T_start)
    gx, gy, gyaw = se3_to_xyyaw(T_goal)
    print(f"[2] Fixed TCP task resolved ({task_meta.get('mode', 'unknown')})")
    print(f"    start TCP: x={sx:.6f}, y={sy:.6f}, yaw={syaw:.6f}")
    print(f"    goal  TCP: x={gx:.6f}, y={gy:.6f}, yaw={gyaw:.6f}")

    t, Ts, _, _ = create_cartesian_trajectory(robot, spec, q0_seed, end_name)
    ref_xy = se3_list_to_xyyaw(Ts)[:, 0:2]
    print(f"[3] Cartesian trajectory prepared: {len(t)} samples")

    q_seed_for_family = np.array(task_meta.get("reference_q0", q0_seed), dtype=float)
    start_candidates = planar_pose_candidates(spec, sx, sy, syaw, q_seed=q_seed_for_family)
    goal_family = planar_pose_candidates(spec, gx, gy, gyaw, q_seed=None)
    print(f"[4] Start candidate count: {len(start_candidates)}")
    print(f"    Goal family count    : {len(goal_family)}")

    results: list[dict] = []
    for idx, q0_candidate in enumerate(start_candidates, start=1):
        print(f"    evaluating candidate {idx}/{len(start_candidates)}: q0={np.round(q0_candidate, 5)}")
        try:
            res = evaluate_start_pose_candidate(
                robot=robot,
                spec=spec,
                t=t,
                Ts=Ts,
                q0_candidate=q0_candidate,
                end_name=end_name,
                urdf_path=urdf_path,
                T_goal=T_goal,
                goal_family=goal_family,
            )
            res["status"] = "ok"
            results.append(res)
            print(
                f"      score={res['score']['score']:.6f}, "
                f"min_parallel={res['score']['min_parallel']:.6f}, "
                f"cross_rms={1e3*res['score']['cross_rms']:.4f} mm, "
                f"goal_family_dist={res['task']['goal_family_distance']:.6f}"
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
    csv_path = RESULTS_DIR / "search_results.csv"
    summary_png = RESULTS_DIR / "search_summary.png"
    timeseries_png = RESULTS_DIR / "search_top_timeseries.png"
    q0_txt = RESULTS_DIR / "recommended_q0.txt"
    task_txt = RESULTS_DIR / "fixed_task_info.txt"

    save_start_pose_search_csv(results, csv_path)
    save_fixed_task_info(task_txt, task_meta, T_start, T_goal, len(start_candidates), len(goal_family))

    if not feasible:
        print("No feasible start pose candidates. See search_results.csv for failures.")
        print(f"[5] Search CSV saved: {csv_path}")
        print(f"[6] Task info saved : {task_txt}")
        return

    feasible = sorted(feasible, key=lambda r: r["score"]["score"], reverse=True)
    best = feasible[0]

    save_start_pose_search_plots(spec, t, q_seed_for_family, results, summary_png, top_k=keep_top_k, ref_xy=ref_xy)
    save_start_pose_timeseries(spec, t, results, timeseries_png, top_k=keep_top_k)
    save_recommended_q0(best, q0_txt)

    print_top_results(results, keep_top_k=keep_top_k)
    print(f"[5] Search CSV saved       : {csv_path}")
    print(f"[6] Search summary saved   : {summary_png}")
    print(f"[7] Top timeseries saved   : {timeseries_png}")
    print(f"[8] Task info saved        : {task_txt}")
    print(f"[9] Recommended q0 saved   : {q0_txt}")
    print(f"[10] Best q0 recommendation: {np.round(best['q0'], 8)}")


if __name__ == "__main__":
    main()
