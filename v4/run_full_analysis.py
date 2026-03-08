from __future__ import annotations

import numpy as np

from generate_urdf import generate_urdf_file
from robot_utils import (
    RESULTS_DIR,
    SPEC_PATH,
    animate_trajectory,
    compute_metrics,
    create_cartesian_trajectory,
    ensure_results_dir,
    finite_difference,
    load_robot,
    load_spec,
    resolve_task_poses,
    save_start_pose_heatmap,
    save_summary_plots,
    save_trajectory_csv,
    se3_list_to_xyyaw,
    se3_to_xyyaw,
    solve_ik_trajectory,
    weighted_pose_error,
)


def print_summary(robot, q_seed, q_path, T_start, T_goal, task_meta, metrics, qd, qdd, end_name):
    x0, y0, yaw0 = se3_to_xyyaw(T_start)
    xg, yg, yawg = se3_to_xyyaw(T_goal)
    seed_pose = robot.fkine(q_seed, end=end_name)
    seed_start_res = weighted_pose_error(seed_pose, T_start, np.array([1, 1, 0, 0, 0, 1], dtype=float))

    print("=" * 88)
    print(robot)
    print("=" * 88)
    print(f"Task mode      : {task_meta.get('mode', 'unknown')}")
    if "reference_q0" in task_meta:
        print(f"Task ref q0    : {np.round(task_meta['reference_q0'], 6)}")
    print(f"Seed q0        : {np.round(q_seed, 6)}")
    print(f"Solved start q : {np.round(q_path[0], 6)}")
    print(f"Solved final q : {np.round(q_path[-1], 6)}")
    print(f"Seed→start residual = {seed_start_res:.6e}")
    print(f"Start pose     : x={x0:.5f}, y={y0:.5f}, yaw={yaw0:.5f} rad")
    print(f"Goal pose      : x={xg:.5f}, y={yg:.5f}, yaw={yawg:.5f} rad")
    print("-" * 88)
    print(f"min(manip_xy)   = {np.min(metrics['manip_xy']):.6f}")
    print(f"avg(manip_xy)   = {np.mean(metrics['manip_xy']):.6f}")
    print(f"min(sigma_min)  = {np.min(metrics['sigma_min_xy']):.6f}")
    finite_cond = metrics["cond_xy"][np.isfinite(metrics["cond_xy"])]
    if finite_cond.size:
        print(f"max(cond_xy)    = {np.max(finite_cond):.6f}")
    else:
        print("max(cond_xy)    = inf")
    print(f"max(|q|)        = {np.max(np.abs(q_path)):.6f} rad")
    print(f"max(|qd|)       = {np.max(np.abs(qd)):.6f} rad/s")
    print(f"max(|qdd|)      = {np.max(np.abs(qdd)):.6f} rad/s^2")
    tau_abs = np.abs(metrics["tau"])
    if np.all(np.isnan(tau_abs)):
        print(f"max(|tau|)      = unavailable ({metrics.get('tau_backend', 'unknown')})")
    else:
        print(f"max(|tau|)      = {np.nanmax(tau_abs):.6f} N*m")
    print(f"tau backend     = {metrics.get('tau_backend', 'unknown')}")
    print("=" * 88)



def main() -> None:
    spec = load_spec(SPEC_PATH)
    ensure_results_dir()

    urdf_path = generate_urdf_file(SPEC_PATH)
    print(f"[1] URDF generated: {urdf_path}")

    robot = load_robot(urdf_path, gravity=spec["robot"]["gravity"])
    end_name = spec["analysis"]["active_hand"]
    q0 = np.array(spec["analysis"].get("q_seed", spec["analysis"].get("q0")), dtype=float)

    T_start_fixed, T_goal_fixed, task_meta = resolve_task_poses(robot, spec, end_name)
    sx, sy, syaw = se3_to_xyyaw(T_start_fixed)
    gx, gy, gyaw = se3_to_xyyaw(T_goal_fixed)
    print(f"[2] Task resolved ({task_meta.get('mode', 'unknown')})")
    print(f"    fixed start TCP: x={sx:.6f}, y={sy:.6f}, yaw={syaw:.6f}")
    print(f"    fixed goal  TCP: x={gx:.6f}, y={gy:.6f}, yaw={gyaw:.6f}")

    print("[3] Building Cartesian trajectory ...")
    t, Ts, T_start, T_goal = create_cartesian_trajectory(robot, spec, q0, end_name)
    desired_xy = se3_list_to_xyyaw(Ts)[:, 0:2]

    print("[4] Solving IK over the full Cartesian trajectory ...")
    q_path, ik_debug = solve_ik_trajectory(robot, Ts, q0, end_name, spec["analysis"]["ik"])
    print(f"    IK solved successfully for {len(q_path)} steps")
    print(f"    last IK residual: {ik_debug[-1]['residual']:.6e}")

    print("[5] Computing qd / qdd from finite differences ...")
    qd, qdd = finite_difference(t, q_path)

    print("[6] Computing manipulability / ellipses / inverse dynamics ...")
    metrics = compute_metrics(robot, spec, q_path, qd, qdd, end_name, urdf_path=urdf_path, compute_tau=True)

    csv_path = RESULTS_DIR / "trajectory.csv"
    summary_png = RESULTS_DIR / "summary_plots.png"
    heatmap_png = RESULTS_DIR / "start_pose_heatmap_q1_q2.png"
    save_trajectory_csv(t, q_path, qd, qdd, metrics, csv_path)
    save_summary_plots(t, q_path, qd, qdd, metrics, summary_png)
    save_start_pose_heatmap(spec, q0, heatmap_png)

    print_summary(robot, q0, q_path, T_start, T_goal, task_meta, metrics, qd, qdd, end_name)
    print(f"[7] CSV saved         : {csv_path}")
    print(f"[8] Summary plot saved: {summary_png}")
    print(f"[9] Heatmap saved     : {heatmap_png}")

    save_gif = None
    if bool(spec["analysis"]["plotting"].get("save_animation_gif", False)):
        save_gif = RESULTS_DIR / "motion_animation.gif"

    print("[10] Opening animation window ...")
    animate_trajectory(spec, t, q_path, metrics, desired_xy=desired_xy, save_gif_path=save_gif)


if __name__ == "__main__":
    main()
