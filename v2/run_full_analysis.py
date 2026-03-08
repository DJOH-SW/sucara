from __future__ import annotations

from pathlib import Path
import numpy as np

from generate_urdf import generate_urdf_file
from robot_utils import (
    ROOT,
    RESULTS_DIR,
    SPEC_PATH,
    animate_trajectory,
    compute_metrics,
    create_cartesian_trajectory,
    ensure_results_dir,
    finite_difference,
    load_robot,
    load_spec,
    save_start_pose_heatmap,
    save_summary_plots,
    save_trajectory_csv,
    se3_to_xyyaw,
    solve_ik_trajectory,
)


def print_summary(robot, q0, T_start, T_goal, metrics, q, qd, qdd):
    x0, y0, yaw0 = se3_to_xyyaw(T_start)
    xg, yg, yawg = se3_to_xyyaw(T_goal)

    print("=" * 80)
    print(robot)
    print("=" * 80)
    print(f"Initial q0: {np.round(q0, 6)}")
    print(f"Start pose  : x={x0:.5f}, y={y0:.5f}, yaw={yaw0:.5f} rad")
    print(f"Goal pose   : x={xg:.5f}, y={yg:.5f}, yaw={yawg:.5f} rad")
    print("-" * 80)
    print(f"min(manip_xy)   = {np.min(metrics['manip_xy']):.6f}")
    print(f"avg(manip_xy)   = {np.mean(metrics['manip_xy']):.6f}")
    print(f"min(sigma_min)  = {np.min(metrics['sigma_min_xy']):.6f}")
    finite_cond = metrics["cond_xy"][np.isfinite(metrics["cond_xy"])]
    if finite_cond.size:
        print(f"max(cond_xy)    = {np.max(finite_cond):.6f}")
    else:
        print("max(cond_xy)    = inf")
    print(f"max(|q|)        = {np.max(np.abs(q)):.6f} rad")
    print(f"max(|qd|)       = {np.max(np.abs(qd)):.6f} rad/s")
    print(f"max(|qdd|)      = {np.max(np.abs(qdd)):.6f} rad/s^2")
    tau_abs = np.abs(metrics["tau"])
    if np.all(np.isnan(tau_abs)):
        print(f"max(|tau|)      = unavailable ({metrics.get('tau_backend', 'unknown')})")
    else:
        print(f"max(|tau|)      = {np.nanmax(tau_abs):.6f} N*m")
    print(f"tau backend     = {metrics.get('tau_backend', 'unknown')}")
    print("=" * 80)



def main() -> None:
    spec = load_spec(SPEC_PATH)
    ensure_results_dir()

    urdf_path = generate_urdf_file(SPEC_PATH)
    print(f"[1] URDF generated: {urdf_path}")

    robot = load_robot(urdf_path, gravity=spec["robot"]["gravity"])
    end_name = spec["analysis"]["active_hand"]
    q0 = np.array(spec["analysis"]["q0"], dtype=float)

    print("[2] Building Cartesian trajectory ...")
    t, Ts, T_start, T_goal = create_cartesian_trajectory(robot, spec, q0, end_name)

    print("[3] Solving IK over the full Cartesian trajectory ...")
    q_path, ik_debug = solve_ik_trajectory(robot, Ts, q0, end_name, spec["analysis"]["ik"])
    print(f"    IK solved successfully for {len(q_path)} steps")
    print(f"    last IK residual: {ik_debug[-1]['residual']:.6e}")

    print("[4] Computing qd / qdd from finite differences ...")
    qd, qdd = finite_difference(t, q_path)

    print("[5] Computing manipulability / ellipses / inverse dynamics ...")
    metrics = compute_metrics(robot, spec, q_path, qd, qdd, end_name, urdf_path=urdf_path, compute_tau=True)

    csv_path = RESULTS_DIR / "trajectory.csv"
    summary_png = RESULTS_DIR / "summary_plots.png"
    heatmap_png = RESULTS_DIR / "start_pose_heatmap_q1_q2.png"
    save_trajectory_csv(t, q_path, qd, qdd, metrics, csv_path)
    save_summary_plots(t, q_path, qd, qdd, metrics, summary_png)
    save_start_pose_heatmap(spec, q0, heatmap_png)

    print_summary(robot, q0, T_start, T_goal, metrics, q_path, qd, qdd)
    print(f"[6] CSV saved         : {csv_path}")
    print(f"[7] Summary plot saved: {summary_png}")
    print(f"[8] Heatmap saved     : {heatmap_png}")

    save_gif = None
    if bool(spec["analysis"]["plotting"].get("save_animation_gif", False)):
        save_gif = RESULTS_DIR / "motion_animation.gif"

    print("[9] Opening animation window ...")
    animate_trajectory(spec, t, q_path, metrics, save_gif_path=save_gif)


if __name__ == "__main__":
    main()
