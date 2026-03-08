from __future__ import annotations

from pathlib import Path
import csv
import math
from typing import Any

import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Ellipse, Polygon

import roboticstoolbox as rtb
from roboticstoolbox.robot.ERobot import ERobot
from spatialmath import SE3

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "config" / "robot_spec.yaml"
RESULTS_DIR = ROOT / "results"
URDF_DIR = ROOT / "urdf"


# -----------------------------------------------------------------------------
# basic I/O
# -----------------------------------------------------------------------------

def load_spec(spec_path: Path = SPEC_PATH) -> dict[str, Any]:
    with spec_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)



def ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)



def load_robot(urdf_path: Path, gravity: list[float] | np.ndarray | None = None) -> ERobot:
    robot = ERobot.URDF(str(urdf_path))
    if gravity is not None:
        robot.gravity = np.array(gravity, dtype=float)
    return robot


# -----------------------------------------------------------------------------
# kinematics and trajectory
# -----------------------------------------------------------------------------



def build_delta_pose(spec: dict[str, Any]) -> SE3:
    delta = spec["analysis"]["target_delta_hand"]
    xyz = delta["xyz"]
    rpy = delta["rpy"]
    return SE3.Trans(*xyz) * SE3.RPY(rpy, order="xyz", unit="rad")



def build_pose_from_cfg(pose_cfg: dict[str, Any]) -> SE3:
    xyz = pose_cfg.get("xyz", [0.0, 0.0, 0.0])
    if "rpy" in pose_cfg:
        rpy = pose_cfg["rpy"]
    else:
        rpy = [0.0, 0.0, float(pose_cfg.get("yaw", 0.0))]
    return SE3.Trans(*xyz) * SE3.RPY(rpy, order="xyz", unit="rad")



def build_pose_from_xyz_yaw(xyz: list[float] | np.ndarray, yaw: float) -> SE3:
    xyz = [float(v) for v in xyz]
    return SE3.Trans(*xyz) * SE3.RPY([0.0, 0.0, float(yaw)], order="xyz", unit="rad")



def planar_axis_angle(axis_name: str) -> float:
    axis = str(axis_name).strip().lower()
    mapping = {"+x": 0.0, "-x": math.pi, "+y": math.pi / 2.0, "-y": -math.pi / 2.0}
    if axis not in mapping:
        raise ValueError(f"Unsupported tcp_forward_axis: {axis_name}")
    return float(mapping[axis])



def compute_face_motion_yaw(start_xyz: np.ndarray, goal_xyz: np.ndarray, tcp_forward_axis: str, yaw_offset: float = 0.0) -> float:
    delta = np.asarray(goal_xyz, dtype=float)[:2] - np.asarray(start_xyz, dtype=float)[:2]
    norm = float(np.linalg.norm(delta))
    motion_yaw = 0.0 if norm < 1e-12 else math.atan2(float(delta[1]), float(delta[0]))
    return float(wrap_to_pi(motion_yaw - planar_axis_angle(tcp_forward_axis) + float(yaw_offset)))



def resolve_world_task_poses(spec: dict[str, Any]) -> tuple[SE3, SE3, dict[str, Any]]:
    task_cfg = spec["analysis"].get("task_definition", {})
    world_task = task_cfg["world_task"]

    start_cfg = world_task["start"]
    goal_cfg = world_task["goal"]
    orientation_cfg = world_task.get("orientation", {})

    start_xyz = np.array(start_cfg.get("xyz", [0.0, 0.0, 0.0]), dtype=float)
    goal_xyz = np.array(goal_cfg.get("xyz", [0.0, 0.0, 0.0]), dtype=float)

    tcp_forward_axis = str(orientation_cfg.get("tcp_forward_axis", "+x"))
    yaw_offset = float(orientation_cfg.get("yaw_offset", 0.0))
    start_policy = str(orientation_cfg.get("start_policy", "face_motion")).lower()
    goal_policy = str(orientation_cfg.get("goal_policy", "keep_start")).lower()

    if start_policy == "face_motion":
        start_yaw = compute_face_motion_yaw(start_xyz, goal_xyz, tcp_forward_axis, yaw_offset)
    elif start_policy == "explicit":
        if "explicit_start_yaw" in orientation_cfg:
            start_yaw = float(orientation_cfg["explicit_start_yaw"])
        elif "yaw" in start_cfg:
            start_yaw = float(start_cfg["yaw"])
        else:
            start_yaw = float(start_cfg.get("rpy", [0.0, 0.0, 0.0])[2])
    else:
        raise ValueError(f"Unsupported world_task.orientation.start_policy: {start_policy}")

    if goal_policy == "keep_start":
        goal_yaw = start_yaw
    elif goal_policy == "face_motion":
        goal_yaw = compute_face_motion_yaw(start_xyz, goal_xyz, tcp_forward_axis, yaw_offset)
    elif goal_policy == "explicit":
        if "explicit_goal_yaw" in orientation_cfg:
            goal_yaw = float(orientation_cfg["explicit_goal_yaw"])
        elif "yaw" in goal_cfg:
            goal_yaw = float(goal_cfg["yaw"])
        else:
            goal_yaw = float(goal_cfg.get("rpy", [0.0, 0.0, 0.0])[2])
    else:
        raise ValueError(f"Unsupported world_task.orientation.goal_policy: {goal_policy}")

    start_yaw = float(wrap_to_pi(start_yaw))
    goal_yaw = float(wrap_to_pi(goal_yaw))

    T_start = build_pose_from_xyz_yaw(start_xyz, start_yaw)
    T_goal = build_pose_from_xyz_yaw(goal_xyz, goal_yaw)

    meta = {
        "mode": "fixed_world_poses",
        "description": "Task uses absolute world-frame TCP start/goal poses",
        "world_start_xyz": start_xyz,
        "world_goal_xyz": goal_xyz,
        "start_policy": start_policy,
        "goal_policy": goal_policy,
        "tcp_forward_axis": tcp_forward_axis,
        "yaw_offset": yaw_offset,
        "start_yaw": start_yaw,
        "goal_yaw": goal_yaw,
    }
    return T_start, T_goal, meta



def resolve_task_timing(spec: dict[str, Any]) -> tuple[float, int]:
    analysis = spec["analysis"]
    task_cfg = analysis.get("task_definition", {})
    mode = str(task_cfg.get("mode", "relative_from_q0")).lower()

    if mode == "fixed_world_poses":
        path_cfg = task_cfg.get("world_task", {}).get("path", {})
        duration = float(path_cfg.get("duration", analysis.get("target_delta_hand", {}).get("duration", 1.0)))
        samples = int(path_cfg.get("samples", analysis.get("trajectory", {}).get("samples", 100)))
        return duration, samples

    duration = float(analysis.get("target_delta_hand", {}).get("duration", 1.0))
    samples = int(analysis.get("trajectory", {}).get("samples", 100))
    return duration, samples



def resolve_task_poses(robot: ERobot, spec: dict[str, Any], end_name: str):
    analysis = spec["analysis"]
    task_cfg = analysis.get("task_definition", {})
    mode = str(task_cfg.get("mode", "relative_from_q0")).lower()

    if mode == "relative_from_q0":
        q_ref = np.array(analysis["q0"], dtype=float)
        T_start = robot.fkine(q_ref, end=end_name)
        T_goal = T_start * build_delta_pose(spec)
        meta = {
            "mode": mode,
            "reference_q0": q_ref,
            "description": "Task is defined relative to analysis.q0",
        }
        return T_start, T_goal, meta

    if mode == "fixed_from_reference_q0":
        q_ref = np.array(task_cfg.get("reference_q0", analysis["q0"]), dtype=float)
        T_start = robot.fkine(q_ref, end=end_name)
        goal_mode = str(task_cfg.get("goal_mode", "relative_delta")).lower()
        if goal_mode == "relative_delta":
            T_goal = T_start * build_delta_pose(spec)
        elif goal_mode == "explicit_absolute":
            T_goal = build_pose_from_cfg(task_cfg["goal_pose"])
        else:
            raise ValueError(f"Unsupported task_definition.goal_mode: {goal_mode}")
        meta = {
            "mode": mode,
            "goal_mode": goal_mode,
            "reference_q0": q_ref,
            "description": "Task is frozen from task_definition.reference_q0",
        }
        return T_start, T_goal, meta

    if mode == "explicit_absolute":
        T_start = build_pose_from_cfg(task_cfg["start_pose"])
        T_goal = build_pose_from_cfg(task_cfg["goal_pose"])
        meta = {
            "mode": mode,
            "description": "Task uses explicit absolute start/goal TCP poses",
        }
        return T_start, T_goal, meta

    if mode == "fixed_world_poses":
        return resolve_world_task_poses(spec)

    raise ValueError(f"Unsupported task_definition.mode: {mode}")



def create_cartesian_trajectory(robot: ERobot, spec: dict[str, Any], q0: np.ndarray, end_name: str):
    duration, samples = resolve_task_timing(spec)
    t = np.linspace(0.0, duration, samples)

    T_start, T_goal, _ = resolve_task_poses(robot, spec, end_name)
    Ts = rtb.ctraj(T_start, T_goal, t)
    return t, Ts, T_start, T_goal



def weighted_pose_error(Te, Tep, mask: np.ndarray) -> float:
    TeA = Te.A if hasattr(Te, "A") else np.array(Te, dtype=float)
    TepA = Tep.A if hasattr(Tep, "A") else np.array(Tep, dtype=float)
    e = np.array(rtb.angle_axis(TeA, TepA), dtype=float)
    We = np.diag(mask)
    return float(0.5 * e @ We @ e)



def solve_ik_trajectory(
    robot: ERobot,
    Ts,
    q0: np.ndarray,
    end_name: str,
    ik_cfg: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    q_path: list[np.ndarray] = []
    debug: list[dict[str, Any]] = []

    mask = np.array(ik_cfg["mask"], dtype=float)
    q_seed = np.array(q0, dtype=float).copy()
    nsteps = len(Ts)
    tol = float(ik_cfg.get("tol", 1e-6))
    primary_method = str(ik_cfg.get("method", "sugihara"))

    km = float(ik_cfg.get("km", 0.0))
    if robot.n < 6 and km != 0.0:
        print(
            "[IK] km > 0 requested, but this 4-DOF robot uses a 6D full-Jacobian "
            "jacobm() inside RTB. For stability, km is forced to 0.0."
        )
        km = 0.0

    method_candidates = [primary_method]
    if primary_method.lower().startswith("chan"):
        method_candidates.append("sugihara")

    for i in range(nsteps):
        Tep = Ts[i]

        E0 = weighted_pose_error(robot.fkine(q_seed, end=end_name), Tep, mask)
        if E0 < tol:
            q_path.append(q_seed.copy())
            debug.append(
                {
                    "index": i,
                    "success": True,
                    "iterations": 0,
                    "searches": 0,
                    "residual": E0,
                    "reason": "seed already satisfies target",
                    "method": "skip",
                }
            )
            continue

        sol = None
        used_method = None
        for method_name in method_candidates:
            sol = robot.ikine_LM(
                Tep,
                end=end_name,
                q0=q_seed,
                ilimit=int(ik_cfg.get("ilimit", 80)),
                slimit=int(ik_cfg.get("slimit", 50)),
                tol=tol,
                mask=mask,
                joint_limits=bool(ik_cfg.get("joint_limits", True)),
                k=float(ik_cfg.get("k", 0.03)),
                method=method_name,
                kq=float(ik_cfg.get("kq", 0.0)),
                km=km,
            )
            used_method = method_name
            if sol.success:
                break

        debug.append(
            {
                "index": i,
                "success": bool(sol.success),
                "iterations": int(sol.iterations),
                "searches": int(sol.searches),
                "residual": float(sol.residual),
                "reason": str(sol.reason),
                "method": used_method,
            }
        )

        if not sol.success:
            raise RuntimeError(
                f"IK failed at step {i}: residual={sol.residual:.3e}, "
                f"method={used_method}, reason={sol.reason}"
            )

        q_seed = np.array(sol.q, dtype=float)
        q_path.append(q_seed.copy())

    return np.vstack(q_path), debug



def finite_difference(t: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qd = np.gradient(q, t, axis=0, edge_order=2)
    qdd = np.gradient(qd, t, axis=0, edge_order=2)
    return qd, qdd



def se3_to_xyyaw(T) -> tuple[float, float, float]:
    x = float(T.t[0])
    y = float(T.t[1])
    R = np.array(T.R, dtype=float)
    yaw = math.atan2(R[1, 0], R[0, 0])
    return x, y, yaw


def se3_list_to_xyyaw(Ts) -> np.ndarray:
    out = np.zeros((len(Ts), 3), dtype=float)
    for i, T in enumerate(Ts):
        out[i] = np.array(se3_to_xyyaw(T), dtype=float)
    return out



def nearest_configuration_distance(q: np.ndarray, family: list[np.ndarray]) -> float:
    if not family:
        return float("nan")
    q = np.asarray(q, dtype=float)
    dists = [float(np.linalg.norm(wrap_to_pi(q - np.asarray(qf, dtype=float)))) for qf in family]
    return float(min(dists))


# -----------------------------------------------------------------------------
# manipulability and ellipses
# -----------------------------------------------------------------------------

def ellipse_from_metric(metric: np.ndarray, scale: float = 1.0, max_axis: float | None = None) -> tuple[float, float, float]:
    sym = 0.5 * (metric + metric.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, 1e-12, None)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    axes = scale * np.sqrt(eigvals)
    if max_axis is not None:
        axes = np.clip(axes, 0.0, max_axis)

    angle_deg = math.degrees(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
    return float(axes[0]), float(axes[1]), float(angle_deg)



def _compute_tau_pinocchio(urdf_path: Path, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        import pinocchio as pin
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(f"Pinocchio import failed: {exc}") from exc

    model = pin.buildModelFromUrdf(str(urdf_path))
    data = model.createData()

    if model.nv != q.shape[1]:
        raise RuntimeError(
            f"Pinocchio model.nv={model.nv} does not match trajectory width={q.shape[1]}"
        )

    tau = np.zeros_like(q, dtype=float)
    for i in range(q.shape[0]):
        tau_i = pin.rnea(model, data, q[i], qd[i], qdd[i])
        tau[i] = np.array(tau_i, dtype=float).reshape(-1)

    return tau, "pinocchio.rnea"



def _compute_tau_optional(
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    urdf_path: Path | None,
) -> tuple[np.ndarray, str]:
    if urdf_path is not None:
        try:
            return _compute_tau_pinocchio(urdf_path, q, qd, qdd)
        except Exception as exc:
            print(f"[Dynamics] Pinocchio inverse dynamics unavailable: {exc}")

    tau = np.full((q.shape[0], q.shape[1]), np.nan, dtype=float)
    return tau, "unavailable"



def compute_metrics(
    robot: ERobot,
    spec: dict[str, Any],
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    end_name: str,
    urdf_path: Path | None = None,
    compute_tau: bool = True,
) -> dict[str, np.ndarray]:
    n = q.shape[0]
    nj = q.shape[1]

    ee_xy = np.zeros((n, 2), dtype=float)
    ee_yaw = np.zeros(n, dtype=float)
    manip_xy = np.zeros(n, dtype=float)
    sigma_min_xy = np.zeros(n, dtype=float)
    cond_xy = np.zeros(n, dtype=float)
    tau = np.full((n, nj), np.nan, dtype=float)
    vel_axes = np.zeros((n, 2), dtype=float)
    vel_angle = np.zeros(n, dtype=float)
    force_axes = np.zeros((n, 2), dtype=float)
    force_angle = np.zeros(n, dtype=float)
    Jxy_all = np.zeros((n, 2, nj), dtype=float)
    Axy_all = np.zeros((n, 2, 2), dtype=float)

    plot_cfg = spec["analysis"]["plotting"]
    vel_scale = float(plot_cfg.get("vel_ellipse_scale", 0.12))
    force_scale = float(plot_cfg.get("force_ellipse_scale", 0.05))
    max_axis = float(plot_cfg.get("max_ellipse_axis", 0.25))

    for i in range(n):
        T = robot.fkine(q[i], end=end_name)
        x, y, yaw = se3_to_xyyaw(T)
        ee_xy[i] = [x, y]
        ee_yaw[i] = yaw

        J0 = np.array(robot.jacob0(q[i], end=end_name), dtype=float)
        Jxy = J0[0:2, :]
        A = Jxy @ Jxy.T
        Jxy_all[i] = Jxy
        Axy_all[i] = A

        detA = float(np.linalg.det(A))
        manip_xy[i] = math.sqrt(max(detA, 0.0))

        s = np.linalg.svd(Jxy, compute_uv=False)
        sigma_min_xy[i] = float(np.min(s))
        cond_xy[i] = float(s[0] / max(s[-1], 1e-12))

        vel_a, vel_b, vel_ang = ellipse_from_metric(A, scale=vel_scale, max_axis=max_axis)
        force_metric = np.linalg.pinv(A)
        force_a, force_b, force_ang = ellipse_from_metric(force_metric, scale=force_scale, max_axis=max_axis)

        vel_axes[i] = [vel_a, vel_b]
        vel_angle[i] = vel_ang
        force_axes[i] = [force_a, force_b]
        force_angle[i] = force_ang

    tau_backend = "unavailable"
    if compute_tau:
        tau, tau_backend = _compute_tau_optional(q, qd, qdd, urdf_path)

    return {
        "ee_xy": ee_xy,
        "ee_yaw": ee_yaw,
        "manip_xy": manip_xy,
        "sigma_min_xy": sigma_min_xy,
        "cond_xy": cond_xy,
        "tau": tau,
        "tau_backend": tau_backend,
        "vel_axes": vel_axes,
        "vel_angle": vel_angle,
        "force_axes": force_axes,
        "force_angle": force_angle,
        "Jxy": Jxy_all,
        "Axy": Axy_all,
    }


# -----------------------------------------------------------------------------
# planar drawing utilities
# -----------------------------------------------------------------------------

def rot2(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)



def link_size(spec: dict[str, Any], link_name: str) -> tuple[float, float, float]:
    cfg = spec["links"][link_name]
    if link_name == "base":
        sx, sy, sz = cfg["size"]
        return float(sx), float(sy), float(sz)
    return float(cfg["length"]), float(cfg["width"]), float(cfg["thickness"])



def planar_link_lengths(spec: dict[str, Any]) -> np.ndarray:
    return np.array([link_size(spec, name)[0] for name in spec["chain"]["link_order"]], dtype=float)



def planar_joint_origin_offsets(spec: dict[str, Any]) -> list[np.ndarray]:
    joint_names = spec["chain"]["joint_order"]
    if len(joint_names) < 2:
        return []
    out: list[np.ndarray] = []
    for joint_name in joint_names[1:]:
        xyz = spec["joints"][joint_name]["origin_xyz"]
        out.append(np.array(xyz[:2], dtype=float))
    return out



def tcp_planar_offset(spec: dict[str, Any]) -> np.ndarray:
    return np.array(spec["tcp"].get("origin_xyz", [0.0, 0.0, 0.0])[:2], dtype=float)



def tcp_yaw_offset(spec: dict[str, Any]) -> float:
    return float(spec["tcp"].get("origin_rpy", [0.0, 0.0, 0.0])[2])



def planar_kinematic_lengths(spec: dict[str, Any]) -> np.ndarray:
    offsets = planar_joint_origin_offsets(spec)
    tcp_off = tcp_planar_offset(spec)
    return np.array([float(np.linalg.norm(v)) for v in [*offsets, tcp_off]], dtype=float)



def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi



def joint_limits_arrays(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint_names = spec["chain"]["joint_order"]
    lower = np.array([float(spec["joints"][j]["limit"]["lower"]) for j in joint_names], dtype=float)
    upper = np.array([float(spec["joints"][j]["limit"]["upper"]) for j in joint_names], dtype=float)
    velocity = np.array([float(spec["joints"][j]["limit"]["velocity"]) for j in joint_names], dtype=float)
    return lower, upper, velocity



def forward_planar_chain(spec: dict[str, Any], q: np.ndarray) -> list[dict[str, Any]]:
    chain = spec["chain"]["link_order"]
    segments: list[dict[str, Any]] = []
    origin = np.array([0.0, 0.0], dtype=float)
    theta = 0.0

    for idx, link_name in enumerate(chain):
        length, width, _ = link_size(spec, link_name)
        theta += float(q[idx])
        end = origin + rot2(theta) @ np.array([length, 0.0])
        segments.append(
            {
                "name": link_name,
                "origin": origin.copy(),
                "end": end.copy(),
                "theta": theta,
                "length": length,
                "width": width,
                "color": spec["links"][link_name].get("color", [0.5, 0.5, 0.5, 1.0]),
            }
        )
        origin = end

    return segments



def planar_fk_xyyaw(spec: dict[str, Any], q: np.ndarray) -> tuple[float, float, float]:
    q = np.asarray(q, dtype=float).reshape(-1)
    theta = np.cumsum(q)
    xy = np.zeros(2, dtype=float)

    offsets = planar_joint_origin_offsets(spec)
    for i, off in enumerate(offsets):
        xy += rot2(float(theta[i])) @ np.asarray(off, dtype=float)

    xy += rot2(float(theta[-1])) @ tcp_planar_offset(spec)
    yaw = float(wrap_to_pi(theta[-1] + tcp_yaw_offset(spec)))
    return float(xy[0]), float(xy[1]), yaw



def rectangle_polygon(origin: np.ndarray, theta: float, length: float, width: float) -> np.ndarray:
    local = np.array(
        [
            [0.0, -width / 2.0],
            [length, -width / 2.0],
            [length, width / 2.0],
            [0.0, width / 2.0],
        ],
        dtype=float,
    )
    return origin + (rot2(theta) @ local.T).T



def total_reach(spec: dict[str, Any]) -> float:
    visual_reach = float(np.sum(planar_link_lengths(spec)))
    kin_reach = float(np.sum(planar_kinematic_lengths(spec)))
    return max(visual_reach, kin_reach)


# -----------------------------------------------------------------------------
# directional metrics and search utilities
# -----------------------------------------------------------------------------

def compute_motion_frame(path_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = np.asarray(path_xy[-1] - path_xy[0], dtype=float)
    norm = float(np.linalg.norm(delta))
    if norm < 1e-12:
        d = np.array([1.0, 0.0], dtype=float)
    else:
        d = delta / norm
    n = np.array([-d[1], d[0]], dtype=float)
    return d, n



def directional_metrics_from_jacobians(
    Jxy_all: np.ndarray,
    motion_dir: np.ndarray,
    joint_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    Jxy_all = np.asarray(Jxy_all, dtype=float)
    d = np.asarray(motion_dir, dtype=float).reshape(2)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    n = np.array([-d[1], d[0]], dtype=float)

    nj = Jxy_all.shape[2]
    if joint_weights is None:
        gamma = np.ones(nj, dtype=float)
    else:
        gamma = np.asarray(joint_weights, dtype=float).reshape(nj)

    nsteps = Jxy_all.shape[0]
    r_parallel = np.zeros(nsteps, dtype=float)
    r_perp = np.zeros(nsteps, dtype=float)
    align = np.zeros(nsteps, dtype=float)
    major_angle = np.zeros(nsteps, dtype=float)

    for i in range(nsteps):
        J = Jxy_all[i]
        Jw = J * gamma.reshape(1, -1)
        A = Jw @ Jw.T
        Areg = 0.5 * (A + A.T) + 1e-12 * np.eye(2)
        invA = np.linalg.pinv(Areg, rcond=1e-12)

        val_parallel = float(d @ invA @ d)
        val_perp = float(n @ invA @ n)
        r_parallel[i] = 1.0 / math.sqrt(max(val_parallel, 1e-12))
        r_perp[i] = 1.0 / math.sqrt(max(val_perp, 1e-12))

        eigvals, eigvecs = np.linalg.eigh(Areg)
        idx = int(np.argmax(eigvals))
        u_major = eigvecs[:, idx]
        align[i] = abs(float(u_major @ d))
        major_angle[i] = math.degrees(math.atan2(u_major[1], u_major[0]))

    return {
        "motion_dir": d,
        "normal_dir": n,
        "r_parallel": r_parallel,
        "r_perp": r_perp,
        "align": align,
        "major_angle": major_angle,
    }



def get_joint_response_weights(spec: dict[str, Any]) -> np.ndarray:
    cfg = spec["analysis"].get("joint_capability", {})
    if "response_weight" in cfg:
        return np.array(cfg["response_weight"], dtype=float)
    return np.ones(len(spec["chain"]["joint_order"]), dtype=float)



def get_joint_accel_limits(spec: dict[str, Any]) -> np.ndarray:
    cfg = spec["analysis"].get("joint_capability", {})
    if "acceleration_limit" in cfg:
        return np.array(cfg["acceleration_limit"], dtype=float)
    return np.full(len(spec["chain"]["joint_order"]), 100.0, dtype=float)



def simulate_joint_servo_tracking(
    t: np.ndarray,
    q_ref: np.ndarray,
    spec: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    servo_cfg = spec["analysis"].get("servo_model", {})
    enabled = bool(servo_cfg.get("enabled", False))
    if not enabled:
        q_act = np.array(q_ref, dtype=float, copy=True)
        qd_act, qdd_act = finite_difference(t, q_act)
        return q_act, qd_act, qdd_act

    model_type = str(servo_cfg.get("type", "first_order")).lower()
    if model_type != "first_order":
        raise ValueError(f"Unsupported servo_model.type: {model_type}")

    bw_hz = np.array(servo_cfg.get("bandwidth_hz", np.ones(q_ref.shape[1]) * 20.0), dtype=float)
    delay_s = np.array(servo_cfg.get("delay_s", np.zeros(q_ref.shape[1])), dtype=float)

    nsteps, nj = q_ref.shape
    q_act = np.zeros_like(q_ref, dtype=float)
    q_act[0] = q_ref[0]

    delayed_ref = np.zeros_like(q_ref, dtype=float)
    for j in range(nj):
        delayed_ref[:, j] = np.interp(
            t - float(delay_s[j]),
            t,
            q_ref[:, j],
            left=float(q_ref[0, j]),
            right=float(q_ref[-1, j]),
        )

    for k in range(1, nsteps):
        dt = float(t[k] - t[k - 1])
        for j in range(nj):
            omega = max(2.0 * np.pi * float(bw_hz[j]), 0.0)
            alpha = 1.0 - math.exp(-omega * dt)
            q_act[k, j] = q_act[k - 1, j] + alpha * (delayed_ref[k, j] - q_act[k - 1, j])

    qd_act, qdd_act = finite_difference(t, q_act)
    return q_act, qd_act, qdd_act



def compute_actual_tcp_path(robot: ERobot, q_path: np.ndarray, end_name: str) -> tuple[np.ndarray, np.ndarray]:
    n = q_path.shape[0]
    xy = np.zeros((n, 2), dtype=float)
    yaw = np.zeros(n, dtype=float)
    for i in range(n):
        T = robot.fkine(q_path[i], end=end_name)
        x, y, yw = se3_to_xyyaw(T)
        xy[i] = [x, y]
        yaw[i] = yw
    return xy, yaw



def compute_cross_track_error(
    ref_xy: np.ndarray,
    actual_xy: np.ndarray,
    motion_dir: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    ref_xy = np.asarray(ref_xy, dtype=float)
    actual_xy = np.asarray(actual_xy, dtype=float)
    if motion_dir is None:
        d, n = compute_motion_frame(ref_xy)
    else:
        d = np.asarray(motion_dir, dtype=float)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        n = np.array([-d[1], d[0]], dtype=float)

    e = actual_xy - ref_xy
    along = e @ d
    cross = e @ n

    endpoint = actual_xy[-1] - ref_xy[-1]
    endpoint_error = float(np.linalg.norm(endpoint))
    rms_cross = float(math.sqrt(np.mean(cross**2)))
    max_cross = float(np.max(np.abs(cross)))
    rms_along = float(math.sqrt(np.mean(along**2)))

    line_cross = (actual_xy - ref_xy[0]) @ n
    rms_line_cross = float(math.sqrt(np.mean(line_cross**2)))
    max_line_cross = float(np.max(np.abs(line_cross)))

    return {
        "motion_dir": d,
        "normal_dir": n,
        "along_error": along,
        "cross_error": cross,
        "rms_cross": rms_cross,
        "max_cross": max_cross,
        "rms_along": rms_along,
        "endpoint_error": endpoint_error,
        "line_cross_error": line_cross,
        "rms_line_cross": rms_line_cross,
        "max_line_cross": max_line_cross,
    }



def score_trajectory(
    spec: dict[str, Any],
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    metrics: dict[str, np.ndarray],
    directional: dict[str, np.ndarray],
    tracking: dict[str, Any],
) -> dict[str, float]:
    search_cfg = spec["analysis"].get("search", {})
    weights_cfg = search_cfg.get("score_weights", {})

    _, _, velocity_limits = joint_limits_arrays(spec)
    accel_limits = get_joint_accel_limits(spec)

    max_vel_usage = float(np.max(np.abs(qd) / np.maximum(velocity_limits.reshape(1, -1), 1e-9)))
    max_acc_usage = float(np.max(np.abs(qdd) / np.maximum(accel_limits.reshape(1, -1), 1e-9)))
    finite_cond = metrics["cond_xy"][np.isfinite(metrics["cond_xy"])]
    max_cond = float(np.max(finite_cond)) if finite_cond.size else float("inf")

    min_parallel = float(np.min(directional["r_parallel"]))
    mean_parallel = float(np.mean(directional["r_parallel"]))
    min_perp = float(np.min(directional["r_perp"]))
    mean_align = float(np.mean(directional["align"]))

    cross_rms = float(tracking["cross_track"]["rms_cross"])
    line_cross_rms = float(tracking["cross_track"]["rms_line_cross"])
    endpoint_error = float(tracking["cross_track"]["endpoint_error"])

    w_min_parallel = float(weights_cfg.get("min_parallel", 0.30))
    w_mean_parallel = float(weights_cfg.get("mean_parallel", 0.15))
    w_mean_align = float(weights_cfg.get("mean_align", 0.15))
    w_cross_rms = float(weights_cfg.get("cross_track_rms", 0.20))
    w_max_velocity = float(weights_cfg.get("max_velocity_usage", 0.10))
    w_max_acceleration = float(weights_cfg.get("max_acceleration_usage", 0.05))
    w_max_condition = float(weights_cfg.get("max_condition", 0.05))

    score = (
        w_min_parallel * min_parallel
        + w_mean_parallel * mean_parallel
        + w_mean_align * mean_align
        - w_cross_rms * cross_rms
        - w_max_velocity * max_vel_usage
        - w_max_acceleration * max_acc_usage
        - w_max_condition * max_cond
    )

    return {
        "score": float(score),
        "min_parallel": min_parallel,
        "mean_parallel": mean_parallel,
        "min_perp": min_perp,
        "mean_align": mean_align,
        "cross_rms": cross_rms,
        "line_cross_rms": line_cross_rms,
        "endpoint_error": endpoint_error,
        "max_velocity_usage": max_vel_usage,
        "max_acceleration_usage": max_acc_usage,
        "max_condition": max_cond,
    }





def planar_pose_candidates(
    spec: dict[str, Any],
    x: float,
    y: float,
    phi: float,
    q_seed: np.ndarray | None = None,
) -> list[np.ndarray]:
    search_cfg = spec["analysis"].get("search", {})
    n_q4_samples = int(search_cfg.get("n_q4_samples", 41))
    dedup_tol = float(search_cfg.get("dedup_tol", 1e-4))
    pose_tol = float(search_cfg.get("pose_tol", 1e-7))

    lower, upper, _ = joint_limits_arrays(spec)
    offsets = planar_joint_origin_offsets(spec)
    if len(offsets) != 3:
        raise ValueError("planar_pose_candidates currently expects a 4R planar chain")

    # Current analytical candidate generator assumes the inter-joint origins are pure x-offsets.
    if any(abs(float(v[1])) > 1e-12 for v in offsets):
        raise ValueError("planar_pose_candidates requires zero y-offset for R2/R3/R4 origins")

    l1 = float(offsets[0][0])
    l2 = float(offsets[1][0])
    l3 = float(offsets[2][0])
    tcp_off = tcp_planar_offset(spec)
    beta = tcp_yaw_offset(spec)

    q4_lower = float(lower[3])
    q4_upper = float(upper[3])
    if q_seed is not None and bool(search_cfg.get("q4_centered_search", False)):
        half_range = float(search_cfg.get("q4_half_range", math.pi / 2.0))
        q4_lower = max(q4_lower, float(q_seed[3] - half_range))
        q4_upper = min(q4_upper, float(q_seed[3] + half_range))

    q4_values = np.linspace(q4_lower, q4_upper, n_q4_samples)
    p_tcp = np.array([float(x), float(y)], dtype=float)
    phi_body = float(phi) - beta
    p_joint4 = p_tcp - rot2(phi_body) @ tcp_off

    candidates: list[np.ndarray] = []

    def add_candidate(qcand: np.ndarray) -> None:
        qwrap = np.asarray(wrap_to_pi(qcand), dtype=float)
        if np.any(qwrap < lower - 1e-9) or np.any(qwrap > upper + 1e-9):
            return
        xq, yq, phiq = planar_fk_xyyaw(spec, qwrap)
        pose_err = math.hypot(xq - x, yq - y)
        yaw_err = abs(float(wrap_to_pi(phiq - phi)))
        if pose_err > pose_tol or yaw_err > pose_tol:
            return
        for qold in candidates:
            if float(np.max(np.abs(wrap_to_pi(qwrap - qold)))) < dedup_tol:
                return
        candidates.append(qwrap)

    if q_seed is not None:
        add_candidate(np.asarray(q_seed, dtype=float))

    for q4 in q4_values:
        theta123 = phi_body - float(q4)
        p_joint3 = p_joint4 - rot2(theta123) @ np.array([l3, 0.0], dtype=float)
        wx, wy = float(p_joint3[0]), float(p_joint3[1])
        r2 = wx * wx + wy * wy
        c2 = (r2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        if c2 < -1.0 - 1e-9 or c2 > 1.0 + 1e-9:
            continue
        c2 = float(np.clip(c2, -1.0, 1.0))
        s2_abs = math.sqrt(max(1.0 - c2 * c2, 0.0))

        for sgn in (+1.0, -1.0):
            s2 = sgn * s2_abs
            q2 = math.atan2(s2, c2)
            q1 = math.atan2(wy, wx) - math.atan2(l2 * s2, l1 + l2 * c2)
            q3 = theta123 - q1 - q2
            qcand = np.array([q1, q2, q3, q4], dtype=float)
            add_candidate(qcand)

    if q_seed is not None and candidates:
        q_seed = np.asarray(q_seed, dtype=float)
        candidates = sorted(
            candidates,
            key=lambda qc: float(np.linalg.norm(wrap_to_pi(np.asarray(qc) - q_seed))),
        )
    return candidates



def planar_same_tcp_candidates(spec: dict[str, Any], q_ref: np.ndarray) -> list[np.ndarray]:
    x, y, phi = planar_fk_xyyaw(spec, np.asarray(q_ref, dtype=float))
    return planar_pose_candidates(spec, x, y, phi, q_seed=np.asarray(q_ref, dtype=float))





def evaluate_start_pose_candidate(
    robot: ERobot,
    spec: dict[str, Any],
    t: np.ndarray,
    Ts,
    q0_candidate: np.ndarray,
    end_name: str,
    urdf_path: Path | None = None,
    T_goal=None,
    goal_family: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    q_path, ik_debug = solve_ik_trajectory(robot, Ts, q0_candidate, end_name, spec["analysis"]["ik"])
    qd, qdd = finite_difference(t, q_path)
    metrics = compute_metrics(robot, spec, q_path, qd, qdd, end_name, urdf_path=urdf_path, compute_tau=False)

    motion_dir, normal_dir = compute_motion_frame(metrics["ee_xy"])
    dir_unweighted = directional_metrics_from_jacobians(metrics["Jxy"], motion_dir)
    dir_weighted = directional_metrics_from_jacobians(metrics["Jxy"], motion_dir, get_joint_response_weights(spec))

    q_act, qd_act, qdd_act = simulate_joint_servo_tracking(t, q_path, spec)
    actual_xy, actual_yaw = compute_actual_tcp_path(robot, q_act, end_name)
    cross_track = compute_cross_track_error(metrics["ee_xy"], actual_xy, motion_dir=motion_dir)

    tracking = {
        "q_act": q_act,
        "qd_act": qd_act,
        "qdd_act": qdd_act,
        "actual_xy": actual_xy,
        "actual_yaw": actual_yaw,
        "cross_track": cross_track,
    }

    score = score_trajectory(spec, q_path, qd, qdd, metrics, dir_weighted, tracking)

    task_info = {
        "goal_family_distance": float("nan"),
        "goal_xy_error": float("nan"),
        "goal_yaw_error": float("nan"),
    }
    if T_goal is not None:
        gx, gy, gyaw = se3_to_xyyaw(T_goal)
        task_info["goal_xy_error"] = float(np.linalg.norm(metrics["ee_xy"][-1] - np.array([gx, gy], dtype=float)))
        task_info["goal_yaw_error"] = abs(float(wrap_to_pi(metrics["ee_yaw"][-1] - gyaw)))
    if goal_family is not None:
        task_info["goal_family_distance"] = nearest_configuration_distance(q_path[-1], goal_family)

    return {
        "q0": np.array(q0_candidate, dtype=float),
        "q_path": q_path,
        "qd": qd,
        "qdd": qdd,
        "ik_debug": ik_debug,
        "metrics": metrics,
        "directional": {
            "unweighted": dir_unweighted,
            "weighted": dir_weighted,
            "motion_dir": motion_dir,
            "normal_dir": normal_dir,
        },
        "tracking": tracking,
        "score": score,
        "task": task_info,
    }


# -----------------------------------------------------------------------------
# result saving
# -----------------------------------------------------------------------------

def save_trajectory_csv(
    t: np.ndarray,
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    metrics: dict[str, np.ndarray],
    path: Path,
) -> None:
    ensure_results_dir()
    nj = q.shape[1]

    headers = ["t", "x", "y", "yaw", "manip_xy", "sigma_min_xy", "cond_xy"]
    headers += [f"q{i+1}" for i in range(nj)]
    headers += [f"qd{i+1}" for i in range(nj)]
    headers += [f"qdd{i+1}" for i in range(nj)]
    headers += [f"tau{i+1}" for i in range(nj)]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(len(t)):
            row = [
                float(t[i]),
                float(metrics["ee_xy"][i, 0]),
                float(metrics["ee_xy"][i, 1]),
                float(metrics["ee_yaw"][i]),
                float(metrics["manip_xy"][i]),
                float(metrics["sigma_min_xy"][i]),
                float(metrics["cond_xy"][i]),
            ]
            row += [float(v) for v in q[i]]
            row += [float(v) for v in qd[i]]
            row += [float(v) for v in qdd[i]]
            row += [float(v) for v in metrics["tau"][i]]
            writer.writerow(row)



def save_summary_plots(
    t: np.ndarray,
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    metrics: dict[str, np.ndarray],
    path: Path,
) -> None:
    ensure_results_dir()
    nj = q.shape[1]

    fig, axes = plt.subplots(5, 1, figsize=(13, 18), sharex=True)

    axes[0].plot(t, metrics["manip_xy"], label="planar manipulability")
    axes[0].plot(t, metrics["sigma_min_xy"], label="min singular value")
    axes[0].set_ylabel("metric")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[0].set_title("Planar manipulability / singular value")

    for j in range(nj):
        axes[1].plot(t, q[:, j], label=f"q{j+1}")
    axes[1].set_ylabel("rad")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")
    axes[1].set_title("Joint position")

    for j in range(nj):
        axes[2].plot(t, qd[:, j], label=f"qd{j+1}")
    axes[2].set_ylabel("rad/s")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")
    axes[2].set_title("Joint velocity")

    for j in range(nj):
        axes[3].plot(t, qdd[:, j], label=f"qdd{j+1}")
    axes[3].set_ylabel("rad/s²")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")
    axes[3].set_title("Joint acceleration")

    tau = np.asarray(metrics["tau"], dtype=float)
    if np.all(np.isnan(tau)):
        axes[4].text(0.5, 0.5, "Torque unavailable", transform=axes[4].transAxes, ha="center", va="center")
        axes[4].set_title(f"Inverse dynamics torque ({metrics.get('tau_backend', 'unavailable')})")
    else:
        for j in range(nj):
            axes[4].plot(t, tau[:, j], label=f"tau{j+1}")
        axes[4].legend(loc="best")
        axes[4].set_title(f"Inverse dynamics torque ({metrics.get('tau_backend', 'unknown')})")
    axes[4].set_ylabel("N·m")
    axes[4].set_xlabel("time [s]")
    axes[4].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)



def save_start_pose_heatmap(spec: dict[str, Any], q0: np.ndarray, path: Path) -> None:
    ensure_results_dir()
    joint_names = spec["chain"]["joint_order"]
    link_order = spec["chain"]["link_order"]

    q = q0.copy()
    j1 = spec["joints"][joint_names[0]]["limit"]
    j2 = spec["joints"][joint_names[1]]["limit"]
    q1_grid = np.linspace(float(j1["lower"]), float(j1["upper"]), 140)
    q2_grid = np.linspace(float(j2["lower"]), float(j2["upper"]), 140)
    Z = np.zeros((len(q2_grid), len(q1_grid)), dtype=float)

    kin_lengths = planar_kinematic_lengths(spec)

    for r, q2 in enumerate(q2_grid):
        for c, q1 in enumerate(q1_grid):
            q[0] = q1
            q[1] = q2
            th1 = q[0]
            th2 = q[0] + q[1]
            th3 = q[0] + q[1] + q[2]
            th4 = q[0] + q[1] + q[2] + q[3]
            Jxy = np.array(
                [
                    [
                        -kin_lengths[0] * math.sin(th1) - kin_lengths[1] * math.sin(th2) - kin_lengths[2] * math.sin(th3) - kin_lengths[3] * math.sin(th4),
                        -kin_lengths[1] * math.sin(th2) - kin_lengths[2] * math.sin(th3) - kin_lengths[3] * math.sin(th4),
                        -kin_lengths[2] * math.sin(th3) - kin_lengths[3] * math.sin(th4),
                        -kin_lengths[3] * math.sin(th4),
                    ],
                    [
                        kin_lengths[0] * math.cos(th1) + kin_lengths[1] * math.cos(th2) + kin_lengths[2] * math.cos(th3) + kin_lengths[3] * math.cos(th4),
                        kin_lengths[1] * math.cos(th2) + kin_lengths[2] * math.cos(th3) + kin_lengths[3] * math.cos(th4),
                        kin_lengths[2] * math.cos(th3) + kin_lengths[3] * math.cos(th4),
                        kin_lengths[3] * math.cos(th4),
                    ],
                ],
                dtype=float,
            )
            A = Jxy @ Jxy.T
            Z[r, c] = math.sqrt(max(float(np.linalg.det(A)), 0.0))

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(
        Z,
        extent=[q1_grid[0], q1_grid[-1], q2_grid[0], q2_grid[-1]],
        origin="lower",
        aspect="auto",
    )
    ax.plot(q0[0], q0[1], "wx", markersize=10, markeredgewidth=2, label="q0")
    ax.set_xlabel("q1 [rad]")
    ax.set_ylabel("q2 [rad]")
    ax.set_title("Planar manipulability heatmap (q3, q4 fixed at q0)")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="manip_xy")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)



def save_start_pose_search_csv(results: list[dict[str, Any]], path: Path) -> None:
    ensure_results_dir()
    headers = [
        "candidate_id",
        "status",
        "score",
        "q1",
        "q2",
        "q3",
        "q4",
        "min_parallel",
        "mean_parallel",
        "min_perp",
        "mean_align",
        "cross_rms",
        "line_cross_rms",
        "endpoint_error",
        "max_velocity_usage",
        "max_acceleration_usage",
        "max_condition",
        "goal_family_distance",
        "task_goal_xy_error_mm",
        "task_goal_yaw_error_deg",
        "failure_reason",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, res in enumerate(results):
            if res.get("status") != "ok":
                row = [idx, res.get("status", "failed"), ""] + [""] * 17 + [res.get("failure_reason", "")]
            else:
                s = res["score"]
                q0 = res["q0"]
                row = [
                    idx,
                    "ok",
                    s["score"],
                    q0[0],
                    q0[1],
                    q0[2],
                    q0[3],
                    s["min_parallel"],
                    s["mean_parallel"],
                    s["min_perp"],
                    s["mean_align"],
                    s["cross_rms"],
                    s["line_cross_rms"],
                    s["endpoint_error"],
                    s["max_velocity_usage"],
                    s["max_acceleration_usage"],
                    s["max_condition"],
                    res.get("task", {}).get("goal_family_distance", float("nan")),
                    1e3 * res.get("task", {}).get("goal_xy_error", float("nan")),
                    math.degrees(res.get("task", {}).get("goal_yaw_error", float("nan"))),
                    "",
                ]
            writer.writerow(row)



def save_start_pose_search_plots(
    spec: dict[str, Any],
    t: np.ndarray,
    q0_ref: np.ndarray,
    results: list[dict[str, Any]],
    path: Path,
    top_k: int | None = None,
    ref_xy: np.ndarray | None = None,
) -> None:
    ensure_results_dir()
    feasible = [r for r in results if r.get("status") == "ok"]
    if not feasible:
        return

    feasible = sorted(feasible, key=lambda r: r["score"]["score"], reverse=True)
    if top_k is None:
        top_k = int(spec["analysis"].get("search", {}).get("keep_top_k", 5))
    top = feasible[:top_k]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    labels = [str(i) for i in range(min(len(feasible), 12))]
    scores = [feasible[i]["score"]["score"] for i in range(min(len(feasible), 12))]
    axes[0, 0].bar(labels, scores)
    axes[0, 0].set_title("Top candidate scores")
    axes[0, 0].set_xlabel("rank")
    axes[0, 0].set_ylabel("score")
    axes[0, 0].grid(True, alpha=0.3)

    q1 = np.array([r["q0"][0] for r in feasible], dtype=float)
    q2 = np.array([r["q0"][1] for r in feasible], dtype=float)
    c = np.array([r["score"]["score"] for r in feasible], dtype=float)
    sc = axes[0, 1].scatter(q1, q2, c=c)
    axes[0, 1].plot(q0_ref[0], q0_ref[1], "rx", markersize=10, markeredgewidth=2, label="reference q0")
    axes[0, 1].plot(feasible[0]["q0"][0], feasible[0]["q0"][1], "k*", markersize=14, label="best")
    axes[0, 1].set_title("Candidate start poses in q1-q2")
    axes[0, 1].set_xlabel("q1 [rad]")
    axes[0, 1].set_ylabel("q2 [rad]")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")
    fig.colorbar(sc, ax=axes[0, 1], label="score")

    xvals = np.array([r["score"]["min_parallel"] for r in feasible], dtype=float)
    yvals = 1e3 * np.array([r["score"]["cross_rms"] for r in feasible], dtype=float)
    sc2 = axes[1, 0].scatter(xvals, yvals, c=c)
    axes[1, 0].set_title("Directional capability vs cross-track error")
    axes[1, 0].set_xlabel("min weighted r_parallel")
    axes[1, 0].set_ylabel("RMS cross-track [mm]")
    axes[1, 0].grid(True, alpha=0.3)
    fig.colorbar(sc2, ax=axes[1, 0], label="score")

    if ref_xy is None:
        ref_xy = feasible[0]["metrics"]["ee_xy"]
    ref_xy = np.asarray(ref_xy, dtype=float)
    axes[1, 1].plot(ref_xy[:, 0], ref_xy[:, 1], "k--", linewidth=2.0, label="reference path")
    for rank, res in enumerate(top, start=1):
        act_xy = res["tracking"]["actual_xy"]
        axes[1, 1].plot(act_xy[:, 0], act_xy[:, 1], linewidth=1.6, label=f"top {rank}")
    axes[1, 1].set_aspect("equal")
    axes[1, 1].set_title("Actual tracked paths for the same fixed TCP task")
    axes[1, 1].set_xlabel("x [m]")
    axes[1, 1].set_ylabel("y [m]")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)



def save_start_pose_timeseries(
    spec: dict[str, Any],
    t: np.ndarray,
    results: list[dict[str, Any]],
    path: Path,
    top_k: int | None = None,
) -> None:
    ensure_results_dir()
    feasible = [r for r in results if r.get("status") == "ok"]
    if not feasible:
        return
    feasible = sorted(feasible, key=lambda r: r["score"]["score"], reverse=True)
    if top_k is None:
        top_k = int(spec["analysis"].get("search", {}).get("keep_top_k", 5))
    top = feasible[:top_k]

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    for rank, res in enumerate(top, start=1):
        axes[0].plot(t, res["directional"]["weighted"]["r_parallel"], label=f"top {rank}")
        axes[1].plot(t, res["directional"]["weighted"]["align"], label=f"top {rank}")
        axes[2].plot(t, 1e3 * res["tracking"]["cross_track"]["cross_error"], label=f"top {rank}")

    axes[0].set_ylabel("r_parallel")
    axes[0].set_title("Weighted directional radius along motion")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].set_ylabel("alignment")
    axes[1].set_title("Major-axis alignment with motion direction")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    axes[2].set_ylabel("cross-track [mm]")
    axes[2].set_xlabel("time [s]")
    axes[2].set_title("Actual servo-tracked cross-track error")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)



def save_recommended_q0(best_result: dict[str, Any], path: Path) -> None:
    q0 = np.asarray(best_result["q0"], dtype=float)
    lines = [
        "Recommended q0 seed for config/robot_spec.yaml",
        "analysis:",
        f"  q0: [{q0[0]:.8f}, {q0[1]:.8f}, {q0[2]:.8f}, {q0[3]:.8f}]",
        "",
        f"Score: {best_result['score']['score']:.6f}",
        f"Min weighted r_parallel: {best_result['score']['min_parallel']:.6f}",
        f"RMS cross-track [mm]: {1e3 * best_result['score']['cross_rms']:.6f}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# animation
# -----------------------------------------------------------------------------



def animate_trajectory(
    spec: dict[str, Any],
    t: np.ndarray,
    q: np.ndarray,
    metrics: dict[str, np.ndarray],
    desired_xy: np.ndarray | None = None,
    save_gif_path: Path | None = None,
) -> None:
    plot_cfg = spec["analysis"]["plotting"]
    pad = float(plot_cfg.get("workspace_padding", 0.1))
    interval_ms = int(plot_cfg.get("animation_interval_ms", 40))
    trail_enabled = bool(plot_cfg.get("ellipse_trail_enabled", True))
    trail_stride = max(int(plot_cfg.get("ellipse_trail_stride", 8)), 1)
    trail_alpha = float(plot_cfg.get("ellipse_trail_alpha", 0.18))
    trail_linewidth = float(plot_cfg.get("ellipse_trail_linewidth", 1.2))

    reach = total_reach(spec) + pad

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("SCARA single-hand motion with velocity / force ellipses")

    base_size_x, base_size_y, _ = link_size(spec, "base")
    base_poly_pts = np.array(
        [
            [-base_size_x / 2.0, -base_size_y / 2.0],
            [base_size_x / 2.0, -base_size_y / 2.0],
            [base_size_x / 2.0, base_size_y / 2.0],
            [-base_size_x / 2.0, base_size_y / 2.0],
        ],
        dtype=float,
    )
    base_patch = Polygon(base_poly_pts, closed=True, alpha=0.35)
    ax.add_patch(base_patch)

    link_patches: list[Polygon] = []
    for name in spec["chain"]["link_order"]:
        rgba = spec["links"][name].get("color", [0.5, 0.5, 0.5, 1.0])
        patch = Polygon(np.zeros((4, 2)), closed=True, facecolor=rgba[:3], alpha=rgba[3])
        link_patches.append(patch)
        ax.add_patch(patch)

    joint_markers = [Circle((0, 0), radius=0.008, color="k") for _ in range(len(spec["chain"]["joint_order"]))]
    for marker in joint_markers:
        ax.add_patch(marker)

    if desired_xy is not None:
        desired_xy = np.asarray(desired_xy, dtype=float)
        ax.plot(desired_xy[:, 0], desired_xy[:, 1], linestyle=":", linewidth=1.4, color="0.35", alpha=0.8, label="desired TCP path")
    path_line, = ax.plot([], [], "k--", linewidth=1.0, alpha=0.7, label="solved TCP path")
    start_pt, = ax.plot([], [], "go", markersize=6, label="start")
    goal_pt, = ax.plot([], [], "ro", markersize=6, label="goal")
    tcp_pt, = ax.plot([], [], "ko", markersize=5, label="TCP")

    vel_patch = Ellipse((0, 0), width=0.01, height=0.01, angle=0.0, fill=False, linewidth=2.0, edgecolor="tab:blue", label="velocity ellipse")
    force_patch = Ellipse((0, 0), width=0.01, height=0.01, angle=0.0, fill=False, linewidth=2.0, linestyle="--", edgecolor="tab:red", label="force ellipse")
    ax.add_patch(vel_patch)
    ax.add_patch(force_patch)

    trail_frames: list[int] = []
    vel_trail_patches: list[Ellipse] = []
    force_trail_patches: list[Ellipse] = []
    if trail_enabled:
        trail_frames = list(range(0, len(t), trail_stride))
        if trail_frames[-1] != len(t) - 1:
            trail_frames.append(len(t) - 1)
        for idx in trail_frames:
            tcp_xy = metrics["ee_xy"][idx]
            vp = Ellipse(
                (float(tcp_xy[0]), float(tcp_xy[1])),
                width=2.0 * float(metrics["vel_axes"][idx, 0]),
                height=2.0 * float(metrics["vel_axes"][idx, 1]),
                angle=float(metrics["vel_angle"][idx]),
                fill=False,
                linewidth=trail_linewidth,
                edgecolor="tab:blue",
                alpha=trail_alpha,
                visible=False,
            )
            fp = Ellipse(
                (float(tcp_xy[0]), float(tcp_xy[1])),
                width=2.0 * float(metrics["force_axes"][idx, 0]),
                height=2.0 * float(metrics["force_axes"][idx, 1]),
                angle=float(metrics["force_angle"][idx]),
                fill=False,
                linewidth=trail_linewidth,
                linestyle="--",
                edgecolor="tab:red",
                alpha=trail_alpha,
                visible=False,
            )
            vel_trail_patches.append(vp)
            force_trail_patches.append(fp)
            ax.add_patch(vp)
            ax.add_patch(fp)

    info_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left")
    ax.legend(loc="lower left")

    path_xy = metrics["ee_xy"]
    if desired_xy is not None:
        start_xy = desired_xy[0]
        goal_xy = desired_xy[-1]
    else:
        start_xy = path_xy[0]
        goal_xy = path_xy[-1]
    start_pt.set_data([start_xy[0]], [start_xy[1]])
    goal_pt.set_data([goal_xy[0]], [goal_xy[1]])

    def update(frame_idx: int):
        qk = q[frame_idx]
        segments = forward_planar_chain(spec, qk)

        joint_positions = [np.array([0.0, 0.0])]
        for idx, seg in enumerate(segments):
            poly = rectangle_polygon(seg["origin"], seg["theta"], seg["length"], seg["width"])
            link_patches[idx].set_xy(poly)
            joint_positions.append(seg["end"])

        for j, marker in enumerate(joint_markers):
            pos = joint_positions[j]
            marker.center = (float(pos[0]), float(pos[1]))

        tcp_xy = metrics["ee_xy"][frame_idx]
        tcp_pt.set_data([tcp_xy[0]], [tcp_xy[1]])
        path_line.set_data(path_xy[: frame_idx + 1, 0], path_xy[: frame_idx + 1, 1])

        vel_patch.center = (float(tcp_xy[0]), float(tcp_xy[1]))
        vel_patch.width = 2.0 * float(metrics["vel_axes"][frame_idx, 0])
        vel_patch.height = 2.0 * float(metrics["vel_axes"][frame_idx, 1])
        vel_patch.angle = float(metrics["vel_angle"][frame_idx])

        force_patch.center = (float(tcp_xy[0]), float(tcp_xy[1]))
        force_patch.width = 2.0 * float(metrics["force_axes"][frame_idx, 0])
        force_patch.height = 2.0 * float(metrics["force_axes"][frame_idx, 1])
        force_patch.angle = float(metrics["force_angle"][frame_idx])

        if trail_enabled:
            for tidx, trail_frame in enumerate(trail_frames):
                visible = trail_frame <= frame_idx
                vel_trail_patches[tidx].set_visible(visible)
                force_trail_patches[tidx].set_visible(visible)

        info_text.set_text(
            "\n".join(
                [
                    f"t = {t[frame_idx]:.3f} s",
                    f"manip_xy = {metrics['manip_xy'][frame_idx]:.5f}",
                    f"sigma_min = {metrics['sigma_min_xy'][frame_idx]:.5f}",
                    f"cond_xy = {metrics['cond_xy'][frame_idx]:.3f}",
                ]
            )
        )

        return (
            *link_patches,
            *joint_markers,
            path_line,
            tcp_pt,
            vel_patch,
            force_patch,
            *vel_trail_patches,
            *force_trail_patches,
            info_text,
        )

    ani = FuncAnimation(fig, update, frames=len(t), interval=interval_ms, blit=False, repeat=False)

    if save_gif_path is not None:
        try:
            ani.save(save_gif_path, dpi=120)
            print(f"Animation saved to: {save_gif_path}")
        except Exception as exc:
            print(f"Animation save skipped: {exc}")

    plt.show()
