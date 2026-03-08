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



def create_cartesian_trajectory(robot: ERobot, spec: dict[str, Any], q0: np.ndarray, end_name: str):
    duration = float(spec["analysis"]["target_delta_hand"]["duration"])
    samples = int(spec["analysis"]["trajectory"]["samples"])
    t = np.linspace(0.0, duration, samples)

    T_start = robot.fkine(q0, end=end_name)
    T_goal = T_start * build_delta_pose(spec)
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

    # 4-DOF planar arm에서는 RTB의 built-in full-6D jacobm 기반 km 항을 끈다.
    km = float(ik_cfg.get("km", 0.0))
    if robot.n < 6 and km != 0.0:
        print(
            "[IK] km > 0 requested, but this 4-DOF robot uses a 6D full-Jacobian "
            "jacobm() inside RTB. For stability, km is forced to 0.0."
        )
        km = 0.0

    # Chan 방식은 exact target(E=0)에서 Wn=0이 되어 singular해질 수 있으므로
    # 필요시 Sugihara를 fallback으로 둔다.
    method_candidates = [primary_method]
    if primary_method.lower().startswith("chan"):
        method_candidates.append("sugihara")

    for i in range(nsteps):
        Tep = Ts[i]

        # 현재 seed가 이미 현재 샘플 target을 만족하면 IK를 건너뛴다.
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
    import pinocchio as pin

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
    robot,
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
    robot,
    spec,
    q,
    qd,
    qdd,
    end_name,
    urdf_path: Path | None = None,
):
    n = q.shape[0]
    nj = q.shape[1]

    ee_xy = np.zeros((n, 2), dtype=float)
    ee_yaw = np.zeros(n, dtype=float)
    manip_xy = np.zeros(n, dtype=float)
    sigma_min_xy = np.zeros(n, dtype=float)
    cond_xy = np.zeros(n, dtype=float)
    tau = np.zeros((n, nj), dtype=float)
    vel_axes = np.zeros((n, 2), dtype=float)
    vel_angle = np.zeros(n, dtype=float)
    force_axes = np.zeros((n, 2), dtype=float)
    force_angle = np.zeros(n, dtype=float)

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

        detA = float(np.linalg.det(A))
        manip_xy[i] = math.sqrt(max(detA, 0.0))

        s = np.linalg.svd(Jxy, compute_uv=False)
        sigma_min_xy[i] = float(np.min(s))
        if s[-1] < 1e-12:
            cond_xy[i] = np.inf
        else:
            cond_xy[i] = float(s[0] / s[-1])

        vel_a, vel_b, vel_ang = ellipse_from_metric(A, scale=vel_scale, max_axis=max_axis)
        force_metric = np.linalg.pinv(A)
        force_a, force_b, force_ang = ellipse_from_metric(force_metric, scale=force_scale, max_axis=max_axis)

        vel_axes[i] = [vel_a, vel_b]
        vel_angle[i] = vel_ang
        force_axes[i] = [force_a, force_b]
        force_angle[i] = force_ang

        tau, tau_backend = _compute_tau_optional(robot, q, qd, qdd, urdf_path)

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
    return sum(link_size(spec, name)[0] for name in spec["chain"]["link_order"])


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

    for j in range(nj):
        axes[4].plot(t, metrics["tau"][:, j], label=f"tau{j+1}")
    axes[4].set_ylabel("N·m")
    axes[4].set_xlabel("time [s]")
    axes[4].grid(True, alpha=0.3)
    axes[4].legend(loc="best")
    axes[4].set_title("Inverse dynamics torque (RNE)")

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

    lengths = [link_size(spec, name)[0] for name in link_order]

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
                        -lengths[0] * math.sin(th1) - lengths[1] * math.sin(th2) - lengths[2] * math.sin(th3) - lengths[3] * math.sin(th4),
                        -lengths[1] * math.sin(th2) - lengths[2] * math.sin(th3) - lengths[3] * math.sin(th4),
                        -lengths[2] * math.sin(th3) - lengths[3] * math.sin(th4),
                        -lengths[3] * math.sin(th4),
                    ],
                    [
                        lengths[0] * math.cos(th1) + lengths[1] * math.cos(th2) + lengths[2] * math.cos(th3) + lengths[3] * math.cos(th4),
                        lengths[1] * math.cos(th2) + lengths[2] * math.cos(th3) + lengths[3] * math.cos(th4),
                        lengths[2] * math.cos(th3) + lengths[3] * math.cos(th4),
                        lengths[3] * math.cos(th4),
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


# -----------------------------------------------------------------------------
# animation
# -----------------------------------------------------------------------------


def animate_trajectory(
    spec: dict[str, Any],
    t: np.ndarray,
    q: np.ndarray,
    metrics: dict[str, np.ndarray],
    save_gif_path: Path | None = None,
) -> None:
    plot_cfg = spec["analysis"]["plotting"]
    pad = float(plot_cfg.get("workspace_padding", 0.1))
    interval_ms = int(plot_cfg.get("animation_interval_ms", 40))

    trail_enabled = bool(plot_cfg.get("ellipse_trail_enabled", True))
    trail_stride = max(1, int(plot_cfg.get("ellipse_trail_stride", 8)))
    trail_alpha = float(plot_cfg.get("ellipse_trail_alpha", 0.18))
    trail_linewidth = float(plot_cfg.get("ellipse_trail_linewidth", 1.2))

    repeat_view_enabled = bool(plot_cfg.get("repeat_view_enabled", True))
    repeat_view_interval_ms = int(plot_cfg.get("repeat_view_interval_ms", interval_ms))

    reach = total_reach(spec) + pad
    path_xy = metrics["ee_xy"]
    start_xy = path_xy[0]
    goal_xy = path_xy[-1]

    base_rgba = spec["links"]["base"].get("color", [0.45, 0.45, 0.45, 1.0])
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

    def build_scene(title: str, show_controls: bool = False):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_aspect("equal")
        ax.set_xlim(-reach, reach)
        ax.set_ylim(-reach, reach)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title)

        base_patch = Polygon(
            base_poly_pts,
            closed=True,
            facecolor=base_rgba[:3],
            alpha=float(base_rgba[3]) * 0.35,
            edgecolor="none",
        )
        ax.add_patch(base_patch)

        link_patches: list[Polygon] = []
        for name in spec["chain"]["link_order"]:
            rgba = spec["links"][name].get("color", [0.5, 0.5, 0.5, 1.0])
            patch = Polygon(
                np.zeros((4, 2)),
                closed=True,
                facecolor=rgba[:3],
                alpha=float(rgba[3]),
                edgecolor="none",
            )
            link_patches.append(patch)
            ax.add_patch(patch)

        joint_markers = [Circle((0, 0), radius=0.008, color="k") for _ in range(len(spec["chain"]["joint_order"]))]
        for marker in joint_markers:
            ax.add_patch(marker)

        full_path_line, = ax.plot(
            path_xy[:, 0],
            path_xy[:, 1],
            color="0.75",
            linewidth=1.0,
            alpha=0.7,
            label="TCP full path",
        )
        path_line, = ax.plot([], [], "k--", linewidth=1.2, alpha=0.65, label="TCP traversed path")
        start_pt, = ax.plot([start_xy[0]], [start_xy[1]], "go", markersize=6, label="start")
        goal_pt, = ax.plot([goal_xy[0]], [goal_xy[1]], "ro", markersize=6, label="goal")
        tcp_pt, = ax.plot([], [], "ko", markersize=5, label="TCP")

        vel_patch = Ellipse(
            (0, 0),
            width=0.01,
            height=0.01,
            angle=0.0,
            fill=False,
            linewidth=2.0,
            edgecolor="tab:blue",
            label="velocity ellipse",
        )
        force_patch = Ellipse(
            (0, 0),
            width=0.01,
            height=0.01,
            angle=0.0,
            fill=False,
            linewidth=2.0,
            linestyle="--",
            edgecolor="tab:red",
            label="force ellipse",
        )
        ax.add_patch(vel_patch)
        ax.add_patch(force_patch)

        info_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left")
        controls_text = None
        if show_controls:
            controls_text = ax.text(
                0.02,
                0.02,
                "keys: space=play/pause, left/right=step, r=reset, home/end=first/last",
                transform=ax.transAxes,
                va="bottom",
                ha="left",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.75, edgecolor="0.7"),
            )

        ax.legend(loc="lower left")

        artists = {
            "fig": fig,
            "ax": ax,
            "base_patch": base_patch,
            "link_patches": link_patches,
            "joint_markers": joint_markers,
            "full_path_line": full_path_line,
            "path_line": path_line,
            "start_pt": start_pt,
            "goal_pt": goal_pt,
            "tcp_pt": tcp_pt,
            "vel_patch": vel_patch,
            "force_patch": force_patch,
            "info_text": info_text,
            "controls_text": controls_text,
        }
        return fig, ax, artists

    def apply_frame(artists: dict[str, Any], frame_idx: int, partial_path: bool = True):
        qk = q[frame_idx]
        segments = forward_planar_chain(spec, qk)

        joint_positions = [np.array([0.0, 0.0])]
        for idx, seg in enumerate(segments):
            poly = rectangle_polygon(seg["origin"], seg["theta"], seg["length"], seg["width"])
            artists["link_patches"][idx].set_xy(poly)
            joint_positions.append(seg["end"])

        for j, marker in enumerate(artists["joint_markers"]):
            pos = joint_positions[j]
            marker.center = (float(pos[0]), float(pos[1]))

        tcp_xy = metrics["ee_xy"][frame_idx]
        artists["tcp_pt"].set_data([tcp_xy[0]], [tcp_xy[1]])

        if partial_path:
            artists["path_line"].set_data(path_xy[: frame_idx + 1, 0], path_xy[: frame_idx + 1, 1])
        else:
            artists["path_line"].set_data(path_xy[:, 0], path_xy[:, 1])

        artists["vel_patch"].center = (float(tcp_xy[0]), float(tcp_xy[1]))
        artists["vel_patch"].width = 2.0 * float(metrics["vel_axes"][frame_idx, 0])
        artists["vel_patch"].height = 2.0 * float(metrics["vel_axes"][frame_idx, 1])
        artists["vel_patch"].angle = float(metrics["vel_angle"][frame_idx])

        artists["force_patch"].center = (float(tcp_xy[0]), float(tcp_xy[1]))
        artists["force_patch"].width = 2.0 * float(metrics["force_axes"][frame_idx, 0])
        artists["force_patch"].height = 2.0 * float(metrics["force_axes"][frame_idx, 1])
        artists["force_patch"].angle = float(metrics["force_angle"][frame_idx])

        artists["info_text"].set_text(
            "\n".join(
                [
                    f"frame = {frame_idx + 1}/{len(t)}",
                    f"t = {t[frame_idx]:.3f} s",
                    f"manip_xy = {metrics['manip_xy'][frame_idx]:.5f}",
                    f"sigma_min = {metrics['sigma_min_xy'][frame_idx]:.5f}",
                    f"cond_xy = {metrics['cond_xy'][frame_idx]:.3f}",
                ]
            )
        )

        return (
            *artists["link_patches"],
            *artists["joint_markers"],
            artists["path_line"],
            artists["tcp_pt"],
            artists["vel_patch"],
            artists["force_patch"],
            artists["info_text"],
        )

    # ------------------------------------------------------------------
    # Figure 1: one-shot animation + ellipse afterimage trail
    # ------------------------------------------------------------------
    fig1, ax1, art1 = build_scene(
        "SCARA motion + ellipse trail (one-shot)",
        show_controls=False,
    )

    used_trail_frames: set[int] = set()
    vel_trail_patches: list[Ellipse] = []
    force_trail_patches: list[Ellipse] = []

    def add_trail_patch(frame_idx: int):
        tcp_xy = metrics["ee_xy"][frame_idx]

        vp = Ellipse(
            (float(tcp_xy[0]), float(tcp_xy[1])),
            width=2.0 * float(metrics["vel_axes"][frame_idx, 0]),
            height=2.0 * float(metrics["vel_axes"][frame_idx, 1]),
            angle=float(metrics["vel_angle"][frame_idx]),
            fill=False,
            linewidth=trail_linewidth,
            alpha=trail_alpha,
            edgecolor="tab:blue",
        )
        fp = Ellipse(
            (float(tcp_xy[0]), float(tcp_xy[1])),
            width=2.0 * float(metrics["force_axes"][frame_idx, 0]),
            height=2.0 * float(metrics["force_axes"][frame_idx, 1]),
            angle=float(metrics["force_angle"][frame_idx]),
            fill=False,
            linewidth=trail_linewidth,
            alpha=trail_alpha,
            linestyle="--",
            edgecolor="tab:red",
        )
        ax1.add_patch(vp)
        ax1.add_patch(fp)
        vel_trail_patches.append(vp)
        force_trail_patches.append(fp)
        used_trail_frames.add(frame_idx)

    def update_main(frame_idx: int):
        if trail_enabled:
            if frame_idx % trail_stride == 0 or frame_idx == len(t) - 1:
                if frame_idx not in used_trail_frames:
                    add_trail_patch(frame_idx)
        return apply_frame(art1, frame_idx, partial_path=True)

    ani_main = FuncAnimation(
        fig1,
        update_main,
        frames=len(t),
        interval=interval_ms,
        blit=False,
        repeat=False,
    )

    if save_gif_path is not None:
        try:
            ani_main.save(save_gif_path, dpi=120)
            print(f"Animation saved to: {save_gif_path}")
        except Exception as exc:
            print(f"Animation save skipped: {exc}")

    # ------------------------------------------------------------------
    # Figure 2: loop / replay viewer
    # ------------------------------------------------------------------
    ani_loop = None
    if repeat_view_enabled:
        fig2, ax2, art2 = build_scene(
            "SCARA replay viewer (loop + keyboard control)",
            show_controls=True,
        )

        state = {"frame": 0, "paused": False}

        def draw_loop_frame(frame_idx: int):
            frame_idx = int(np.clip(frame_idx, 0, len(t) - 1))
            apply_frame(art2, frame_idx, partial_path=True)
            fig2.canvas.draw_idle()

        def update_loop(_):
            frame_idx = state["frame"]
            artists = apply_frame(art2, frame_idx, partial_path=True)
            state["frame"] = (frame_idx + 1) % len(t)
            return artists

        ani_loop = FuncAnimation(
            fig2,
            update_loop,
            frames=None,
            interval=repeat_view_interval_ms,
            blit=False,
            repeat=True,
        )

        def on_key(event):
            key = (event.key or "").lower()
            if key == " ":
                if state["paused"]:
                    ani_loop.event_source.start()
                    state["paused"] = False
                else:
                    ani_loop.event_source.stop()
                    state["paused"] = True
            elif key == "right":
                ani_loop.event_source.stop()
                state["paused"] = True
                state["frame"] = min(state["frame"] + 1, len(t) - 1)
                draw_loop_frame(state["frame"])
            elif key == "left":
                ani_loop.event_source.stop()
                state["paused"] = True
                state["frame"] = max(state["frame"] - 1, 0)
                draw_loop_frame(state["frame"])
            elif key == "r":
                state["frame"] = 0
                draw_loop_frame(state["frame"])
                if not state["paused"]:
                    ani_loop.event_source.start()
            elif key == "home":
                ani_loop.event_source.stop()
                state["paused"] = True
                state["frame"] = 0
                draw_loop_frame(state["frame"])
            elif key == "end":
                ani_loop.event_source.stop()
                state["paused"] = True
                state["frame"] = len(t) - 1
                draw_loop_frame(state["frame"])

        fig2.canvas.mpl_connect("key_press_event", on_key)

    # keep references alive until the window closes
    _animations = [ani_main, ani_loop]
    plt.show()
