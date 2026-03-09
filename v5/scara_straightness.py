
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import math
import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "config" / "robot_spec.yaml"
RESULTS_DIR = ROOT / "results"


def load_spec(spec_path: Path = SPEC_PATH) -> dict[str, Any]:
    with spec_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def finite_difference(path: np.ndarray, t: np.ndarray) -> np.ndarray:
    dt = np.gradient(t)
    out = np.zeros_like(path, dtype=float)
    for j in range(path.shape[1]):
        out[:, j] = np.gradient(path[:, j], t, edge_order=2)
    return out


def time_law_samples(t: np.ndarray, duration: float, law: str = "quintic") -> np.ndarray:
    s = np.clip(t / max(duration, 1e-9), 0.0, 1.0)
    law = str(law).lower()
    if law == "linear":
        return s
    # quintic 10s^3 - 15s^4 + 6s^5
    return 10*s**3 - 15*s**4 + 6*s**5


@dataclass
class Candidate:
    start_x: float
    q4_const: float
    branch: str
    q_start: np.ndarray
    q_ref: np.ndarray
    q_act: np.ndarray
    x_des: np.ndarray
    y_des: np.ndarray
    yaw_des: np.ndarray
    x_ref: np.ndarray
    y_ref: np.ndarray
    yaw_ref: np.ndarray
    x_act: np.ndarray
    y_act: np.ndarray
    yaw_act: np.ndarray
    qd_ref: np.ndarray
    qdd_ref: np.ndarray
    x_capability: np.ndarray
    leakage_proxy: np.ndarray
    burden: np.ndarray
    joint_usage: np.ndarray
    metrics: dict[str, float]


class Planar4RScara:
    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.lengths = np.array(
            [
                float(spec["links"]["L1"]["length"]),
                float(spec["links"]["L2"]["length"]),
                float(spec["links"]["L3"]["length"]),
                float(spec["tcp"]["origin_xyz"][0]),
            ],
            dtype=float,
        )
        self.draw_lengths = np.array(
            [
                float(spec["links"]["L1"]["length"]),
                float(spec["links"]["L2"]["length"]),
                float(spec["links"]["L3"]["length"]),
                float(spec["links"]["H1_body"]["length"]),
            ],
            dtype=float,
        )
        self.widths = np.array(
            [
                float(spec["links"]["L1"]["width"]),
                float(spec["links"]["L2"]["width"]),
                float(spec["links"]["L3"]["width"]),
                float(spec["links"]["H1_body"]["width"]),
            ],
            dtype=float,
        )
        self.colors = [
            spec["links"]["L1"]["color"],
            spec["links"]["L2"]["color"],
            spec["links"]["L3"]["color"],
            spec["links"]["H1_body"]["color"],
        ]
        self.q_lower = np.array([spec["joints"][j]["limit"]["lower"] for j in spec["chain"]["joint_order"]], dtype=float)
        self.q_upper = np.array([spec["joints"][j]["limit"]["upper"] for j in spec["chain"]["joint_order"]], dtype=float)
        self.qd_limit = np.array([spec["joints"][j]["limit"]["velocity"] for j in spec["chain"]["joint_order"]], dtype=float)

    @staticmethod
    def _c(a: float) -> float:
        return math.cos(float(a))

    @staticmethod
    def _s(a: float) -> float:
        return math.sin(float(a))

    def fk(self, q: np.ndarray) -> dict[str, Any]:
        q = np.asarray(q, dtype=float).reshape(4)
        a = np.cumsum(q)
        p0 = np.array([0.0, 0.0])
        p1 = p0 + self.lengths[0] * np.array([math.cos(a[0]), math.sin(a[0])])
        p2 = p1 + self.lengths[1] * np.array([math.cos(a[1]), math.sin(a[1])])
        p3 = p2 + self.lengths[2] * np.array([math.cos(a[2]), math.sin(a[2])])
        tcp = p3 + self.lengths[3] * np.array([math.cos(a[3]), math.sin(a[3])])

        # body end is just for drawing; tcp may be inside the body length
        body_end = p3 + self.draw_lengths[3] * np.array([math.cos(a[3]), math.sin(a[3])])

        return {
            "x": float(tcp[0]),
            "y": float(tcp[1]),
            "psi": float(wrap_to_pi(a[3])),
            "points": np.vstack([p0, p1, p2, p3, tcp]),
            "body_end": body_end,
            "angles": a,
        }

    def jacobian_task(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(4)
        a = np.cumsum(q)
        J = np.zeros((3, 4), dtype=float)
        for i in range(4):
            dx = 0.0
            dy = 0.0
            for k in range(i, 4):
                dx += -self.lengths[k] * math.sin(a[k])
                dy +=  self.lengths[k] * math.cos(a[k])
            J[0, i] = dx
            J[1, i] = dy
            J[2, i] = 1.0
        return J

    def solve_pose_given_q4(self, x: float, y: float, psi: float, q4_const: float, branch: str, tol: float = 1e-9) -> np.ndarray | None:
        l1, l2, l3, l4 = self.lengths
        q4_const = float(wrap_to_pi(q4_const))
        phi = float(wrap_to_pi(psi - q4_const))

        p_tcp = np.array([x, y], dtype=float)
        p3 = p_tcp - l4 * np.array([math.cos(psi), math.sin(psi)], dtype=float)
        p2 = p3 - l3 * np.array([math.cos(phi), math.sin(phi)], dtype=float)

        px, py = float(p2[0]), float(p2[1])
        c2 = (px*px + py*py - l1*l1 - l2*l2) / (2.0 * l1 * l2)
        if c2 < -1.0 - tol or c2 > 1.0 + tol:
            return None
        c2 = float(np.clip(c2, -1.0, 1.0))
        s2_abs = math.sqrt(max(0.0, 1.0 - c2*c2))
        s2 = -s2_abs if str(branch).lower() == "down" else s2_abs

        q2 = math.atan2(s2, c2)
        q1 = math.atan2(py, px) - math.atan2(l2*s2, l1 + l2*c2)
        q3 = float(wrap_to_pi(phi - q1 - q2))
        q4 = q4_const

        q = np.array([q1, q2, q3, q4], dtype=float)
        q = np.array(wrap_to_pi(q), dtype=float)

        if not self.within_limits(q):
            return None

        f = self.fk(q)
        err = np.array([f["x"] - x, f["y"] - y, float(wrap_to_pi(f["psi"] - psi))], dtype=float)
        if np.linalg.norm(err) > 5.0e-7:
            return None
        return q

    def within_limits(self, q: np.ndarray, margin: float = 1e-9) -> bool:
        q = np.asarray(q, dtype=float).reshape(4)
        return bool(np.all(q >= self.q_lower - margin) and np.all(q <= self.q_upper + margin))

    def draw_robot(self, ax: plt.Axes, q: np.ndarray, alpha: float = 1.0) -> None:
        f = self.fk(q)
        pts = f["points"]

        for i in range(4):
            p0 = pts[i]
            p1 = f["body_end"] if i == 3 else pts[i+1]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                    color=self.colors[i][:3], linewidth=max(self.widths[i] * 65.0, 4.0),
                    alpha=alpha, solid_capstyle="round")
            ax.plot(p0[0], p0[1], "ko", ms=4, alpha=alpha)
        ax.plot(pts[-1, 0], pts[-1, 1], "ks", ms=5, alpha=alpha)

    def path_from_constant_q4(
        self,
        start_x: float,
        goal_x: float,
        y_fixed: float,
        yaw_fixed: float,
        q4_const: float,
        branch: str,
        t: np.ndarray,
        time_law: str = "quintic",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        duration = float(t[-1] - t[0]) if len(t) > 1 else 1.0
        s = time_law_samples(t - t[0], duration, law=time_law)
        x_des = start_x + (goal_x - start_x) * s
        y_des = np.full_like(x_des, float(y_fixed))
        yaw_des = np.full_like(x_des, float(yaw_fixed))

        q_path = np.zeros((len(t), 4), dtype=float)
        for k, x in enumerate(x_des):
            q = self.solve_pose_given_q4(float(x), float(y_fixed), float(yaw_fixed), float(q4_const), branch)
            if q is None:
                return None
            q_path[k] = q

        return q_path, x_des, y_des, yaw_des


def task_from_spec(spec: dict[str, Any]) -> dict[str, Any]:
    task = spec["analysis"]["world_x_task"]
    return {
        "start_x_nominal": float(task["start_x_nominal"]),
        "goal_x_absolute": float(task["goal_x_absolute"]),
        "y_fixed": float(task["y_fixed"]),
        "yaw_fixed": float(task["yaw_fixed"]),
        "duration": float(task["duration"]),
        "samples": int(task["samples"]),
        "time_law": str(task.get("time_law", "quintic")),
    }


def servo_penalty_weights(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    capability = np.array(spec["analysis"]["joint_capability"]["response_weight"], dtype=float)
    bw = np.array(spec["analysis"]["servo_model"]["bandwidth_hz"], dtype=float)
    bw_norm = bw / max(float(np.max(bw)), 1e-9)
    effective = np.maximum(1e-4, capability * bw_norm)
    penalty = 1.0 / (effective ** 2)
    return effective, penalty


def branch_matches_q0(robot: Planar4RScara, q0: np.ndarray, x: float, y: float, psi: float) -> str:
    q0 = np.asarray(q0, dtype=float).reshape(4)
    q4 = float(q0[3])
    errors = {}
    for branch in ("down", "up"):
        q = robot.solve_pose_given_q4(x, y, psi, q4, branch)
        if q is None:
            errors[branch] = float("inf")
        else:
            errors[branch] = float(np.linalg.norm(np.array(wrap_to_pi(q - q0), dtype=float)))
    return min(errors, key=errors.get)


def simulate_first_order_with_delay(q_ref: np.ndarray, t: np.ndarray, bandwidth_hz: np.ndarray, delay_s: np.ndarray) -> np.ndarray:
    q_ref = np.asarray(q_ref, dtype=float)
    t = np.asarray(t, dtype=float)
    n, m = q_ref.shape
    dt = float(np.mean(np.diff(t))) if len(t) > 1 else 1.0

    tau = np.array([1.0 / max(2.0 * math.pi * float(bw), 1.0e-9) for bw in bandwidth_hz], dtype=float)
    delay_steps = np.array([int(round(float(d) / dt)) for d in delay_s], dtype=int)

    q_act = np.zeros_like(q_ref)
    q_act[0] = q_ref[0]

    for k in range(n - 1):
        for i in range(m):
            idx = max(0, k - delay_steps[i])
            q_cmd = q_ref[idx, i]
            alpha = 1.0 - math.exp(-dt / max(tau[i], 1.0e-9))
            q_act[k + 1, i] = q_act[k, i] + alpha * (q_cmd - q_act[k, i])
    return q_act


def capability_x_constrained(robot: Planar4RScara, q: np.ndarray, penalty_weights: np.ndarray) -> float:
    J = robot.jacobian_task(q)
    jx = J[0:1, :]
    Jc = J[1:3, :]
    W_inv = np.diag(1.0 / np.maximum(penalty_weights, 1.0e-12))
    mid = Jc @ W_inv @ Jc.T
    mid_inv = np.linalg.pinv(mid, rcond=1.0e-9)
    P = W_inv - W_inv @ Jc.T @ mid_inv @ Jc @ W_inv
    value = float(jx @ P @ jx.T)
    return math.sqrt(max(value, 0.0))


def leakage_proxy(robot: Planar4RScara, q: np.ndarray, qd: np.ndarray, effective_capability: np.ndarray) -> float:
    J = robot.jacobian_task(q)
    C = np.array([[0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]], dtype=float)
    Gamma = np.diag(effective_capability / max(float(np.max(effective_capability)), 1.0e-9))
    eta = C @ J @ (Gamma - np.eye(4)) @ qd
    return float(np.linalg.norm(eta))


def evaluate_candidate(
    robot: Planar4RScara,
    spec: dict[str, Any],
    start_x: float,
    q4_const: float,
    branch: str,
) -> Candidate | None:
    task = task_from_spec(spec)
    t = np.linspace(0.0, task["duration"], task["samples"])
    path = robot.path_from_constant_q4(
        start_x=start_x,
        goal_x=task["goal_x_absolute"],
        y_fixed=task["y_fixed"],
        yaw_fixed=task["yaw_fixed"],
        q4_const=q4_const,
        branch=branch,
        t=t,
        time_law=task["time_law"],
    )
    if path is None:
        return None

    q_ref, x_des, y_des, yaw_des = path
    if not np.all(np.isfinite(q_ref)):
        return None

    qd_ref = finite_difference(q_ref, t)
    qdd_ref = finite_difference(qd_ref, t)

    servo_cfg = spec["analysis"]["servo_model"]
    if bool(servo_cfg.get("enabled", True)):
        q_act = simulate_first_order_with_delay(
            q_ref, t,
            bandwidth_hz=np.array(servo_cfg["bandwidth_hz"], dtype=float),
            delay_s=np.array(servo_cfg["delay_s"], dtype=float),
        )
    else:
        q_act = q_ref.copy()

    x_ref = np.zeros(len(t), dtype=float)
    y_ref = np.zeros(len(t), dtype=float)
    yaw_ref = np.zeros(len(t), dtype=float)
    x_act = np.zeros(len(t), dtype=float)
    y_act = np.zeros(len(t), dtype=float)
    yaw_act = np.zeros(len(t), dtype=float)

    _, penalty = servo_penalty_weights(spec)
    effective, penalty = servo_penalty_weights(spec)
    x_cap = np.zeros(len(t), dtype=float)
    leak = np.zeros(len(t), dtype=float)
    burden = np.zeros(len(t), dtype=float)
    joint_usage = np.zeros(len(t), dtype=float)

    acc_limit = np.array(spec["analysis"]["joint_capability"]["acceleration_limit"], dtype=float)

    for k in range(len(t)):
        f_ref = robot.fk(q_ref[k])
        f_act = robot.fk(q_act[k])
        x_ref[k], y_ref[k], yaw_ref[k] = f_ref["x"], f_ref["y"], f_ref["psi"]
        x_act[k], y_act[k], yaw_act[k] = f_act["x"], f_act["y"], f_act["psi"]
        x_cap[k] = capability_x_constrained(robot, q_ref[k], penalty)
        leak[k] = leakage_proxy(robot, q_ref[k], qd_ref[k], effective)
        burden[k] = float(qd_ref[k].T @ np.diag(penalty) @ qd_ref[k])
        vel_usage = np.abs(qd_ref[k]) / np.maximum(robot.qd_limit, 1.0e-9)
        acc_usage = np.abs(qdd_ref[k]) / np.maximum(acc_limit, 1.0e-9)
        joint_usage[k] = float(max(np.max(vel_usage), np.max(acc_usage)))

    y_err = y_act - y_des
    yaw_err = np.array(wrap_to_pi(yaw_act - yaw_des), dtype=float)

    metrics = {
        "start_x": float(start_x),
        "stroke": float(task["goal_x_absolute"] - start_x),
        "q4_const": float(q4_const),
        "branch": 0.0 if branch == "down" else 1.0,
        "x_capability_min": float(np.min(x_cap)),
        "x_capability_mean": float(np.mean(x_cap)),
        "y_rms": float(math.sqrt(np.mean(y_err**2))),
        "y_peak": float(np.max(np.abs(y_err))),
        "yaw_rms": float(math.sqrt(np.mean(yaw_err**2))),
        "yaw_peak": float(np.max(np.abs(yaw_err))),
        "leakage_proxy": float(np.mean(leak)),
        "weak_joint_burden": float(np.mean(burden)),
        "joint_usage_peak": float(np.max(joint_usage)),
    }

    return Candidate(
        start_x=float(start_x),
        q4_const=float(q4_const),
        branch=branch,
        q_start=q_ref[0].copy(),
        q_ref=q_ref,
        q_act=q_act,
        x_des=x_des,
        y_des=y_des,
        yaw_des=yaw_des,
        x_ref=x_ref,
        y_ref=y_ref,
        yaw_ref=yaw_ref,
        x_act=x_act,
        y_act=y_act,
        yaw_act=yaw_act,
        qd_ref=qd_ref,
        qdd_ref=qdd_ref,
        x_capability=x_cap,
        leakage_proxy=leak,
        burden=burden,
        joint_usage=joint_usage,
        metrics=metrics,
    )


def search_candidates(robot: Planar4RScara, spec: dict[str, Any]) -> list[Candidate]:
    task = task_from_spec(spec)
    search = spec["analysis"]["posture_search"]
    offsets = [float(v) for v in search["start_x_offsets"]]
    q4s = np.linspace(float(search["q4_scan_min"]), float(search["q4_scan_max"]), int(search["n_q4_samples"]))
    branches = [str(b) for b in search["elbow_branches"]]

    candidates: list[Candidate] = []
    for dx in offsets:
        start_x = task["start_x_nominal"] + dx
        for branch in branches:
            for q4 in q4s:
                cand = evaluate_candidate(robot, spec, start_x=start_x, q4_const=float(q4), branch=branch)
                if cand is not None:
                    candidates.append(cand)
    return candidates


def candidate_metrics_table(candidates: list[Candidate]) -> tuple[list[str], np.ndarray]:
    cols = [
        "start_x", "stroke", "q4_const", "branch",
        "x_capability_min", "x_capability_mean",
        "y_rms", "y_peak", "yaw_rms", "yaw_peak",
        "leakage_proxy", "weak_joint_burden", "joint_usage_peak",
    ]
    data = np.zeros((len(candidates), len(cols)), dtype=float)
    for i, c in enumerate(candidates):
        for j, k in enumerate(cols):
            data[i, j] = c.metrics[k]
    return cols, data


def rank_candidates(candidates: list[Candidate], spec: dict[str, Any]) -> list[Candidate]:
    if not candidates:
        return []
    weights = spec["analysis"]["posture_search"]["score_weights"]
    benefit_cols = ["x_capability_min", "x_capability_mean"]
    cost_cols = ["y_rms", "y_peak", "yaw_rms", "leakage_proxy", "weak_joint_burden", "joint_usage_peak"]

    values = {k: np.array([c.metrics[k] for c in candidates], dtype=float) for k in set(benefit_cols + cost_cols)}
    normalized: dict[str, np.ndarray] = {}

    for k, v in values.items():
        vmin = float(np.min(v))
        vmax = float(np.max(v))
        if abs(vmax - vmin) < 1.0e-12:
            normalized[k] = np.ones_like(v) * 0.5
        else:
            n = (v - vmin) / (vmax - vmin)
            normalized[k] = n if k in benefit_cols else (1.0 - n)

    scores = np.zeros(len(candidates), dtype=float)
    for k in benefit_cols + cost_cols:
        if k in weights:
            scores += float(weights[k]) * normalized[k]

    for c, s in zip(candidates, scores):
        c.metrics["score"] = float(s)

    return sorted(candidates, key=lambda c: c.metrics["score"], reverse=True)


def save_candidates_csv(candidates: list[Candidate], csv_path: Path) -> None:
    import csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "rank", "score", "start_x", "stroke", "q4_const", "branch",
        "x_capability_min", "x_capability_mean",
        "y_rms", "y_peak", "yaw_rms", "yaw_peak",
        "leakage_proxy", "weak_joint_burden", "joint_usage_peak",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for idx, c in enumerate(candidates, start=1):
            row = [idx] + [c.metrics.get(k, "") if k != "branch" else c.branch for k in cols[1:]]
            w.writerow(row)


def baseline_candidate_from_q0(robot: Planar4RScara, spec: dict[str, Any]) -> Candidate | None:
    task = task_from_spec(spec)
    q0 = np.array(spec["analysis"]["q0"], dtype=float)
    start_x = task["start_x_nominal"]
    y_fixed = task["y_fixed"]
    yaw_fixed = task["yaw_fixed"]
    branch = branch_matches_q0(robot, q0, start_x, y_fixed, yaw_fixed)
    q4_const = float(q0[3])
    return evaluate_candidate(robot, spec, start_x=start_x, q4_const=q4_const, branch=branch)


def plot_candidate_overview(robot: Planar4RScara, candidate: Candidate, spec: dict[str, Any], out_path: Path) -> None:
    ensure_results_dir()
    task = task_from_spec(spec)
    t = np.linspace(0.0, task["duration"], task["samples"])
    y_err_mm = 1000.0 * (candidate.y_act - candidate.y_des)
    yaw_err_deg = np.rad2deg(np.array(wrap_to_pi(candidate.yaw_act - candidate.yaw_des), dtype=float))

    fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    ax = axs[0, 0]
    ax.plot(candidate.x_des, candidate.y_des, "k--", lw=2.0, label="Desired line")
    ax.plot(candidate.x_ref, candidate.y_ref, color="#2b6cb0", lw=2.0, label="Kinematic path")
    ax.plot(candidate.x_act, candidate.y_act, color="#c53030", lw=2.0, label="Servo-simulated path")
    ax.set_title("TCP path in world XY")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.axis("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    ax = axs[0, 1]
    ax.plot(t, y_err_mm, label="Y error [mm]", color="#c53030", lw=2.0)
    ax.plot(t, yaw_err_deg, label="Yaw error [deg]", color="#2f855a", lw=2.0)
    ax.axhline(0.0, color="k", lw=1.0, alpha=0.35)
    ax.set_title("Open-loop tracking leakage")
    ax.set_xlabel("Time [s]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    ax = axs[1, 0]
    ax.plot(t, candidate.x_capability, color="#805ad5", lw=2.0, label="Weighted constrained X capability")
    ax.plot(t, candidate.leakage_proxy, color="#dd6b20", lw=1.8, label="Leakage proxy")
    ax.set_title("Task-oriented capability vs leakage proxy")
    ax.set_xlabel("Time [s]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    ax = axs[1, 1]
    for j in range(4):
        ax.plot(t, np.rad2deg(candidate.qd_ref[:, j]), lw=1.8, label=f"q{j+1}dot ref")
    ax.set_title("Joint velocity commands")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("deg/s")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", ncol=2, fontsize=8)

    fig.suptitle(
        f"Single-candidate analysis | start_x={candidate.start_x:.6f} m | "
        f"q4_const={candidate.q4_const:.4f} rad | branch={candidate.branch}",
        fontsize=14,
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_search_summary(robot: Planar4RScara, ranked: list[Candidate], baseline: Candidate | None, spec: dict[str, Any], out_path: Path) -> None:
    ensure_results_dir()
    if not ranked:
        return

    top_k = int(spec["analysis"]["posture_search"]["keep_top_k"])
    top = ranked[:top_k]

    fig, axs = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)

    ax = axs[0, 0]
    q4 = np.array([c.q4_const for c in ranked], dtype=float)
    yrms = 1000.0 * np.array([c.metrics["y_rms"] for c in ranked], dtype=float)
    xcap = np.array([c.metrics["x_capability_mean"] for c in ranked], dtype=float)
    colors = np.array([c.start_x for c in ranked], dtype=float)
    sc = ax.scatter(xcap, yrms, c=colors, cmap="viridis", s=40, alpha=0.85)
    if baseline is not None:
        ax.scatter([baseline.metrics["x_capability_mean"]], [1000.0 * baseline.metrics["y_rms"]],
                   marker="X", s=150, color="red", label="baseline q0")
        ax.legend(loc="best")
    ax.set_title("Mean X capability vs cross-track RMS")
    ax.set_xlabel("Mean weighted X capability")
    ax.set_ylabel("Y RMS error [mm]")
    ax.grid(True, alpha=0.25)
    fig.colorbar(sc, ax=ax, label="start_x [m]")

    ax = axs[0, 1]
    for branch, marker in [("down", "o"), ("up", "^")]:
        mask = [c.branch == branch for c in ranked]
        ax.scatter(q4[mask], yrms[mask], s=35, alpha=0.8, marker=marker, label=branch)
    ax.set_title("q4 family vs cross-track RMS")
    ax.set_xlabel("Constant q4 [rad]")
    ax.set_ylabel("Y RMS error [mm]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    ax = axs[1, 0]
    # Desired line + top candidate paths
    c0 = top[0]
    ax.plot(c0.x_des, c0.y_des, "k--", lw=2.0, label="Desired line")
    palette = ["#2b6cb0", "#2f855a", "#805ad5", "#dd6b20", "#d53f8c", "#718096"]
    for idx, c in enumerate(top):
        ax.plot(c.x_act, c.y_act, lw=2.0, color=palette[idx % len(palette)],
                label=f"rank {idx+1}: dx={c.start_x - task_from_spec(spec)['start_x_nominal']:+.3f}, q4={c.q4_const:+.2f}")
    if baseline is not None:
        ax.plot(baseline.x_act, baseline.y_act, color="red", lw=2.0, alpha=0.7, label="baseline q0")
    ax.set_title("Top actual paths")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.axis("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    ax = axs[1, 1]
    labels = [f"{i+1}" for i in range(len(top))]
    vals = [1000.0 * c.metrics["y_rms"] for c in top]
    ax.bar(labels, vals, color="#2b6cb0", alpha=0.8)
    ax.set_title("Top candidates: Y RMS error")
    ax.set_xlabel("Candidate rank")
    ax.set_ylabel("Y RMS [mm]")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Servo-aware posture search summary", fontsize=15)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_recommendation_text(ranked: list[Candidate], baseline: Candidate | None, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        if not ranked:
            f.write("No feasible candidates found.\n")
            return
        best = ranked[0]
        f.write("Recommended start posture for open-loop straightness\n")
        f.write("===================================================\n\n")
        f.write(f"rank-1 score      : {best.metrics['score']:.6f}\n")
        f.write(f"start_x           : {best.start_x:.9f} m\n")
        f.write(f"q4_const          : {best.q4_const:.9f} rad\n")
        f.write(f"branch            : {best.branch}\n")
        f.write(f"q_start           : {np.array2string(best.q_start, precision=8, separator=', ')}\n")
        f.write(f"y_rms             : {best.metrics['y_rms']*1000.0:.6f} mm\n")
        f.write(f"y_peak            : {best.metrics['y_peak']*1000.0:.6f} mm\n")
        f.write(f"yaw_rms           : {np.rad2deg(best.metrics['yaw_rms']):.6f} deg\n")
        f.write(f"x_capability_mean : {best.metrics['x_capability_mean']:.6f}\n")
        f.write("\n")
        if baseline is not None:
            f.write("Baseline q0 comparison\n")
            f.write("----------------------\n")
            f.write(f"baseline q_start   : {np.array2string(baseline.q_start, precision=8, separator=', ')}\n")
            f.write(f"baseline y_rms     : {baseline.metrics['y_rms']*1000.0:.6f} mm\n")
            f.write(f"baseline y_peak    : {baseline.metrics['y_peak']*1000.0:.6f} mm\n")
            f.write(f"baseline yaw_rms   : {np.rad2deg(baseline.metrics['yaw_rms']):.6f} deg\n")
            if baseline.metrics["y_rms"] > 0:
                improv = 100.0 * (1.0 - best.metrics["y_rms"] / baseline.metrics["y_rms"])
                f.write(f"y_rms improvement  : {improv:.2f} %\n")


def animate_candidate(robot: Planar4RScara, candidate: Candidate, spec: dict[str, Any], out_path: Path | None = None) -> None:
    plotting = spec["analysis"]["plotting"]
    pad = float(plotting.get("workspace_padding", 0.1))
    interval_ms = int(plotting.get("animation_interval_ms", 40))
    trail_enabled = bool(plotting.get("ellipse_trail_enabled", True))
    trail_stride = int(plotting.get("ellipse_trail_stride", 8))
    trail_alpha = float(plotting.get("ellipse_trail_alpha", 0.15))
    trail_lw = float(plotting.get("ellipse_trail_linewidth", 1.0))

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_title("Servo-aware open-loop straightness animation")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)

    xmin = min(np.min(candidate.x_des), np.min(candidate.x_act), np.min(candidate.x_ref)) - pad
    xmax = max(np.max(candidate.x_des), np.max(candidate.x_act), np.max(candidate.x_ref)) + pad
    ymin = min(np.min(candidate.y_des), np.min(candidate.y_act), np.min(candidate.y_ref)) - pad
    ymax = max(np.max(candidate.y_des), np.max(candidate.y_act), np.max(candidate.y_ref)) + pad
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.plot(candidate.x_des, candidate.y_des, "k--", lw=2.0, label="Desired line")
    ref_line, = ax.plot([], [], color="#2b6cb0", lw=2.0, label="Kinematic TCP")
    act_line, = ax.plot([], [], color="#c53030", lw=2.0, label="Servo-simulated TCP")
    robot_line, = ax.plot([], [], "ko-", lw=1.0)

    vel_ell = Ellipse((0, 0), width=0.0, height=0.0, angle=0.0,
                      fill=False, edgecolor="#805ad5", lw=2.0, label="Velocity ellipse")
    ax.add_patch(vel_ell)

    trail_artists: list[Ellipse] = []

    def ellipse_from_jac(q: np.ndarray) -> tuple[float, float, float]:
        Jp = robot.jacobian_task(q)[0:2, :]
        A = Jp @ Jp.T
        eigvals, eigvecs = np.linalg.eigh(A)
        eigvals = np.clip(eigvals, 1.0e-12, None)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        axes = np.sqrt(eigvals) * 0.08
        angle = math.degrees(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
        return float(axes[0]), float(axes[1]), float(angle)

    def update(k: int):
        f = robot.fk(candidate.q_act[k])
        pts = f["points"]

        ref_line.set_data(candidate.x_ref[:k+1], candidate.y_ref[:k+1])
        act_line.set_data(candidate.x_act[:k+1], candidate.y_act[:k+1])
        robot_line.set_data(pts[:, 0], pts[:, 1])

        a1, a2, ang = ellipse_from_jac(candidate.q_ref[k])
        vel_ell.center = (candidate.x_ref[k], candidate.y_ref[k])
        vel_ell.width = 2.0 * a1
        vel_ell.height = 2.0 * a2
        vel_ell.angle = ang

        if trail_enabled and (k % max(trail_stride, 1) == 0):
            tr = Ellipse((candidate.x_ref[k], candidate.y_ref[k]),
                         width=2.0 * a1, height=2.0 * a2, angle=ang,
                         fill=False, edgecolor="#805ad5", lw=trail_lw, alpha=trail_alpha)
            ax.add_patch(tr)
            trail_artists.append(tr)

        return [ref_line, act_line, robot_line, vel_ell, *trail_artists]

    ax.legend(loc="best")
    ani = FuncAnimation(fig, update, frames=len(candidate.x_ref), interval=interval_ms, blit=False, repeat=True)

    if out_path is not None and bool(plotting.get("save_animation_gif", False)):
        ani.save(out_path, writer=PillowWriter(fps=max(1, int(round(1000.0 / max(interval_ms, 1))))))

    plt.show()


def summarize_task(robot: Planar4RScara, spec: dict[str, Any]) -> dict[str, float]:
    task = task_from_spec(spec)
    q0 = np.array(spec["analysis"]["q0"], dtype=float)
    fk0 = robot.fk(q0)
    return {
        "baseline_x_from_q0": fk0["x"],
        "baseline_y_from_q0": fk0["y"],
        "baseline_yaw_from_q0": fk0["psi"],
        "task_start_x_nominal": task["start_x_nominal"],
        "task_goal_x_absolute": task["goal_x_absolute"],
        "task_y_fixed": task["y_fixed"],
        "task_yaw_fixed": task["yaw_fixed"],
    }
