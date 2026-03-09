# Servo-aware posture selection for open-loop straightness

This project keeps the robot geometry and mass properties from `config/robot_spec.yaml`, but shifts the analysis from generic manipulability toward a task-aware question:

- The TCP must move along world X.
- The TCP Y position stays fixed.
- The TCP yaw stays fixed.
- Joint servo dynamics are unequal.
- The controller is open-loop at the robot level: only joint position commands are sent.

The code searches posture families that satisfy the same world-frame straight-line task and ranks them by:
- cross-track error after a simple joint-servo simulation,
- weighted constrained X capability,
- leakage proxy from joint mismatch,
- weak-joint burden.

## Files

- `run_posture_search.py` - scan start X offsets and constant-q4 posture families, save CSV and summary plots.
- `run_single_analysis.py` - analyze the baseline `analysis.q0` and show the trail animation.
- `scara_straightness.py` - planar 4R model, candidate generation, metrics, plotting.
- `config/robot_spec.yaml` - robot spec (same geometry) + world-task/search/servo settings.

## Usage

```bash
python run_posture_search.py
python run_single_analysis.py
```
