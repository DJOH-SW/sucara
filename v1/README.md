# SCARA Single-Hand Project (VS Code / Windows)

## Run order
1. Open this folder in VS Code.
2. Select your Python/Conda interpreter.
3. Run `generate_urdf.py`.
4. Run `run_full_analysis.py`.
5. Optional: run `run_mujoco_viewer.py`.

## Main editable file
- `config/robot_spec.yaml`

## Outputs
- `urdf/scara_singlehand.urdf`
- `results/trajectory.csv`
- `results/summary_plots.png`
- `results/start_pose_heatmap_q1_q2.png`
- Optional: `results/motion_animation.gif`
