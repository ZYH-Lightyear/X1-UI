# Riemann-RUA 27B Adapter (`methods/riemann`)

Official `HarnessEpisode` / `RoboDojoSession` adapter for X1 built on `x1_core.backend` (`X1RobotBackend`, `MonitorClient`, `observe_with_head_rgbd`, `export_letterbox_observation`, `dispatch_step_rpc`) and `x1_core.services` (`ServiceConfig`).

## Safety & Configuration

- **Preview by default**: `run_task.py` previews the first motion command without executing unless `--live` is explicitly passed.
- **Dynamic robot profile**: `--robot` selects any `configs/robots/<id>.json` profile (or `$X1_ROBOT`), dynamically populating `camera_calibration` (`X1 <machine_id> RGB-D`), `table_z_m`, kinematics, and `0.145 m` (`-GRASP_REACH`) virtual flange compensation.
- **Centralized services**: Control Hub URL (`8787`), Riemann dashboard port (`8788`), H20 host, remote workspace, and vLLM port (`18380`) come from `configs/services.json`.

## Usage

```bash
# Start read-only local episode viewer (port 8788)
.venv/bin/python -B -m methods.riemann.console

# Offline snapshot preview (no physical robot connection)
.venv/bin/python -B -m methods.riemann.run_task --robot x1_311_v3 --snapshot <snapshot_dir> "Stack the red block on top of the blue block."

# Read-only KSystem + H20 round-trip check
.venv/bin/python -B -m methods.riemann.run_task --robot x1_311_v3 --check-link
```
