# X1 MuJoCo Tabletop Simulator (`apps/sim_mujoco`)

Offline MuJoCo tabletop simulator, KSystem pure-planning trajectory bridge, and read-only Three.js web replay viewer built strictly on `x1_core` (`x1_core.profile`, `x1_core.services`, `x1_core.kinematics`, `x1_core.backend.observation`, `x1_core.backend.rpc`) with zero imports from `methods/*` or `integration/*`.

## Data & Asset Layout

All build artifacts (`scene.xml`, simplified `.stl` meshes, `plan`, `alignment.json`), recorded runs (`runs/`), and reports (`reports/`) resolve through `ServiceConfig.sim_mujoco_data_dir` (`data/sim_mujoco/`, gitignored). URDF and Three.js assets resolve via `ServiceConfig.ksystem_host_source` (`third_party/ksystem-host`).

## Commands

```bash
# Start read-only replay web server (default port 8789 from configs/services.json)
python -B -m apps.sim_mujoco.web_server

# Run camera alignment + KSystem offline IK verification
python -B -m apps.sim_mujoco.verify_alignment

# Run red-on-blue stacking regression
python -B -m apps.sim_mujoco.run check
```
