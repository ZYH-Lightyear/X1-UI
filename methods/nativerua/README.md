# NativeRUA-9B-RoboDojo Adapter (`methods/nativerua`)

Bimanual X1 adapter for the upstream Native-RUA Tianji Robot runtime (`BimanualHostRuntime`, `CommandGate`, `QwenVLLMClient`, `run_episode`) built strictly on `x1_core.backend` and `x1_core.services` with zero cross-method imports.

## Coordinate & Safety Conventions

- **Read-only by default**: `X1Backend(live=False)` previews commands and rejects live dispatch unless `--live` is passed explicitly.
- **Unified `base_link` frame**: `capture_raw()` expresses all cameras (`T_base_cam = inv(WORLD_FROM_BASE) @ cam.world_T_camera`), TCP poses, and action targets in X1 `base_link` (+X forward, +Y left, +Z up).
- **Upstream source resolution**: loads `third_party/native-rua/src` (or `$NATIVERUA_SOURCE`) via `x1_core.services.activate_third_party_source()`.

## Usage

```bash
# Start SSH tunnel to H20 vLLM (port 18381 from configs/services.json)
bash methods/nativerua/tunnel.sh

# Read-only observation & episode check
.venv/bin/python -B -m methods.nativerua.x1_backend --robot x1_311_v3 "Inspect the three camera views and describe the tabletop. Do not move."
```
