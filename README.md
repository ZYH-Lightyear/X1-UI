# X1 Real-Robot Manipulation & Policy Evaluation Stack

Unified protocol, zero-install SSH/WebSocket transport, hardware profile system, forward kinematics, depth/3D perception tools, tabletop MuJoCo simulation, and manipulation policy adapters for Knowin X1 bimanual robots (`HB200s V3` and `HB100s V2`).

## Repository Layout

```text
x1/
├── configs/
│   ├── services.json                # Centralized local ports, H20 endpoints & path resolvers
│   ├── robots/                      # Hardware profiles (x1_311_v3.json, x1_106_v2.json)
│   ├── models/                      # 21-DOF kinematic chain definitions
│   ├── calibrations/                # Camera/depth & frame calibration parameters
│   └── schemas/                     # KSystem Manipulation v1 JSON Schema
├── src/x1_core/
│   ├── profile.py                   # Typed RobotProfile validation & loaders
│   ├── services.py                  # ServiceConfig, URLs & controlled third_party loader
│   ├── protocol/                    # Pure-stdlib MessagePack/WebSocket wire & receipt domain
│   ├── remote/                      # Zero-install SSH worker bundler, direct channels & RGB-D
│   ├── kinematics/                  # SE(3) transforms, Rot6D, FK, cameras, grippers & requests
│   ├── backend/                     # Shared X1RobotBackend, MonitorClient, letterbox & RPC
│   └── trajectory/                  # Dual-arm trajectory lookahead & planner helpers
├── apps/
│   ├── control_hub/                 # X1 Control WebUI, /monitor multiplexer & WebM recorder (8787)
│   ├── sim_mujoco/                  # Tabletop MuJoCo simulator, KSystem planner & replay UI (8789)
│   └── policy_eval/                 # Policy evaluation archive & byte-range video server (18797)
├── methods/
│   ├── pear/                        # Astra (gpt-6-astra) / PEAR VLM direct perception-action CLI
│   ├── roboapi/                     # RoboAPI dual-arm & single-arm client adapters (18766)
│   ├── riemann/                     # Riemann-RUA-27B official HarnessEpisode adapter
│   ├── nativerua/                   # NativeRUA-9B-RoboDojo bimanual runtime adapter
│   └── ora/                         # Ora-BF16 9B SGLang WebSocket MsgPack v6 bridge (8770)
├── scripts/
│   └── x1ctl.py                     # Read-only diagnostics for profiles, ports, SSH & H20 tunnels
├── tests/
│   ├── core/                        # Protocol, profile, kinematics, remote, backend & trajectory tests
│   ├── apps/                        # Control Hub, MuJoCo sim & Policy Eval tests
│   └── methods/                     # PEAR/Astra, RoboAPI, Riemann, NativeRUA & Ora tests
├── docs/                            # Deployment notes & HB200 operations guide
├── third_party/                     # Gitignored upstream checkouts (ksystem-host, ora, riemann-rua, native-rua)
└── data/                            # Gitignored runtime outputs, recordings & MuJoCo build/runs
```

### Architectural Boundaries

1. **Zero Hardcoding**: Robot IPs, SSH ControlMaster sockets, KSystem token paths, `machine_id`, model digests, camera extrinsics, and gripper mappings live exclusively in `configs/robots/*.json` (`RobotProfile`). Service ports and H20 remote workspaces live in `configs/services.json` (`ServiceConfig`).
2. **Strict Package Layering**:
   - `x1_core` never imports `apps/*` or `methods/*`.
   - `apps/*` never imports `methods/*`.
   - `methods/*` never imports another `methods/*` package.
   - External checkouts under `third_party/` are resolved exclusively through `x1_core.services.activate_third_party_source()`.
3. **Motion Disabled by Default**: All apps and method adapters default to read-only observation or request preview (`live=False`, `allow_motion=False` -> HTTP `423`, or `--execute` required). Live motion reserves an isolated `stop` WebSocket channel before opening the `action` channel.

---

## Colleague Onboarding (`git clone` -> Running in 2 Minutes)

`x1_core`, `X1 Control` (`apps/control_hub`), Astra/PEAR (`methods/pear`), RoboAPI (`methods/roboapi`), Policy Eval UI (`apps/policy_eval`), and `scripts/x1ctl.py` work **100% out-of-the-box** on a fresh `git clone` with zero external binary downloads.

```bash
# 1. Create a Python 3.11+ virtual environment and install core + test dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Verify your setup (passes out-of-the-box on a fresh clone; never touches physical robots)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -v

# 3. Check robot profiles, local service ports, SSH sockets, and H20 tunnels
.venv/bin/python -B scripts/x1ctl.py status
```

### Connecting to Physical X1 Robots (SSH `ControlMaster`)

No files are ever installed onto the robot's filesystem (`x1_core.remote` streams pure-stdlib workers in memory over SSH and reads the Manipulation auth token directly into memory). Open an authenticated SSH `ControlMaster` socket once per session:

```bash
# Prototype 3 — x1_311_v3 (robot-311-hq, HB200s V3)
ssh -MNf -o ControlMaster=yes -o ControlPersist=8h -S /private/tmp/x1-311.sock root@192.168.80.99

# Prototype 2 — x1_106_v2 (robot-106-hq, HB100s V2)
ssh -MNf -o ControlMaster=yes -o ControlPersist=8h -S /private/tmp/x1-roboapi.sock root@192.168.88.30
```

Pass `--robot x1_311_v3` or `--robot x1_106_v2` to any CLI (or export `X1_ROBOT=x1_311_v3`). Non-default network/checkout paths can be overridden via `X1_SSH_HOST`, `X1_SSH_SOCKET`, `X1_CONFIG_DIR`, `X1_H20_HOST`, `X1_THIRD_PARTY_DIR`, and `X1_DATA_DIR`.

### Optional `third_party/` Checkouts (Only for Ora / Riemann / NativeRUA / KSystem Host)

If working on upstream policy harnesses, place or symlink their repositories under gitignored `third_party/` (or set `ORA_SOURCE`, `RIEMANN_SOURCE`, `NATIVERUA_SOURCE`, `KSYSTEM_HOST_SOURCE`):

- `third_party/ora` — upstream Amazon-FAR Ora checkout
- `third_party/riemann-rua` — upstream Riemann-RUA checkout
- `third_party/native-rua` — upstream NativeRUA checkout
- `third_party/ksystem-host` — official KSystem Host web console (`npm run dev -- --host 127.0.0.1 --port 28888`)

---

## Astra Direct Control & `X1 Control` WebUI

The repository supports **three self-contained workflows** for operating X1 with **Astra** or human teleop:

### 1. `X1 Control` Browser Console (`apps/control_hub`, Port `8787`)

Loopback web UI designed for both human operators and browser-capable agents (such as Astra / Skydive operating the screen directly). Startup and `/preview` use local static assets only (`static/model.bin`, `model.js`, `preview/*` — zero `npm` build required).

```bash
.venv/bin/python -B -m apps.control_hub.server --robot x1_311_v3
# Open http://127.0.0.1:8787/
```

- **Connect X1**: Reserves an isolated `stop` WebSocket first, opens `action` and read-only `state` WebSockets directly to KSystem Manipulation (`8990`), and launches fault-isolated `camera_gst` SSH streams on the head and `handcam` boards.
- **World / Local Jogging & Grippers**: Single-click discrete Cartesian steps (`1–100 mm`, `1°/5°/15°` in `base_link` World or tool-local EE frame using KSystem `arm_only` IK) and binary jaw open/close.
- **Shared `/monitor` Multiplexer & UI Recording**: Exposes `GET http://127.0.0.1:8787/monitor` so local Python tools and policy runners read live wrist RGB + joint feedback without opening duplicate sessions, plus chunked browser WebM recording (`~/Movies/X1 Control/`).

### 2. Programmatic Python API (`X1RobotBackend` in `x1_core.backend`)

Direct Python perception-and-control backend pairing `X1 Control` `/monitor` wrist RGB & telemetry with synchronized onboard head RGB-D (`live=False` previews packets safely; `live=True` opens an isolated `DirectControlPair`):

```python
from x1_core.backend import X1RobotBackend

# Read-only / dry-run preview by default; pass live=True to dispatch to KSystem
with X1RobotBackend("x1_311_v3", live=False) as robot:
    print(robot.state())                             # Left/right grasp TCP xyz (m) & angles (deg)
    grid_img = robot.look("head", grid=True, zoom=2) # Annotated PIL image with pixel grid
    spot = robot.to_world("head", (220, 140))        # 3D point (m) from registered head depth
    region = robot.find("head", at=(220, 140))[0]    # Flood-filled contiguous RGB mask
    surface = robot.measure(region)                  # 3D surface center of region
    preview = robot.goto("left", spot.xyz, pitch=90, yaw=180, roll=0, dry_run=True)
```

### 3. Autonomous `gpt-6-astra` VLM API Loop (`methods/pear`)

Closed-loop VLM perception-and-action CLI supporting **both Prototype 3 (`x1_311_v3`, via `camera_gst` head RGB-D) and Prototype 2 (`x1_106_v2`, via KSystem App `8989`)**:

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-6-astra"

# Read-only controller health check
.venv/bin/python -B -m methods.pear.cli --robot x1_311_v3 status

# Capture synchronized head + dual-wrist RGB-D observation bundle (no motion)
.venv/bin/python -B -m methods.pear.cli --robot x1_311_v3 capture --out /tmp/x1_obs_001

# Preview one Astra proposal & KSystem plan without sending motion
.venv/bin/python -B -m methods.pear.cli --robot x1_311_v3 run \
  --provider openai --task "Upright the water bottle." --out /tmp/x1_astra_preview

# Execute closed-loop motion (touch /tmp/x1_astra_run/STOP at any time to halt cleanly)
.venv/bin/python -B -m methods.pear.cli --robot x1_311_v3 run \
  --provider openai --task "Upright the water bottle." --out /tmp/x1_astra_run --execute
```

---

## Depth & 3D Geometry Tools

All depth capture, calibration scaling, and 3D back-projection utilities live in `x1_core` and `methods/pear`:

1. **Zero-Install SSH Head RGB-D Capture (`x1_core.remote.ssh.capture_head_rgbd`)**:
   Subscribes to `camera_gst` (`NV12_FULL` + `DEPTH_MAP`) in memory on the head controller, enforces 15-frame warmup and exact `pair_timestamp_ns` synchronization, and returns JPEG RGB + `uint16` millimetre depth + intrinsics `(fx, fy, cx, cy)`:
   ```python
   from x1_core.profile import load_profile
   from x1_core.remote.ssh import capture_head_rgbd

   cap = capture_head_rgbd(load_profile("x1_311_v3"))
   rgb = cap.decode_rgb()  # PIL.Image (1280x720)
   print(cap.depth_mm.shape, cap.intrinsics, cap.pair_timestamp_ns)
   ```
2. **3D Back-Projection, Plane Intersection & Stereo Triangulation (`X1RobotBackend.to_world`)**:
   - `robot.to_world("head", (u, v))` — registered head depth back-projection through 21-DOF torso + neck yaw/pitch forward kinematics (`project_resized_head_depth_pixel`).
   - `robot.to_world("head", (u, v), z=0.76)` — ray intersection with horizontal plane `Z = z` (`locate`).
   - `robot.to_world("head", (u1, v1), pair=("left_wrist", (u2, v2)))` — two-view stereo ray midpoint + skew gap in millimetres.
3. **Offline Capture Pixel-to-3D CLI (`methods.pear.pixel_to_3d`)**:
   Back-projects any pixel `(u, v)` from a saved `capture` directory (`head/`, `left/`, or `right/`) to camera optical coordinates or `base_link` coordinates (rejecting invalid/zero depths without interpolation):
   ```bash
   .venv/bin/python -B -m methods.pear.pixel_to_3d /tmp/x1_obs_001/head 320 176 --base
   ```
4. **Core Camera Primitives (`x1_core.kinematics.cameras`)**:
   - `scale_intrinsics_pixel_center`: pixel-center-preserving intrinsics scaling `(cx + 0.5) * s - 0.5`.
   - `letterbox_image` & `RegisteredHeadDepth`: `640x480` letterbox affine `K` update and padding-aware optical-axis depth unmapping.
   - `pixel_to_3d`: strict finite metric depth back-projection.

---

## Other Applications & Policy Adapters

```bash
# MuJoCo Tabletop Simulation Replay Viewer (http://127.0.0.1:8789)
.venv/bin/python -B -m apps.sim_mujoco.web_server

# Policy Evaluation Video Archive (http://127.0.0.1:18797)
node apps/policy_eval/server.mjs

# RoboAPI Client Server (HTTP 423 motion-locked by default; http://127.0.0.1:18766)
.venv/bin/python -B -m methods.roboapi.server --robot x1_106_v2

# Riemann-RUA 27B (preview by default; pass --live to execute)
.venv/bin/python -B -m methods.riemann.console
.venv/bin/python -B -m methods.riemann.run_task --robot x1_311_v3 --check-link

# NativeRUA 9B (read-only by default; pass --live to execute)
bash methods/nativerua/tunnel.sh
.venv/bin/python -B -m methods.nativerua.x1_backend --robot x1_311_v3 "Describe the tabletop."

# Ora-BF16 9B Bridge & Playground (preview by default; http://127.0.0.1:8770)
.venv/bin/python -B -m methods.ora.playground_view
.venv/bin/python -B -m methods.ora.bridge --robot x1_106_v2 --task "Pick up the blue cup."
```

---

## Adding a New Method on `x1_core`

Create `methods/<new_method>/` importing only from `x1_core`:

1. Load hardware & service settings via `load_profile(args.robot)` and `load_services_config()`.
2. For single-step or RGB-D tabletop policies, instantiate `X1RobotBackend(profile, live=args.live)` from `x1_core.backend`.
3. For 30 Hz dual-arm streaming policies, build `DualFollowXquatTrajectoryReq` packets via `FrameMapper`, `GripperMapper`, and `x1_core.trajectory.DualTrajectoryPlanner` over `SSHControlChannels`.
4. Keep motion disabled by default and add offline tests under `tests/methods/test_<new_method>.py` (skipping optional `third_party/` imports cleanly when absent).

---

## Hardware & Deployment References

- [X1 / HB200 Hardware Connection & KSystem Operations Guide](docs/X1-HB200-operations.md)
- [RoboAPI × KSystem Development Notes](docs/RoboAPI-KSystem-development.md)
- [PEAR × KSystem Deployment Notes](docs/PEAR-KSystem-deployment.md)
- [PEAR × H20 Setup](docs/PEAR-H20-X1.md)
