# X1 Real-Robot Manipulation & Policy Evaluation Stack

Unified protocol, zero-install SSH/WebSocket transport, hardware profile system, forward kinematics, tabletop MuJoCo simulation, and manipulation policy adapters for Knowin X1 bimanual robots (`HB200s V3` and `HB100s V2`).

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
│   ├── control_hub/                 # Loopback WebUI, /monitor multiplexer & WebM recorder (8787)
│   ├── sim_mujoco/                  # Tabletop MuJoCo simulator, KSystem planner & replay UI (8789)
│   └── policy_eval/                 # Policy evaluation archive & byte-range video server (18797)
├── methods/
│   ├── riemann/                     # Riemann-RUA-27B official HarnessEpisode adapter
│   ├── nativerua/                   # NativeRUA-9B-RoboDojo bimanual runtime adapter
│   ├── roboapi/                     # RoboAPI dual-arm & single-arm client adapters (18766)
│   ├── ora/                         # Ora-BF16 9B SGLang WebSocket MsgPack v6 bridge (8770)
│   └── pear/                        # PEAR VLM perception-action CLI
├── scripts/
│   └── x1ctl.py                     # Read-only diagnostics for profiles, ports, SSH & H20 tunnels
├── tests/
│   ├── core/                        # Protocol, profile, kinematics, remote, backend & trajectory tests
│   ├── apps/                        # Control Hub, MuJoCo sim & Policy Eval tests
│   └── methods/                     # Riemann, NativeRUA, RoboAPI, Ora & PEAR tests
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

## Environment & Diagnostics

```bash
# Install editable package into .venv
uv pip install --offline --python .venv/bin/python -e . --no-deps

# Check configured robot profiles, local services, SSH sockets, and H20 tunnels
.venv/bin/python -B scripts/x1ctl.py status

# Run the full offline test suite (zero physical robot connections)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -v
```

### Switching Robot Profiles

Pass `--robot <profile_id>` to any CLI or export `X1_ROBOT`:

- **`x1_311_v3`**: Prototype 3 (`robot-311-hq`, `HB200s_v3_26w42_3d`)
- **`x1_106_v2`**: Prototype 2 (`robot-106-hq`, `HB100s_v1_26w32_2d`)

Environment overrides (`X1_CONFIG_DIR`, `X1_SSH_HOST`, `X1_SSH_SOCKET`, `X1_H20_HOST`, `X1_THIRD_PARTY_DIR`, `X1_DATA_DIR`, `ORA_SOURCE`, `RIEMANN_SOURCE`, `NATIVERUA_SOURCE`, `KSYSTEM_HOST_SOURCE`) allow non-standard paths without modifying code.

---

## Quickstart Commands

### Applications

```bash
# 1. Control Hub WebUI & /monitor camera/state multiplexer (http://127.0.0.1:8787)
.venv/bin/python -B -m apps.control_hub.server --robot x1_311_v3

# 2. MuJoCo Tabletop Simulation Replay Viewer (http://127.0.0.1:8789)
.venv/bin/python -B -m apps.sim_mujoco.web_server

# 3. Policy Evaluation Video Archive (http://127.0.0.1:18797)
node apps/policy_eval/server.mjs
```

### Manipulation Methods

```bash
# Riemann-RUA 27B (preview by default; pass --live to execute)
.venv/bin/python -B -m methods.riemann.console
.venv/bin/python -B -m methods.riemann.run_task --robot x1_311_v3 --check-link

# NativeRUA 9B (read-only by default; pass --live to execute)
bash methods/nativerua/tunnel.sh
.venv/bin/python -B -m methods.nativerua.x1_backend --robot x1_311_v3 "Describe the tabletop."

# RoboAPI Client Server (HTTP 423 motion-locked by default; http://127.0.0.1:18766)
.venv/bin/python -B -m methods.roboapi.server --robot x1_106_v2

# Ora-BF16 9B Bridge & Playground (preview by default; http://127.0.0.1:8770)
.venv/bin/python -B -m methods.ora.playground_view
.venv/bin/python -B -m methods.ora.bridge --robot x1_106_v2 --task "Pick up the blue cup."

# PEAR CLI (dry-run preview by default; pass --execute to dispatch)
.venv/bin/python -B -m methods.pear.cli --robot x1_106_v2 status
```

---

## Adding a New Method on `x1_core`

Create `methods/<new_method>/` importing only from `x1_core`:

1. Load hardware & service settings via `load_profile(args.robot)` and `load_services_config()`.
2. For single-step or RGB-D tabletop policies, instantiate `X1RobotBackend(profile, live=args.live)` from `x1_core.backend` (provides calibrated `CameraModel` projection, `to_world` depth/plane/stereo lookup, `goto`/`gripper` dry-run previews, and isolated `DirectControlPair` live channels).
3. For 30 Hz dual-arm streaming policies, build `DualFollowXquatTrajectoryReq` packets via `FrameMapper`, `GripperMapper`, and `x1_core.trajectory.DualTrajectoryPlanner` over `SSHControlChannels`.
4. Keep motion disabled by default and add offline tests under `tests/methods/test_<new_method>.py`.

---

## Hardware & Deployment References

- [X1 / HB200 Hardware Connection & KSystem Operations Guide](docs/X1-HB200-operations.md)
- [RoboAPI × KSystem Development Notes](docs/RoboAPI-KSystem-development.md)
- [PEAR × KSystem Deployment Notes](docs/PEAR-KSystem-deployment.md)
- [PEAR × H20 Setup](docs/PEAR-H20-X1.md)
