# X1 Control Hub (`apps/control_hub`)

Loopback web console, shared `/monitor` camera/joint multiplexer, discrete Cartesian step teleop, and local WebM recorder built on `x1_core`.

## Quick Start

```bash
.venv/bin/python -B -m apps.control_hub.server --robot x1_311_v3
```

Default port (`8787`) and loopback host (`127.0.0.1`) come from `configs/services.json` (`x1_core.services.load_services_config()`). Robot hardware parameters (SSH target/socket, KSystem Manipulation token path, model digest, camera pairs, and gripper knots) come from `configs/robots/<profile_id>.json` (`x1_core.profile.load_profile()`).

## HTTP Endpoints

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/`, `/<asset>` | Loopback UI (`static/index.html`, `app.js`, `model.js`, `video.js`, `style.css`) |
| `GET` | `/preview` | Offline fixture sample + CSRF `X-Key` token (no robot connection) |
| `GET` | `/monitor` | Read-only shared RGB frames + joint/EE telemetry for local consumers (`x1_core.backend.MonitorClient`) |
| `GET` | `/cameras` | Authenticated session camera frame poll (`head` + `hands` boards) |
| `GET` | `/state` | Authenticated session joint/arm readiness snapshot |
| `POST` | `/connect` | Reserve `stop` WebSocket, open `action` & `state` WebSockets, start camera feeds |
| `POST` | `/disconnect` | Close session channels without folding or releasing motor ownership |
| `POST` | `/step` | Single discrete world/local Cartesian or binary jaw step (`arm_only` IK) |
| `POST` | `/stop` | Immediate emergency `cancel` over the isolated `stop` WebSocket |
| `POST` | `/record/start` | Create `0600` `.partial.webm` recording file |
| `POST` | `/record/write` | Idempotent offset-checked WebM chunk append & final `ffmpeg` stream remux |
