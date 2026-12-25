"""Unified read-only X1 workstation diagnostic CLI (`x1ctl`).

Inspects configured robot profiles, local service listener ports, robot SSH
ControlMaster sockets, H20 forwarded tunnel ports, and third-party/data paths.
Never sends robot commands or mutates remote state.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import socket
import subprocess
import sys
from typing import Any

from x1_core.profile import RobotProfile, load_profile, resolve_configs_root
from x1_core.services import ServiceConfig, load_services_config


def check_tcp_port(
    host: str,
    port: int,
    *,
    timeout_s: float = 0.25,
) -> bool:
    """Return True iff a TCP listener accepts a loopback connection within ``timeout_s``."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def discover_profiles(configs_root: Path | None = None) -> list[RobotProfile]:
    """Load all valid ``RobotProfile`` JSON definitions under ``configs/robots/``."""
    root = configs_root if configs_root is not None else resolve_configs_root()
    robots_dir = root / "robots"
    if not robots_dir.is_dir():
        return []
    profiles: list[RobotProfile] = []
    for path in sorted(robots_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "profile_id" not in raw:
            continue
        profiles.append(load_profile(path))
    return profiles


def inspect_profiles(profiles: Sequence[RobotProfile]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in profiles:
        rows.append(
            {
                "profile_id": p.profile_id,
                "machine_id": p.machine_id,
                "model_name": p.model_name,
                "motor_count": p.motor_count,
                "ssh_host": p.ssh.host,
                "ssh_socket": p.ssh.socket,
                "source_path": str(p.source_path) if p.source_path else None,
            }
        )
    return rows


def inspect_local_services(
    services: ServiceConfig,
    *,
    probe_fn: Callable[[str, int], bool] = check_tcp_port,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, port in services.ports.as_dict().items():
        rows.append(
            {
                "service": name,
                "host": services.local_host,
                "port": port,
                "url": services.local_url(name),
                "listening": bool(probe_fn(services.local_host, port)),
            }
        )
    return rows


def inspect_ssh_sockets(
    profiles: Sequence[RobotProfile],
    *,
    run_check: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in profiles:
        sock_path = Path(p.ssh.socket) if p.ssh.socket else None
        exists = bool(sock_path and sock_path.is_socket())
        master_alive: bool | None = None
        if exists and run_check and sock_path is not None:
            proc = subprocess.run(
                [
                    "ssh",
                    "-O",
                    "check",
                    "-S",
                    str(sock_path),
                    p.ssh.host,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            master_alive = proc.returncode == 0
        rows.append(
            {
                "profile_id": p.profile_id,
                "machine_id": p.machine_id,
                "ssh_host": p.ssh.host,
                "socket": p.ssh.socket,
                "socket_exists": exists,
                "master_alive": master_alive,
            }
        )
    return rows


def inspect_h20_tunnels(
    services: ServiceConfig,
    *,
    probe_fn: Callable[[str, int], bool] = check_tcp_port,
) -> dict[str, Any]:
    tunnel_ports = {
        "ora_hf_preview": services.ora_hf_preview_port,
        "ora_sglang": services.ora_sglang_port,
        "riemann_vllm": services.riemann_vllm_port,
        "nativerua_vllm": services.nativerua_vllm_port,
        "h20_sim_viewer": services.h20_sim_viewer_port,
    }
    tunnels = [
        {
            "endpoint": name,
            "local_host": services.local_host,
            "port": port,
            "tunnel_listening": bool(probe_fn(services.local_host, port)),
        }
        for name, port in tunnel_ports.items()
    ]
    sources = {
        key: {
            "path": str(services.resolve_third_party_source(key)),
            "exists": services.resolve_third_party_source(key).exists(),
        }
        for key in ("ksystem_host", "ora", "riemann", "nativerua")
    }
    return {
        "h20_ssh_host": services.h20_ssh_host,
        "workspaces": services.remote_workspaces,
        "tunnels": tunnels,
        "third_party_sources": sources,
        "data_dir": {
            "path": str(services.data_dir),
            "exists": services.data_dir.exists(),
        },
    }


def collect_full_report(
    *,
    configs_root: Path | None = None,
    services: ServiceConfig | None = None,
    probe_fn: Callable[[str, int], bool] = check_tcp_port,
    run_ssh_check: bool = True,
) -> dict[str, Any]:
    resolved_services = (
        services if services is not None else load_services_config()
    )
    profiles = discover_profiles(configs_root)
    return {
        "profiles": inspect_profiles(profiles),
        "services": inspect_local_services(resolved_services, probe_fn=probe_fn),
        "ssh": inspect_ssh_sockets(profiles, run_check=run_ssh_check),
        "h20": inspect_h20_tunnels(resolved_services, probe_fn=probe_fn),
    }


def _format_human_report(section: str, report: dict[str, Any]) -> str:
    lines: list[str] = []
    if section in ("status", "profiles"):
        lines.append("== Robot Profiles ==")
        for p in report["profiles"]:
            lines.append(
                f"  {p['profile_id']:<14} {p['machine_id']:<14} {p['model_name']:<22} "
                f"{p['ssh_host']}"
            )
    if section in ("status", "services"):
        lines.append("== Local Services ==")
        for svc in report["services"]:
            state = "ONLINE " if svc["listening"] else "offline"
            lines.append(
                f"  {svc['service']:<24} {state}  {svc['url']}"
            )
    if section in ("status", "ssh"):
        lines.append("== Robot SSH ControlMaster Sockets ==")
        for row in report["ssh"]:
            if not row["socket"]:
                sock_state = "no-socket-configured"
            elif row["master_alive"]:
                sock_state = "master-alive"
            elif row["socket_exists"]:
                sock_state = "socket-stale"
            else:
                sock_state = "not-connected"
            lines.append(
                f"  {row['profile_id']:<14} {sock_state:<20} {row['socket'] or '-'}"
            )
    if section in ("status", "tunnels", "h20"):
        h20 = report["h20"]
        lines.append(f"== H20 Tunnels (host: {h20['h20_ssh_host']}) ==")
        for tun in h20["tunnels"]:
            state = "TUNNEL-UP" if tun["tunnel_listening"] else "closed   "
            lines.append(
                f"  {tun['endpoint']:<18} {state}  {tun['local_host']}:{tun['port']}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="status",
        choices=["status", "profiles", "services", "ssh", "tunnels", "h20"],
        help="Diagnostic section to inspect (default: status)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON",
    )
    parser.add_argument(
        "--no-ssh-check",
        action="store_true",
        help="Check socket file existence only without invoking ssh -O check",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = collect_full_report(run_ssh_check=not args.no_ssh_check)
    if args.json:
        if args.command == "status":
            payload: Any = report
        elif args.command in ("tunnels", "h20"):
            payload = report["h20"]
        else:
            payload = report[args.command]
        print(json.dumps(payload, indent=2))
    else:
        print(_format_human_report(args.command, report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
