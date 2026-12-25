"""Centralized local service ports, H20 endpoints, and workspace path resolvers.

Loads ``configs/services.json`` and applies environment variable overrides so
applications and method adapters never hardcode service ports, H20 SSH hosts,
remote directories, or external ``third_party/`` / ``data/`` checkout locations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

from x1_core.profile import resolve_configs_root


ENV_SERVICES_CONFIG = "X1_SERVICES_CONFIG"
ENV_H20_HOST = "X1_H20_HOST"
ENV_THIRD_PARTY_DIR = "X1_THIRD_PARTY_DIR"
ENV_DATA_DIR = "X1_DATA_DIR"
ENV_CONTROL_HUB_URL = "X1_CONTROL_HUB_URL"

ENV_ORA_SOURCE = "ORA_SOURCE"
ENV_RIEMANN_SOURCE = "RIEMANN_SOURCE"
ENV_NATIVERUA_SOURCE = "NATIVERUA_SOURCE"
ENV_KSYSTEM_HOST_SOURCE = "KSYSTEM_HOST_SOURCE"

_SOURCE_ENV_VARS: dict[str, str] = {
    "ora": ENV_ORA_SOURCE,
    "riemann": ENV_RIEMANN_SOURCE,
    "nativerua": ENV_NATIVERUA_SOURCE,
    "ksystem_host": ENV_KSYSTEM_HOST_SOURCE,
}

_SOURCE_ALIASES: dict[str, str] = {
    "ora": "ora",
    "riemann": "riemann",
    "riemann-rua": "riemann",
    "riemann_rua": "riemann",
    "nativerua": "nativerua",
    "native-rua": "nativerua",
    "native_rua": "nativerua",
    "ksystem-host": "ksystem_host",
    "ksystem_host": "ksystem_host",
}


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for {field_name!r}")
    return value.strip()


def _require_port(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 65535):
        raise ValueError(f"Expected TCP port in 1..65535 for {field_name!r}, got {value!r}")
    return value


def resolve_repo_root() -> Path:
    """Resolve the repository root directory from package location."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LocalPorts:
    control_hub: int = 8787
    roboapi_client: int = 18766
    roboapi_console: int = 8080
    roboapi_policy: int = 8081
    roboapi_single_console: int = 8082
    ora_playground: int = 8770
    riemann_console: int = 8788
    sim_viewer: int = 8789
    policy_eval: int = 18797

    def __post_init__(self) -> None:
        for field_name in (
            "control_hub",
            "roboapi_client",
            "roboapi_console",
            "roboapi_policy",
            "roboapi_single_console",
            "ora_playground",
            "riemann_console",
            "sim_viewer",
            "policy_eval",
        ):
            _require_port(getattr(self, field_name), f"local.ports.{field_name}")

    def as_dict(self) -> dict[str, int]:
        return {
            "control_hub": self.control_hub,
            "roboapi_client": self.roboapi_client,
            "roboapi_console": self.roboapi_console,
            "roboapi_policy": self.roboapi_policy,
            "roboapi_single_console": self.roboapi_single_console,
            "ora_playground": self.ora_playground,
            "riemann_console": self.riemann_console,
            "sim_viewer": self.sim_viewer,
            "policy_eval": self.policy_eval,
        }


@dataclass(frozen=True)
class H20Config:
    ssh_host: str
    loopback_host: str = "127.0.0.1"
    ora_hf_preview_port: int = 18371
    ora_sglang_port: int = 18372
    riemann_vllm_port: int = 18380
    nativerua_vllm_port: int = 18381
    sim_viewer_port: int = 18789
    policy_eval_port: int = 18797
    workspaces: dict[str, str] | None = None

    def __post_init__(self) -> None:
        host = _require_non_empty_str(self.ssh_host, "h20.ssh_host")
        if any(ch in host for ch in " \t\r\n"):
            raise ValueError("h20.ssh_host must not contain whitespace")
        _require_non_empty_str(self.loopback_host, "h20.loopback_host")
        for field_name in (
            "ora_hf_preview_port",
            "ora_sglang_port",
            "riemann_vllm_port",
            "nativerua_vllm_port",
            "sim_viewer_port",
            "policy_eval_port",
        ):
            _require_port(getattr(self, field_name), f"h20.ports.{field_name}")
        if self.workspaces is not None:
            for key, val in self.workspaces.items():
                _require_non_empty_str(key, "h20.workspaces.<key>")
                _require_non_empty_str(val, f"h20.workspaces.{key}")

    def workspace(self, name: str) -> str:
        mapping = self.workspaces or {}
        if name not in mapping:
            raise KeyError(f"Unknown H20 workspace {name!r}; configured keys: {sorted(mapping)}")
        return mapping[name]


@dataclass(frozen=True)
class ServiceConfig:
    local_host: str
    ports: LocalPorts
    h20: H20Config
    repo_root: Path
    third_party_dir: Path
    data_dir: Path
    source_subdirs: dict[str, str]
    source_overrides: dict[str, Path]
    control_hub_url_override: str | None = None
    source_path: Path | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.local_host, "local.host")

    # --- Convenience local port properties ---
    @property
    def control_hub_port(self) -> int:
        return self.ports.control_hub

    @property
    def roboapi_client_port(self) -> int:
        return self.ports.roboapi_client

    @property
    def roboapi_console_port(self) -> int:
        return self.ports.roboapi_console

    @property
    def roboapi_policy_port(self) -> int:
        return self.ports.roboapi_policy

    @property
    def roboapi_single_console_port(self) -> int:
        return self.ports.roboapi_single_console

    @property
    def ora_playground_port(self) -> int:
        return self.ports.ora_playground

    @property
    def riemann_console_port(self) -> int:
        return self.ports.riemann_console

    @property
    def sim_viewer_port(self) -> int:
        return self.ports.sim_viewer

    @property
    def policy_eval_port(self) -> int:
        return self.ports.policy_eval

    # --- Convenience H20 properties ---
    @property
    def h20_ssh_host(self) -> str:
        return self.h20.ssh_host

    @property
    def ora_sglang_port(self) -> int:
        return self.h20.ora_sglang_port

    @property
    def ora_hf_preview_port(self) -> int:
        return self.h20.ora_hf_preview_port

    @property
    def riemann_vllm_port(self) -> int:
        return self.h20.riemann_vllm_port

    @property
    def nativerua_vllm_port(self) -> int:
        return self.h20.nativerua_vllm_port

    @property
    def h20_sim_viewer_port(self) -> int:
        return self.h20.sim_viewer_port

    @property
    def remote_workspaces(self) -> dict[str, str]:
        return dict(self.h20.workspaces or {})

    # --- Local HTTP & WebSocket URLs ---
    def local_url(self, service: str, path: str = "", *, scheme: str = "http") -> str:
        if service == "control_hub" and self.control_hub_url_override and scheme == "http":
            base = self.control_hub_url_override.rstrip("/")
        else:
            port_map = {
                **self.ports.as_dict(),
                "ora_sglang": self.h20.ora_sglang_port,
                "ora_hf_preview": self.h20.ora_hf_preview_port,
                "riemann_vllm": self.h20.riemann_vllm_port,
                "nativerua_vllm": self.h20.nativerua_vllm_port,
                "h20_sim_viewer": self.h20.sim_viewer_port,
            }
            if service not in port_map:
                raise KeyError(f"Unknown service {service!r}; available: {sorted(port_map)}")
            base = f"{scheme}://{self.local_host}:{port_map[service]}"
        if not path:
            return base
        return f"{base}/{path.lstrip('/')}"

    @property
    def control_hub_url(self) -> str:
        return self.local_url("control_hub")

    @property
    def roboapi_client_url(self) -> str:
        return self.local_url("roboapi_client")

    @property
    def roboapi_console_url(self) -> str:
        return self.local_url("roboapi_console")

    @property
    def roboapi_policy_url(self) -> str:
        return self.local_url("roboapi_policy")

    @property
    def ora_playground_url(self) -> str:
        return self.local_url("ora_playground")

    @property
    def riemann_console_url(self) -> str:
        return self.local_url("riemann_console")

    @property
    def sim_viewer_url(self) -> str:
        return self.local_url("sim_viewer")

    @property
    def policy_eval_url(self) -> str:
        return self.local_url("policy_eval")

    @property
    def ora_sglang_ws_url(self) -> str:
        return self.local_url("ora_sglang", scheme="ws")

    @property
    def riemann_vllm_api_base(self) -> str:
        return self.local_url("riemann_vllm", "/v1")

    @property
    def riemann_vllm_chat_url(self) -> str:
        return self.local_url("riemann_vllm", "/v1/chat/completions")

    @property
    def nativerua_vllm_api_base(self) -> str:
        return self.local_url("nativerua_vllm", "/v1")

    @property
    def nativerua_vllm_chat_url(self) -> str:
        return self.local_url("nativerua_vllm", "/v1/chat/completions")

    # --- Workspace & third-party path resolvers ---
    def resolve_third_party_source(self, name: str) -> Path:
        canonical = _SOURCE_ALIASES.get(name.strip().lower())
        if canonical is None:
            raise KeyError(
                f"Unknown third-party source {name!r}; supported: {sorted(set(_SOURCE_ALIASES.values()))}"
            )
        if canonical in self.source_overrides:
            return self.source_overrides[canonical]
        subdir = self.source_subdirs.get(canonical, canonical)
        return self.third_party_dir / subdir

    @property
    def ora_source(self) -> Path:
        return self.resolve_third_party_source("ora")

    @property
    def riemann_source(self) -> Path:
        return self.resolve_third_party_source("riemann")

    @property
    def nativerua_source(self) -> Path:
        return self.resolve_third_party_source("nativerua")

    @property
    def ksystem_host_source(self) -> Path:
        return self.resolve_third_party_source("ksystem_host")

    def resolve_data_subdir(self, *parts: str) -> Path:
        return self.data_dir.joinpath(*parts)

    @property
    def sim_mujoco_data_dir(self) -> Path:
        return self.resolve_data_subdir("sim_mujoco")

    @property
    def riemann_data_dir(self) -> Path:
        return self.resolve_data_subdir("riemann")

    @property
    def nativerua_data_dir(self) -> Path:
        return self.resolve_data_subdir("nativerua")


def resolve_services_config_path(
    path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve ``configs/services.json`` via explicit path, ``X1_SERVICES_CONFIG``, or ``X1_CONFIG_DIR``."""
    environ = os.environ if env is None else env
    override = path if path is not None else environ.get(ENV_SERVICES_CONFIG)
    if override:
        resolved = Path(override).expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"Services configuration file not found: {resolved}")
        return resolved
    resolved = (resolve_configs_root(environ) / "services.json").resolve()
    if not resolved.is_file():
        raise ValueError(f"Services configuration file not found: {resolved}")
    return resolved


def load_services_config(
    path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ServiceConfig:
    """Load and validate ``configs/services.json`` with environment overrides."""
    environ = os.environ if env is None else env
    cfg_path = resolve_services_config_path(path, env=environ)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {cfg_path}")

    local_raw = raw.get("local")
    h20_raw = raw.get("h20")
    paths_raw = raw.get("paths")
    if not isinstance(local_raw, dict) or not isinstance(h20_raw, dict) or not isinstance(paths_raw, dict):
        raise ValueError(f"services.json must define 'local', 'h20', and 'paths' objects: {cfg_path}")

    local_ports_raw = local_raw.get("ports")
    if not isinstance(local_ports_raw, dict):
        raise ValueError("services.json local.ports must be an object")
    ports = LocalPorts(
        control_hub=local_ports_raw["control_hub"],
        roboapi_client=local_ports_raw["roboapi_client"],
        roboapi_console=local_ports_raw["roboapi_console"],
        roboapi_policy=local_ports_raw["roboapi_policy"],
        roboapi_single_console=local_ports_raw.get("roboapi_single_console", 8082),
        ora_playground=local_ports_raw["ora_playground"],
        riemann_console=local_ports_raw["riemann_console"],
        sim_viewer=local_ports_raw["sim_viewer"],
        policy_eval=local_ports_raw["policy_eval"],
    )

    h20_ports_raw = h20_raw.get("ports")
    if not isinstance(h20_ports_raw, dict):
        raise ValueError("services.json h20.ports must be an object")
    workspaces_raw = h20_raw.get("workspaces")
    if not isinstance(workspaces_raw, dict):
        raise ValueError("services.json h20.workspaces must be an object")

    h20_host = environ.get(ENV_H20_HOST, "").strip() or h20_raw["ssh_host"]
    h20 = H20Config(
        ssh_host=h20_host,
        loopback_host=h20_raw.get("loopback_host", "127.0.0.1"),
        ora_hf_preview_port=h20_ports_raw.get("ora_hf_preview", 18371),
        ora_sglang_port=h20_ports_raw["ora_sglang"],
        riemann_vllm_port=h20_ports_raw["riemann_vllm"],
        nativerua_vllm_port=h20_ports_raw["nativerua_vllm"],
        sim_viewer_port=h20_ports_raw.get("sim_viewer", 18789),
        policy_eval_port=h20_ports_raw.get("policy_eval", ports.policy_eval),
        workspaces={str(k): str(v) for k, v in workspaces_raw.items()},
    )

    repo_root = resolve_repo_root()
    tp_override = environ.get(ENV_THIRD_PARTY_DIR, "").strip()
    third_party_dir = (
        Path(tp_override).expanduser().resolve()
        if tp_override
        else (repo_root / _require_non_empty_str(paths_raw.get("third_party_dir"), "paths.third_party_dir"))
    )

    data_override = environ.get(ENV_DATA_DIR, "").strip()
    data_dir = (
        Path(data_override).expanduser().resolve()
        if data_override
        else (repo_root / _require_non_empty_str(paths_raw.get("data_dir"), "paths.data_dir"))
    )

    sources_raw = paths_raw.get("sources", {})
    if not isinstance(sources_raw, dict):
        raise ValueError("services.json paths.sources must be an object")
    source_subdirs = {
        str(k): _require_non_empty_str(v, f"paths.sources.{k}") for k, v in sources_raw.items()
    }
    source_overrides: dict[str, Path] = {}
    for canonical, env_var in _SOURCE_ENV_VARS.items():
        raw_val = environ.get(env_var, "").strip()
        if raw_val:
            source_overrides[canonical] = Path(raw_val).expanduser().resolve()

    control_hub_url_override = environ.get(ENV_CONTROL_HUB_URL, "").strip() or None

    return ServiceConfig(
        local_host=_require_non_empty_str(local_raw.get("host"), "local.host"),
        ports=ports,
        h20=h20,
        repo_root=repo_root,
        third_party_dir=third_party_dir,
        data_dir=data_dir,
        source_subdirs=source_subdirs,
        source_overrides=source_overrides,
        control_hub_url_override=control_hub_url_override,
        source_path=cfg_path,
    )


def activate_third_party_source(
    source_name: str,
    relative_import_root: str | Path | None = None,
    *,
    services: ServiceConfig | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Single controlled loader helper registering a gitignored ``third_party/`` checkout on ``sys.path``."""
    cfg = services if services is not None else load_services_config(env=env)
    base = cfg.resolve_third_party_source(source_name)
    target = (base / relative_import_root) if relative_import_root is not None else base
    if not target.exists():
        env_var = _SOURCE_ENV_VARS.get(_SOURCE_ALIASES.get(source_name.strip().lower(), ""), "")
        hint = f" (or set {env_var})" if env_var else ""
        raise FileNotFoundError(f"Third-party checkout for {source_name!r} not found at {target}{hint}")
    target_str = str(target)
    if target_str not in sys.path:
        sys.path.insert(0, target_str)
    return target


__all__ = [
    "ENV_CONTROL_HUB_URL",
    "ENV_DATA_DIR",
    "ENV_H20_HOST",
    "ENV_KSYSTEM_HOST_SOURCE",
    "ENV_NATIVERUA_SOURCE",
    "ENV_ORA_SOURCE",
    "ENV_RIEMANN_SOURCE",
    "ENV_SERVICES_CONFIG",
    "ENV_THIRD_PARTY_DIR",
    "H20Config",
    "LocalPorts",
    "ServiceConfig",
    "activate_third_party_source",
    "load_services_config",
    "resolve_repo_root",
    "resolve_services_config_path",
]
