"""Zero-install onboard SSH worker bundling, persistent RPC streams, and RGB-D capture."""

from __future__ import annotations

from x1_core.remote.ssh import (
    Feed,
    HeadRGBDCapture,
    NotExecuted,
    RPCStream,
    SSHControlChannels,
    SessionStore,
    build_in_memory_worker_python,
    build_ssh_base_argv,
    build_worker_ssh_command,
    capture_head_rgbd,
    rpc_once,
)

__all__ = [
    "Feed",
    "HeadRGBDCapture",
    "NotExecuted",
    "RPCStream",
    "SSHControlChannels",
    "SessionStore",
    "build_in_memory_worker_python",
    "build_ssh_base_argv",
    "build_worker_ssh_command",
    "capture_head_rgbd",
    "rpc_once",
]
