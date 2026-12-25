"""Zero-install onboard SSH worker bundling, persistent RPC streams, direct channels, and RGB-D capture."""

from __future__ import annotations

from x1_core.protocol.native import NotExecuted
from x1_core.remote.channels import (
    ControlChannel,
    DirectControlPair,
    StateFeed,
    StateSnapshot,
    read_credentials_over_ssh,
)
from x1_core.remote.ssh import (
    Feed,
    HeadRGBDCapture,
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
    "ControlChannel",
    "DirectControlPair",
    "Feed",
    "HeadRGBDCapture",
    "NotExecuted",
    "RPCStream",
    "SSHControlChannels",
    "SessionStore",
    "StateFeed",
    "StateSnapshot",
    "build_in_memory_worker_python",
    "build_ssh_base_argv",
    "build_worker_ssh_command",
    "capture_head_rgbd",
    "read_credentials_over_ssh",
    "rpc_once",
]
