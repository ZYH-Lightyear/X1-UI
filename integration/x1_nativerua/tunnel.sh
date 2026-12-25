#!/usr/bin/env bash
set -eu
exec ssh -NT -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
   -L 127.0.0.1:18381:127.0.0.1:18381 huoshanyun_h20
