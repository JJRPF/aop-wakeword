#!/bin/bash
# SPDX-License-Identifier: MIT
# setup.sh [--system]: the aurora-aopww Python environment and Piper voices; with --system, the listener and its session service.
set -eu
T=$(cd "$(dirname "$0")" && pwd)
H=${AOPWW_HOME:-$HOME/.local/share/aopww}
V=${AOPWW_VOICES:-$H/voices}
mkdir -p "$H" "$V" "$HOME/.local/bin"

if [ ! -x "$H/venv/bin/python" ]; then
  command -v uv >/dev/null || { echo "setup: needs uv (pacman -S uv)" >&2; exit 1; }
  uv venv -q --python 3.12 "$H/venv"
fi
VIRTUAL_ENV=$H/venv uv pip install -q --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu numpy scipy soundfile torch piper-tts textual
# A checkout gets its own commands; an installed package already has /usr/bin/aurora-aopww and /usr/bin/aopww.
[ "$(command -v aurora-aopww || true)" = /usr/bin/aurora-aopww ] || ln -sf "$T/bin/aurora-aopww" "$HOME/.local/bin/aurora-aopww"
[ "$(command -v aopww || true)" = /usr/bin/aopww ] || ln -sf "$T/bin/aurora-aopww" "$HOME/.local/bin/aopww"

# Piper voices: eight English voices, several of them multi-speaker (hundreds of speakers in all)
BASE=https://huggingface.co/rhasspy/piper-voices/resolve/main/en
for v in en_US/amy/medium en_US/joe/medium en_US/lessac/medium en_US/ryan/medium en_US/hfc_female/medium \
         en_US/libritts_r/medium en_GB/alba/medium en_GB/vctk/medium; do
  n=$(echo "$v" | awk -F/ '{print $1"-"$2"-"$3}')
  for ext in onnx onnx.json; do
    [ -s "$V/$n.$ext" ] || { echo "downloading $n.$ext"; curl -sfL -o "$V/$n.$ext.part" "$BASE/$v/$n.$ext" &&
                             mv "$V/$n.$ext.part" "$V/$n.$ext"; }
  done
done

if [ "${1:-}" = --system ]; then
  # The kernel's /dev/aop-voicetrigger: the session service holds the model, no root at run time.
  if [ -f "$T/Makefile" ]; then              # a checkout; the aurora-aop-wakeword package installs these itself
    sudo make -s -C "$T" install-runtime
    sudo udevadm control --reload
    sudo udevadm trigger --action=change --subsystem-match=misc --sysname-match=aop-voicetrigger
  fi
  systemctl --user daemon-reload
  systemctl --user enable --now aop-wakeword.service
  echo "system: aop-wakeword (session) installed; aurora-aopww install NAME gives it a model"
fi
echo "setup: ok ($H)"
