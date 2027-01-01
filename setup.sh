#!/usr/bin/env bash
# SpotClean Studio — One-shot macOS / Linux Setup Script.
# Creates a local Python venv, installs dependencies, checks FFmpeg,
# and installs the global `run-watermark` command into ~/.local/bin.
set -euo pipefail

FORCE=0
NO_ALIAS=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --no-alias) NO_ALIAS=1 ;;
    *) echo "Unknown flag: $arg (supported: --force, --no-alias)"; exit 1 ;;
  esac
done

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$APP_DIR/.." && pwd)"
VENV_DIR="$APP_DIR/.venv"
PARENT_VENV="$ROOT_DIR/.venv"
BIN_DIR="$HOME/.local/bin"
SHIM="$BIN_DIR/run-watermark"

step() { printf '\033[36m[Setup]\033[0m %s\n' "$1"; }
ok()   { printf '\033[32m[OK]   \033[0m %s\n' "$1"; }
warn() { printf '\033[33m[Warn] \033[0m %s\n' "$1"; }

echo ""
echo "====================================================="
echo "  SpotClean Studio — macOS / Linux One-Shot Setup"
echo "====================================================="

# 1. Verify required files
for f in engine.py server.py recursive_clean_cli.py static/index.html templates/star_photo_62.npy templates/star_video_56.npy; do
  if [[ ! -f "$APP_DIR/$f" ]]; then
    echo "[ERROR] Missing required file: $APP_DIR/$f"
    exit 1
  fi
done
ok "App files verified."

# 2. Detect or create virtual environment
if [[ -x "$VENV_DIR/bin/python" ]]; then
  PY="$VENV_DIR/bin/python"
  ok "Using existing venv: $VENV_DIR"
elif [[ -x "$PARENT_VENV/bin/python" ]]; then
  PY="$PARENT_VENV/bin/python"
  ok "Using workspace venv: $PARENT_VENV"
else
  if command -v python3 >/dev/null 2>&1; then
    BOOT="python3"
  elif command -v python >/dev/null 2>&1; then
    BOOT="python"
  else
    echo "[ERROR] Python 3 not found."
    echo "  macOS: brew install python"
    echo "  Linux: sudo apt install python3 python3-venv"
    exit 1
  fi
  step "Creating virtual environment at $VENV_DIR ..."
  "$BOOT" -m venv "$VENV_DIR"
  PY="$VENV_DIR/bin/python"
  ok "Created virtual environment."
fi

# 3. Install Python packages only if missing
if ! "$PY" -c "import cv2, numpy, PIL" >/dev/null 2>&1; then
  step "Installing required packages (opencv-python, numpy, pillow)..."
  "$PY" -m pip install --upgrade pip opencv-python numpy pillow
  ok "Python packages installed."
else
  ok "Python packages already installed (opencv-python, numpy, pillow)."
fi

# 4. Check FFmpeg (needed for video export)
if command -v ffmpeg >/dev/null 2>&1; then
  ok "FFmpeg found: $(command -v ffmpeg)"
else
  if [[ "$(uname -s)" == "Darwin" ]]; then
    warn "FFmpeg not found (photos work now; for videos run: brew install ffmpeg)"
  else
    warn "FFmpeg not found (photos work now; for videos run: sudo apt install ffmpeg)"
  fi
fi

# 5. Install global `run-watermark` command into ~/.local/bin
if [[ "$NO_ALIAS" -eq 0 ]]; then
  mkdir -p "$BIN_DIR"
  if [[ -f "$SHIM" && "$FORCE" -eq 0 ]]; then
    ok "Global command already exists: $SHIM (use --force to overwrite)"
  else
    cat > "$SHIM" <<EOF
#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$APP_DIR"
PY="$PY"
PORT="\${LOGO_REMOVER_PORT:-8765}"
PID_FILE="\$APP_DIR/.spotclean.pid"

case "\${1:-}" in
  --stop|-Stop)
    if [[ -f "\$PID_FILE" ]]; then
      OLD_PID="\$(cat "\$PID_FILE")"
      if kill -0 "\$OLD_PID" >/dev/null 2>&1; then
        kill "\$OLD_PID" && echo "[SpotClean] Stopped (PID \$OLD_PID)."
      fi
      rm -f "\$PID_FILE"
    elif command -v pkill >/dev/null 2>&1 && pkill -f "watermark_remover_app/server.py"; then
      echo "[SpotClean] Stopped running SpotClean server."
    else
      echo "[SpotClean] No running server found."
    fi
    exit 0
    ;;
  --clean|-Clean)
    shift
    exec "\$PY" "\$APP_DIR/recursive_clean_cli.py" "\$@"
    ;;
  --port|-Port)
    PORT="\${2:-8765}"
    ;;
esac

if command -v curl >/dev/null 2>&1 && curl -sf "http://127.0.0.1:\$PORT/api/health" >/dev/null 2>&1; then
  echo "[SpotClean] Already running at http://127.0.0.1:\$PORT"
  if command -v open >/dev/null 2>&1; then open "http://127.0.0.1:\$PORT"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "http://127.0.0.1:\$PORT"; fi
  exit 0
fi

export LOGO_REMOVER_PORT="\$PORT"
echo "[SpotClean] Starting at http://127.0.0.1:\$PORT ..."
exec "\$PY" "\$APP_DIR/server.py"
EOF
    chmod +x "$SHIM"
    ok "Installed global command: $SHIM"
  fi

  # Ensure ~/.local/bin is in PATH in shell rc if missing
  if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    RC_FILE="$HOME/.zshrc"
    [[ "${SHELL:-}" == *"bash"* ]] && RC_FILE="$HOME/.bashrc"
    LINE='export PATH="$HOME/.local/bin:$PATH"'
    if ! grep -qsF "$LINE" "$RC_FILE" 2>/dev/null; then
      printf '\n# SpotClean Studio\n%s\n' "$LINE" >> "$RC_FILE"
      ok "Added ~/.local/bin to PATH in $RC_FILE (run: source $RC_FILE)"
    fi
  else
    ok "$BIN_DIR is already in PATH."
  fi
fi

echo ""
echo "Setup complete! Run from any terminal:"
echo "  run-watermark                                 # Launch server + browser UI"
echo "  run-watermark --clean /path/to/file_or_dir    # Headless batch cleanup"
echo "  run-watermark --stop                          # Stop running server"
echo ""
