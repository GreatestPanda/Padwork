#!/bin/bash
# Installs or updates Padwork on a Steam Deck. It also works on other 64-bit Linux PCs.
#   curl -fsSL https://raw.githubusercontent.com/GreatestPanda/Padwork/main/steamdeck.sh | bash
# Everything goes into your home folder. No password is needed, and SteamOS updates leave it alone.
set -euo pipefail

say() { printf '\n  %s\n' "$*"; }
stop() { printf '\n  %s\n\n' "$*" >&2; exit 1; }

main() {
    [ "$(uname -m)" = x86_64 ] || stop "Padwork needs a 64-bit Intel or AMD computer."
    [ "$(id -u)" != 0 ] || [ -n "${PADWORK_TEST:-}" ] || stop "Please run this without sudo."
    for tool in curl tar sha256sum; do command -v $tool >/dev/null || stop "This needs $tool, which is missing here."; done
    local base="${XDG_DATA_HOME:-$HOME/.local/share}/Padwork"
    local env="$base/python-env" uv="$base/uv/uv" new="$base/new" first=1
    [ -d "$base/app" ] && first=
    [ "$(df -Pk "$HOME" | awk 'NR==2 {print int($4 / 1000000)}')" -ge 3 ] || stop "Padwork needs 3 GB of free space here, and 5 GB to take songs apart on this device."
    mkdir -p "$base/uv"
    rm -rf "$new" && mkdir "$new"

    say "Getting Padwork (60 MB)"
    curl -fL --retry 3 --progress-bar "${PADWORK_FROM:-https://github.com/GreatestPanda/Padwork/archive/refs/heads/main.tar.gz}" |
        tar xz --strip-components=1 -C "$new" || stop "The download did not work. Check the internet connection and run this again."
    [ -f "$new/padwork/app.py" ] || stop "The download is not complete. Please run this again."

    if [ ! -x "$uv" ]; then
        say "Getting the installer for Python"
        curl -fL --retry 3 --progress-bar -o "$base/uv.tar.gz" \
            https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz || stop "The download did not work. Please run this again."
        echo "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9  $base/uv.tar.gz" | sha256sum -c --quiet || stop "That download was damaged. Please run this again."
        tar xzf "$base/uv.tar.gz" --strip-components=1 -C "$base/uv"
        rm "$base/uv.tar.gz"
    fi

    local want; want=$(sha256sum < "$new/requirements.txt")
    if [ "$(cat "$env/ready" 2>/dev/null)" != "$want" ]; then
        say "Getting the parts Padwork runs on (about 500 MB, only when they change)"
        export UV_PYTHON_INSTALL_DIR="$base/python" UV_CACHE_DIR="$base/cache" UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1 UV_HTTP_TIMEOUT=120
        "$uv" venv --quiet --python 3.12 --allow-existing "$env" </dev/null
        "$uv" pip install --python "$env/bin/python" -r "$new/requirements.txt" --torch-backend=cpu </dev/null || stop "That did not work. Check the internet connection and run this again."
        (cd "$new" && "$env/bin/python" -c "import padwork.engine as e; e.lib(); import scipy.signal, soundfile, av, onnxruntime, torch, PySide6.QtWidgets") </dev/null ||
            stop "Something is missing on this device. The lines above say what."
        local lost; lost=$(ldd "$env"/lib/python3*/site-packages/PySide6/Qt/plugins/platforms/libqxcb.so 2>/dev/null | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ')
        [ -z "$lost" ] || say "If the window does not open, install these with your system's package manager: $lost"
        echo "$want" > "$env/ready"
        rm -rf "$base/cache"
    fi

    rm -rf "$base/old"
    [ -d "$base/app" ] && mv "$base/app" "$base/old"
    mv "$new" "$base/app"
    rm -rf "$base/old"

    cat > "$base/start.sh" <<EOF
#!/bin/bash
# Steam puts its own libraries in front, which do not fit here
unset LD_PRELOAD LD_LIBRARY_PATH PYTHONHOME PYTHONPATH
cd "$base/app" || exit 1
[ "\$(stat -c %s "$base/log.txt" 2>/dev/null || echo 0)" -gt 2000000 ] && rm "$base/log.txt"
exec "$env/bin/python" -m padwork "\$@" >> "$base/log.txt" 2>&1
EOF
    chmod +x "$base/start.sh"
    local apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications" desk; desk=$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")
    mkdir -p "$apps"
    cat > "$apps/padwork.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Padwork
Comment=Takes songs apart and puts every sound on a pad
Exec="$base/start.sh"
Icon=$base/app/docs/icon.png
Categories=AudioVideo;Audio;Music;
Terminal=false
StartupWMClass=Padwork
EOF
    chmod +x "$apps/padwork.desktop"
    [ -d "$desk" ] && [ "$desk" != "$HOME" ] && cp -p "$apps/padwork.desktop" "$desk/Padwork.desktop"
    mkdir -p "$(xdg-user-dir MUSIC 2>/dev/null || echo "$HOME/Music")/Padwork"

    if [ -z "$first" ]; then
        say "Padwork is up to date. Your boards and settings are as they were."
    else
        say "Padwork is installed. Start it with the Padwork icon on the desktop."
        if command -v steamos-add-to-steam >/dev/null && pgrep -x steam >/dev/null; then
            if steamos-add-to-steam "$apps/padwork.desktop" >/dev/null 2>&1 </dev/null; then
                say "It is also in your Steam library under Non-Steam, for Gaming Mode."
            fi
        else
            say "For Gaming Mode: right-click the icon and choose Add to Steam."
        fi
    fi
    echo
}
main "$@"
