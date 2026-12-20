#!/usr/bin/env bash
# Build a native Apple Silicon (arm64) wineserver for Wine Staging 11.23 (x86_64).
# Eliminates Rosetta 2 from the wineserver daemon while keeping native_machine = AMD64
# so x86_64 Rosetta 2 Wine clients spawn x86_64/i386 Windows processes identically.
set -euo pipefail

WINE_VER="${WINE_VER:-11.23}"
STACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WINE_ROOT="${WINE_ROOT:-$STACK_DIR/Wine Staging.app/Contents/Resources/wine}"
OUT_BIN="$WINE_ROOT/bin/wineserver"
BAK_BIN="$WINE_ROOT/bin/wineserver.x86_64"

if [[ ! -d "$WINE_ROOT/bin" ]]; then
    echo "ERROR: Wine Staging root not found at: $WINE_ROOT" >&2
    exit 1
fi

TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/wine-arm64-server.XXXXXX")"
trap 'rm -rf "$TMPDIR_WORK"' EXIT

echo "[build-arm64-wineserver] Fetching wine-$WINE_VER and wine-staging v$WINE_VER..."
git clone --depth 1 --branch "wine-$WINE_VER" https://github.com/wine-mirror/wine.git "$TMPDIR_WORK/wine-src" &
P1=$!
git clone --depth 1 --branch "v$WINE_VER" https://github.com/wine-staging/wine-staging.git "$TMPDIR_WORK/staging-src" &
P2=$!
wait "$P1" "$P2"

echo "[build-arm64-wineserver] Applying Wine-Staging v$WINE_VER patches..."
(
    cd "$TMPDIR_WORK/wine-src"
    python3 "$TMPDIR_WORK/staging-src/staging/patchinstall.py" --all --no-autoconf
    ./tools/make_requests

    # Report AMD64/i386 supported machines to x86_64 Rosetta 2 Wine clients
    python3 - << 'PY'
from pathlib import Path
p = Path("server/registry.c")
src = p.read_text()
old = "#elif defined(__x86_64__)"
new = "#elif defined(__x86_64__) || defined(WINESERVER_X86_64_CLIENTS)"
assert old in src, "expected #elif defined(__x86_64__) in server/registry.c"
p.write_text(src.replace(old, new, 1))
PY
)

echo "[build-arm64-wineserver] Configuring & building native arm64 server/wineserver..."
mkdir -p "$TMPDIR_WORK/build"
export PATH="/opt/homebrew/opt/llvm/bin:/opt/homebrew/opt/bison/bin:/opt/homebrew/opt/flex/bin:/opt/homebrew/bin:$PATH"
(
    cd "$TMPDIR_WORK/build"
    CC="xcrun clang" \
    CFLAGS="-O3 -arch arm64 -mmacosx-version-min=15.0 -DWINESERVER_X86_64_CLIENTS=1" \
    LDFLAGS="-arch arm64" \
    ../wine-src/configure \
        --enable-archs=x86_64 \
        --without-x \
        --without-freetype \
        --without-vulkan \
        --without-opengl \
        --without-opencl \
        --without-gstreamer \
        --without-pcsclite \
        --without-cups \
        --without-dbus \
        --without-sane \
        --without-v4l2 \
        --without-gphoto \
        --without-usb \
        --without-krb5 \
        --without-gssapi \
        --without-pcap \
        --without-netapi \
        --without-pulse \
        --without-alsa \
        --without-oss \
        --without-udev \
        --without-wayland \
        --disable-tests

    make -j"$(sysctl -n hw.ncpu)" \
        BISON=/opt/homebrew/opt/bison/bin/bison \
        FLEX=/opt/homebrew/opt/flex/bin/flex \
        server/wineserver
)

# Preserve original x86_64 wineserver for easy rollback / A/B testing
if [[ ! -f "$BAK_BIN" ]] && [[ -f "$OUT_BIN" ]] && file "$OUT_BIN" | grep -q "x86_64"; then
    cp -p "$OUT_BIN" "$BAK_BIN"
fi

cp "$TMPDIR_WORK/build/server/wineserver" "$OUT_BIN"
codesign --force --sign - --timestamp=none "$OUT_BIN"
file "$OUT_BIN"
"$OUT_BIN" --version
echo "[build-arm64-wineserver] Installed native arm64 wineserver -> $OUT_BIN"
