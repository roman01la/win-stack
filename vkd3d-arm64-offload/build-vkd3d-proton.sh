#!/usr/bin/env bash
# Builds native arm64 widl (build/tools/widl) from build/wine-widl-src, required by
# nvidia-linux-icd when cross-compiling guest ARM64 Linux libvkd3d-proton.a.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$HERE/build"
WINE_SRC="$BUILD/wine-widl-src"
TOOLS_DIR="$BUILD/tools"
WIDL_BIN="$TOOLS_DIR/widl"
WIDL_GEN="$BUILD/widl-gen"

BISON="/opt/homebrew/opt/bison/bin/bison"
FLEX="/opt/homebrew/opt/flex/bin/flex"
[ -x "$BISON" ] || BISON="$(command -v bison)"
[ -x "$FLEX" ] || FLEX="$(command -v flex)"

CC="xcrun clang"
SDK="$(xcrun --show-sdk-path)"

mkdir -p "$TOOLS_DIR" "$WIDL_GEN"

if [ ! -x "$WIDL_BIN" ]; then
    echo "[build-widl] Building native arm64 widl..."
    [ -d "$WINE_SRC/tools/widl" ] || {
        echo "missing $WINE_SRC/tools/widl" >&2
        exit 1
    }
    "$BISON" -o "$WIDL_GEN/parser.tab.c" --defines="$WIDL_GEN/parser.tab.h" "$WINE_SRC/tools/widl/parser.y"
    "$BISON" -o "$WIDL_GEN/ppy.tab.c" --defines="$WIDL_GEN/ppy.tab.h" "$WINE_SRC/tools/wrc/ppy.y"
    "$FLEX" -o "$WIDL_GEN/parser.yy.c" "$WINE_SRC/tools/widl/parser.l"
    "$FLEX" -o "$WIDL_GEN/ppl.yy.c" "$WINE_SRC/tools/wrc/ppl.l"

    cat > "$WIDL_GEN/config.h" <<'EOF'
#ifndef __WINE_CONFIG_H
#define __WINE_CONFIG_H 1
#define PACKAGE_VERSION "11.0"
#define PACKAGE_STRING "Wine 11.0"
#define PACKAGE_NAME "Wine"
#define PACKAGE_BUGREPORT "wine-devel@winehq.org"
#define HAVE_SYS_SYSCTL_H 1
#define HAVE_UNISTD_H 1
#define HAVE_STDINT_H 1
#define HAVE_GETOPT_LONG 1
#define HAVE_STDARG_H 1
#define HAVE_ALLOCA_H 1
#define HAVE_MMAP 1
#define EXEEXT ""
#define __WINE_USE_LOCAL_TOOLS 1
#endif
EOF

    WIDL_SRCS=(
        "$WINE_SRC/tools/widl/attribute.c"
        "$WINE_SRC/tools/widl/client.c"
        "$WINE_SRC/tools/widl/expr.c"
        "$WINE_SRC/tools/widl/hash.c"
        "$WINE_SRC/tools/widl/header.c"
        "$WINE_SRC/tools/widl/metadata.c"
        "$WINE_SRC/tools/widl/proxy.c"
        "$WINE_SRC/tools/widl/register.c"
        "$WINE_SRC/tools/widl/server.c"
        "$WINE_SRC/tools/widl/typegen.c"
        "$WINE_SRC/tools/widl/typelib.c"
        "$WINE_SRC/tools/widl/typetree.c"
        "$WINE_SRC/tools/widl/utils.c"
        "$WINE_SRC/tools/widl/widl.c"
        "$WINE_SRC/tools/widl/write_msft.c"
        "$WINE_SRC/tools/widl/write_sltg.c"
        "$WINE_SRC/tools/wrc/wpp.c"
        "$WIDL_GEN/parser.tab.c"
        "$WIDL_GEN/ppy.tab.c"
        "$WIDL_GEN/parser.yy.c"
        "$WIDL_GEN/ppl.yy.c"
    )
    $CC -arch arm64 -O2 -mmacosx-version-min=15.0 -isysroot "$SDK" \
        -D__WINE_TOOLS \
        -DINCLUDEDIR="\"$WINE_SRC/include\"" \
        -DBINDIR="\"$TOOLS_DIR\"" \
        -DLIBDIR="\"$TOOLS_DIR\"" \
        -I"$WIDL_GEN" \
        -I"$WINE_SRC/tools/widl" \
        -I"$WINE_SRC/tools/wrc" \
        -I"$WINE_SRC/tools" \
        -I"$WINE_SRC/include" \
        -Wno-deprecated-declarations -Wno-unused-function -Wno-unused-parameter -Wno-format \
        "${WIDL_SRCS[@]}" -o "$WIDL_BIN"
    codesign --force --sign - --timestamp=none "$WIDL_BIN"
fi
echo "[build-widl] Ready: $WIDL_BIN"

VKD3D_SRC="$BUILD/vkd3d-proton-src"
VPATCH_DIR="$HERE/../patches/vkd3d-proton"
if [ -d "$VKD3D_SRC/.git" ] && [ -d "$VPATCH_DIR" ]; then
    for p in "$VPATCH_DIR"/[0-9][0-9]-*.patch; do
        [ -f "$p" ] || continue
        if git -C "$VKD3D_SRC" apply --check "$p" 2>/dev/null; then
            echo "[build-vkd3d] Applying $(basename "$p")..."
            git -C "$VKD3D_SRC" apply "$p"
        fi
    done
fi
