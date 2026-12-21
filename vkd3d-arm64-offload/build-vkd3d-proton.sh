#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$HERE/build"
VKD3D_SRC="$BUILD/vkd3d-proton-src"
WINE_SRC="$BUILD/wine-widl-src"
TOOLS_DIR="$BUILD/tools"
WIDL_BIN="$TOOLS_DIR/widl"
WIDL_GEN="$BUILD/widl-gen"
IDL_GEN="$BUILD/idl-gen"
HOST_OBJ="$BUILD/host-obj"
HOST_DYLIB="$BUILD/libvkd3d_shader_arm64.dylib"
CROSS_BUILD="$BUILD/vkd3d-build-x64"

BISON="/opt/homebrew/opt/bison/bin/bison"
FLEX="/opt/homebrew/opt/flex/bin/flex"
[ -x "$BISON" ] || BISON="$(command -v bison)"
[ -x "$FLEX" ] || FLEX="$(command -v flex)"

CC="xcrun clang"
CXX="xcrun clang++"
SDK="$(xcrun --show-sdk-path)"
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"

mkdir -p "$TOOLS_DIR" "$WIDL_GEN" "$IDL_GEN" "$HOST_OBJ"

# 1. Build native arm64 widl if missing
if [ ! -x "$WIDL_BIN" ]; then
    echo "[build-vkd3d] Building native arm64 widl..."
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

# 2. Apply idempotent dxil.c offload patch
python3 "$HERE/apply_patch.py" "$VKD3D_SRC/libs/vkd3d-shader/dxil.c"

# 3. Generate IDL headers for native arm64 host build
IDLS=(
    vkd3d_d3d12.idl
    vkd3d_d3d12sdklayers.idl
    vkd3d_d3dcommon.idl
    vkd3d_dxcapi.idl
    vkd3d_dxgi.idl
    vkd3d_dxgi1_2.idl
    vkd3d_dxgi1_3.idl
    vkd3d_dxgi1_4.idl
    vkd3d_dxgi1_5.idl
    vkd3d_dxgibase.idl
    vkd3d_dxgiformat.idl
    vkd3d_dxgitype.idl
    vkd3d_swapchain_factory.idl
    vkd3d_command_list_vkd3d_ext.idl
    vkd3d_command_queue_vkd3d_ext.idl
    vkd3d_device_vkd3d_ext.idl
    vkd3d_core_interface.idl
)
for idl in "${IDLS[@]}"; do
    out="$IDL_GEN/${idl%.idl}.h"
    if [ ! -f "$out" ] || [ "$VKD3D_SRC/include/$idl" -nt "$out" ]; then
        "$WIDL_BIN" -h -I"$VKD3D_SRC/include" -o "$out" "$VKD3D_SRC/include/$idl"
    fi
done

# 4. Build native arm64 libvkd3d_shader_arm64.dylib
echo "[build-vkd3d] Building native arm64 libvkd3d_shader_arm64.dylib..."
DXIL_SPV="$VKD3D_SRC/subprojects/dxil-spirv"
DXBC_SPV="$DXIL_SPV/subprojects/dxbc-spirv"

COMMON_INC=(
    -I"$HERE"
    -I"$IDL_GEN"
    -I"$VKD3D_SRC/include"
    -I"$VKD3D_SRC/include/private"
    -I"$VKD3D_SRC/khronos/Vulkan-Headers/include"
    -I"$VKD3D_SRC/khronos/SPIRV-Headers/include"
    -I"$VKD3D_SRC/libs/vkd3d-shader"
    -I"$DXIL_SPV"
    -I"$DXIL_SPV/bc"
    -I"$DXIL_SPV/debug"
    -I"$DXIL_SPV/util"
    -I"$DXIL_SPV/third_party/bc-decoder"
    -I"$DXIL_SPV/third_party/glslang-spirv"
    -I"$DXIL_SPV/third_party/spirv-headers/include/spirv/unified1"
    -I"$DXBC_SPV"
)

C_FLAGS=(
    -arch arm64 -O3 -mcpu=apple-m2 -std=c11 -mmacosx-version-min=15.0 -isysroot "$SDK"
    -fPIC -fvisibility=hidden
    -DVKD3D_ARM64_HOST_BUILD=1 -D_GNU_SOURCE -DPACKAGE_VERSION=\"3.2.0\" -DVKD3D_NO_TRACE_MESSAGES
    -Wno-missing-field-initializers -Wno-unused-parameter -Wno-unused-function -Wno-deprecated-declarations
    "${COMMON_INC[@]}"
)

CXX14_FLAGS=(
    -arch arm64 -O3 -mcpu=apple-m2 -std=c++14 -mmacosx-version-min=15.0 -isysroot "$SDK"
    -fPIC -fno-exceptions -fvisibility=hidden
    -DAMD_EXTENSIONS -DHAVE_LLVMBC -DNOMINMAX -DNDEBUG
    -Wno-missing-field-initializers -Wno-empty-body -Wno-unused-parameter -Wno-unused-function
    "${COMMON_INC[@]}"
)

CXX17_FLAGS=(
    -arch arm64 -O3 -mcpu=apple-m2 -std=c++17 -mmacosx-version-min=15.0 -isysroot "$SDK"
    -fPIC -fno-exceptions -fvisibility=hidden
    -DAMD_EXTENSIONS -DHAVE_LLVMBC -DNOMINMAX -DDXBC_SPV_ENABLE_SM5 -DNDEBUG
    -Wno-missing-field-initializers -Wno-empty-body -Wno-unused-parameter -Wno-unused-function
    "${COMMON_INC[@]}"
)

C_SRCS=(
    "$HERE/vkd3d_shader_arm64_host.c"
    "$VKD3D_SRC/libs/vkd3d-shader/checksum.c"
    "$VKD3D_SRC/libs/vkd3d-shader/dxil.c"
    "$VKD3D_SRC/libs/vkd3d-shader/dxbc.c"
    "$VKD3D_SRC/libs/vkd3d-shader/vkd3d_shader_main.c"
    "$VKD3D_SRC/libs/vkd3d-shader/3rdparty/md5/md5.c"
    "$VKD3D_SRC/libs/vkd3d-common/debug.c"
    "$VKD3D_SRC/libs/vkd3d-common/memory.c"
    "$VKD3D_SRC/libs/vkd3d-common/utf8.c"
    "$VKD3D_SRC/libs/vkd3d-common/profiling.c"
    "$VKD3D_SRC/libs/vkd3d-common/string.c"
    "$VKD3D_SRC/libs/vkd3d-common/file_utils.c"
    "$VKD3D_SRC/libs/vkd3d-common/platform.c"
)

DXIL_CPP_SRCS=(
    dxil_spirv_c.cpp
    third_party/bc-decoder/llvm_decoder.cpp
    third_party/glslang-spirv/SpvBuilder.cpp
    bc/value.cpp bc/instruction.cpp bc/function.cpp bc/context.cpp bc/type.cpp
    bc/module.cpp bc/metadata.cpp bc/disassembler.cpp
    spirv_module.cpp descriptor_qa.cpp spirv_module_instrumentation.cpp
    memory_stream.cpp llvm_bitcode_parser.cpp
    dxil_converter.cpp cfg_structurizer.cpp cfg_structurizer_debug.cpp
    cfg_structurizer_operations.cpp cfg_structurizer_passes.cpp
    cfg_structurizer_traversal.cpp node_pool.cpp node.cpp dxil_parser.cpp
    opcodes/dxil/dxil_ags.cpp opcodes/dxil/dxil_nvapi.cpp opcodes/dxil/dxil_common.cpp
    opcodes/dxil/dxil_resources.cpp opcodes/dxil/dxil_compute.cpp
    opcodes/dxil/dxil_arithmetic.cpp opcodes/dxil/dxil_pixel_ops.cpp
    opcodes/dxil/dxil_geometry.cpp opcodes/dxil/dxil_tessellation.cpp
    opcodes/dxil/dxil_waveops.cpp opcodes/dxil/dxil_sampling.cpp
    opcodes/dxil/dxil_buffer.cpp opcodes/dxil/dxil_ray_tracing.cpp
    opcodes/dxil/dxil_mesh.cpp opcodes/dxil/dxil_workgraph.cpp
    opcodes/opcodes_llvm_builtins.cpp opcodes/opcodes_dxil_builtins.cpp
    util/thread_local_allocator.cpp
    debug/logging.cpp
)

DXBC_CPP_SRCS=(
    dxbc/dxbc_api.cpp dxbc/dxbc_container.cpp dxbc/dxbc_converter.cpp
    dxbc/dxbc_disasm.cpp dxbc/dxbc_interface.cpp dxbc/dxbc_io_map.cpp
    dxbc/dxbc_parser.cpp dxbc/dxbc_registers.cpp dxbc/dxbc_resources.cpp
    dxbc/dxbc_signature.cpp dxbc/dxbc_types.cpp
    ir/ir.cpp ir/ir_builder.cpp ir/ir_disasm.cpp ir/ir_divergence.cpp
    ir/ir_dominance.cpp ir/ir_legalize.cpp ir/ir_serialize.cpp ir/ir_utils.cpp
    ir/passes/ir_pass_arithmetic.cpp ir/passes/ir_pass_buffer_indexing.cpp
    ir/passes/ir_pass_buffer_kind.cpp ir/passes/ir_pass_cfg_cleanup.cpp
    ir/passes/ir_pass_cfg_convert.cpp ir/passes/ir_pass_conditions.cpp
    ir/passes/ir_pass_cse.cpp ir/passes/ir_pass_derivative.cpp
    ir/passes/ir_pass_descriptor_indexing.cpp ir/passes/ir_pass_eval.cpp
    ir/passes/ir_pass_function.cpp ir/passes/ir_pass_lower_consume.cpp
    ir/passes/ir_pass_lower_io.cpp ir/passes/ir_pass_lower_min16.cpp
    ir/passes/ir_pass_propagate_resource_types.cpp
    ir/passes/ir_pass_propagate_types.cpp ir/passes/ir_pass_remove_unused.cpp
    ir/passes/ir_pass_scalarize.cpp ir/passes/ir_pass_scratch.cpp
    ir/passes/ir_pass_ssa.cpp ir/passes/ir_pass_sync.cpp
    util/util_float16.cpp util/util_log.cpp util/util_md5.cpp util/util_swizzle.cpp
)

OBJS=()
compile_jobs=()
for src in "${C_SRCS[@]}"; do
    base="$(echo "$src" | shasum | cut -c1-12)_$(basename "$src").o"
    obj="$HOST_OBJ/$base"
    OBJS+=("$obj")
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
        compile_jobs+=("$CC ${C_FLAGS[*]} -c '$src' -o '$obj'")
    fi
done
for rel in "${DXIL_CPP_SRCS[@]}"; do
    src="$DXIL_SPV/$rel"
    base="dxil_$(echo "$rel" | tr '/' '_').o"
    obj="$HOST_OBJ/$base"
    OBJS+=("$obj")
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
        compile_jobs+=("$CXX ${CXX14_FLAGS[*]} -c '$src' -o '$obj'")
    fi
done
mod_src="$DXIL_SPV/bc/module_dxbc_ir.cpp"
mod_obj="$HOST_OBJ/dxil_bc_module_dxbc_ir.cpp.o"
OBJS+=("$mod_obj")
if [ ! -f "$mod_obj" ] || [ "$mod_src" -nt "$mod_obj" ]; then
    compile_jobs+=("$CXX ${CXX17_FLAGS[*]} -c '$mod_src' -o '$mod_obj'")
fi
for rel in "${DXBC_CPP_SRCS[@]}"; do
    src="$DXBC_SPV/$rel"
    base="dxbc_$(echo "$rel" | tr '/' '_').o"
    obj="$HOST_OBJ/$base"
    OBJS+=("$obj")
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
        compile_jobs+=("$CXX ${CXX17_FLAGS[*]} -c '$src' -o '$obj'")
    fi
done

if [ "${#compile_jobs[@]}" -gt 0 ]; then
    echo "[build-vkd3d] Compiling ${#compile_jobs[@]} arm64 objects with -j$NCPU..."
    JOBS_FILE="$BUILD/compile_jobs.txt"
    printf '%s\n' "${compile_jobs[@]}" > "$JOBS_FILE"
    python3 - "$JOBS_FILE" "$NCPU" <<'PY'
import concurrent.futures, subprocess, sys
jobs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
ncpu = int(sys.argv[2])
def run(cmd):
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        return (cmd, r.returncode, r.stderr or r.stdout)
    return None
failed = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=ncpu) as ex:
    for res in ex.map(run, jobs):
        if res:
            cmd, rc, out = res
            print(f"FAILED ({rc}): {cmd}\n{out}", file=sys.stderr)
            failed += 1
if failed:
    sys.exit(1)
PY
fi

$CXX -arch arm64 -mmacosx-version-min=15.0 -isysroot "$SDK" -dynamiclib \
    -install_name @rpath/libvkd3d_shader_arm64.dylib \
    "${OBJS[@]}" -lpthread -o "$HOST_DYLIB"
codesign --force --sign - --timestamp=none "$HOST_DYLIB"
lipo -info "$HOST_DYLIB"
nm -gU "$HOST_DYLIB" | grep vkd3d_arm64_host_compile_dxil

# 5. Cross-compile x64 VKD3D-Proton 3.2 (d3d12.dll, d3d12core.dll, libvkd3d-shader.a)
echo "[build-vkd3d] Cross-compiling x64 VKD3D-Proton 3.2..."
export PATH="$TOOLS_DIR:$PATH"
if [ ! -f "$CROSS_BUILD/build.ninja" ]; then
    meson setup "$CROSS_BUILD" "$VKD3D_SRC" \
        --cross-file "$VKD3D_SRC/build-win64.txt" \
        --buildtype release \
        -Db_ndebug=true \
        -Denable_tests=false \
        -Denable_extras=false \
        -Dc_args="-O3 -march=x86-64-v3 -mavx2 -mbmi2 -I$HERE" \
        -Dcpp_args="-O3 -march=x86-64-v3 -mavx2 -mbmi2"
fi
ninja -C "$CROSS_BUILD" -j "$NCPU"
echo "[build-vkd3d] DONE."
