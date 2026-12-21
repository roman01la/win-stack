PE_CC      := x86_64-w64-mingw32-gcc
PE_CXX     := x86_64-w64-mingw32-g++
UNIX_CC    := xcrun clang
SDK        := $(shell xcrun --show-sdk-path)
BUILD      := build
VKD3D_SRC  := $(BUILD)/vkd3d-proton-src
CROSS_BLD  := $(BUILD)/vkd3d-build-x64
WINE_APP   := $(CURDIR)/../Wine Staging.app/Contents/Resources/wine
WINE_BIN   := $(WINE_APP)/bin/wine
WINE_SRV   := $(WINE_APP)/bin/wineserver
DLL_ROOT   := $(abspath ../sikarugir-rtx5070-dlls)
VKD_BIN    := $(abspath ../vk-arm64-thunk/build/nvk-vkd)
MOCK_ICD   := $(abspath ../vk-arm64-thunk/build/libvulkan_mock_arm64.dylib)

.PHONY: all bridge vkd3d install check clean

all: bridge vkd3d

bridge: $(BUILD)/vkd3d_arm64_bridge.dll $(BUILD)/vkd3d_arm64_bridge.so

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/vkd3d_arm64_bridge.dll: vkd3d_arm64_bridge.c vkd3d_arm64_bridge.def vkd3d_arm64_proto.h | $(BUILD)
	$(PE_CC) -O2 -Wall -Wextra -o $@ vkd3d_arm64_bridge.c vkd3d_arm64_bridge.def -shared -Wl,--kill-at
	python3 -c 'import struct; p="$@"; d=bytearray(open(p,"rb").read()); lfa=struct.unpack_from("<I",d,0x3c)[0]; assert lfa>=0x60, lfa; d[0x40:lfa]=b"\x00"*(lfa-0x40); sig=b"Wine builtin DLL\x00"; d[0x40:0x40+len(sig)]=sig; open(p,"wb").write(d)'

$(BUILD)/vkd3d_arm64_bridge.so: vkd3d_arm64_unix.c vkd3d_arm64_proto.h ../vk-arm64-thunk/vk_thunk_proto.h | $(BUILD)
	$(UNIX_CC) -arch x86_64 -O2 -std=c11 -mmacosx-version-min=15.0 -isysroot $(SDK) \
	  -Wall -Wextra -dynamiclib -install_name vkd3d_arm64_bridge.so \
	  vkd3d_arm64_unix.c -lpthread -o $@
	codesign --force --sign - --timestamp=none $@

vkd3d:
	chmod +x build-vkd3d-proton.sh
	./build-vkd3d-proton.sh

install: all
	mkdir -p $(DLL_ROOT)/x86_64-windows $(DLL_ROOT)/x86_64-unix
	cp $(BUILD)/vkd3d_arm64_bridge.dll $(DLL_ROOT)/x86_64-windows/vkd3d_arm64_bridge.dll
	cp $(BUILD)/vkd3d_arm64_bridge.so $(DLL_ROOT)/x86_64-unix/vkd3d_arm64_bridge.so
	cp $(CROSS_BLD)/libs/d3d12/d3d12.dll $(DLL_ROOT)/x86_64-windows/d3d12.dll
	cp $(CROSS_BLD)/libs/d3d12core/d3d12core.dll $(DLL_ROOT)/x86_64-windows/d3d12core.dll
	x86_64-w64-mingw32-strip --strip-unneeded $(DLL_ROOT)/x86_64-windows/d3d12.dll $(DLL_ROOT)/x86_64-windows/d3d12core.dll
	python3 -c 'import struct; sig=b"Wine builtin DLL\x00"; [ (lambda d,lfa,p: (d.__setitem__(slice(0x40,lfa),b"\x00"*(lfa-0x40)), d.__setitem__(slice(0x40,0x40+len(sig)),sig), open(p,"wb").write(d)))(bytearray(open(p,"rb").read()), struct.unpack_from("<I",open(p,"rb").read(0x40),0x3c)[0], p) for p in ("$(DLL_ROOT)/x86_64-windows/d3d12.dll", "$(DLL_ROOT)/x86_64-windows/d3d12core.dll") ]'

$(BUILD)/test_vkd3d_host_x64: tests/test_vkd3d_host.c vkd3d_arm64_proto.h | $(BUILD)
	$(UNIX_CC) -arch x86_64 -O2 -std=c11 -mmacosx-version-min=15.0 -isysroot $(SDK) \
	  -I. -I$(VKD3D_SRC)/tests -o $@ tests/test_vkd3d_host.c
	codesign --force --sign - --timestamp=none $@

$(BUILD)/test_vkd3d_wine.exe: tests/test_vkd3d_wine.c | $(BUILD)
	$(PE_CC) -O2 -c tests/test_vkd3d_wine.c -o $(BUILD)/test_vkd3d_wine.o \
	  -DVKD3D_NO_TRACE_MESSAGES -D_GNU_SOURCE -D_WIN32_WINNT=0x600 \
	  -I$(VKD3D_SRC)/include -I$(VKD3D_SRC)/include/private \
	  -I$(VKD3D_SRC)/khronos/Vulkan-Headers/include -I$(VKD3D_SRC)/khronos/SPIRV-Headers/include \
	  -I$(VKD3D_SRC)/libs/vkd3d-shader -I$(BUILD)/idl-gen -I$(CROSS_BLD)/include -I$(VKD3D_SRC)/tests
	$(PE_CXX) -O2 -static -static-libgcc -static-libstdc++ -o $@ $(BUILD)/test_vkd3d_wine.o \
	  $(CROSS_BLD)/libs/vkd3d-shader/libvkd3d-shader.a \
	  $(CROSS_BLD)/libs/vkd3d-common/libvkd3d_common.a \
	  $(CROSS_BLD)/subprojects/dxil-spirv/libdxil-spirv.a \
	  $(CROSS_BLD)/subprojects/dxil-spirv/libdxbc_spv_module.a \
	  $(CROSS_BLD)/subprojects/dxil-spirv/subprojects/dxbc-spirv/libdxbc_spv.a \
	  -lversion -lpathcch -lole32 -luuid -lpthread

check: all install $(BUILD)/test_vkd3d_host_x64 $(BUILD)/test_vkd3d_wine.exe
	@set -eu; \
	SOCK="/tmp/nvk_vkd_vkd3d_$$$$.sock"; \
	TMPPFX=$$(mktemp -d /tmp/vkd3d_wine_pfx_XXXXXX); \
	NVK_VKD_BACKEND_LIB="$(MOCK_ICD)" \
	  NVK_VKD_VKD3D_SHADER_LIB="$(abspath $(BUILD)/libvkd3d_shader_arm64.dylib)" \
	  "$(VKD_BIN)" "$$SOCK" & \
	VKD_PID=$$!; \
	cleanup() { \
	  WINEPREFIX="$$TMPPFX" "$(WINE_SRV)" -k 2>/dev/null || true; \
	  WINEPREFIX="$$TMPPFX" "$(WINE_SRV)" -w 2>/dev/null || true; \
	  kill $$VKD_PID 2>/dev/null || true; wait $$VKD_PID 2>/dev/null || true; \
	  rm -rf "$$SOCK" "$$TMPPFX"; \
	}; \
	trap cleanup EXIT; \
	for i in $$(seq 1 50); do [ -S "$$SOCK" ] && break; sleep 0.05; done; \
	NVK_VKD_SOCK="$$SOCK" arch -x86_64 "$(abspath $(BUILD)/test_vkd3d_host_x64)"; \
	WINEPREFIX="$$TMPPFX" WINEDEBUG=-all MVK_CONFIG_LOG_LEVEL=0 \
	  NVK_VKD_SOCK="$$SOCK" \
	  WINEDLLPATH="$(DLL_ROOT):$(WINE_APP)/lib/wine" \
	  WINEDLLOVERRIDES="vkd3d_arm64_bridge,dxgi,d3d12,d3d12core=b" \
	  ROSETTA_ADVERTISE_AVX=1 \
	  "$(WINE_BIN)" "$(abspath $(BUILD)/test_vkd3d_wine.exe)"

clean:
	rm -rf $(BUILD)
