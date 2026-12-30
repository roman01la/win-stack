CC       := xcrun clang
SDK      := $(shell xcrun --show-sdk-path)
MESA_DIR := $(abspath ../../mesa-nvk-macos)
VK_XML   := $(MESA_DIR)/src/vulkan/registry/vk.xml
NVK_EPS  := $(MESA_DIR)/build-macos/src/nouveau/vulkan/nvk_entrypoints.h
VK_INC   := $(MESA_DIR)/include
VK_LOADER_LIB := $(abspath ../Vulkan-Loader/build-universal/loader)
BUILD    := build
GEN      := $(BUILD)/gen

COMMON_FLAGS := -mmacosx-version-min=15.0 -isysroot $(SDK) -DVK_ENABLE_BETA_EXTENSIONS -I. -I$(GEN) -I$(VK_INC) -I$(MESA_DIR)/src/vulkan/wsi -Wall -Wno-unused-parameter -Wno-unused-function -Wno-deprecated-declarations -Wno-missing-field-initializers

.PHONY: all gen check clean

all: $(BUILD)/nvk-vkd $(BUILD)/libvulkan_nouveau_thunk.dylib $(BUILD)/nouveau_thunk_icd.x86_64.json

gen: $(GEN)/gen_vk_thunk_ops.h $(GEN)/gen_vk_thunk_structs.h $(GEN)/gen_vk_thunk_client.inc $(GEN)/gen_vk_thunk_server.inc

$(GEN)/gen_vk_thunk_ops.h $(GEN)/gen_vk_thunk_structs.h $(GEN)/gen_vk_thunk_client.inc $(GEN)/gen_vk_thunk_server.inc: gen_vk_thunk.py $(VK_XML) $(NVK_EPS)
	python3 gen_vk_thunk.py --xml $(VK_XML) --entrypoints $(NVK_EPS) --out-dir $(GEN)

$(BUILD)/vk_thunk_metal.o: vk_thunk_metal.m vk_thunk_metal.h vk_thunk_hud.h | $(BUILD)
	$(CC) -arch x86_64 -O2 -fPIC $(COMMON_FLAGS) -c $< -o $@

$(BUILD)/vk_thunk_hud.o: vk_thunk_hud.m vk_thunk_hud.h | $(BUILD)
	$(CC) -arch x86_64 -O2 -fPIC $(COMMON_FLAGS) -c $< -o $@

$(BUILD)/libvulkan_nouveau_thunk.dylib: vk_thunk_client.c $(BUILD)/vk_thunk_metal.o $(BUILD)/vk_thunk_hud.o vk_thunk_proto.h vk_thunk_ring.h gen | $(BUILD)
	$(CC) -arch x86_64 -O2 -std=c11 -dynamiclib $(COMMON_FLAGS) \
	  -install_name @rpath/libvulkan_nouveau_thunk.dylib \
	  vk_thunk_client.c $(BUILD)/vk_thunk_metal.o $(BUILD)/vk_thunk_hud.o \
	  -framework Metal -framework QuartzCore -framework Foundation -framework CoreGraphics -framework CoreText -framework IOKit \
	  -Wl,-rpath,@loader_path/../../../nvgpu-apple-kext/compute/build \
	  -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nvk-vkd: nvk_vkd.c vk_thunk_proto.h vk_thunk_ring.h gen | $(BUILD)
	$(CC) -arch arm64 -O3 -mcpu=apple-m2 -std=c11 $(COMMON_FLAGS) \
	  nvk_vkd.c -lpthread -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nouveau_thunk_icd.x86_64.json: nouveau_thunk_icd.x86_64.json.in $(BUILD)/libvulkan_nouveau_thunk.dylib | $(BUILD)
	sed 's|@LIB_PATH@|$(abspath $(BUILD)/libvulkan_nouveau_thunk.dylib)|g' $< > $@

$(BUILD)/libvulkan_mock_arm64.dylib: tests/mock_vulkan_icd.c | $(BUILD)
	$(CC) -arch arm64 -O2 -std=c11 -dynamiclib $(COMMON_FLAGS) \
	  -install_name @rpath/libvulkan_mock_arm64.dylib \
	  tests/mock_vulkan_icd.c -lpthread -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/test_vk_thunk_x64: tests/test_vk_thunk.m | $(BUILD)
	$(CC) -arch x86_64 -O2 $(COMMON_FLAGS) \
	  tests/test_vk_thunk.m -L$(VK_LOADER_LIB) -lvulkan -Wl,-rpath,$(VK_LOADER_LIB) \
	  -framework Metal -framework QuartzCore -framework Foundation -framework CoreGraphics -lpthread -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD):
	mkdir -p $(BUILD)

check: all $(BUILD)/libvulkan_mock_arm64.dylib $(BUILD)/test_vk_thunk_x64
	@set -eu; \
	SOCK="/tmp/nvk_vkd_test_$$$$.sock"; \
	NVK_VKD_BACKEND_LIB="$(abspath $(BUILD)/libvulkan_mock_arm64.dylib)" \
	  NVK_VKD_VKD3D_SHADER_LIB=/nonexistent \
	  "$(abspath $(BUILD)/nvk-vkd)" "$$SOCK" & \
	VKD_PID=$$!; \
	trap 'kill $$VKD_PID 2>/dev/null || true; wait $$VKD_PID 2>/dev/null || true; rm -f "$$SOCK"' EXIT; \
	for i in $$(seq 1 50); do [ -S "$$SOCK" ] && break; sleep 0.05; done; \
	NVK_VKD_SOCK="$$SOCK" \
	  VK_DRIVER_FILES="$(abspath $(BUILD)/nouveau_thunk_icd.x86_64.json)" \
	  VK_LOADER_DRIVERS_SELECT="*nouveau*" \
	  arch -x86_64 "$(abspath $(BUILD)/test_vk_thunk_x64)"

clean:
	rm -rf $(BUILD)
