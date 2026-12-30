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

.PHONY: all gen clean

all: $(BUILD)/libvulkan_nouveau_thunk.dylib $(BUILD)/nouveau_thunk_icd.x86_64.json

gen: $(GEN)/gen_vk_thunk_ops.h $(GEN)/gen_vk_thunk_structs.h $(GEN)/gen_vk_thunk_client.inc $(GEN)/gen_vk_thunk_server.inc

$(GEN)/gen_vk_thunk_ops.h $(GEN)/gen_vk_thunk_structs.h $(GEN)/gen_vk_thunk_client.inc $(GEN)/gen_vk_thunk_server.inc: gen_vk_thunk.py $(VK_XML) $(NVK_EPS)
	python3 gen_vk_thunk.py --xml $(VK_XML) --entrypoints $(NVK_EPS) --out-dir $(GEN)

$(BUILD)/vk_thunk_metal.o: vk_thunk_metal.m vk_thunk_metal.h vk_thunk_hud.h vk_thunk_mac_fg.h | $(BUILD)
	$(CC) -arch x86_64 -O2 -fPIC $(COMMON_FLAGS) -c $< -o $@

$(BUILD)/vk_thunk_hud.o: vk_thunk_hud.m vk_thunk_hud.h | $(BUILD)
	$(CC) -arch x86_64 -O2 -fPIC $(COMMON_FLAGS) -c $< -o $@

$(BUILD)/vk_thunk_mac_fg.o: vk_thunk_mac_fg.m vk_thunk_mac_fg.h | $(BUILD)
	$(CC) -arch x86_64 -O2 -fPIC $(COMMON_FLAGS) -c $< -o $@

$(BUILD)/libvulkan_nouveau_thunk.dylib: vk_thunk_client.c $(BUILD)/vk_thunk_metal.o $(BUILD)/vk_thunk_hud.o $(BUILD)/vk_thunk_mac_fg.o vk_thunk_proto.h vk_thunk_ring.h gen | $(BUILD)
	$(CC) -arch x86_64 -O2 -std=c11 -dynamiclib $(COMMON_FLAGS) \
	  -install_name @rpath/libvulkan_nouveau_thunk.dylib \
	  vk_thunk_client.c $(BUILD)/vk_thunk_metal.o $(BUILD)/vk_thunk_hud.o $(BUILD)/vk_thunk_mac_fg.o \
	  -framework AppKit -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework CoreGraphics -framework CoreText -framework IOKit \
	  -Wl,-rpath,@loader_path/../../../nvgpu-apple-kext/compute/build \
	  -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/nouveau_thunk_icd.x86_64.json: nouveau_thunk_icd.x86_64.json.in $(BUILD)/libvulkan_nouveau_thunk.dylib | $(BUILD)
	sed 's|@LIB_PATH@|$(abspath $(BUILD)/libvulkan_nouveau_thunk.dylib)|g' $< > $@

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)
