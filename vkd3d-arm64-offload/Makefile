BUILD := build

.PHONY: all vkd3d clean

all: vkd3d

vkd3d:
	chmod +x build-vkd3d-proton.sh
	./build-vkd3d-proton.sh

# Preserve build/vkd3d-proton-src, build/wine-widl-src, and build/tools/widl
# because nvidia-linux-icd builds guest vkd3d-proton from those trees.
clean:
	rm -rf $(BUILD)/host-obj $(BUILD)/libvkd3d_shader_arm64.dylib $(BUILD)/compile_jobs.txt
