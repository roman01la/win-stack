BUILD := build

.PHONY: all widl clean

all: widl

widl:
	chmod +x build-vkd3d-proton.sh
	./build-vkd3d-proton.sh

# Preserve build/vkd3d-proton-src, build/wine-widl-src, and build/tools/widl
# because nvidia-linux-icd builds guest vkd3d-proton from those trees.
clean:
	rm -rf $(BUILD)/widl-gen $(BUILD)/idl-gen
