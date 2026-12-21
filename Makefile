VULKAN_INC ?= /opt/homebrew/include
VULKAN_LIB ?= $(if $(wildcard Vulkan-Loader/build-universal/loader/libvulkan.dylib),Vulkan-Loader/build-universal/loader,/usr/local/lib)

.PHONY: all shim install-shim thunk vkd3d-offload install-vkd3d-offload tests probe check-offline clean

all: shim thunk tests

shim:
	$(MAKE) -C nvcuda-shim

install-shim:
	$(MAKE) -C nvcuda-shim install

thunk:
	$(MAKE) -C vk-arm64-thunk all

vkd3d-offload:
	$(MAKE) -C vkd3d-arm64-offload all

install-vkd3d-offload:
	$(MAKE) -C vkd3d-arm64-offload install

tests:
	$(MAKE) -C tests

check-offline:
	$(MAKE) -C vk-arm64-thunk check
	$(MAKE) -C vkd3d-arm64-offload check
	$(MAKE) -C nvcuda-shim check
	python3 -m unittest discover -s tests -p 'test_*.py' -v

probe: vk_x64_probe

vk_x64_probe: vk_x64_probe.c
	arch -x86_64 clang -O2 -o $@ $< -I$(VULKAN_INC) -L$(VULKAN_LIB) -lvulkan -Wl,-rpath,$(abspath $(VULKAN_LIB))

clean:
	$(MAKE) -C nvcuda-shim clean
	$(MAKE) -C vk-arm64-thunk clean
	$(MAKE) -C vkd3d-arm64-offload clean
	$(MAKE) -C tests clean
	rm -f vk_x64_probe
