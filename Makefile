VULKAN_INC ?= /opt/homebrew/include
VULKAN_LIB ?= $(if $(wildcard Vulkan-Loader/build-universal/loader/libvulkan.dylib),Vulkan-Loader/build-universal/loader,/usr/local/lib)

.PHONY: all shim install-shim tests probe clean

all: shim tests

shim:
	$(MAKE) -C nvcuda-shim

install-shim:
	$(MAKE) -C nvcuda-shim install

tests:
	$(MAKE) -C tests

probe: vk_x64_probe

vk_x64_probe: vk_x64_probe.c
	arch -x86_64 clang -O2 -o $@ $< -I$(VULKAN_INC) -L$(VULKAN_LIB) -lvulkan -Wl,-rpath,$(abspath $(VULKAN_LIB))

clean:
	$(MAKE) -C nvcuda-shim clean
	$(MAKE) -C tests clean
	rm -f vk_x64_probe
