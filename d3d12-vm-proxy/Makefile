PE_CC      := x86_64-w64-mingw32-gcc
UNIX_CC    := xcrun clang
SDK        := $(shell xcrun --show-sdk-path)
BUILD      := build
THUNK_DIR  := $(abspath ../vk-arm64-thunk)
MESA_INC   := /Users/romanliutikov/.gemini/antigravity/scratch/mesa-nvk-macos/include
VKD3D_BLD_INC := /Users/romanliutikov/.gemini/antigravity/scratch/nvidia-linux-icd/build/vkd3d-arm64-linux/include
VKD3D_SRC_INC := /Users/romanliutikov/.gemini/antigravity/scratch/win-stack/vkd3d-arm64-offload/build/vkd3d-proton-src/include
PE_CFLAGS  := -O2 -Wall -Wextra -Wno-unused-parameter -Wno-discarded-qualifiers -I$(VKD3D_BLD_INC) -I$(VKD3D_SRC_INC)
ORIG_DLLS  := $(abspath ../sikarugir-rtx5070-dlls)
VM_DLLS    := $(abspath ../d3d12-vm-dlls)

.PHONY: all install clean

all: $(BUILD)/d3d12core.so $(BUILD)/d3d12core.dll $(BUILD)/d3d12.dll

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/d3d12core.so: d3d12core_unix.c d3d12_vm_proto.h $(THUNK_DIR)/vk_thunk_proto.h $(THUNK_DIR)/vk_thunk_ring.h $(THUNK_DIR)/build/vk_thunk_metal.o | $(BUILD)
	$(UNIX_CC) -arch x86_64 -O2 -std=c11 -mmacosx-version-min=15.0 -isysroot $(SDK) \
	  -I$(MESA_INC) -Wall -Wextra -Wno-unused-parameter -Wno-gnu-variable-sized-type-not-at-end \
	  -dynamiclib -install_name d3d12core.so \
	  d3d12core_unix.c $(THUNK_DIR)/build/vk_thunk_metal.o \
	  -framework Metal -framework QuartzCore -framework Foundation -framework CoreGraphics \
	  -lpthread -o $@
	codesign --force --sign - --timestamp=none $@

$(BUILD)/d3d12core.dll: d3d12core_pe.c d3d12core_pe_cl_dev.inc d3d12core.def d3d12_vm_proto.h d3d12_vm_ser.h | $(BUILD)
	$(PE_CC) $(PE_CFLAGS) -o $@ d3d12core_pe.c d3d12core.def \
	  -shared -static-libgcc -Wl,--kill-at -Wl,--out-implib,$(BUILD)/libd3d12core.a -luuid
	python3 -c 'import struct; p="$@"; d=bytearray(open(p,"rb").read()); lfa=struct.unpack_from("<I",d,0x3c)[0]; assert lfa>=0x60, lfa; d[0x40:lfa]=b"\x00"*(lfa-0x40); sig=b"Wine builtin DLL\x00"; d[0x40:0x40+len(sig)]=sig; open(p,"wb").write(d)'

$(BUILD)/d3d12.dll: d3d12_pe.c d3d12.def $(BUILD)/d3d12core.dll | $(BUILD)
	$(PE_CC) $(PE_CFLAGS) -o $@ d3d12_pe.c d3d12.def \
	  $(BUILD)/libd3d12core.a -shared -static-libgcc -Wl,--kill-at
	python3 -c 'import struct; p="$@"; d=bytearray(open(p,"rb").read()); lfa=struct.unpack_from("<I",d,0x3c)[0]; assert lfa>=0x60, lfa; d[0x40:lfa]=b"\x00"*(lfa-0x40); sig=b"Wine builtin DLL\x00"; d[0x40:0x40+len(sig)]=sig; open(p,"wb").write(d)'

install: all
	mkdir -p $(VM_DLLS)/x86_64-windows $(VM_DLLS)/x86_64-unix
	for f in $(ORIG_DLLS)/x86_64-windows/*; do \
	  bn=$$(basename "$$f"); \
	  if [ "$$bn" != "d3d12.dll" ] && [ "$$bn" != "d3d12core.dll" ]; then \
	    ln -sf "$$f" "$(VM_DLLS)/x86_64-windows/$$bn"; \
	  fi; \
	done
	for f in $(ORIG_DLLS)/x86_64-unix/*; do \
	  bn=$$(basename "$$f"); \
	  if [ "$$bn" != "d3d12core.so" ]; then \
	    ln -sf "$$f" "$(VM_DLLS)/x86_64-unix/$$bn"; \
	  fi; \
	done
	cp $(BUILD)/d3d12.dll $(VM_DLLS)/x86_64-windows/d3d12.dll
	cp $(BUILD)/d3d12core.dll $(VM_DLLS)/x86_64-windows/d3d12core.dll
	cp $(BUILD)/d3d12core.so $(VM_DLLS)/x86_64-unix/d3d12core.so

clean:
	rm -rf $(BUILD) $(VM_DLLS)
