PE_CC = x86_64-w64-mingw32-gcc
UNIX_CC = clang
PE_CFLAGS = -O2 -Wall -Wextra
PE_LDFLAGS = -shared -Wl,--kill-at
UNIX_CFLAGS = -arch x86_64 -O2 -Wall -Wextra -dynamiclib
NVGPU_COMPUTE = $(abspath ../../nvgpu-apple-kext/compute)
UNIX_LDFLAGS = -L$(NVGPU_COMPUTE)/build -lnvgpu_compute -Wl,-rpath,$(NVGPU_COMPUTE)/build -install_name nvcuda.so -lpthread

INSTALL_PE_DIR = ../sikarugir-rtx5070-dlls/x86_64-windows
INSTALL_UNIX_DIR = ../sikarugir-rtx5070-dlls/x86_64-unix

all: nvcuda.dll nvcuda.so

nvcuda.dll: nvcuda.c nvcuda_unix.h nvcuda.def
	$(PE_CC) $(PE_CFLAGS) -o $@ nvcuda.c nvcuda.def $(PE_LDFLAGS)
	python3 -c 'import struct; d=bytearray(open("nvcuda.dll","rb").read()); lfa=struct.unpack_from("<I",d,0x3c)[0]; assert lfa>=0x60, lfa; d[0x40:lfa]=b"\x00"*(lfa-0x40); sig=b"Wine builtin DLL\x00"; d[0x40:0x40+len(sig)]=sig; open("nvcuda.dll","wb").write(d)'

nvcuda.so: nvcuda_unix.c nvcuda_unix.h
	$(UNIX_CC) $(UNIX_CFLAGS) -I$(NVGPU_COMPUTE)/include nvcuda_unix.c $(UNIX_LDFLAGS) -o $@
	codesign --force --sign - $@

install: nvcuda.dll nvcuda.so
	mkdir -p $(INSTALL_PE_DIR) $(INSTALL_UNIX_DIR)
	cp nvcuda.dll $(INSTALL_PE_DIR)/nvcuda.dll
	cp nvcuda.so $(INSTALL_UNIX_DIR)/nvcuda.so

clean:
	rm -f nvcuda.dll nvcuda.so

.PHONY: check
check:
	@set -eu; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(UNIX_CC) -std=c11 -O1 -Wall -Wextra $(TEST_CFLAGS) \
	  -I$(NVGPU_COMPUTE)/include test_cuda_cpu.c -L$(NVGPU_COMPUTE)/build \
	  -lnvgpu_compute -Wl,-rpath,$(NVGPU_COMPUTE)/build -lpthread -o "$$tmp/test"; \
	"$$tmp/test"
