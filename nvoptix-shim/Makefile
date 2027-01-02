PE_CC = x86_64-w64-mingw32-gcc
UNIX_CC = clang
PE_CFLAGS = -O2 -Wall -Wextra
PE_LDFLAGS = -shared -Wl,--kill-at
UNIX_CFLAGS = -arch x86_64 -O2 -Wall -Wextra -dynamiclib
UNIX_LDFLAGS = -install_name nvoptix.so -lpthread

INSTALL_PE_DIR = ../d3d12-vm-dlls/x86_64-windows
INSTALL_UNIX_DIR = ../d3d12-vm-dlls/x86_64-unix

all: nvoptix.dll nvoptix.so

nvoptix.dll: nvoptix.c nvoptix_unix.h nvoptix.def
	$(PE_CC) $(PE_CFLAGS) -o $@ nvoptix.c nvoptix.def $(PE_LDFLAGS)
	python3 -c 'import struct; d=bytearray(open("nvoptix.dll","rb").read()); lfa=struct.unpack_from("<I",d,0x3c)[0]; assert lfa>=0x60, lfa; d[0x40:lfa]=b"\x00"*(lfa-0x40); sig=b"Wine builtin DLL\x00"; d[0x40:0x40+len(sig)]=sig; open("nvoptix.dll","wb").write(d)'

nvoptix.so: nvoptix_unix.c nvoptix_unix.h
	$(UNIX_CC) $(UNIX_CFLAGS) nvoptix_unix.c $(UNIX_LDFLAGS) -o $@
	codesign --force --sign - $@

install: nvoptix.dll nvoptix.so
	mkdir -p $(INSTALL_PE_DIR) $(INSTALL_UNIX_DIR)
	cp nvoptix.dll $(INSTALL_PE_DIR)/nvoptix.dll
	cp nvoptix.so $(INSTALL_UNIX_DIR)/nvoptix.so

clean:
	rm -f nvoptix.dll nvoptix.so

.PHONY: check
check:
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(UNIX_CC) -std=c11 -O1 -Wall -Wextra -dynamiclib -DBUILD_MOCK_LIBNVOPTIX $(TEST_CFLAGS) test_optix_cpu.c -o "$$tmp/libnvoptix.dylib"; \
	$(UNIX_CC) -std=c11 -O1 -Wall -Wextra $(TEST_CFLAGS) test_optix_cpu.c -lpthread -o "$$tmp/test"; \
	NVGPU_LIBNVOPTIX_PATH="$$tmp/libnvoptix.dylib" "$$tmp/test"
