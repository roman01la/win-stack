PE_CC = x86_64-w64-mingw32-gcc
HOST_CC = clang
PE_CFLAGS = -std=c11 -O2 -Wall -Wextra
PE_LDFLAGS = -shared -Wl,--kill-at -ladvapi32
HOST_CFLAGS = -std=c11 -O2 -Wall -Wextra -pthread

BUILD_DIR = build

.PHONY: all check clean

all: $(BUILD_DIR)/nvngx.dll $(BUILD_DIR)/_nvngx.dll

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Stamp "Wine builtin DLL" into the unused DOS stub (offset 64..128) so Wine
# resolves nvngx.dll / _nvngx.dll from WINEDLLPATH_PREPEND even under
# LOAD_LIBRARY_SEARCH_SYSTEM32, without touching C:\windows\system32\.
STAMP_BUILTIN = python3 -c 'import sys; p=sys.argv[1]; d=bytearray(open(p,"rb").read()); assert d[:2]==b"MZ" and int.from_bytes(d[0x3c:0x40],"little")>=0x80; d[0x40:0x80]=b"Wine builtin DLL"+b"\x00"*48; open(p,"wb").write(d)'

$(BUILD_DIR)/nvngx.dll: ngx_core.c ngx_params.c nvngx_abi.h nvngx.def | $(BUILD_DIR)
	$(PE_CC) $(PE_CFLAGS) -o $@ ngx_core.c ngx_params.c nvngx.def $(PE_LDFLAGS)
	$(STAMP_BUILTIN) $@

$(BUILD_DIR)/_nvngx.dll: ngx_core.c ngx_params.c nvngx_abi.h _nvngx.def | $(BUILD_DIR)
	$(PE_CC) $(PE_CFLAGS) -o $@ ngx_core.c ngx_params.c _nvngx.def $(PE_LDFLAGS)
	$(STAMP_BUILTIN) $@

check: $(BUILD_DIR)/test_ngx_params
	./$(BUILD_DIR)/test_ngx_params

$(BUILD_DIR)/test_ngx_params: test_ngx_params.c ngx_params.c nvngx_abi.h | $(BUILD_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -o $@ test_ngx_params.c ngx_params.c

clean:
	rm -rf $(BUILD_DIR)
