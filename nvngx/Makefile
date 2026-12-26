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

# Native-override PE DLLs (rtx5070-env.sh sets nvngx,_nvngx=n; do NOT stamp
# "Wine builtin DLL" or Wine will reject them under native-only overrides).
$(BUILD_DIR)/nvngx.dll: ngx_core.c ngx_params.c nvngx_abi.h nvngx.def | $(BUILD_DIR)
	$(PE_CC) $(PE_CFLAGS) -o $@ ngx_core.c ngx_params.c nvngx.def $(PE_LDFLAGS)

$(BUILD_DIR)/_nvngx.dll: ngx_core.c ngx_params.c nvngx_abi.h _nvngx.def | $(BUILD_DIR)
	$(PE_CC) $(PE_CFLAGS) -o $@ ngx_core.c ngx_params.c _nvngx.def $(PE_LDFLAGS)

check: $(BUILD_DIR)/test_ngx_params
	./$(BUILD_DIR)/test_ngx_params

$(BUILD_DIR)/test_ngx_params: test_ngx_params.c ngx_params.c nvngx_abi.h | $(BUILD_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -o $@ test_ngx_params.c ngx_params.c

clean:
	rm -rf $(BUILD_DIR)
