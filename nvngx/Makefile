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

# Unstamped native MinGW PE DLLs signed with a local Authenticode cert so
# Streamline NGX's CryptQueryObject + WinVerifyTrust check passes cleanly.
$(BUILD_DIR)/nvngx.dll: ngx_core.c ngx_params.c nvngx_abi.h nvngx.def sign_pe_authenticode.py | $(BUILD_DIR)
	$(PE_CC) $(PE_CFLAGS) -o $@ ngx_core.c ngx_params.c nvngx.def $(PE_LDFLAGS)
	python3 sign_pe_authenticode.py --key $(BUILD_DIR)/ngx_sign.key --cert $(BUILD_DIR)/ngx_root.cer $@

$(BUILD_DIR)/_nvngx.dll: ngx_core.c ngx_params.c nvngx_abi.h _nvngx.def sign_pe_authenticode.py | $(BUILD_DIR)
	$(PE_CC) $(PE_CFLAGS) -o $@ ngx_core.c ngx_params.c _nvngx.def $(PE_LDFLAGS)
	python3 sign_pe_authenticode.py --key $(BUILD_DIR)/ngx_sign.key --cert $(BUILD_DIR)/ngx_root.cer $@

$(BUILD_DIR)/test_wintrust_pe.exe: test_wintrust_pe.c | $(BUILD_DIR)
	$(PE_CC) $(PE_CFLAGS) -o $@ test_wintrust_pe.c -lcrypt32 -lwintrust

check: $(BUILD_DIR)/test_ngx_params
	./$(BUILD_DIR)/test_ngx_params

$(BUILD_DIR)/test_ngx_params: test_ngx_params.c ngx_params.c nvngx_abi.h | $(BUILD_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -o $@ test_ngx_params.c ngx_params.c

clean:
	rm -rf $(BUILD_DIR)
