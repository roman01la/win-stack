CC = xcrun clang
CFLAGS = -arch x86_64 -arch arm64 -O2 -std=c11 -mmacosx-version-min=15.0 -Wall -Wextra -Werror
BUILD = build

.PHONY: all check clean

all: $(BUILD)/libwine_hags_shim.dylib

check: all
	lipo -archs $(BUILD)/libwine_hags_shim.dylib | grep -q "x86_64"
	lipo -archs $(BUILD)/libwine_hags_shim.dylib | grep -q "arm64"

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libwine_hags_shim.dylib: wine_hags_shim.c | $(BUILD)
	$(CC) $(CFLAGS) -dynamiclib -install_name @rpath/libwine_hags_shim.dylib $< -o $@
	codesign --force --sign - --timestamp=none $@

clean:
	rm -rf $(BUILD)
