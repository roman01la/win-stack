CC = x86_64-w64-mingw32-gcc
CFLAGS = -O2 -Wall -Wextra
VULKAN_INC ?= $(if $(wildcard ../../mesa-nvk-macos/include/vulkan/vulkan_core.h),../../mesa-nvk-macos/include,/opt/homebrew/include)

TARGETS = dx11_rtx5070_test.exe dx12_rtx5070_test.exe cuda_rtx5070_test.exe

.PHONY: all clean

all: $(TARGETS)

dx11_rtx5070_test.exe: dx11_rtx5070_test.c dx_verify.h
	$(CC) $(CFLAGS) -idirafter "$(VULKAN_INC)" -o $@ $< -ld3d11 -ldxgi -lm

dx12_rtx5070_test.exe: dx12_rtx5070_test.c dx_verify.h
	$(CC) $(CFLAGS) -idirafter "$(VULKAN_INC)" -o $@ $< -ld3d12 -ldxgi -lm

cuda_rtx5070_test.exe: cuda_rtx5070_test.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS) *.bmp *.cache.write
