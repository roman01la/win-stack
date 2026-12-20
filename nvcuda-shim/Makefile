CC = x86_64-w64-mingw32-gcc
CFLAGS = -O2 -Wall -Wextra
LDFLAGS = -shared -Wl,--kill-at -lws2_32
INSTALL_DIR = ../sikarugir-rtx5070-dlls/x86_64-windows

all: nvcuda.dll

nvcuda.dll: nvcuda.c nvcuda.def
	$(CC) $(CFLAGS) -o $@ nvcuda.c nvcuda.def $(LDFLAGS)

install: nvcuda.dll
	mkdir -p $(INSTALL_DIR)
	cp nvcuda.dll $(INSTALL_DIR)/nvcuda.dll

clean:
	rm -f nvcuda.dll
