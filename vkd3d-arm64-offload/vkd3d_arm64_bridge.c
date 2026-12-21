/*
 * vkd3d_arm64_bridge.c — Wine 11 builtin PE forwarding VKD3D-Proton DXBC/DXIL
 * compilation requests into macOS x86_64 vkd3d_arm64_bridge.so -> native arm64 nvk-vkd.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>

#include "vkd3d_arm64_proto.h"

extern IMAGE_DOS_HEADER __ImageBase;

typedef int32_t  NTSTATUS;
typedef uint64_t unixlib_handle_t;
typedef NTSTATUS (WINAPI *pfn_NtQueryVirtualMemory)(
   HANDLE, PVOID, uint32_t, PVOID, SIZE_T, PSIZE_T);
typedef NTSTATUS (WINAPI *unix_call_dispatcher_t)(
   unixlib_handle_t, unsigned int, void *);

#define MemoryWineUnixFuncs 1000U

static INIT_ONCE              g_init_once = INIT_ONCE_STATIC_INIT;
static unixlib_handle_t       g_unix_handle = 0;
static unix_call_dispatcher_t g_unix_dispatch = NULL;
static volatile LONG64        g_hits = 0;

static BOOL CALLBACK init_unix(PINIT_ONCE once, PVOID param, PVOID *ctx) {
   (void)once; (void)param; (void)ctx;
   HMODULE ntdll = GetModuleHandleA("ntdll.dll");
   if (!ntdll) return TRUE;
   pfn_NtQueryVirtualMemory pNtQVM =
      (pfn_NtQueryVirtualMemory)(void *)GetProcAddress(ntdll, "NtQueryVirtualMemory");
   unix_call_dispatcher_t *pdisp =
      (unix_call_dispatcher_t *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher");
   if (!pNtQVM || !pdisp || !*pdisp) return TRUE;
   unixlib_handle_t h = 0;
   if (pNtQVM((HANDLE)(intptr_t)-1, &__ImageBase, MemoryWineUnixFuncs,
              &h, sizeof(h), NULL) == 0 && h != 0) {
      g_unix_handle = h;
      g_unix_dispatch = *pdisp;
   }
   return TRUE;
}

int __cdecl vkd3d_arm64_bridge_call(uint32_t op, const void *req, uint32_t req_len,
                                    void **out_resp, uint32_t *out_resp_len) {
   if (!out_resp || !out_resp_len) return -1;
   *out_resp = NULL;
   *out_resp_len = 0;
   InitOnceExecuteOnce(&g_init_once, init_unix, NULL, NULL);
   if (!g_unix_dispatch || !g_unix_handle)
      return -38; /* -ENOSYS */

   struct vkd3d_arm64_unix_call_args args;
   args.op = op;
   args.req_len = req_len;
   args.req_ptr = (uint64_t)(uintptr_t)req;
   args.resp_ptr = 0;
   args.resp_len = 0;
   args.status = -1;

   NTSTATUS st = g_unix_dispatch(g_unix_handle, VKD3D_ARM64_UOP_CALL, &args);
   if (st != 0 || args.status != 0)
      return args.status ? args.status : -1;

   InterlockedIncrement64(&g_hits);
   *out_resp = (void *)(uintptr_t)args.resp_ptr;
   *out_resp_len = args.resp_len;
   return 0;
}

void __cdecl vkd3d_arm64_bridge_free(void *ptr) {
   if (!ptr || !g_unix_dispatch || !g_unix_handle) return;
   struct vkd3d_arm64_unix_free_args args;
   args.resp_ptr = (uint64_t)(uintptr_t)ptr;
   g_unix_dispatch(g_unix_handle, VKD3D_ARM64_UOP_FREE, &args);
}

uint64_t __cdecl vkd3d_arm64_bridge_hit_count(void) {
   return (uint64_t)InterlockedCompareExchange64(&g_hits, 0, 0);
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) {
   (void)inst; (void)reason; (void)reserved;
   return TRUE;
}
