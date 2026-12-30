#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
   uint32_t hAdapter;
   LUID     AdapterLuid;
   uint32_t NumOfSources;
   BOOL     bPresentMoveRegionsPreferred;
} D3DKMT_ADAPTERINFO;

typedef struct {
   uint32_t           NumAdapters;
   D3DKMT_ADAPTERINFO *pAdapters;
} D3DKMT_ENUMADAPTERS2;

typedef struct {
   uint32_t hAdapter;
   uint32_t Type;
   void    *pPrivateDriverData;
   uint32_t PrivateDriverDataSize;
} D3DKMT_QUERYADAPTERINFO;

typedef struct {
   uint32_t PhysicalAdapterIndex;
   uint32_t VendorID;
   uint32_t DeviceID;
   uint32_t SubVendorID;
   uint32_t SubSystemID;
   uint32_t RevisionID;
   uint32_t BusType;
} D3DKMT_QUERY_DEVICE_IDS;

typedef uint32_t (WINAPI *pfn_enum2_t)(D3DKMT_ENUMADAPTERS2 *);
typedef uint32_t (WINAPI *pfn_qai_t)(const D3DKMT_QUERYADAPTERINFO *);

int main(void) {
   HMODULE gdi = LoadLibraryA("gdi32.dll");
   pfn_enum2_t enum2 = (pfn_enum2_t)GetProcAddress(gdi, "D3DKMTEnumAdapters2");
   pfn_qai_t qai = (pfn_qai_t)GetProcAddress(gdi, "D3DKMTQueryAdapterInfo");
   if (!enum2 || !qai) {
      printf("FAIL: missing D3DKMT exports (enum2=%p qai=%p)\n", enum2, qai);
      return 1;
   }
   D3DKMT_ENUMADAPTERS2 ea = { 0, NULL };
   uint32_t st = enum2(&ea);
   printf("EnumAdapters2(count): st=0x%08x NumAdapters=%u\n", st, ea.NumAdapters);
   if (st != 0 || ea.NumAdapters == 0) return 2;
   D3DKMT_ADAPTERINFO infos[16];
   memset(infos, 0, sizeof(infos));
   ea.pAdapters = infos;
   if (ea.NumAdapters > 16) ea.NumAdapters = 16;
   st = enum2(&ea);
   printf("EnumAdapters2(list):  st=0x%08x hAdapter=0x%x LUID=%lu:%ld\n",
          st, infos[0].hAdapter, (unsigned long)infos[0].AdapterLuid.LowPart, (long)infos[0].AdapterLuid.HighPart);
   if (st != 0 || infos[0].hAdapter == 0) return 3;

   uint32_t h = infos[0].hAdapter;
   uint32_t v = 0;
   D3DKMT_QUERYADAPTERINFO q = { h, 11, &v, 4 };
   st = qai(&q); printf("ADAPTERTYPE(11):      st=0x%08x val=0x%x\n", st, v);
   v = 0; q.Type = 13;
   st = qai(&q); printf("DRIVERVERSION(13):    st=0x%08x val=%u\n", st, v);
   v = 0; q.Type = 70;
   st = qai(&q); printf("WDDM_2_7_CAPS(70):    st=0x%08x val=0x%x (HwSchSupported=%u HwSchEnabled=%u)\n",
                        st, v, v & 1u, (v >> 1) & 1u);
   D3DKMT_QUERY_DEVICE_IDS ids;
   memset(&ids, 0, sizeof(ids));
   q.Type = 31; q.pPrivateDriverData = &ids; q.PrivateDriverDataSize = sizeof(ids);
   st = qai(&q); printf("DEVICE_IDS(31):       st=0x%08x vid=0x%04x did=0x%04x\n", st, ids.VendorID, ids.DeviceID);

   int ok = (st == 0 && ids.VendorID == 0x10de && (v & 0x3) == 0x3);
   printf("HAGS_SHIM_PASS=%s\n", ok ? "YES" : "NO");
   return ok ? 0 : 4;
}
