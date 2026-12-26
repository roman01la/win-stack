#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nouveau/cubin/nv_cubin.h"

int main(int argc, char **argv) {
   const char *dir = (argc > 1) ? argv[1] : NULL;
   if (!dir) {
      fprintf(stderr, "Usage: %s <nvk_cubin_sm120_dir>\n", argv[0]);
      return 2;
   }
   DIR *d = opendir(dir);
   if (!d) {
      perror("opendir");
      return 1;
   }
   struct dirent *de;
   unsigned ok = 0, fail = 0, funcs = 0, params = 0, const2 = 0;
   while ((de = readdir(d)) != NULL) {
      size_t len = strlen(de->d_name);
      if (len < 7 || strcmp(de->d_name + len - 6, ".cubin") != 0 || de->d_name[0] == '.')
         continue;
      char path[2048];
      snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
      FILE *fp = fopen(path, "rb");
      if (!fp) { fail++; continue; }
      fseek(fp, 0, SEEK_END);
      long sz = ftell(fp);
      fseek(fp, 0, SEEK_SET);
      if (sz <= 0) { fclose(fp); fail++; continue; }
      uint8_t *buf = malloc((size_t)sz);
      if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
         free(buf); fclose(fp); fail++; continue;
      }
      fclose(fp);
      struct nv_cubin_module mod;
      memset(&mod, 0, sizeof(mod));
      if (!nv_cubin_module_init(&mod, buf, (size_t)sz)) {
         fprintf(stderr, "FAIL parse: %s (%ld B)\n", de->d_name, sz);
         fail++;
      } else if (mod.sm != 120) {
         fprintf(stderr, "FAIL sm=%u (expected 120): %s\n", mod.sm, de->d_name);
         nv_cubin_module_fini(&mod);
         fail++;
      } else {
         ok++;
         funcs += mod.function_count;
         for (uint32_t i = 0; i < mod.function_count; i++) {
            params += mod.functions[i].param_info_count;
            if (mod.functions[i].const2_size > 0)
               const2++;
         }
         nv_cubin_module_fini(&mod);
      }
      free(buf);
   }
   closedir(d);
   printf("verify_dlss_cubins: ok=%u fail=%u funcs=%u params=%u const2=%u\n",
          ok, fail, funcs, params, const2);
   return (fail == 0 && ok > 0) ? 0 : 1;
}
