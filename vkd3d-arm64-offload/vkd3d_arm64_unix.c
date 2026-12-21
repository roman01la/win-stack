/*
 * vkd3d_arm64_unix.c — macOS x86_64 Wine Unix-callout backend for
 * vkd3d_arm64_bridge.dll. Connects to native arm64 nvk-vkd over AF_UNIX.
 */
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "../vk-arm64-thunk/vk_thunk_proto.h"
#include "vkd3d_arm64_proto.h"

typedef uint32_t NTSTATUS;
typedef NTSTATUS (*unixlib_entry_t)(void *args);
#define STATUS_SUCCESS ((NTSTATUS)0x00000000U)

#define VKD3D_SOCK_POOL 8U

struct vkd3d_sock_slot {
   pthread_mutex_t lock;
   int             fd;
   char            path[128];
};

static struct vkd3d_sock_slot g_slots[VKD3D_SOCK_POOL] = {
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
   { PTHREAD_MUTEX_INITIALIZER, -1, "" },
};
static uint32_t g_rr = 0;

static int connect_slot_locked(struct vkd3d_sock_slot *slot) {
   const char *sp = getenv("NVK_VKD_SOCK");
   if (!sp || !sp[0]) sp = NVK_VKD_DEFAULT_SOCK;
   if (slot->fd >= 0 && strcmp(slot->path, sp) == 0)
      return 0;
   if (slot->fd >= 0) { close(slot->fd); slot->fd = -1; }

   int fd = socket(AF_UNIX, SOCK_STREAM, 0);
   if (fd < 0) return -errno;
   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   addr.sun_family = AF_UNIX;
   if (strlcpy(addr.sun_path, sp, sizeof(addr.sun_path)) >= sizeof(addr.sun_path)) {
      close(fd);
      return -ENAMETOOLONG;
   }
   if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
      int err = -errno;
      close(fd);
      return err;
   }
   nvk_vkd_tune_sock(fd);
   slot->fd = fd;
   strlcpy(slot->path, sp, sizeof(slot->path));
   return 0;
}

static struct vkd3d_sock_slot *acquire_slot(void) {
   uint32_t start = __atomic_fetch_add(&g_rr, 1U, __ATOMIC_RELAXED) % VKD3D_SOCK_POOL;
   for (uint32_t i = 0; i < VKD3D_SOCK_POOL; i++) {
      uint32_t idx = (start + i) % VKD3D_SOCK_POOL;
      if (pthread_mutex_trylock(&g_slots[idx].lock) == 0)
         return &g_slots[idx];
   }
   pthread_mutex_lock(&g_slots[start].lock);
   return &g_slots[start];
}

static NTSTATUS op_call(void *raw) {
   struct vkd3d_arm64_unix_call_args *a = (struct vkd3d_arm64_unix_call_args *)raw;
   a->resp_ptr = 0;
   a->resp_len = 0;
   if (a->req_len > NVK_VKD_MAX_PAYLOAD || (a->req_len > 0 && a->req_ptr == 0)) {
      a->status = -EINVAL;
      return STATUS_SUCCESS;
   }

   struct vkd3d_sock_slot *slot = acquire_slot();
   int rc = connect_slot_locked(slot);
   if (rc != 0) {
      pthread_mutex_unlock(&slot->lock);
      a->status = rc;
      return STATUS_SUCCESS;
   }

   struct nvk_vkd_hdr hdr = {
      .magic = NVK_VKD_MAGIC,
      .op = a->op,
      .payload_len = a->req_len,
      .status = 0,
   };
   rc = nvk_vkd_send_msg(slot->fd, &hdr, (const void *)(uintptr_t)a->req_ptr, -1);
   if (rc != 0) {
      close(slot->fd); slot->fd = -1;
      /* One reconnect retry in case daemon restarted */
      if (connect_slot_locked(slot) == 0)
         rc = nvk_vkd_send_msg(slot->fd, &hdr, (const void *)(uintptr_t)a->req_ptr, -1);
   }
   if (rc != 0) {
      if (slot->fd >= 0) { close(slot->fd); slot->fd = -1; }
      pthread_mutex_unlock(&slot->lock);
      a->status = rc;
      return STATUS_SUCCESS;
   }

   struct nvk_vkd_hdr rh;
   rc = nvk_vkd_recv_hdr(slot->fd, &rh, NULL);
   if (rc != 0) {
      close(slot->fd); slot->fd = -1;
      pthread_mutex_unlock(&slot->lock);
      a->status = rc;
      return STATUS_SUCCESS;
   }
   uint8_t *buf = NULL;
   if (rh.payload_len > 0) {
      buf = (uint8_t *)malloc(rh.payload_len);
      if (!buf) {
         close(slot->fd); slot->fd = -1;
         pthread_mutex_unlock(&slot->lock);
         a->status = -ENOMEM;
         return STATUS_SUCCESS;
      }
      rc = nvk_vkd_recv_exact(slot->fd, buf, rh.payload_len, NULL);
      if (rc != 0) {
         free(buf);
         close(slot->fd); slot->fd = -1;
         pthread_mutex_unlock(&slot->lock);
         a->status = rc;
         return STATUS_SUCCESS;
      }
   }
   pthread_mutex_unlock(&slot->lock);

   if (rh.status != 0) {
      free(buf);
      a->status = rh.status;
      return STATUS_SUCCESS;
   }
   a->resp_ptr = (uint64_t)(uintptr_t)buf;
   a->resp_len = rh.payload_len;
   a->status = 0;
   return STATUS_SUCCESS;
}

static NTSTATUS op_free(void *raw) {
   struct vkd3d_arm64_unix_free_args *a = (struct vkd3d_arm64_unix_free_args *)raw;
   free((void *)(uintptr_t)a->resp_ptr);
   return STATUS_SUCCESS;
}

__attribute__((visibility("default")))
const unixlib_entry_t __wine_unix_call_funcs[VKD3D_ARM64_UOP_COUNT] = {
   [VKD3D_ARM64_UOP_CALL] = op_call,
   [VKD3D_ARM64_UOP_FREE] = op_free,
};
