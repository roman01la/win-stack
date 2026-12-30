/*
 * vk_thunk_proto.h
 *
 * Wire protocol and shared-memory ring constants for the x86_64 -> native arm64
 * Mesa NVK + VKD3D-Proton host thunk (nvk-vkd).
 *
 * Both x86_64-apple-darwin and arm64-apple-darwin are little-endian LP64 with
 * identical Vulkan ABI struct sizes and field alignments.
 */
#ifndef VK_THUNK_PROTO_H
#define VK_THUNK_PROTO_H 1

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#define NVK_VKD_MAGIC         0x4E565644U /* "NVVD" */
#define NVK_VKD_PROTO_VER     1U
#define NVK_VKD_DEFAULT_SOCK  "/tmp/nvk_vkd.sock"
#define NVK_VKD_MAX_PAYLOAD   (64U * 1024U * 1024U)

/* Shared device ring slab: 15 command-pool SPSC rings + 1 async-control ring,
 * each 4 MB (data) + 4 KB (header) -> ~64 MB total, unlinked POSIX shm. */
#define NVK_VKD_CMD_RING_SLOTS   15U
#define NVK_VKD_CTRL_RING_SLOT   15U
#define NVK_VKD_TOTAL_RING_SLOTS 16U
#define NVK_VKD_RING_HDR_SIZE    4096U
#define NVK_VKD_RING_DATA_SIZE   (4U * 1024U * 1024U)
#define NVK_VKD_RING_SLOT_SIZE   (NVK_VKD_RING_HDR_SIZE + NVK_VKD_RING_DATA_SIZE)
#define NVK_VKD_RING_SLAB_SIZE   ((uint64_t)NVK_VKD_TOTAL_RING_SLOTS * NVK_VKD_RING_SLOT_SIZE)
#define NVK_VKD_PROMO_MAGIC      0x4E565052U /* "NVPR" */
#define NVK_VKD_PROMO_MAX_SLOTS  63U
#define NVK_VKD_PROMO_SHM_SIZE   (256U * 1024U)
#define NVK_VKD_RING_TOTAL_SHM_SIZE (NVK_VKD_RING_SLAB_SIZE + NVK_VKD_PROMO_SHM_SIZE)
#define NVK_VKD_RING_MAGIC       0x4E565247U /* "NVRG" */
#define NVK_VKD_RING_MAX_REC     (NVK_VKD_RING_DATA_SIZE / 2U)

/* Ring record special ops */
#define NVK_VKD_REC_WRAP         0U
#define NVK_VKD_REC_SYNC_MARKER  0xFFFFFFFFU
#define NVK_VKD_REC_HINT_BDA_VA  0xFFFF003DU

struct nvk_vkd_bda_hint_rec {
   uint64_t va;
   uint32_t weight;
   uint32_t _pad;
};

/* AF_UNIX Control RPC opcodes */
enum nvk_vkd_op {
   NVK_VKD_OP_PING                     = 1,
   NVK_VKD_OP_HELLO                    = 2,
   NVK_VKD_OP_JOIN_SESSION             = 3,
   NVK_VKD_OP_VK_CALL                  = 10,
   NVK_VKD_OP_SETUP_DEV_RING           = 20,
   NVK_VKD_OP_BIND_CMD_POOL_RING       = 21,
   NVK_VKD_OP_UNBIND_CMD_POOL_RING     = 22,
   NVK_VKD_OP_DRAIN_RING_SYNC          = 23,
   NVK_VKD_OP_SETUP_DIRECT_BRIDGE      = 24,
   NVK_VKD_OP_WAKE_GUEST               = 25,
   NVK_VKD_OP_SET_APP_CACHE            = 26,

   /* Host bridge introspection for zero-IPC client fast paths */
   NVK_VKD_OP_BRIDGE_QUERY_DEVICE      = 30,
   NVK_VKD_OP_BRIDGE_QUERY_MEM         = 31,
   NVK_VKD_OP_BRIDGE_QUERY_IVIEW       = 32,
   NVK_VKD_OP_BRIDGE_QUERY_SAMPLER     = 33,
   NVK_VKD_OP_BRIDGE_QUERY_SEM         = 34,
   NVK_VKD_OP_BRIDGE_DUP_SEM_POOL      = 35,

   /* Cross-process zero-copy CAMetalLayer WSI */
   NVK_VKD_OP_WSI_CREATE_SWAPCHAIN     = 40,
   NVK_VKD_OP_WSI_ACQUIRE              = 41,
   NVK_VKD_OP_WSI_PRESENT              = 42,
   NVK_VKD_OP_WSI_DESTROY_SWAPCHAIN    = 43,

   /* VKD3D-Proton DXBC/DXIL -> SPIR-V native arm64 shader offload */
   NVK_VKD_OP_VKD3D_COMPILE_DXIL       = 50,
   NVK_VKD_OP_VKD3D_COMPILE_DXIL_EXPORT = 51,
};

struct nvk_vkd_hdr {
   uint32_t magic;
   uint32_t op;
   uint32_t payload_len;
   int32_t  status; /* 0 = OK, else negative errno */
};

struct nvk_vkd_hello_req {
   uint32_t version;
   uint32_t client_is_arm64;
   uint32_t client_translated;
   uint32_t _pad;
};

struct nvk_vkd_hello_resp {
   uint32_t version;
   uint32_t icd_version;
   uint32_t server_is_arm64;
   uint32_t server_translated;
   uint32_t has_host_bridge;
   uint32_t has_vkd3d_shader;
   uint64_t session_id;
};

struct nvk_vkd_join_req {
   uint64_t session_id;
};

struct nvk_vkd_ring_setup_req {
   uint64_t device;
};

struct nvk_vkd_ring_setup_resp {
   uint64_t total_size;
   uint32_t slot_count;
   uint32_t slot_size;
   uint32_t hdr_size;
   uint32_t data_size;
};

/* Direct shared-memory VM RPC bridge (bypassing AF_UNIX hop for nvidia-linux backend) */
struct nvk_vkd_direct_bridge_resp {
   uint64_t ctrl_size;
   uint32_t num_chans;
   uint32_t chan_off;
   uint32_t chan_stride;
   uint32_t max_pay;
   uint32_t big_off;
   uint32_t big_size;
};

struct nvk_vkd_direct_ctrl_hdr {
   volatile uint32_t magic;
   uint32_t          version;
   volatile uint32_t guest_ready;
   volatile uint32_t host_stop;
   uint64_t          ram_base;
   uint64_t          ram_size;
   volatile uint32_t ring_active;
   volatile uint32_t chan_mask;
   volatile uint32_t guest_wake_mask;
   volatile uint32_t prof_flags;      /* bit 0: NV_D3D12_PROF enabled from host */
   uint32_t          _pad[10];
};

struct nvk_vkd_direct_chan_hdr {
   volatile uint32_t state;
   uint32_t          op;
   uint64_t          session_id;
   uint32_t          req_len;
   uint32_t          resp_len;
   int32_t           status;
   uint32_t          use_big;
   uint32_t          resp_fd_kind;
   volatile uint32_t guest_sleeping;
   volatile uint32_t host_sleeping;
   uint32_t          _pad[13];
};

struct nvk_vkd_bind_pool_req {
   uint64_t device;
   uint64_t cmd_pool;
   uint32_t slot;
   uint32_t _pad;
};

struct nvk_vkd_drain_ring_req {
   uint64_t device;
   uint32_t slot;
   uint32_t _pad;
};

/* Mirror of nvk_macos_host_bridge.h structs (identical LP64 layout) */
#define NVK_THUNK_MEM_DEVICE_ONLY 0U
#define NVK_THUNK_MEM_GART        1U
#define NVK_THUNK_MEM_BAR1        2U
#define NVK_THUNK_MEM_VRAM_SHADOW 3U

struct nvk_thunk_dev_bridge_info {
   uint32_t cls_eng3d;
   uint32_t min_cbuf_alignment;
   uint32_t min_ssbo_alignment;
   uint32_t ssbo_bounds_check_alignment;
   uint32_t max_cbuf_size;
   uint32_t cbuf_mode;
   uint32_t sampled_desc_size;
   uint32_t storage_desc_size;
   uint32_t buffer_desc_size;
   uint32_t as_desc_size;
   uint32_t sem_irq_epoch_offset;
   uint32_t shadow_chunk_shift;
};

struct nvk_thunk_mem_bridge_req {
   uint64_t device;
   uint64_t memory;
   uint32_t want_fd;
   uint32_t _pad;
};

struct nvk_thunk_mem_bridge_info {
   uint32_t kind;
   uint32_t slab_id;
   uint64_t size_B;
   uint64_t slab_off;
   uint64_t slab_size;
   uint64_t bar1_off;
   uint64_t shadow_shm_total_B;
   uint64_t shadow_ext_meta_off;
   uint32_t shadow_num_chunks;
   uint32_t shadow_dirty_words;
};

struct nvk_thunk_shadow_ext_meta {
   uint32_t magic; /* 0x4E565348U */
   uint32_t num_chunks;
   uint32_t dirty_words;
   uint32_t has_dirty;
   uint64_t dirty_bits[];
};
#define NVK_THUNK_SHADOW_META_MAGIC 0x4E565348U

/* Shared cross-process promotion table (appended at offset NVK_VKD_RING_SLAB_SIZE).
 * Mirrors nvk_macos_host_bridge.c struct nvk_bridge_promo_table. */
struct nvk_vkd_promo_slot {
   uint32_t state; /* 0 = empty, 1 = promoted, 2 = demoted */
   uint32_t flags;
   uint64_t mem_handle;
   uint64_t va_addr;
   uint64_t size_B;
   struct nvk_thunk_shadow_ext_meta ext;
   uint64_t dirty_bits_storage[64];
   uint8_t  _pad[4096 - 32 - 16 - 512];
};

struct nvk_vkd_promo_table {
   uint32_t magic;
   uint32_t epoch;
   uint32_t slot_count;
   uint32_t _pad_hdr[1021];
   struct nvk_vkd_promo_slot slots[NVK_VKD_PROMO_MAX_SLOTS];
};

_Static_assert(sizeof(struct nvk_vkd_promo_slot) == 4096, "promo slot size");
_Static_assert(sizeof(struct nvk_vkd_promo_table) == NVK_VKD_PROMO_SHM_SIZE, "promo table size");

struct nvk_thunk_iview_bridge_req {
   uint64_t device;
   uint64_t view;
};

struct nvk_thunk_iview_bridge_info {
   uint8_t  plane_count;
   uint8_t  _pad[3];
   uint32_t sampled_desc_index[3];
   uint32_t storage_desc_index;
};

struct nvk_thunk_sampler_bridge_req {
   uint64_t device;
   uint64_t sampler;
};

struct nvk_thunk_sampler_bridge_info {
   uint8_t  plane_count;
   uint8_t  _pad[3];
   uint32_t desc_index[3];
};

struct nvk_thunk_sem_bridge_req {
   uint64_t device;
   uint64_t semaphore;
};

struct nvk_thunk_sem_bridge_resp {
   uint32_t sem_id;
   uint32_t _pad;
};

struct nvk_thunk_sem_pool_resp {
   uint64_t sem_size;
};

/* Cross-process CAMetalLayer swapchain RPC payloads */
#define NVK_VKD_WSI_MAX_IMAGES 8U

struct nvk_vkd_wsi_create_req {
   uint64_t device;
   uint32_t width;
   uint32_t height;
   uint32_t min_image_count;
   uint32_t format;      /* VkFormat */
   uint32_t color_space; /* VkColorSpaceKHR */
   uint32_t image_usage; /* VkImageUsageFlags */
   uint32_t present_mode;
   uint32_t composite_alpha;
   uint32_t image_sharing_mode;
   uint32_t swapchain_flags; /* VkSwapchainCreateFlagsKHR */
};

#define NVK_VKD_WSI_FLAG_PACK_422 (1U << 0)
#define NVK_VKD_WSI_FLAG_SRGB     (1U << 1)

struct nvk_vkd_wsi_create_resp {
   int32_t  vk_result;
   uint32_t image_count;
   uint64_t swapchain_id;
   uint64_t present_sem;
   uint32_t present_sem_id;
   uint32_t row_pitch;
   uint64_t images[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t staging_bufs[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t staging_mems[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t staging_size;
   uint32_t wsi_flags;
   uint32_t _wsi_pad;
};

struct nvk_vkd_wsi_acquire_req {
   uint64_t device;
   uint64_t swapchain_id;
   uint64_t timeout;
   uint64_t semaphore;
   uint64_t fence;
};

struct nvk_vkd_wsi_acquire_resp {
   int32_t  vk_result;
   uint32_t image_index;
};

struct nvk_vkd_wsi_present_req {
   uint64_t device;
   uint64_t queue;
   uint64_t swapchain_id;
   uint32_t image_index;
   uint32_t wait_sem_count;
   uint64_t present_fence;
   /* Followed by uint64_t wait_sems[wait_sem_count] */
};

struct nvk_vkd_wsi_present_resp {
   int32_t  vk_result;
   uint32_t _pad;
   uint64_t present_seq;
};

struct nvk_vkd_wsi_destroy_req {
   uint64_t device;
   uint64_t swapchain_id;
};

/* Socket framing helpers (handles SCM_RIGHTS FD passing) */
static inline void nvk_vkd_tune_sock(int fd) {
#ifdef SO_NOSIGPIPE
   int one = 1;
   setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
   int buf_sz = 1024 * 1024;
   setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
   setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

static inline int nvk_vkd_send_msg(int fd, const struct nvk_vkd_hdr *hdr,
                                   const void *payload, int send_fd) {
   struct iovec iov[2];
   int iovcnt = 1;
   iov[0].iov_base = (void *)hdr;
   iov[0].iov_len = sizeof(*hdr);
   if (hdr->payload_len > 0 && payload != NULL) {
      iov[1].iov_base = (void *)payload;
      iov[1].iov_len = hdr->payload_len;
      iovcnt = 2;
   }

   int sent_fd = 0;
   size_t total = sizeof(*hdr) + (iovcnt == 2 ? hdr->payload_len : 0);
   size_t done = 0;
   while (done < total) {
      struct msghdr msg;
      char cmsg_buf[CMSG_SPACE(sizeof(int))];
      msg.msg_name = NULL;
      msg.msg_namelen = 0;
      msg.msg_flags = 0;

      struct iovec rem[2];
      int rcnt = 0;
      size_t skip = done;
      for (int i = 0; i < iovcnt; i++) {
         if (skip >= iov[i].iov_len) {
            skip -= iov[i].iov_len;
            continue;
         }
         rem[rcnt].iov_base = (uint8_t *)iov[i].iov_base + skip;
         rem[rcnt].iov_len = iov[i].iov_len - skip;
         skip = 0;
         rcnt++;
      }
      msg.msg_iov = rem;
      msg.msg_iovlen = rcnt;

      if (send_fd >= 0 && !sent_fd) {
         msg.msg_control = cmsg_buf;
         msg.msg_controllen = sizeof(cmsg_buf);
         struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
         cmsg->cmsg_level = SOL_SOCKET;
         cmsg->cmsg_type = SCM_RIGHTS;
         cmsg->cmsg_len = CMSG_LEN(sizeof(int));
         int fd_copy = send_fd;
         __builtin_memcpy(CMSG_DATA(cmsg), &fd_copy, sizeof(int));
         msg.msg_controllen = cmsg->cmsg_len;
      } else {
         msg.msg_control = NULL;
         msg.msg_controllen = 0;
      }

      ssize_t n = sendmsg(fd, &msg, 0);
      if (n < 0) {
         if (errno == EINTR)
            continue;
         return -errno;
      }
      if (n == 0)
         return -EPIPE;
      sent_fd = 1;
      done += (size_t)n;
   }
   return 0;
}

static inline int nvk_vkd_recv_exact(int fd, void *buf, size_t len, int *out_fd) {
   uint8_t *p = (uint8_t *)buf;
   size_t got = 0;
   while (got < len) {
      struct iovec iov = { .iov_base = p + got, .iov_len = len - got };
      char cmsg_buf[CMSG_SPACE(sizeof(int))];
      struct msghdr msg;
      msg.msg_name = NULL;
      msg.msg_namelen = 0;
      msg.msg_iov = &iov;
      msg.msg_iovlen = 1;
      msg.msg_control = out_fd ? cmsg_buf : NULL;
      msg.msg_controllen = out_fd ? sizeof(cmsg_buf) : 0;
      msg.msg_flags = 0;

      ssize_t n = recvmsg(fd, &msg, 0);
      if (n < 0) {
         if (errno == EINTR)
            continue;
         return -errno;
      }
      if (n == 0)
         return -EPIPE;
      if (out_fd) {
         for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm != NULL;
              cm = CMSG_NXTHDR(&msg, cm)) {
            if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
                cm->cmsg_len >= CMSG_LEN(sizeof(int))) {
               int rfd = -1;
               __builtin_memcpy(&rfd, CMSG_DATA(cm), sizeof(int));
               if (*out_fd < 0)
                  *out_fd = rfd;
               else if (rfd >= 0)
                  close(rfd);
            }
         }
      }
      got += (size_t)n;
   }
   return 0;
}

static inline int nvk_vkd_recv_hdr(int fd, struct nvk_vkd_hdr *hdr, int *out_fd) {
   if (out_fd)
      *out_fd = -1;
   int rc = nvk_vkd_recv_exact(fd, hdr, sizeof(*hdr), out_fd);
   if (rc != 0)
      return rc;
   if (hdr->magic != NVK_VKD_MAGIC || hdr->payload_len > NVK_VKD_MAX_PAYLOAD) {
      if (out_fd && *out_fd >= 0) {
         close(*out_fd);
         *out_fd = -1;
      }
      return -EPROTO;
   }
   return 0;
}

/* Generic vk call wire header (used on both control RPC and SPSC ring) */
struct nvk_vk_call_hdr {
   uint32_t opcode;      /* Generated VK_THUNK_FN_* ID */
   uint32_t payload_len; /* Bytes of packed args+arena following this header */
};

struct nvk_vk_resp_hdr {
   int64_t  ret_val;     /* Return value (VkResult/VkBool32/uint64_t/VkDeviceAddress) */
   uint32_t payload_len; /* Bytes of output arena following this header */
   uint32_t _pad;
};

_Static_assert(sizeof(void *) == 8, "LP64 required");
_Static_assert(sizeof(struct nvk_vkd_hdr) == 16, "hdr size");
_Static_assert(sizeof(struct nvk_thunk_mem_bridge_info) == 64, "mem bridge info size");

#endif /* VK_THUNK_PROTO_H */
