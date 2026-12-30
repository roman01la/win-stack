/*
 * vk_thunk_ring.h
 *
 * Lock-free cross-process SPSC shared-memory ring buffer for Apple Silicon
 * (128-byte cache-line separated write_pos / read_pos + os_sync_wait_on_address).
 */
#ifndef VK_THUNK_RING_H
#define VK_THUNK_RING_H 1

#include "vk_thunk_proto.h"

#include <os/os_sync_wait_on_address.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

struct nvk_vkd_ring_hdr {
   /* Producer-owned cache line */
   alignas(128) uint32_t magic;
   uint32_t data_size;
   uint32_t write_pos;
   uint32_t prod_waiting;

   /* Consumer-owned cache line */
   alignas(128) uint32_t read_pos;
   uint32_t cons_waiting;
   uint32_t closed;
   uint32_t _pad_cons;

   /* Per-VkQueue async submit completion counters (slot 7 consumer -> client) */
   alignas(128) uint64_t q_done[32];
};

_Static_assert(sizeof(struct nvk_vkd_ring_hdr) <= NVK_VKD_RING_HDR_SIZE,
               "ring header fits in 4 KB");

struct nvk_vkd_ring_rec {
   uint32_t opcode;      /* NVK_VKD_REC_WRAP, NVK_VKD_REC_SYNC_MARKER, or VK_THUNK_FN_* */
   uint32_t payload_len; /* Unpadded byte length of payload following this header */
   uint32_t rec_size;    /* Total 8-byte-aligned bytes consumed (including header + tail absorb) */
   uint32_t _pad;
};
_Static_assert(sizeof(struct nvk_vkd_ring_rec) == 16, "ring rec size");

struct nvk_vkd_ring_view {
   struct nvk_vkd_ring_hdr *hdr;
   uint8_t                 *data;
   uint32_t                 mask;
   uint32_t                 is_vm;
};

static inline struct nvk_vkd_ring_view nvk_vkd_ring_slot_view(uint8_t *slab_base, uint32_t slot) {
   uint8_t *base = slab_base + (size_t)slot * NVK_VKD_RING_SLOT_SIZE;
   struct nvk_vkd_ring_view v = {
      .hdr = (struct nvk_vkd_ring_hdr *)base,
      .data = base + NVK_VKD_RING_HDR_SIZE,
      .mask = NVK_VKD_RING_DATA_SIZE - 1U,
      .is_vm = 0U,
   };
   return v;
}

static inline void nvk_vkd_ring_init(struct nvk_vkd_ring_view v) {
   memset(v.hdr, 0, sizeof(*v.hdr));
   v.hdr->magic = NVK_VKD_RING_MAGIC;
   v.hdr->data_size = NVK_VKD_RING_DATA_SIZE;
}

static inline void nvk_vkd_cpu_pause(void) {
#if defined(__aarch64__)
   __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
   __asm__ volatile("pause" ::: "memory");
#endif
}

/* Producer: reserve contiguous space for a record of payload_len bytes.
 * Writes header + returns payload pointer; caller writes payload then calls
 * nvk_vkd_ring_commit(v, next_wp). Returns NULL if ring is closed or oversized. */
static inline void *nvk_vkd_ring_reserve(struct nvk_vkd_ring_view v,
                                         uint32_t opcode, uint32_t payload_len,
                                         uint32_t *out_next_wp) {
   if (!v.hdr || payload_len > NVK_VKD_RING_MAX_REC - sizeof(struct nvk_vkd_ring_rec))
      return NULL;

   const uint32_t data_size = NVK_VKD_RING_DATA_SIZE;
   const uint32_t mask = v.mask;
   uint32_t rec_size = (uint32_t)((sizeof(struct nvk_vkd_ring_rec) + payload_len + 7U) & ~7U);

   uint32_t wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
   uint32_t off = wp & mask;
   uint32_t tail_room = data_size - off;
   uint32_t pad_bytes = (tail_room < rec_size) ? tail_room : 0U;
   uint32_t post_tail = (pad_bytes > 0U) ? data_size : tail_room;
   uint32_t rem = post_tail - rec_size;
   if (rem > 0U && rem < sizeof(struct nvk_vkd_ring_rec))
      rec_size += rem;
   const uint32_t need = pad_bytes + rec_size;

   uint32_t spins = 0;
   for (;;) {
      if (__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE))
         return NULL;
      uint32_t rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE);
      uint32_t used = wp - rp;
      if (data_size - used >= need)
         break;
      if (spins < 512) {
         nvk_vkd_cpu_pause();
         spins++;
      } else {
         __atomic_store_n(&v.hdr->prod_waiting, 1U, __ATOMIC_SEQ_CST);
         rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_SEQ_CST);
         if (data_size - (wp - rp) < need &&
             !__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE)) {
            os_sync_wait_on_address_with_timeout(
               &v.hdr->read_pos, rp, sizeof(uint32_t),
               OS_SYNC_WAIT_ON_ADDRESS_SHARED,
               OS_CLOCK_MACH_ABSOLUTE_TIME, 1000000ULL);
         }
         __atomic_store_n(&v.hdr->prod_waiting, 0U, __ATOMIC_RELAXED);
      }
   }

   if (pad_bytes > 0U) {
      struct nvk_vkd_ring_rec *wrap = (struct nvk_vkd_ring_rec *)(v.data + off);
      wrap->opcode = NVK_VKD_REC_WRAP;
      wrap->payload_len = 0U;
      wrap->rec_size = pad_bytes;
      wrap->_pad = 0U;
      wp += pad_bytes;
      off = 0U;
   }

   struct nvk_vkd_ring_rec *rec = (struct nvk_vkd_ring_rec *)(v.data + off);
   rec->opcode = opcode;
   rec->payload_len = payload_len;
   rec->rec_size = rec_size;
   rec->_pad = 0U;
   *out_next_wp = wp + rec_size;
   return (void *)(rec + 1);
}

static inline void nvk_vkd_ring_commit(struct nvk_vkd_ring_view v, uint32_t next_wp) {
   __atomic_store_n(&v.hdr->write_pos, next_wp, __ATOMIC_RELEASE);
   if (!v.is_vm && __atomic_load_n(&v.hdr->cons_waiting, __ATOMIC_SEQ_CST)) {
      os_sync_wake_by_address_any(&v.hdr->write_pos, sizeof(uint32_t),
                                  OS_SYNC_WAKE_BY_ADDRESS_SHARED);
   }
}

static inline bool nvk_vkd_ring_write(struct nvk_vkd_ring_view v,
                                      uint32_t opcode, const void *payload,
                                      uint32_t payload_len) {
   uint32_t next_wp = 0;
   void *dst = nvk_vkd_ring_reserve(v, opcode, payload_len, &next_wp);
   if (!dst)
      return false;
   if (payload_len > 0 && payload != NULL)
      memcpy(dst, payload, payload_len);
   nvk_vkd_ring_commit(v, next_wp);
   return true;
}

/* Producer: atomically commit a contiguous pre-encoded batch of ring records.
 * Caller ensures batch_len is 8-byte aligned and last_rec_off points to the
 * final record header inside batch_data so tiny tail padding can be absorbed. */
static inline bool nvk_vkd_ring_write_batch(struct nvk_vkd_ring_view v,
                                            const uint8_t *batch_data,
                                            uint32_t batch_len,
                                            uint32_t last_rec_off) {
   if (!v.hdr || !batch_data || batch_len == 0U ||
       (batch_len & 7U) != 0U || batch_len > NVK_VKD_RING_MAX_REC ||
       last_rec_off + sizeof(struct nvk_vkd_ring_rec) > batch_len)
      return false;

   const uint32_t data_size = NVK_VKD_RING_DATA_SIZE;
   const uint32_t mask = v.mask;
   uint32_t wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
   uint32_t off = wp & mask;
   uint32_t tail_room = data_size - off;
   uint32_t pad_bytes = (tail_room < batch_len) ? tail_room : 0U;
   uint32_t post_tail = (pad_bytes > 0U) ? data_size : tail_room;
   uint32_t rem = post_tail - batch_len;
   uint32_t absorb = (rem > 0U && rem < sizeof(struct nvk_vkd_ring_rec)) ? rem : 0U;
   const uint32_t need = pad_bytes + batch_len + absorb;

   uint32_t spins = 0;
   for (;;) {
      if (__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE))
         return false;
      uint32_t rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE);
      if (data_size - (wp - rp) >= need)
         break;
      if (spins < 512) {
         nvk_vkd_cpu_pause();
         spins++;
      } else {
         __atomic_store_n(&v.hdr->prod_waiting, 1U, __ATOMIC_SEQ_CST);
         rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_SEQ_CST);
         if (data_size - (wp - rp) < need &&
             !__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE)) {
            os_sync_wait_on_address_with_timeout(
               &v.hdr->read_pos, rp, sizeof(uint32_t),
               OS_SYNC_WAIT_ON_ADDRESS_SHARED,
               OS_CLOCK_MACH_ABSOLUTE_TIME, 1000000ULL);
         }
         __atomic_store_n(&v.hdr->prod_waiting, 0U, __ATOMIC_RELAXED);
      }
   }

   if (pad_bytes > 0U) {
      struct nvk_vkd_ring_rec *wrap = (struct nvk_vkd_ring_rec *)(v.data + off);
      wrap->opcode = NVK_VKD_REC_WRAP;
      wrap->payload_len = 0U;
      wrap->rec_size = pad_bytes;
      wrap->_pad = 0U;
      wp += pad_bytes;
      off = 0U;
   }

   memcpy(v.data + off, batch_data, batch_len);
   if (absorb > 0U) {
      struct nvk_vkd_ring_rec *last = (struct nvk_vkd_ring_rec *)(v.data + off + last_rec_off);
      last->rec_size += absorb;
   }
   nvk_vkd_ring_commit(v, wp + batch_len + absorb);
   return true;
}

static inline bool nvk_vkd_ring_wait_pos(struct nvk_vkd_ring_view v, uint32_t target_wp) {
   if (!v.hdr)
      return false;
   if ((int32_t)(__atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE) - target_wp) >= 0)
      return true;
   uint32_t spins = 0;
   for (;;) {
      uint32_t rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE);
      if ((int32_t)(rp - target_wp) >= 0)
         return true;
      if (__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE))
         return false;
      if (spins < 1024) {
         nvk_vkd_cpu_pause();
         spins++;
      } else {
         __atomic_store_n(&v.hdr->prod_waiting, 1U, __ATOMIC_SEQ_CST);
         rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_SEQ_CST);
         if ((int32_t)(rp - target_wp) < 0 &&
             !__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE)) {
            os_sync_wait_on_address_with_timeout(
               &v.hdr->read_pos, rp, sizeof(uint32_t),
               OS_SYNC_WAIT_ON_ADDRESS_SHARED,
               OS_CLOCK_MACH_ABSOLUTE_TIME, 1000000ULL);
         }
         __atomic_store_n(&v.hdr->prod_waiting, 0U, __ATOMIC_RELAXED);
      }
   }
}

static inline bool nvk_vkd_ring_wait_empty(struct nvk_vkd_ring_view v) {
   if (!v.hdr)
      return false;
   uint32_t wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
   return nvk_vkd_ring_wait_pos(v, wp);
}

/* Consumer: wait for next non-wrap record, returns NULL if closed & drained. */
static inline const struct nvk_vkd_ring_rec *
nvk_vkd_ring_peek(struct nvk_vkd_ring_view v, uint32_t *out_rp_before) {
   uint32_t rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_RELAXED);
   for (;;) {
      uint32_t wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
      if (rp == wp) {
         if (__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE))
            return NULL;
         uint32_t spins = 0;
         while (spins < 512) {
            wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
            if (rp != wp)
               break;
            if (__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE))
               return NULL;
            nvk_vkd_cpu_pause();
            spins++;
         }
         if (rp == wp) {
            __atomic_store_n(&v.hdr->cons_waiting, 1U, __ATOMIC_SEQ_CST);
            wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_SEQ_CST);
            if (rp == wp && !__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE)) {
               os_sync_wait_on_address_with_timeout(
                  &v.hdr->write_pos, wp, sizeof(uint32_t),
                  OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                  OS_CLOCK_MACH_ABSOLUTE_TIME, 2000000ULL);
            }
            __atomic_store_n(&v.hdr->cons_waiting, 0U, __ATOMIC_RELAXED);
            continue;
         }
      }

      uint32_t off = rp & v.mask;
      const struct nvk_vkd_ring_rec *rec = (const struct nvk_vkd_ring_rec *)(v.data + off);
      if (rec->opcode == NVK_VKD_REC_WRAP) {
         rp += rec->rec_size;
         __atomic_store_n(&v.hdr->read_pos, rp, __ATOMIC_RELEASE);
         if (__atomic_load_n(&v.hdr->prod_waiting, __ATOMIC_SEQ_CST)) {
            os_sync_wake_by_address_any(&v.hdr->read_pos, sizeof(uint32_t),
                                        OS_SYNC_WAKE_BY_ADDRESS_SHARED);
         }
         continue;
      }
      *out_rp_before = rp;
      return rec;
   }
}

static inline void nvk_vkd_ring_consume(struct nvk_vkd_ring_view v,
                                        uint32_t rp_before, uint32_t rec_size) {
   __atomic_store_n(&v.hdr->read_pos, rp_before + rec_size, __ATOMIC_RELEASE);
   if (__atomic_load_n(&v.hdr->prod_waiting, __ATOMIC_SEQ_CST)) {
      os_sync_wake_by_address_any(&v.hdr->read_pos, sizeof(uint32_t),
                                  OS_SYNC_WAKE_BY_ADDRESS_SHARED);
   }
}

#endif /* VK_THUNK_RING_H */
