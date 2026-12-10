// csrc/kernels_kv_stream.cuh - KV streaming for the QSA layers of engine_iq.
//
// The authoritative K/V codes live in pinned, device-mapped host memory (identity/flat layout, exactly the shape of
// the VRAM caches), allocated with alloc_host_mapped(). VRAM keeps a small slot pool per layer plus a residency map
// (page_table): block b of 4 consecutive tokens (one indexer group) maps to a slot or -1.
//
// Invariants (correctness never depends on the resolve pass):
//   1. Writers (k_qsa_qkv_rope_store_kv_iq, k_qsa_kv_compact_commit_iq) ALWAYS write the host copy first, and also
//      the slot when the block is resident, so resident slots are never stale.
//   2. Eviction sets page_table[old_block] = -1; stale slot bytes become unreachable.
//   3. Readers (k_qsa_gqa8_f16tc_iq) read the slot when page_table[block] >= 0, otherwise they read the host copy
//      directly over UVA. A resolve bug can therefore only cost speed, never correctness.
//
// Per sparse call (after top-k selection, before attention):
//   k_kv_stream_resolve_mark  (grid = B queries): stamp resident slots with the current epoch, CAS-claim missing
//                             blocks (-1 -> -2) into a miss list; the last block to finish (atomic ticket) runs a
//                             CLOCK sweep (second chance, never evicting slots stamped this epoch), assigns victims,
//                             publishes page_table early (stream order makes it safe: the copy kernel finishes before
//                             any reader runs), and bumps the epoch.
//   k_kv_stream_copy          (fixed grid): copies claimed host pages into their slots (zero-copy UVA reads).
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace q4iq {

// Per-layer streaming context. Lives in VRAM (one small array for all QSA layers); kernels take a pointer to it.
struct QsaStreamCtx {
    int* page_table;   // [max_groups] block -> slot; -1 unresident, -2 claimed this call
    int* slot_block;   // [n_slots] slot -> block; -1 empty
    int* slot_stamp;   // [n_slots] epoch of the last call that used this slot
    int* slot_ref;     // [n_slots] CLOCK reference bit (second chance)
    int* ctl;          // [0] epoch [1] hand [2] misses/tasks [3] overflow [4] done-ticket [5..] counters
    int* miss_list;    // [miss_cap] claimed blocks (phase 1) == task blocks (phase 2 output order)
    int* task_slot;    // [miss_cap] slot assigned to miss_list[i]
    uint8_t* slot_pool;// [n_slots][page_bytes] VRAM slot pages
    // Host authoritative copies (device pointers into pinned UVA memory, flat identity layout):
    const uint8_t* h_k;
    const uint8_t* h_v;
    const uint16_t* h_ks;   // half scales reinterpreted as uint16 for layout math
    const uint16_t* h_vs;
    int n_slots;
    int miss_cap;
    int page_bytes;   // 4352 (int8) / 2304 (int4)
    int kv_mode;      // 1 = int8, 2 = int4
    int max_groups;   // page_table capacity (block id bound)
};

// ---- Page geometry (page = 4 tokens = one indexer group) ----
// int8:  per token K = 2 heads x 256 codes = 512 B, V = 512 B, Ksc = 2 x 8 half = 32 B, Vsc = 32 B -> 1088 B/tok
//        page = 4352 B: [K: 4x512][V: 4x512][Ksc: 4x32][Vsc: 4x32]
// int4:  per token K = 2 x 128 packed bytes = 256 B, V = 256 B, scales as int8 -> page = 2304 B
//        [K: 4x256][V: 4x256][Ksc: 4x32][Vsc: 4x32]
__host__ __device__ inline int kStreamPageBytes(int kv_mode) { return kv_mode == 2 ? 2304 : 4352; }
__host__ __device__ inline int kStreamTokKBytes(int kv_mode) { return kv_mode == 2 ? 256 : 512; }
__host__ __device__ inline int kStreamVRegion(int kv_mode) { return kv_mode == 2 ? 1024 : 2048; }
__host__ __device__ inline int kStreamKscRegion(int kv_mode) { return kv_mode == 2 ? 2048 : 4096; }
__host__ __device__ inline int kStreamVscRegion(int kv_mode) { return kv_mode == 2 ? 2176 : 4224; }

// Claim one block: resident blocks are stamped (epoch) and marked used; missing blocks are CAS-claimed (-1 -> -2)
// into the miss list. Returns via *overflow when the miss list is full (claim released, block stays unresident).
inline __device__ void stream_claim_block(QsaStreamCtx* s, int blk, int epoch, bool* overflow) {
    int old = atomicCAS(&s->page_table[blk], -1, -2);
    if (old == -1) {
        int idx = atomicAdd(&s->ctl[2], 1);
        if (idx < s->miss_cap) {
            s->miss_list[idx] = blk;
        } else {
            atomicCAS(&s->page_table[blk], -2, -1);  // release: no room, leave unresident
            *overflow = true;
        }
    } else if (old >= 0) {
        s->slot_stamp[old] = epoch;
        s->slot_ref[old] = 1;
    }
    // old == -2: already claimed this call
}

// Phase 1 + 2: mark/claim, then (last finished block) CLOCK-assign victims and build the copy task list.
// topk_grp == nullptr -> dense mode: mark blocks [0, (base_pos+B)>>2 + 1) instead of scanning selection ids.
__global__ void __launch_bounds__(256) k_kv_stream_resolve_mark(
    QsaStreamCtx* s,
    const int* topk_grp,           // [B][512] group ids (-1 padded), or nullptr for dense
    const int* d_base_pos, int base_pos_imm,
    int B
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int epoch = s->ctl[0];
    __shared__ int s_last;

    if (topk_grp != nullptr) {
        // Sparse: scan this query's 512 selected groups + its tail block.
        for (int i = tid; i < 512; i += 256) {
            int g = topk_grp[(size_t)b * 512 + i];
            if (g < 0) continue;
            bool ovf = false;
            stream_claim_block(s, g, epoch, &ovf);
            if (ovf) atomicOr(&s->ctl[3], 1);
        }
        int valid_len = base_pos + b + 1;   // linear approximation for the tail (tree remaps fall back safely)
        if ((valid_len & 3) != 0) {
            bool ovf = false;
            stream_claim_block(s, valid_len >> 2, epoch, &ovf);
            if (ovf) atomicOr(&s->ctl[3], 1);
        }
    } else {
        // Dense (short prefix): every block of [0, valid_len) is read; mark them all.
        int dense_n_blocks = ((base_pos + B) >> 2) + 1;
        if (dense_n_blocks > s->max_groups) dense_n_blocks = s->max_groups;   // clamp: page_table capacity
        for (int blk = tid; blk < dense_n_blocks; blk += 256) {
            bool ovf = false;
            stream_claim_block(s, blk, epoch, &ovf);
            if (ovf) atomicOr(&s->ctl[3], 1);
        }
    }

    // Last block to finish runs the assignment phase.
    __syncthreads();    // every thread of this block finished its phase-1 writes
    __threadfence();    // device-scope visibility of those writes before the ticket
    if (tid == 0) {
        int done = atomicAdd(&s->ctl[4], 1);
        s_last = (done == (int)gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last || tid != 0) return;

    // ---- Phase 2: CLOCK-assign a victim slot to every claimed miss ----
    int n_miss = s->ctl[2];
    int hand = s->ctl[1];
    const int n_slots = s->n_slots;
    for (int i = 0; i < n_miss; ++i) {
        int blk = s->miss_list[i];
        int victim = -1;
        for (int sweep = 0; sweep < n_slots; ++sweep) {
            int sl = hand + sweep;
            if (sl >= n_slots) sl -= n_slots;
            if (s->slot_block[sl] < 0) {            // empty slot: take it
                victim = sl; hand = sl + 1 >= n_slots ? 0 : sl + 1; break;
            }
            if (s->slot_stamp[sl] == epoch) continue;   // used by this very call: never evict
            if (s->slot_ref[sl] == 1) { s->slot_ref[sl] = 0; continue; }  // second chance
            victim = sl; hand = sl + 1 >= n_slots ? 0 : sl + 1; break;    // CLOCK victim
        }
        if (victim < 0) {
            s->task_slot[i] = -1;                          // released: copy kernel skips it
            atomicCAS(&s->page_table[blk], -2, -1);        // pool exhausted: release, readers fall back
            atomicOr(&s->ctl[3], 1);
            continue;
        }
        int old_blk = s->slot_block[victim];
        if (old_blk >= 0) s->page_table[old_blk] = -1;   // evict: stale slot becomes unreachable
        s->slot_block[victim] = blk;
        s->slot_stamp[victim] = epoch;
        s->slot_ref[victim] = 1;
        s->page_table[blk] = victim;                     // publish early (copy kernel completes before any reader)
        s->task_slot[i] = victim;
    }
    s->ctl[1] = hand;
    s->ctl[5] = n_miss;    // task count for the copy kernel (ctl[2] is the phase-1 accumulator)
    s->ctl[2] = 0;         // reset the miss accumulator for the next call
    s->ctl[4] = 0;          // reset the ticket for the next call
    s->ctl[0] = epoch + 1;  // bump epoch (next call stamps with the new value)
    atomicAdd((unsigned long long*)&s->ctl[6], (unsigned long long)n_miss);  // misses_total counter (u64 at [6])
}

// Copy claimed host pages into their slots. Fixed grid; threads stride over the task list.
__global__ void __launch_bounds__(256) k_kv_stream_copy(QsaStreamCtx* s) {
    int n_task = s->ctl[5];
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int nthreads = gridDim.x * blockDim.x;
    const int kv_mode = s->kv_mode;
    const int k_tok = kStreamTokKBytes(kv_mode);      // 512 (int8) / 256 (int4) bytes per token per K or V
    const int vreg = kStreamVRegion(kv_mode);
    const int ksc = kStreamKscRegion(kv_mode);
    const int vsc = kStreamVscRegion(kv_mode);
    const int page = s->page_bytes;
    for (int i = gid; i < n_task; i += nthreads) {
        int blk = s->miss_list[i];
        int slot = s->task_slot[i];
        if (slot < 0) continue;
        uint8_t* pg = s->slot_pool + (size_t)slot * page;
        for (int t = 0; t < 4; ++t) {
            int pos = blk * 4 + t;
            // Flat host rows: one pos = 2 heads contiguous (int8: 512 B = k_tok; int4: 256 B); scales: 2 x 8 half = 32 B.
            const uint8_t* src_k = s->h_k + (size_t)pos * k_tok;
            const uint8_t* src_v = s->h_v + (size_t)pos * k_tok;
            const uint16_t* src_ks = s->h_ks + (size_t)pos * 16;
            const uint16_t* src_vs = s->h_vs + (size_t)pos * 16;
            uint8_t* dst_k = pg + (size_t)t * k_tok;
            uint8_t* dst_v = pg + vreg + (size_t)t * k_tok;
            uint8_t* dst_ks = pg + ksc + (size_t)t * 32;
            uint8_t* dst_vs = pg + vsc + (size_t)t * 32;
            const int n16 = k_tok / 16;
            for (int j = 0; j < n16; ++j) {
                reinterpret_cast<uint4*>(dst_k)[j] = reinterpret_cast<const uint4*>(src_k)[j];
                reinterpret_cast<uint4*>(dst_v)[j] = reinterpret_cast<const uint4*>(src_v)[j];
            }
            reinterpret_cast<uint4*>(dst_ks)[0] = reinterpret_cast<const uint4*>(src_ks)[0];
            reinterpret_cast<uint4*>(dst_ks)[1] = reinterpret_cast<const uint4*>(src_ks)[1];
            reinterpret_cast<uint4*>(dst_vs)[0] = reinterpret_cast<const uint4*>(src_vs)[0];
            reinterpret_cast<uint4*>(dst_vs)[1] = reinterpret_cast<const uint4*>(src_vs)[1];
        }
    }
}

}  // namespace q4iq