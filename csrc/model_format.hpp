#pragma once
#include <cstdint>
#include <cstddef>

namespace q4 {

// Exact Qwen4-35B-A3B architectural constants
constexpr int NUM_LAYERS            = 40;
constexpr int HIDDEN_SIZE           = 2048;
constexpr int HC_COUNT              = 4;
constexpr int HC_DIM                = HC_COUNT * HIDDEN_SIZE; // 8192
constexpr int HC_LOWRANK            = 256;
constexpr int VOCAB_SIZE            = 248320;

// MoE constants
constexpr int NUM_EXPERTS           = 256;
constexpr int TOP_K                 = 8;
constexpr int MOE_INTER             = 512;
constexpr int SHARED_INTER          = 512;

// Gated DeltaNet (30 linear_attention layers: layer_idx % 4 != 3)
constexpr int GDN_NUM_K_HEADS       = 16;
constexpr int GDN_NUM_V_HEADS       = 32;
constexpr int GDN_HEAD_DIM          = 128;
constexpr int GDN_KEY_DIM           = GDN_NUM_K_HEADS * GDN_HEAD_DIM;   // 2048
constexpr int GDN_VAL_DIM           = GDN_NUM_V_HEADS * GDN_HEAD_DIM;   // 4096
constexpr int GDN_CONV_DIM          = GDN_KEY_DIM * 2 + GDN_VAL_DIM;    // 8192
constexpr int GDN_CONV_K            = 4;

// QSA Full Attention (10 full_attention layers: layer_idx % 4 == 3)
constexpr int ATTN_NUM_Q_HEADS      = 16;
constexpr int ATTN_NUM_KV_HEADS     = 2;
constexpr int ATTN_HEAD_DIM         = 256;
constexpr int ATTN_ROPE_DIM         = 64;  // partial_rotary_factor = 0.25
constexpr int ATTN_Q_DIM            = ATTN_NUM_Q_HEADS * ATTN_HEAD_DIM;  // 4096
constexpr int ATTN_KV_DIM           = ATTN_NUM_KV_HEADS * ATTN_HEAD_DIM; // 512
constexpr int QSA_INDEX_N_HEADS     = 4;
constexpr int QSA_INDEX_KV_HEADS    = 1;
constexpr int QSA_INDEX_HEAD_DIM    = 128;
constexpr int QSA_TOKEN_BUDGET      = 2048;
constexpr int QSA_COMPRESS_RATIO    = 4;
constexpr float ROPE_THETA          = 10000000.0f;
constexpr float RMS_NORM_EPS        = 1e-6f;

// PLE (Per-Layer N-gram Embedding at layer_idx = 1)
constexpr int PLE_LAYER_IDX         = 1;
constexpr int PLE_EMBED_DIM         = 2048;
constexpr int PLE_NGRAM_SIZE        = 3;
constexpr int PLE_HEADS_PER_NGRAM   = 8;
constexpr int PLE_NGRAM_HEADS       = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM; // 16
constexpr int PLE_HEAD_DIM          = PLE_EMBED_DIM / PLE_NGRAM_HEADS;            // 128
constexpr int PLE_CONV_K            = 4;
constexpr int PLE_CONV_DILATION     = 3;
constexpr int PLE_CONV_STATE_LEN    = (PLE_CONV_K - 1) * PLE_CONV_DILATION;       // 9
constexpr int64_t PLE_EOS_TOKEN_ID  = 248044;

// DFlash2 drafter constants
constexpr int DFLASH_NUM_LAYERS     = 5;
constexpr int DFLASH_INTER          = 6144;
constexpr int DFLASH_NUM_Q_HEADS    = 16;
constexpr int DFLASH_NUM_KV_HEADS   = 2;
constexpr int DFLASH_HEAD_DIM       = 128;
constexpr int DFLASH_BLOCK_SIZE     = 8;
constexpr int DFLASH_MASK_TOKEN_ID  = 248077;
constexpr int DFLASH_SLIDING_WIN    = 2048;
constexpr int DFLASH_CONV_TAPS      = 2;
constexpr int DFLASH_CONV_GROUP     = 16;
constexpr int DFLASH_CONV_NUM_GRP   = HIDDEN_SIZE / DFLASH_CONV_GROUP;            // 128
constexpr int DFLASH_SEL_RANK       = 256;
constexpr int DFLASH_SEL_TOPK       = 16;
// DFlash2 target_layer_ids = [19, 23, 27, 31, 35] are HF-style AFTER-layer outputs,
// which correspond to BEFORE-layer attn_hyper_connection mixed inputs of layers [20, 24, 28, 32, 36]!
constexpr int DFLASH_TARGET_LAYERS[5] = {20, 24, 28, 32, 36};

// Quantization descriptors
constexpr int NVFP4_GROUP_SIZE      = 16;
constexpr int MXFP8_GROUP_SIZE      = 32;

inline bool is_full_attn_layer(int layer_idx) {
    return (layer_idx % 4) == 3;
}

// Flat binary manifest entry (64-byte aligned offsets in .q4b file)
struct TensorEntry {
    char     name[128];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype;    // 0=BF16, 1=FP32, 2=F8_E4M3, 3=U8(NVFP4/UE8M0), 4=I64
    uint32_t ndim;
    int64_t  shape[4];
};

constexpr uint64_t Q4B_MAGIC   = 0x314234514A53434EULL; // "NCSCJ4B1"
constexpr uint32_t Q4B_VERSION = 1;

struct Q4BHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint64_t data_start_offset;
    uint64_t total_file_bytes;
};

// Wave 24: Static B=8 Lattice-DDTree specification (160 B, 16-byte aligned).
// Nodes are numbered in strict pre-order DFS topological order:
//   - parent[0] = -1, parent[b] < b for all b > 0
//   - Any node b with out-degree == 1 has its sole child at b + 1 (no GDN snapshot needed!)
//   - At most floor(7/2) = 3 nodes have out-degree >= 2 -> fits in 12 KB SMEM s_branch_S[3][8][128]!
struct alignas(16) TreeSpec {
    int8_t   parent[8];       // parent[0] = -1; parent[b] in [0..b-1]
    int8_t   depth[8];        // depth[0] = 0; depth[b] = depth[parent[b]] + 1 (in 1..7)
    int8_t   branch_slot[8];  // 0..2 if node b has >=2 children (GDN SMEM snapshot slot); -1 otherwise
    int8_t   is_linear;       // 1 iff parent[b] == b-1 for all b=1..7
    int8_t   n_leaves;        // number of root-to-leaf paths (1..7; 1 when linear!)
    int8_t   _pad[6];
    uint16_t mask[8];         // bitmask of ancestors (including self) among physical slots 0..7
    int8_t   anc[8][8];       // anc[b][k] = physical node idx of ancestor of b at relative depth k
    int8_t   gdn_anc[8][3];   // lags (3,2,1): physical idx in [-3..7] (<0 => conv_state[3+idx])
    int8_t   ple_anc[8][3];   // lags (9,6,3): physical idx in [-9..7] (<0 => conv_state[9+idx])
    int8_t   ple_prev[8][2];  // lags (2,1): physical idx in [-2..7] (<0 => prev_ctx[2+idx])
    int8_t   leaf_id[8];      // DFS node index of each leaf [0..n_leaves-1]
    int8_t   node_leaf[8];    // which leaf pass [0..n_leaves-1] owns node b
};

// Wave 24C: Zero-overhead 64-byte full-context suffix hint for Suffix-Grafted Lattice-DDTree!
// Cures DFlash2's 2,048-token sliding window blindness on 8K-1M context without overwriting neural drafts.
struct alignas(16) SuffixHint {
    int32_t match_len;        // 0 = disabled; >=4 = graft continuation into Lattice-DDTree
    int32_t _pad;
    int64_t tok[7];           // continuation token IDs for depths 1..7
};

} // namespace q4
