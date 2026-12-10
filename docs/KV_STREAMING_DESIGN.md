# KV Streaming 设计文档 — qwen4_fast engine_iq (sm_86)

状态：设计定稿，实施中 | 日期：2026-12-11 | 工作副本：D:\WorkSpace\q4_stream_src

## 1. 动机（本机实测数据，RTX 3090 24GB）

| 配置 | 专家布局 | decode | prefill |
|---|---|---|---|
| 65K int8 全VRAM | 100% | ~350 tok/s | ~5300 |
| 512K int8 hybrid（WDDM补丁后） | 85.3% VRAM + 15% 主机 | ~100-115 | ~2900-3400 |
| 1M int8 hybrid | 52.7% VRAM + 47% 主机 | ~33-51 | ~1450-1570 |

瓶颈：int8 KV 全量驻 VRAM（1M 时 10.6 GiB）挤压专家驻留 → 冷专家走 CPU/PCIe → decode 掉到 33-51。

关键观察：QSA 每 query 只读 **Top-512 组 = 2048 token**（`k_qsa_topk_512grp_iq`）。1M 上下文下每步真正被读的 KV < 0.2%。**KV 不需要全驻 VRAM。**

思路来源：jesdga95/basalt 的 `kv_stream.hpp`（权威 KV 在 pinned 主机内存 + VRAM slot 池 + 选择驱动的 CLOCK 预取）。

## 2. 架构

### 2.1 三重不变量（正确性根基）

1. **主机副本是权威数据**：写端（store_kv / compact_commit）永远先写主机副本（UVA 零拷贝写）。
2. **slot 是纯缓存**：写端仅在块驻留时同步写 slot；resolve 驱逐块时 `page_table[blk] = -1`，陈旧 slot 数据不可达。
3. **注意力 miss 即回退**：`page_table[blk] < 0` 时直接从主机副本读（UVA）。**正确性永不依赖 resolve 的正确性** —— resolve 是纯性能优化，其任何 bug 最坏只导致变慢。

### 2.2 数据结构（每 QSA 层，q = 0..9）

**主机侧**（pinned UVA，`alloc_host_mapped`——复用 WDDM 补丁机制；形状与 flat 缓存完全一致，kernel 现有算术不变）：
- `h_k[q]`: max_seq × 2 × 256 × sizeof(kv_code)（int8: 512MB @1M）
- `h_v[q]`: 同形状
- `h_ks[q]`, `h_vs[q]`: max_seq × 2 × 8 × half
- 1M int8 合计 ≈ 10.6 GiB pinned（47 GiB RAM 富余；+ PLE 10.73 + embed 0.95 ≈ 22.3 GiB）

**VRAM 侧**（小）：
- `slot_pool[q]`: n_slots × PAGE_BYTES。PAGE(int8) = 4 token × (K 2×256 + V 2×256 + Ksc 2×8×2 + Vsc 2×8×2) = **4352B**；PAGE(int4) = 2304B。n_slots 默认 8192 → 35.6MB/层 → 356MB 总。
  - 页内布局：`[K: tok0(kh0,kh1) tok1 tok2 tok3][V: …][Ksc: …][Vsc: …]`，token 主序：K 偏移 = t×512 + kh×256 + d
- `page_table[q]`: max_groups × int32（块→slot；-1 未驻留；-2 本次调用已认领）。@1M: 1MB/层
- `slot_block[q]`, `slot_stamp[q]`, `slot_ref[q]`: n_slots × int32（CLOCK 元数据）
- `ctl[q]`: 16×int32（epoch、hand、misses、overflow、done 计数、u64 计数器）
- `miss_list[q]`: miss_cap × int32 + 任务数组（slot, blk）对
- `d_idx_k_grp/d_idx_k_sc`（indexer 组表示）**保持 VRAM**（@1M 共 335MB，选择扫描每步全读，不能走 PCIe）

### 2.3 每步流程（forward_target_body 内，QSA 分支）

```
store_kv（写主机副本 + 驻留slot双写）
  → topk（VRAM，不变）
  → [streaming && sparse] resolve_mark kernel（grid=B）
       phase1: 每线程扫本 query 的 512 组 id + tail 块：
               驻留→stamp[slot]=epoch；未驻留→CAS(-1→-2)认领→miss_list
       phase2: 最后完成的 block（atomic ticket + threadfence）：
               串行 CLOCK（second-chance，绝不驱逐 stamp==epoch 的槽）
               为每个 miss 分配 victim：驱逐旧块(page_table=-1)、
               slot_block/slot 更新、page_table[blk]=victim（提前发布——
               stream 顺序保证 copy 完成前无读者）、记录 (slot,blk) 任务
  → [streaming] copy kernel（固定 grid，stride 遍历任务）：
       主机页 → slot 页（uint4 向量化，UVA zero-copy 读）
       最后一个 warp（atomic ticket）：epoch++
  → attention（gqa8 kernel 改造）：
       s_pos 阶段同步查 s_slot[tid] = page_table[pos>>2]（16 线程并行）
       加载时：slot>=0 → slot_pool 页内算术；否则 → 主机平坦算术（回退）
```

dense 路径（前 ~2051 token，topk=null）：resolve 简化为标记块 [0, valid_len>>2]（≤513 块），无需扫描。

### 2.4 写端改造

- **k_qsa_qkv_rope_store_kv_iq**：stream 模式下 k_cache/v_cache 实参 = 主机 UVA 指针（平坦算术不变）；新增 page_table/slot_pool 实参；K/V/scale 写入点追加：`blk=store_pos>>2; slot=page_table[blk]; if(slot>=0) 写页内对应偏移`。
- **k_qsa_kv_compact_commit_iq**：行重排 d_row←s_row：源读主机（权威）；目标写主机 + d_row 块驻留时写 slot。s_row 块无需处理（数据未变）。
- **k_qsa_idx_commit_tree_iq**：只触 indexer（VRAM），零改动。

### 2.5 生命周期

- **reset_state（每请求）**：`page_table` 全 -1（cudaMemsetAsync，10MB ~0.1ms）+ slot_stamp/slot_ref 清 0 + ctl 清零。**必须**——新会话复用块 id，陈旧 slot 数据会被误读。主机副本无需清零（只读 pos < valid_len，必已被新写覆盖）。
- **模式选择**：`--kv-stream` 显式开启；仅 kv_mode ∈ {int8, int4} 支持（bf16 拒绝）。stream 模式下 KV 不占 VRAM → `avail_for_exp` 恢复 → 专家自动回 ~100% VRAM 驻留（专家逻辑零改动）。
- **图捕获**：resolve/copy 在 forward_target_body 内启动 → 自动进入所有 captured graph（T=1..128 × dense/sparse × tree）；grid 尺寸按 B 固定；所有状态在 device memory，无 host callback。epoch 由 copy kernel 尾部递增（graph 重放安全）。

## 3. VRAM/RAM 预算（1M int8 streaming）

VRAM：dense 2.06 + dflash 0.16 + CUDA ~0.5 + GDN 0.06 + scratch ~1.0 + idx 0.34 + slots 0.35 + page_table 0.01 + misc ≈ **4.5 GiB** → 专家可用 ~19.5 > 16.25 → **100% 驻留** ✓
RAM pinned：KV 10.6 + PLE 10.73 + embed 0.95 ≈ **22.3 GiB** < 47 ✓

## 4. 预期收益

- decode：专家回全 VRAM（~350 tok/s 上限）− KV 预取 PCIe 成本。稳态 miss 率预计 5-20%（CLOCK + 时间局部性）：每步 0.1-4 MB PCIe → **预计 150-300 tok/s @1M**（当前 33-51）。
- prefill：resolve 覆盖选择块 → 接近现有 1450-1570；dense 头部块小、回退便宜。
- 512K：预计 decode 200-300+（当前 hybrid 100-115）。

## 5. 验证计划（Gate A/B 对照）

1. 构建 + 启动冒烟：131072 int8 --kv-stream（flat 放得下但强制走 streaming 路径）。
2. **奇偶校验**：streaming vs flat 同配置（131072 int8）同 greedy prompt（短/中/工具调用各一）→ 逐字节一致；nospec vs hybrid 模式一致。
3. 长上下文：512K/1M streaming 启动（专家 ~100% 日志确认）；needle 测试（30K/59K/999K——期望输出与之前 flat/hybrid 实测一致：「猎户座42」「天鹅座77」「织女星1M」）；decode/prefill 速度对照表。
4. RAM/VRAM 实测核对预算。

## 6. 风险与缓解

| 风险 | 缓解 |
|---|---|
| resolve kernel 逻辑 bug | 不变量 3 兜底：最坏 = 回退读，输出仍正确 |
| tree-spec 重映射位置未被 resolve 覆盖 | 回退读兜底（frontier 块小，成本低） |
| prefill  adversarial 选择超 slot 池 | overflow 计数 + 回退；池 8192 覆盖典型场景 |
| Windows UVA 大分配 | alloc_host_mapped（WDDM 补丁已验证 16.25GiB register） |
| PCIe 与专家 DMA 争用 | streaming 下专家全 VRAM，无专家 DMA |
| MSVC/CUDA 13.3 新 kernel 编译 | 避免嵌套 lambda constexpr（AGENTS.md 警告）；单 TU 构建验证 |
| 图捕获遗漏路径 | resolve 在 forward_target_body 内 → 全路径自动覆盖 |

## 7. 实施顺序

1. ✅ 代码考古（本文档 §2 依据）
2. ✅ 引擎侧：数据结构 + 分配/重置 + 写端双写 + attention 间接层（int8/int4）
3. ✅ resolve_mark + copy kernel
4. ✅ forward_target_body 插入 + 图捕获验证
5. ✅ --kv-stream flag（引擎 + serve.py + scaffold）
6. ✅ 构建 → 冒烟 → 奇偶校验 → 长上下文 → 性能报告

## 8. 实测结果（2026-12-11 夜，RTX 3090 24GB，引擎 v0.4.0+WDDM补丁+streaming，CUDA 13.3/VS18 构建）

### 正确性
- **奇偶校验 @131072 int8**（streaming vs flat baseline，greedy temp=0）：p1_short / p2_medium(276tok) / p3_long / p4_needle **4/4 逐字节一致**
- **Gate A 模式奇偶校验**（streaming 下 hybrid vs nospec vs dflash2，276tok）：**3/3 一致**
- **needle 长上下文**：30K「猎户座42」✓、59K「天鹅座77」✓、999K「织女星1M」✓（int8 与 int4 路径均验证）
- **flat 模式回归**：生产二进制无 --kv-stream 时 65536 输出与原引擎逐字节一致
- **长生成稳定性**：512K streaming 1200 token 生成无衰减（178.3 tok/s 全程）

### 性能（对照 flat hybrid 基线）
| 配置 | 专家驻留 | prefill | decode |
|---|---|---|---|
| 512K int8 hybrid（基线） | 85.3% VRAM | 2877-3420 | 100-115 |
| **512K int8 streaming 49152** | **100% VRAM** | **4934 (+72%)** | **184 (+60~80%)** |
| 1M int8 hybrid（基线） | 52.7% VRAM | 1449 | 33 |
| **1M int8 streaming 49152** | **100% VRAM** | **2321 (+60%)** | **63 (+91%)** |

### 关键调优发现
- **slot 池容量是 prefill 的决定因素**：8192 slots/层时 59K prefill 仅 254 tok/s（池溢出→注意力读几乎全走主机回退，PCIe scattered read latency-bound）；**49152 slots/层（204MB/层）时 prefill 4934 tok/s**——池 ≥ 每 chunk distinct 块需求时工作集全驻留。
- 默认 8192 适合短上下文日常使用（VRAM 省 1.7GB）；长上下文场景建议 --kv-stream-slots 49152。
- 1M streaming VRAM 实测 23.07/24.00（0.93 free），host pinned ≈ 22.3 GiB（KV 10.62 + PLE 10.73 + embed 0.95）< 47 GiB RAM ✓。

### 实施中修复的 bug（代码审查发现，构建前）
1. resolve phase-1 ticket 竞态：补 __syncthreads() 在 __threadfence() 前
2. CLOCK 池耗尽释放 claim 时 task_slot[i] 未写 -1（copy kernel 会读垃圾）
3. dense 块标记越界：(base_pos+B)>>2+1 可及 max_groups → 加 max_groups 字段 clamp
4. ctl[2] miss 计数器跨调用未复位 → 任务计数移到 ctl[5]，phase 2 复位 ctl[2]
5. copy kernel 主机源步进 pos*(2*k_tok) 重复乘头数 → pos*k_tok
6. constexpr helper 缺 __host__ __device__（MSVC/nvcc 拒绝从 __global__ 调用）

### 部署状态
- 生产二进制 C:\Users\see\qwen4_fast\qwen4_fast_iq.exe = streaming 构建（备份：.v0.4.0-orig / .wddm-patched-bak / .prev）
- state.json：max_seq=524288, kv=int8, kv_stream=true, kv_stream_slots=49152（Day-2 scaffold 自动沿用）
- scaffold.py / serve.py：--kv-stream / --kv-stream-slots 透传 + state 持久化