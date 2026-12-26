// Reusable 256-thread (8-subgroup) parallel exact radix top-K selection
// helpers (`radix_select.glsl`).
//
// Designed for exact signed-float top-K selection with deterministic two-stage
// output ordering (all keys strictly greater than the exact 32-bit threshold
// in ascending index order, followed by the earliest keys equal to the
// threshold in ascending index order).
//
// Highlights:
// - `radix_float_key(float)`: order-preserving bijection from IEEE-754 float32
//   bits to uint32 (negative floats including -0.0 and -NaN invert all bits;
//   non-negative floats including +0.0 and +NaN flip only bit 31).
// - Parallel subgroup-scan descending threshold search across 256, 1024, 2048,
//   and 4096 radix bins (`radix_find_bin{256,1024,2048,4096}`), replacing
//   thread-0 serial walks with O(1) subgroup scans and zero array registers
//   live across workgroup barriers.
// - Single-pass two-stage stable scatter (`radix_scatter_scores_two_stage`,
//   `radix_scatter_survivors_two_stage`) processing 1024 elements per barrier
//   with double-buffered 8-subgroup counts and register-packed per-chunk
//   offsets.
// - Shared constants for Splash-style multi-workgroup sharded histogram,
//   threshold, ordered survivor gather, and exact finish passes.

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RadixF32x4RO { vec4 v[]; };

// Order-preserving float32 -> uint32 bijection identical to Mistral 5 Nano's
// incumbent `key(i)`.
uint radix_float_key(float f) {
    uint b = floatBitsToUint(f);
    return (b >> 31u) != 0u ? ~b : (b ^ 0x80000000u);
}

const uint RADIX_POS_ZERO_KEY = 0x80000000u;

// Single-WG 12-bit candidate compaction capacity inside 4096-word `rs_mem`:
// `rs_mem[0..1023]` holds 10-bit sub-radix histograms while
// `rs_mem[1024..4095]` holds up to 3072 candidate keys from the threshold bin.
const uint RADIX_SINGLE_CAND_OFF = 1024u;
const uint RADIX_SINGLE_CAND_MAX = 3072u;

// Multi-WG sharded exact radix select layout (11-bit first pass = 2048 bins).
const uint RADIX_SHARD_BITS = 11u;
const uint RADIX_SHARD_BINS = 2048u;
const uint RADIX_SHARD_SHIFT = 21u;
const uint RADIX_SHARD_MASK = 0xffe00000u;
const uint RADIX_SHARD_MAX_SURVIVORS = 8192u;
// Per-row metadata layout in u32 words:
//   [0] bin0  [1] rank_left  [2] bin0_count  [3] total_survivors (M)
//   [4..35] shard_survivor_off[0..31]  [36..39] padding
const uint RADIX_SHARD_META_STRIDE = 40u;

#ifdef RADIX_SELECT_WG_SCRATCH

// 16,560 B shared memory per 256-thread workgroup (fits comfortably with high
// occupancy on 32 KiB TG memory GPUs).
shared uint rs_mem[4096];
shared uint rs_sg[8];
shared uint rs_sg_gt[2][8];
shared uint rs_sg_eq[2][8];
shared uint rs_scalar[4]; // [0]=bin, [1]=rank_left, [2]=bin_count, [3]=cand_count

// Exclusive prefix sum across 256 threads (8 subgroups of 32 lanes) using
// parallel subgroup scans and zero thread-0 loops.
uint radix_wg_exclusive_scan256(uint local_val, out uint wg_total) {
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint incl = subgroupInclusiveAdd(local_val);
    if (lane == 31u) {
        rs_sg[sg] = incl;
    }
    barrier();
    uint sv = lane < 8u ? rs_sg[lane] : 0u;
    uint sg_off = subgroupShuffle(subgroupExclusiveAdd(sv), sg);
    wg_total = subgroupAdd(sv);
    return sg_off + (incl - local_val);
}

// Parallel minimum across 256 threads (leaves `rs_sg` free on return).
uint radix_wg_min256(uint local_val) {
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint m = subgroupMin(local_val);
    if (lane == 0u) {
        rs_sg[sg] = m;
    }
    barrier();
    uint sv = lane < 8u ? rs_sg[lane] : 0xffffffffu;
    uint out_min = subgroupMin(sv);
    barrier();
    return out_min;
}

// Parallel sum across 256 threads (leaves `rs_sg` free on return).
uint radix_wg_sum256(uint local_val) {
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint s = subgroupAdd(local_val);
    if (lane == 0u) {
        rs_sg[sg] = s;
    }
    barrier();
    uint sv = lane < 8u ? rs_sg[lane] : 0u;
    uint out_sum = subgroupAdd(sv);
    barrier();
    return out_sum;
}

void radix_clear_bins(uint num_bins) {
    uint tid = gl_LocalInvocationIndex;
    for (uint b = tid; b < num_bins; b += 256u) {
        rs_mem[b] = 0u;
    }
    barrier();
}

// Parallel subgroup-scan descending threshold search across 256 bins in
// `rs_mem[0..255]`. Writes:
//   rs_scalar[0] = winning bin b in [0..255]
//   rs_scalar[1] = remaining rank inside bin b (rank_left - sum_{c > b} bin[c])
//   rs_scalar[2] = rs_mem[b]
void radix_find_bin256(uint rank_left) {
    uint tid = gl_LocalInvocationIndex;
    uint b = 255u - tid;
    uint c = rs_mem[b];
    uint total_hist;
    uint above = radix_wg_exclusive_scan256(c, total_hist);
    if (above < rank_left && above + c >= rank_left) {
        rs_scalar[0] = b;
        rs_scalar[1] = rank_left - above;
        rs_scalar[2] = c;
    }
    barrier();
}

// Parallel subgroup-scan descending threshold search across `bins_per_thread * 256`
// bins in `rs_mem[0 .. total_bins - 1]` (re-reads `rs_mem` only on the single
// winning thread so zero array registers stay live across `barrier()`).
void radix_find_bin_striped(uint rank_left, uint total_bins, uint bins_per_thread) {
    uint tid = gl_LocalInvocationIndex;
    uint hi_bin = (total_bins - 1u) - tid * bins_per_thread;
    uint local_sum = 0u;
    for (uint j = 0u; j < bins_per_thread; j++) {
        local_sum += rs_mem[hi_bin - j];
    }
    uint total_hist;
    uint above = radix_wg_exclusive_scan256(local_sum, total_hist);
    if (above < rank_left && above + local_sum >= rank_left) {
        uint run = above;
        for (uint j = 0u; j < bins_per_thread; j++) {
            uint c = rs_mem[hi_bin - j];
            if (run + c >= rank_left) {
                rs_scalar[0] = hi_bin - j;
                rs_scalar[1] = rank_left - run;
                rs_scalar[2] = c;
                break;
            }
            run += c;
        }
    }
    barrier();
}

void radix_find_bin1024(uint rank_left) {
    radix_find_bin_striped(rank_left, 1024u, 4u);
}

void radix_find_bin2048(uint rank_left) {
    radix_find_bin_striped(rank_left, 2048u, 8u);
}

void radix_find_bin4096(uint rank_left) {
    radix_find_bin_striped(rank_left, 4096u, 16u);
}

// Vectorized F32x4RO histogram pass over `scores_row[0..n)` into
// `rs_mem[0..bin_mask]` for keys matching `(k & mask) == prefix`, coalescing
// exact `+0.0f` (`0x80000000u`) per subgroup to avoid ReLU zero-bin contention.
void radix_hist_scores_pass(
    uint64_t scores_row,
    uint n,
    uint prefix,
    uint mask,
    uint shift,
    uint bin_mask
) {
    uint tid = gl_LocalInvocationIndex;
    uint lane = gl_SubgroupInvocationID;
    uint quads = n >> 2u;
    uint zero_cnt = 0u;
    for (uint q = tid; q < quads; q += 256u) {
        vec4 s4 = RadixF32x4RO(scores_row).v[q];
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            uint k = radix_float_key(s4[c]);
            if ((k & mask) == prefix) {
                if (k == RADIX_POS_ZERO_KEY) {
                    zero_cnt++;
                } else {
                    atomicAdd(rs_mem[(k >> shift) & bin_mask], 1u);
                }
            }
        }
    }
    uint tail = quads << 2u;
    if (tid < (n & 3u)) {
        uint k = radix_float_key(F32RO(scores_row).v[tail + tid]);
        if ((k & mask) == prefix) {
            if (k == RADIX_POS_ZERO_KEY) {
                zero_cnt++;
            } else {
                atomicAdd(rs_mem[(k >> shift) & bin_mask], 1u);
            }
        }
    }
    zero_cnt = subgroupAdd(zero_cnt);
    if (lane == 0u && zero_cnt != 0u) {
        atomicAdd(rs_mem[(RADIX_POS_ZERO_KEY >> shift) & bin_mask], zero_cnt);
    }
    barrier();
}

// Single-pass two-stage stable scatter over `scores_row[0..n)`:
// - Every `i` with `key(i) > thresh` goes to `out_row[0 .. n_gt - 1]` in
//   strictly ascending index order.
// - The earliest `eq_needed` indices with `key(i) == thresh` go to
//   `out_row[n_gt .. n_gt + eq_needed - 1]` in strictly ascending index order.
// Processes 1024 elements per barrier (4 coalesced 32-lane chunks per subgroup)
// with double-buffered subgroup counts and exits early once all slots are full.
void radix_scatter_scores_two_stage(
    uint64_t scores_row,
    uint64_t out_row,
    uint n,
    uint thresh,
    uint n_gt,
    uint eq_needed
) {
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint gt_cursor = 0u;
    uint eq_cursor = 0u;
    uint iter = 0u;
    for (uint base = 0u; base < n; base += 1024u, iter++) {
        uint ping = iter & 1u;
        uint sg_start = base + sg * 128u;
        uint local_gt = 0u;
        uint local_eq = 0u;
        uint gt_bits = 0u;
        uint eq_bits = 0u;
        uint gt_offs = 0u;
        uint eq_offs = 0u;
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            uint i = sg_start + c * 32u + lane;
            bool valid = i < n;
            uint k = valid ? radix_float_key(F32RO(scores_row).v[i]) : 0u;
            bool is_gt = valid && (k > thresh);
            bool is_eq = valid && (k == thresh);
            uvec4 b_gt = subgroupBallot(is_gt);
            uvec4 b_eq = subgroupBallot(is_eq);
            if (is_gt) {
                gt_bits |= (1u << c);
                gt_offs |= ((local_gt + subgroupBallotExclusiveBitCount(b_gt)) << (c * 8u));
            }
            if (is_eq) {
                eq_bits |= (1u << c);
                eq_offs |= ((local_eq + subgroupBallotExclusiveBitCount(b_eq)) << (c * 8u));
            }
            local_gt += subgroupBallotBitCount(b_gt);
            local_eq += subgroupBallotBitCount(b_eq);
        }
        if (lane == 0u) {
            rs_sg_gt[ping][sg] = local_gt;
            rs_sg_eq[ping][sg] = local_eq;
        }
        barrier();
        uint v_gt = lane < 8u ? rs_sg_gt[ping][lane] : 0u;
        uint v_eq = lane < 8u ? rs_sg_eq[ping][lane] : 0u;
        uint sg_gt_base = gt_cursor + subgroupShuffle(subgroupExclusiveAdd(v_gt), sg);
        uint sg_eq_base = eq_cursor + subgroupShuffle(subgroupExclusiveAdd(v_eq), sg);
        gt_cursor += subgroupAdd(v_gt);
        eq_cursor += subgroupAdd(v_eq);
        if ((gt_bits | eq_bits) != 0u) {
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint i = sg_start + c * 32u + lane;
                if (((gt_bits >> c) & 1u) != 0u) {
                    uint dst = sg_gt_base + ((gt_offs >> (c * 8u)) & 255u);
                    U32(out_row).v[dst] = i;
                } else if (((eq_bits >> c) & 1u) != 0u) {
                    uint eq_pos = sg_eq_base + ((eq_offs >> (c * 8u)) & 255u);
                    if (eq_pos < eq_needed) {
                        U32(out_row).v[n_gt + eq_pos] = i;
                    }
                }
            }
        }
        if (gt_cursor == n_gt && eq_cursor >= eq_needed) {
            break;
        }
    }
}

// Single-pass two-stage stable scatter over pre-ordered `uvec2(key, idx)`
// survivors in `surv_row[0..count)`.
void radix_scatter_survivors_two_stage(
    uint64_t surv_row,
    uint64_t out_row,
    uint count,
    uint thresh,
    uint n_gt,
    uint eq_needed
) {
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint gt_cursor = 0u;
    uint eq_cursor = 0u;
    uint iter = 0u;
    for (uint base = 0u; base < count; base += 1024u, iter++) {
        uint ping = iter & 1u;
        uint sg_start = base + sg * 128u;
        uint local_gt = 0u;
        uint local_eq = 0u;
        uint gt_bits = 0u;
        uint eq_bits = 0u;
        uint gt_offs = 0u;
        uint eq_offs = 0u;
        uint idx0 = 0u, idx1 = 0u, idx2 = 0u, idx3 = 0u;
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            uint j = sg_start + c * 32u + lane;
            bool valid = j < count;
            uvec2 kv = valid ? U32x2RO(surv_row).v[j] : uvec2(0u);
            if (c == 0u) idx0 = kv.y;
            else if (c == 1u) idx1 = kv.y;
            else if (c == 2u) idx2 = kv.y;
            else idx3 = kv.y;
            bool is_gt = valid && (kv.x > thresh);
            bool is_eq = valid && (kv.x == thresh);
            uvec4 b_gt = subgroupBallot(is_gt);
            uvec4 b_eq = subgroupBallot(is_eq);
            if (is_gt) {
                gt_bits |= (1u << c);
                gt_offs |= ((local_gt + subgroupBallotExclusiveBitCount(b_gt)) << (c * 8u));
            }
            if (is_eq) {
                eq_bits |= (1u << c);
                eq_offs |= ((local_eq + subgroupBallotExclusiveBitCount(b_eq)) << (c * 8u));
            }
            local_gt += subgroupBallotBitCount(b_gt);
            local_eq += subgroupBallotBitCount(b_eq);
        }
        if (lane == 0u) {
            rs_sg_gt[ping][sg] = local_gt;
            rs_sg_eq[ping][sg] = local_eq;
        }
        barrier();
        uint v_gt = lane < 8u ? rs_sg_gt[ping][lane] : 0u;
        uint v_eq = lane < 8u ? rs_sg_eq[ping][lane] : 0u;
        uint sg_gt_base = gt_cursor + subgroupShuffle(subgroupExclusiveAdd(v_gt), sg);
        uint sg_eq_base = eq_cursor + subgroupShuffle(subgroupExclusiveAdd(v_eq), sg);
        gt_cursor += subgroupAdd(v_gt);
        eq_cursor += subgroupAdd(v_eq);
        if ((gt_bits | eq_bits) != 0u) {
            [[unroll]] for (uint c = 0u; c < 4u; c++) {
                uint idx = c == 0u ? idx0 : (c == 1u ? idx1 : (c == 2u ? idx2 : idx3));
                if (((gt_bits >> c) & 1u) != 0u) {
                    uint dst = sg_gt_base + ((gt_offs >> (c * 8u)) & 255u);
                    U32(out_row).v[dst] = idx;
                } else if (((eq_bits >> c) & 1u) != 0u) {
                    uint eq_pos = sg_eq_base + ((eq_offs >> (c * 8u)) & 255u);
                    if (eq_pos < eq_needed) {
                        U32(out_row).v[n_gt + eq_pos] = idx;
                    }
                }
            }
        }
        if (gt_cursor == n_gt && eq_cursor >= eq_needed) {
            break;
        }
    }
}

#endif
