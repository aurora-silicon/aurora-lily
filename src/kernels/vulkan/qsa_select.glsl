// Shared QSA top-k block selection (`qsa_select.glsl`):
//
// 1. `qsa_select_ballot_body`: 2-pass 12-bit fused `subgroupBallot` top-K
//    selection with 0 B extra global workspace and 16,464 B shared memory.
//    - Pass 1 reads scores once with coalesced float4 loads into a 4096-bin
//      histogram (top 12 bits of the 31-bit non-negative score key, bits
//      19..30). Zero-bin contention (ReLU zeros, <= 0, -inf, NaN) is coalesced
//      via `subgroupBallot` into one atomic per subgroup.
//    - Case A (`bin0_count == k_rem0`): exact prefix boundary. Pass 2 marks
//      kept blocks directly via `subgroupBallot` and emits ascending indices.
//    - Case B (`bin0_count <= QSA_CAND_MAX && nb <= QSA_BALLOT_MAX_NB`):
//      Pass 2 marks strictly-above blocks into a 512-word shared bitmap via
//      `subgroupBallot` (1 store per 32 blocks) while gathering `bin0`
//      candidates into aliased shared memory. All remaining 19 bits (8+8+3)
//      and exact ascending tie-break cutoff (8+6 bits on block index) finish
//      purely in shared memory with zero extra DRAM reads.
//    - Case C (fallback for `bin0_count > QSA_CAND_MAX` or `nb > 16384`):
//      finishes the remaining 19 bits over DRAM and compacts in ascending
//      order, guaranteeing 100% bit-exact parity for every input.
//
// 2. `qsa_select_body_{4,8,16}` (legacy 4-pass 256-bin radix select, kept for
//    `LILY_QSA_BALLOT=0` A/B comparisons and regression checks).

#ifdef QSA_SELECT_BALLOT_IMPL

#define QSA_BALLOT_HIST_BINS 4096u
#define QSA_BALLOT_SHIFT     19u
#define QSA_BALLOT_MAX_NB    16384u
#define QSA_BALLOT_MAX_WORDS 512u
#define QSA_CAND_MAX         1664u
#define QSA_HIST_OFF         0u
#define QSA_BITS_OFF         256u
#define QSA_CAND_KEY_OFF     768u
#define QSA_CAND_IDX_OFF     2432u

// Shared memory layout (16,464 B total, 0 B extra global workspace):
//   Pass 1:    sel_mem[0..4095] = 4096-bin top-12-bit histogram.
//   Pass 2+:   sel_mem[0..255]  = 256-bin sub-radix histogram,
//              sel_mem[256..767] = 512-word (16,384-block) selection bitmap,
//              sel_mem[768..2431] = candidate keys (up to 1,664),
//              sel_mem[2432..4095] = candidate block indices (up to 1,664).
shared uint sel_mem[QSA_BALLOT_HIST_BINS];
shared uint sel_sums[QSA_SELECT_TG / 32u];
shared uint sel_scalar[4]; // [0]=prefix/bin0, [1]=k_rem, [2]=cand_count, [3]=bin0_count/tie_cutoff

uint qsa_ballot_scan(uint value, out uint total) {
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint local = subgroupExclusiveAdd(value);
    uint sg_total = subgroupAdd(value);
    if (lane == 0u) sel_sums[sg] = sg_total;
    barrier();
    uint mine = sel_sums[lane & (QSA_SELECT_TG / 32u - 1u)];
    if (lane >= QSA_SELECT_TG / 32u) mine = 0u;
    uint before = subgroupAdd(lane < sg ? mine : 0u);
    total = subgroupAdd(mine);
    return before + local;
}

// Emits all set bits in `sel_mem[QSA_BITS_OFF .. QSA_BITS_OFF + words - 1]`
// into `sel_row` in strict ascending block order (requires `words <= 512`).
void qsa_ballot_emit_bitmap(U32 sel_row, uint words) {
    uint tid = thread_index_in_threadgroup;
    uint word = (tid < words) ? sel_mem[QSA_BITS_OFF + tid] : 0u;
    uint total_out;
    uint dst = qsa_ballot_scan(bitCount(word), total_out);
    uint b_base = tid << 5u;
    while (word != 0u) {
        uint bit = findLSB(word);
        sel_row.v[dst++] = b_base | bit;
        word &= word - 1u;
    }
}

void qsa_select_ballot_body(F32 row, U32 sel_row, uint nb, uint k_max) {
    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    // Pass 1: clear 4096-bin histogram (8 bins/thread).
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        sel_mem[tid + i * QSA_SELECT_TG] = 0u;
    }
    barrier();

    // Coalesced float4 Pass 1 with subgroupBallot coalescing on bin 0
    // (ReLU zeros, <= 0, -inf, NaN all collapse to key 0 -> bin 0).
    for (uint base = 0u; base < nb; base += 4u * QSA_SELECT_TG) {
        uint b4 = base + tid * 4u;
        vec4 v = vec4(-1.0);
        if (b4 + 4u <= nb) {
            v = F32x4(row).v[b4 >> 2u];
        } else if (b4 < nb) {
            v.x = row.v[b4];
            if (b4 + 1u < nb) v.y = row.v[b4 + 1u];
            if (b4 + 2u < nb) v.z = row.v[b4 + 2u];
            if (b4 + 3u < nb) v.w = row.v[b4 + 3u];
        }
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            uint bi = b4 + i;
            uint bin = (bi < nb) ? (qsa_key(v[i]) >> QSA_BALLOT_SHIFT) : 0xFFFFFFFFu;
            uvec4 zbal = subgroupBallot(bin == 0u);
            uint zcnt = subgroupBallotBitCount(zbal);
            if (zcnt > 0u && lane == subgroupBallotFindLSB(zbal)) {
                atomicAdd(sel_mem[0], zcnt);
            }
            if (bin != 0u && bin != 0xFFFFFFFFu) {
                atomicAdd(sel_mem[bin], 1u);
            }
        }
    }
    barrier();

    // Descending scan over the 4096 bins (8 contiguous bins per thread).
    uint lo_bin = (511u - tid) * 8u;
    uint hc[8];
    uint local_sum = 0u;
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        uint c = sel_mem[lo_bin + (7u - i)];
        hc[i] = c;
        local_sum += c;
    }
    uint total_hist;
    uint above_tg = qsa_ballot_scan(local_sum, total_hist);
    if (above_tg < k_max && above_tg + local_sum >= k_max) {
        uint run = above_tg;
        [[unroll]] for (uint i = 0u; i < 8u; ++i) {
            uint c = hc[i];
            if (run < k_max && run + c >= k_max) {
                sel_scalar[0] = lo_bin + (7u - i);
                sel_scalar[1] = k_max - run;
                sel_scalar[2] = 0u;
                sel_scalar[3] = c;
            }
            run += c;
        }
    }
    barrier();

    uint bin0 = sel_scalar[0];
    uint k_rem0 = sel_scalar[1];
    uint bin0_count = sel_scalar[3];
    uint words = (nb + 31u) >> 5u;

    // Case A: exact 12-bit boundary — every block with top12 >= bin0 is taken.
    if (bin0_count == k_rem0) {
        if (words <= QSA_BALLOT_MAX_WORDS) {
            for (uint w = sg; w < words; w += QSA_SELECT_TG / 32u) {
                uint b = (w << 5u) + lane;
                bool keep = (b < nb) && ((qsa_key(row.v[b < nb ? b : 0u]) >> QSA_BALLOT_SHIFT) >= bin0);
                uvec4 bal = subgroupBallot(keep);
                if (lane == 0u) sel_mem[QSA_BITS_OFF + w] = bal.x;
            }
            barrier();
            qsa_ballot_emit_bitmap(sel_row, words);
            return;
        }
        // Streaming Case A for > 16,384 blocks (> 64K tokens).
        uint dst_base = 0u;
        for (uint w0 = 0u; w0 < words; w0 += QSA_SELECT_TG / 32u) {
            uint w = w0 + sg;
            uint b = (w << 5u) + lane;
            bool keep = (w < words) && (b < nb)
                && ((qsa_key(row.v[b < nb ? b : 0u]) >> QSA_BALLOT_SHIFT) >= bin0);
            uint mask_w = subgroupBallot(keep).x;
            uint cnt = (lane == 0u) ? bitCount(mask_w) : 0u;
            uint total_chunk;
            uint off = qsa_ballot_scan(cnt, total_chunk);
            if (lane == 0u && mask_w != 0u) {
                uint d = dst_base + off;
                uint b_base = w << 5u;
                while (mask_w != 0u) {
                    uint bit = findLSB(mask_w);
                    sel_row.v[d++] = b_base | bit;
                    mask_w &= mask_w - 1u;
                }
            }
            dst_base += total_chunk;
            barrier();
        }
        return;
    }

    // Case B: fused Pass 2 — subgroupBallot marks strictly-above blocks into
    // shared bitmap while gathering `bin0` candidates (<= QSA_CAND_MAX) into
    // shared memory. All remaining radix + tie-break passes run purely in SMEM.
    if (bin0_count <= QSA_CAND_MAX && words <= QSA_BALLOT_MAX_WORDS) {
        for (uint w = sg; w < words; w += QSA_SELECT_TG / 32u) {
            uint b = (w << 5u) + lane;
            bool valid = b < nb;
            uint k = valid ? qsa_key(row.v[b]) : QSA_NO_KEY;
            uint top = valid ? (k >> QSA_BALLOT_SHIFT) : 0xFFFFFFFFu;
            bool is_above = valid && (top > bin0);
            bool is_cand = valid && (top == bin0);
            uvec4 bal_above = subgroupBallot(is_above);
            if (lane == 0u) sel_mem[QSA_BITS_OFF + w] = bal_above.x;
            uvec4 bal_cand = subgroupBallot(is_cand);
            uint c_cnt = subgroupBallotBitCount(bal_cand);
            if (c_cnt > 0u) {
                uint c_base = 0u;
                if (lane == 0u) c_base = atomicAdd(sel_scalar[2], c_cnt);
                c_base = subgroupBroadcastFirst(c_base);
                if (is_cand) {
                    uint pos = c_base + subgroupBallotExclusiveBitCount(bal_cand);
                    sel_mem[QSA_CAND_KEY_OFF + pos] = k;
                    sel_mem[QSA_CAND_IDX_OFF + pos] = b;
                }
            }
        }
        barrier();

        uint cand_count = sel_scalar[2];
        uint prefix = bin0 << QSA_BALLOT_SHIFT;
        uint mask = 0xFFFu << QSA_BALLOT_SHIFT;
        uint k_rem = k_rem0;
        bool all_in_prefix = false;

        // Refine remaining 19 bits in shared memory: 8 + 8 + 3 bits.
        for (uint p = 0u; p < 3u; ++p) {
            uint shift = (p == 0u) ? 11u : ((p == 1u) ? 3u : 0u);
            uint bmask = (p < 2u) ? 0xFFu : 0x07u;
            uint nb_p = (p < 2u) ? 256u : 8u;
            if (tid < nb_p) sel_mem[QSA_HIST_OFF + tid] = 0u;
            barrier();
            for (uint i = tid; i < cand_count; i += QSA_SELECT_TG) {
                uint k = sel_mem[QSA_CAND_KEY_OFF + i];
                if ((k & mask) == prefix) {
                    atomicAdd(sel_mem[QSA_HIST_OFF + ((k >> shift) & bmask)], 1u);
                }
            }
            barrier();
            uint c = (tid < nb_p) ? sel_mem[QSA_HIST_OFF + (nb_p - 1u - tid)] : 0u;
            uint total_p;
            uint above_p = qsa_ballot_scan(c, total_p);
            if (tid < nb_p && above_p < k_rem && above_p + c >= k_rem) {
                uint bin_p = nb_p - 1u - tid;
                sel_scalar[0] = prefix | (bin_p << shift);
                sel_scalar[1] = k_rem - above_p;
                sel_scalar[3] = c;
            }
            barrier();
            prefix = sel_scalar[0];
            k_rem = sel_scalar[1];
            mask |= bmask << shift;
            if (sel_scalar[3] == k_rem) {
                all_in_prefix = true;
                break;
            }
        }

        uint tie_cutoff = 0xFFFFFFFFu;
        if (!all_in_prefix) {
            // Exact deterministic tie-breaking (lowest block indices first)
            // inside shared memory: 2-pass ascending radix on 14-bit block id.
            uint n_tie = 0u;
            for (uint i = tid; i < cand_count; i += QSA_SELECT_TG) {
                if (sel_mem[QSA_CAND_KEY_OFF + i] == prefix) n_tie += 1u;
            }
            uint total_ties;
            qsa_ballot_scan(n_tie, total_ties);
            barrier();
            if (total_ties > k_rem) {
                // Pass T1: high 8 bits (idx >> 6, 0..255), ascending scan.
                if (tid < 256u) sel_mem[QSA_HIST_OFF + tid] = 0u;
                barrier();
                for (uint i = tid; i < cand_count; i += QSA_SELECT_TG) {
                    if (sel_mem[QSA_CAND_KEY_OFF + i] == prefix) {
                        uint b = sel_mem[QSA_CAND_IDX_OFF + i];
                        atomicAdd(sel_mem[QSA_HIST_OFF + (b >> 6u)], 1u);
                    }
                }
                barrier();
                uint c1 = (tid < 256u) ? sel_mem[QSA_HIST_OFF + tid] : 0u;
                uint total_t1;
                uint below_t1 = qsa_ballot_scan(c1, total_t1);
                if (tid < 256u && below_t1 < k_rem && below_t1 + c1 >= k_rem) {
                    sel_scalar[1] = k_rem - below_t1;
                    sel_scalar[3] = tid;
                }
                barrier();
                uint hi_b = sel_scalar[3];
                uint t_rem = sel_scalar[1];

                // Pass T2: low 6 bits (idx & 63, 0..63) inside `hi_b`.
                if (tid < 64u) sel_mem[QSA_HIST_OFF + tid] = 0u;
                barrier();
                for (uint i = tid; i < cand_count; i += QSA_SELECT_TG) {
                    if (sel_mem[QSA_CAND_KEY_OFF + i] == prefix) {
                        uint b = sel_mem[QSA_CAND_IDX_OFF + i];
                        if ((b >> 6u) == hi_b) {
                            atomicAdd(sel_mem[QSA_HIST_OFF + (b & 63u)], 1u);
                        }
                    }
                }
                barrier();
                uint c2 = (tid < 64u) ? sel_mem[QSA_HIST_OFF + tid] : 0u;
                uint total_t2;
                uint below_t2 = qsa_ballot_scan(c2, total_t2);
                if (tid < 64u && below_t2 < t_rem && below_t2 + c2 >= t_rem) {
                    sel_scalar[3] = (hi_b << 6u) | tid;
                }
                barrier();
                tie_cutoff = sel_scalar[3];
            }
        }

        // Mark kept candidates into the shared selection bitmap.
        for (uint i = tid; i < cand_count; i += QSA_SELECT_TG) {
            uint k = sel_mem[QSA_CAND_KEY_OFF + i];
            uint b = sel_mem[QSA_CAND_IDX_OFF + i];
            bool keep = all_in_prefix
                ? ((k & mask) >= prefix)
                : (k > prefix || (k == prefix && b <= tie_cutoff));
            if (keep) {
                atomicOr(sel_mem[QSA_BITS_OFF + (b >> 5u)], 1u << (b & 31u));
            }
        }
        barrier();

        qsa_ballot_emit_bitmap(sel_row, words);
        return;
    }

    // Case C: exact DRAM fallback (bin0_count > QSA_CAND_MAX or nb > 16,384).
    // Finishes the remaining 19 bits in 3 passes (8 + 8 + 3) and compacts in
    // ascending block order with chunked scans (CHUNK <= 8192 fits 16-bit counters).
    uint prefix = bin0 << QSA_BALLOT_SHIFT;
    uint mask = 0xFFFu << QSA_BALLOT_SHIFT;
    uint k_rem = k_rem0;
    for (uint p = 0u; p < 3u; ++p) {
        uint shift = (p == 0u) ? 11u : ((p == 1u) ? 3u : 0u);
        uint bmask = (p < 2u) ? 0xFFu : 0x07u;
        uint nb_p = (p < 2u) ? 256u : 8u;
        if (tid < nb_p) sel_mem[QSA_HIST_OFF + tid] = 0u;
        barrier();
        for (uint b = tid; b < nb; b += QSA_SELECT_TG) {
            uint k = qsa_key(row.v[b]);
            if ((k & mask) == prefix) {
                atomicAdd(sel_mem[QSA_HIST_OFF + ((k >> shift) & bmask)], 1u);
            }
        }
        barrier();
        uint c = (tid < nb_p) ? sel_mem[QSA_HIST_OFF + (nb_p - 1u - tid)] : 0u;
        uint total_p;
        uint above_p = qsa_ballot_scan(c, total_p);
        if (tid < nb_p && above_p < k_rem && above_p + c >= k_rem) {
            sel_scalar[0] = prefix | ((nb_p - 1u - tid) << shift);
            sel_scalar[1] = k_rem - above_p;
        }
        barrier();
        prefix = sel_scalar[0];
        k_rem = sel_scalar[1];
        mask |= bmask << shift;
    }
    uint threshold = prefix;
    uint ties_to_take = k_rem;

    // Ascending compaction in chunks of 16 * 512 = 8192 blocks.
    const uint FB_CACHE = 16u;
    const uint FB_CHUNK = FB_CACHE * QSA_SELECT_TG;
    uint sel_base = 0u;
    uint tie_base = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += FB_CHUNK) {
        uint t0 = b0 + tid * FB_CACHE;
        uint n_above = 0u;
        uint n_tie = 0u;
        [[unroll]] for (uint i = 0u; i < FB_CACHE; ++i) {
            uint b = t0 + i;
            if (b < nb) {
                uint k = qsa_key(row.v[b]);
                n_above += (k > threshold) ? 1u : 0u;
                n_tie += (k == threshold) ? 1u : 0u;
            }
        }
        uint totals;
        uint ranks = qsa_ballot_scan((n_tie << 16u) | n_above, totals);
        uint quota = (ties_to_take > tie_base) ? (ties_to_take - tie_base) : 0u;
        uint a = sel_base + (ranks & 0xFFFFu);
        uint t = ranks >> 16u;
        [[unroll]] for (uint i = 0u; i < FB_CACHE; ++i) {
            uint b = t0 + i;
            if (b < nb) {
                uint k = qsa_key(row.v[b]);
                bool above = k > threshold;
                bool tie = k == threshold;
                if (above || (tie && t < quota)) {
                    sel_row.v[a + min(t, quota)] = b;
                }
                a += above ? 1u : 0u;
                t += tie ? 1u : 0u;
            }
        }
        sel_base += (totals & 0xFFFFu) + min(totals >> 16u, quota);
        tie_base += totals >> 16u;
        barrier();
    }
}

#else

// Legacy 4-pass 256-bin radix select (qsa.metal's `qsa_select_body<CACHE>`),
// retained for `LILY_QSA_BALLOT=0` A/B comparisons.
#ifndef QSA_LOAD_QUAD
// Four keys by one load where the row holds all four.
#define QSA_LOAD_QUAD(q)                                                                     \
    {                                                                                        \
        uint b = b0 + t0 + 4 * (q);                                                          \
        if (b + 4 <= nb) {                                                                   \
            uvec4 k = qsa_key(F32x4(row).v[b >> 2]);                                         \
            keys[4 * (q)] = k.x;                                                             \
            keys[4 * (q) + 1] = k.y;                                                         \
            keys[4 * (q) + 2] = k.z;                                                         \
            keys[4 * (q) + 3] = k.w;                                                         \
        } else {                                                                             \
            keys[4 * (q)] = qsa_key_at(row, b, nb);                                          \
            keys[4 * (q) + 1] = qsa_key_at(row, b + 1, nb);                                  \
            keys[4 * (q) + 2] = qsa_key_at(row, b + 2, nb);                                  \
            keys[4 * (q) + 3] = qsa_key_at(row, b + 3, nb);                                  \
        }                                                                                    \
    }
// Top digit: the lane's smallest bin from `low` up, and its keys in `leader`.
#define QSA_TOP_NEXT(i)                                                                      \
    next = min(next, (keys[i] >> 24) - low < 0x80u - low ? keys[i] >> 24 : 0xFFu);
#define QSA_TOP_COUNT(i) count += (keys[i] >> 24) == leader ? 1u : 0u;
#define QSA_COUNT(i)                                                                         \
    if ((keys[i] & mask) == prefix) atomicAdd(hist[which][(keys[i] >> shift) & 0xFFu], 1u);
#define QSA_TALLY(i)                                                                         \
    n_above += int(keys[i]) > int(threshold) ? 1u : 0u;                                      \
    n_tie += keys[i] == threshold ? 1u : 0u;
// A key above the threshold lands after the taken keys before it, a tie
// within the quota likewise: the same slot, a + min(t, quota).
#define QSA_PLACE(i)                                                                         \
    {                                                                                        \
        bool above = int(keys[i]) > int(threshold);                                          \
        bool tie = keys[i] == threshold;                                                     \
        if (above || (tie && t < quota)) sel_row.v[a + min(t, quota)] = b0 + t0 + (i);       \
        a += above ? 1u : 0u;                                                                \
        t += tie ? 1u : 0u;                                                                  \
    }
#endif

// The chunks of a row: one, whose keys the registers hold from the start,
// or (QSA_SELECT_CHUNKS) several, each re-read from the score row by every
// walk when the row has more than one.
#undef QSA_EACH_CHUNK
#undef QSA_CHUNK_KEYS
#ifdef QSA_SELECT_CHUNKS
#define QSA_EACH_CHUNK for (uint b0 = 0; b0 < nb; b0 += CHUNK)
#define QSA_CHUNK_KEYS                                                                       \
    if (nb > CHUNK) {                                                                        \
        QSA_EACH_QUAD(QSA_LOAD_QUAD)                                                         \
    }
#else
#define QSA_EACH_CHUNK
#define QSA_CHUNK_KEYS
#endif

void QSA_SELECT_BODY(F32 row, U32 sel_row, uint nb, uint k_max) {
    const uint CACHE = QSA_CACHE;
    const uint CHUNK = CACHE * QSA_SELECT_TG;
    uint tid = thread_index_in_threadgroup;
    uint t0 = tid * CACHE;
    uint keys[QSA_CACHE];
    {
        const uint b0 = 0;
        QSA_EACH_QUAD(QSA_LOAD_QUAD)
    }
    if (tid < 256) {
        hist[0][tid] = 0u;
        hist[1][tid] = 0u;
    }
    barrier();

    uint prefix = 0;
    uint mask = 0;
    uint k_rem = k_max;
    for (uint pass = 0; pass < 4; ++pass) {
        uint shift = 24 - 8 * pass;
        uint which = pass & 1;
#ifndef QSA_SELECT_CHUNKS
        const uint b0 = 0;
#endif
        QSA_EACH_CHUNK {
            QSA_CHUNK_KEYS
            if (pass == 0) {
                uint low = 0;
                while (true) {
                    uint next = 0xFFu;
                    QSA_EACH_KEY(QSA_TOP_NEXT)
                    uint leader = subgroupMin(next);
                    if (leader == 0xFFu) break;
                    uint count = 0;
                    QSA_EACH_KEY(QSA_TOP_COUNT)
                    count = subgroupAdd(count);
                    if (thread_index_in_simdgroup == 0) atomicAdd(hist[which][leader], count);
                    low = leader + 1;
                }
            } else {
                QSA_EACH_KEY(QSA_COUNT)
            }
        }
        barrier();
        uint c = tid < 256 ? hist[which][255 - tid] : 0u;
        uint total;
        uint above = qsa_scan(c, total);
        if (tid < 256 && above < k_rem && above + c >= k_rem) {
            prefix_s = prefix | ((255 - tid) << shift);
            k_rem_s = k_rem - above;
        }
        if (tid < 256) hist[which][tid] = 0u;
        barrier();
        prefix = prefix_s;
        k_rem = k_rem_s;
        mask |= 0xFFu << shift;
    }
    uint threshold = prefix;
    uint ties_to_take = k_rem;

    uint sel_base = 0;
    uint tie_base = 0;
#ifndef QSA_SELECT_CHUNKS
    const uint b0 = 0;
#endif
    QSA_EACH_CHUNK {
        QSA_CHUNK_KEYS
        uint n_above = 0;
        uint n_tie = 0;
        QSA_EACH_KEY(QSA_TALLY)
        uint totals;
        uint ranks = qsa_scan((n_tie << 16) | n_above, totals);
        uint quota = ties_to_take > tie_base ? ties_to_take - tie_base : 0u;
        uint a = sel_base + (ranks & 0xFFFFu);
        uint t = ranks >> 16;
        QSA_EACH_KEY(QSA_PLACE)
        sel_base += (totals & 0xFFFFu) + min(totals >> 16, quota);
        tie_base += totals >> 16;
#ifdef QSA_SELECT_CHUNKS
        barrier();
#endif
    }
}

#endif // QSA_SELECT_BALLOT_IMPL
