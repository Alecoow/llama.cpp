#pragma once

// Exact FP32 operator fusions targeting Muse Glimmer 1.5 and DFlash-2 decode/verify on Intel Arc B70.
// Every fusion is env-gated and preserves exact FP32 math.

#include "common.hpp"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace ggml_sycl_muse {

// ---------------------------------------------------------------------------
// 1. Fused DFlash-2 causal depthwise conv (K=2)
//    Replaces CONT -> REPEAT -> ADD -> CONT -> MUL -> CONT -> PAD -> MUL -> ADD
//    (9 kernel launches + temp traffic) with 1 single launch.
//    Handles arbitrary H, group_size G, block_size B (<= 32), n_blocks.
//    Safe even if dst aliases hidden (each work-item reads its full (h, blk) column into registers).
// ---------------------------------------------------------------------------

struct dflash2_conv_match {
    ggml_tensor *       out       = nullptr; // final ADD node
    const ggml_tensor * hidden    = nullptr; // [H, T] F32 contiguous
    const ggml_tensor * dynamic   = nullptr; // [n_groups * 2 * 2, T] F32 contiguous (parent of view_3d)
    const ggml_tensor * base      = nullptr; // [H, 2, 2] F32 contiguous (or view_1d base)
    int64_t             hidden_sz = 0;
    int64_t             n_tokens  = 0;
    int64_t             n_blocks  = 0;
    int64_t             block_sz  = 0;
    int64_t             n_groups  = 0;
    int64_t             grp_sz    = 0;
    int64_t             dyn_side_off_f32 = 0;  // offset in floats from dynamic->data to side
    int64_t             dyn_stride_t_f32 = 0;  // dynamic stride per token (nb[3]/4)
    int64_t             dyn_stride_k_f32 = 0;  // dynamic stride per tap (nb[1]/4)
    int64_t             base_side_off_f32 = 0; // offset in floats from base->data to side
    ggml_tensor *       skip_nodes[8] = {};
    int                 n_skip = 0;
};

static inline const ggml_tensor * peel_reshape(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE)) {
        t = t->src[0];
    }
    return t;
}

static inline bool tensor_only_used_by(const ggml_cgraph * cgraph,
                                       const ggml_tensor * target,
                                       const std::unordered_set<const ggml_tensor *> & allowed_users) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (allowed_users.count(n)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == target) {
                return false;
            }
        }
    }
    return true;
}

// Match a single build_dflash2_conv (K=2) ending at ADD node `out`.
static inline bool match_dflash2_conv_at(const ggml_cgraph * cgraph,
                                         int out_idx,
                                         dflash2_conv_match & m) {
    ggml_tensor * out = cgraph->nodes[out_idx];
    if (out->op != GGML_OP_ADD || out->type != GGML_TYPE_F32 ||
        out->ne[2] != 1 || out->ne[3] != 1 || !ggml_is_contiguous(out)) {
        return false;
    }
    ggml_tensor * s0 = out->src[0];
    ggml_tensor * s1 = out->src[1];
    if (!s0 || !s1 || s0->op != GGML_OP_MUL || s1->op != GGML_OP_MUL) {
        return false;
    }
    if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(s0, out) || !ggml_are_same_shape(s1, out)) {
        return false;
    }

    // Try both orders for (tap0, tap1)
    auto try_order = [&](ggml_tensor * t0, ggml_tensor * t1) -> bool {
        // t0 = MUL(reshape(cont0), reshape(blocks))
        // t1 = MUL(reshape(cont1), reshape(pad1))
        auto find_cont_and_other = [](ggml_tensor * mul, ggml_tensor *& cont_out, ggml_tensor *& other_out) {
            for (int k = 0; k < 2; ++k) {
                const ggml_tensor * a = peel_reshape(mul->src[k]);
                if (a && a->op == GGML_OP_CONT && a->src[0] && a->src[0]->op == GGML_OP_VIEW) {
                    cont_out  = const_cast<ggml_tensor *>(a);
                    other_out = mul->src[1 - k];
                    return true;
                }
            }
            return false;
        };
        ggml_tensor * cont0 = nullptr, * val0_raw = nullptr;
        ggml_tensor * cont1 = nullptr, * val1_raw = nullptr;
        if (!find_cont_and_other(t0, cont0, val0_raw) ||
            !find_cont_and_other(t1, cont1, val1_raw)) {
            return false;
        }
        const ggml_tensor * v0 = cont0->src[0];
        const ggml_tensor * v1 = cont1->src[0];
        if (v0->op != GGML_OP_VIEW || v1->op != GGML_OP_VIEW) {
            return false;
        }
        ggml_tensor * w_all = v0->src[0];
        if (!w_all || v1->src[0] != w_all || w_all->op != GGML_OP_ADD) {
            return false;
        }
        // Check tap offsets: v0 off=0, v1 off=w_all->nb[2] (K=2)
        if (w_all->ne[2] != 2 || v0->ne[2] != 1 || v1->ne[2] != 1) {
            return false;
        }
        if (v0->view_offs != 0 || v1->view_offs != w_all->nb[2]) {
            return false;
        }
        const int64_t G   = w_all->ne[0];
        const int64_t Gn  = w_all->ne[1];
        const int64_t K   = w_all->ne[2];
        const int64_t T   = w_all->ne[3];
        const int64_t H   = out->ne[0];
        if (K != 2 || H != G * Gn || T != out->ne[1] || G <= 0 || Gn <= 0 || T <= 0) {
            return false;
        }

        // val1_raw should be reshape(pad_ext(view_3d(blocks)))
        const ggml_tensor * pad1_c = peel_reshape(val1_raw);
        if (!pad1_c || pad1_c->op != GGML_OP_PAD) {
            return false;
        }
        // Check pad_ext params: lp0=0, rp0=0, lp1=1, rp1=0, lp2=0, rp2=0, lp3=0, rp3=0, circular=0
        const int32_t * pp = (const int32_t *) pad1_c->op_params;
        if (pp[0] != 0 || pp[1] != 0 || pp[2] != 1 || pp[3] != 0 ||
            pp[4] != 0 || pp[5] != 0 || pp[6] != 0 || pp[7] != 0) {
            return false;
        }
        const ggml_tensor * prev_v = pad1_c->src[0];
        if (!prev_v || prev_v->op != GGML_OP_VIEW || prev_v->view_offs != 0) {
            return false;
        }
        const ggml_tensor * blocks_0 = peel_reshape(val0_raw);
        const ggml_tensor * blocks_1 = prev_v->src[0];
        if (!blocks_0 || !blocks_1 || blocks_0 != peel_reshape(blocks_1)) {
            return false;
        }
        const int64_t B = blocks_1->ne[1];
        const int64_t n_blocks = blocks_1->ne[2];
        if (B < 2 || B > 32 || n_blocks <= 0 || B * n_blocks != T || blocks_1->ne[0] != H) {
            return false;
        }
        if (prev_v->ne[0] != H || prev_v->ne[1] != B - 1 || prev_v->ne[2] != n_blocks) {
            return false;
        }
        if (!ggml_is_contiguous(blocks_0) || blocks_0->type != GGML_TYPE_F32) {
            return false;
        }

        // Trace w_all = ADD(rep, base_side)
        std::unordered_set<const ggml_tensor *> internal = {};
        if (blocks_1 != blocks_0) {
            internal.insert(blocks_1);
        }
        ggml_tensor * rep = nullptr;
        const ggml_tensor * base_side_raw = nullptr;
        if (w_all->src[0] && w_all->src[0]->op == GGML_OP_REPEAT) {
            rep = w_all->src[0];
            base_side_raw = w_all->src[1];
        } else if (w_all->src[1] && w_all->src[1]->op == GGML_OP_REPEAT) {
            rep = w_all->src[1];
            base_side_raw = w_all->src[0];
        } else {
            return false;
        }
        if (!base_side_raw || base_side_raw->type != GGML_TYPE_F32) {
            return false;
        }
        const ggml_tensor * base_v = peel_reshape(base_side_raw);
        if (!base_v || base_v->op != GGML_OP_VIEW || !base_v->src[0]) {
            return false;
        }
        const ggml_tensor * base_t = base_v->src[0];
        if (!ggml_is_contiguous(base_t) || base_t->type != GGML_TYPE_F32 ||
            base_v->view_offs % sizeof(float) != 0) {
            return false;
        }
        if (ggml_nelements(base_v) != H * K) {
            return false;
        }

        // Trace rep = REPEAT(reshape(cont_c))
        const ggml_tensor * cont_c_c = peel_reshape(rep->src[0]);
        if (!cont_c_c || cont_c_c->op != GGML_OP_CONT || !cont_c_c->src[0]) {
            return false;
        }
        ggml_tensor * cont_c = const_cast<ggml_tensor *>(cont_c_c);
        const ggml_tensor * dyn_v = cont_c->src[0];
        if (dyn_v->op != GGML_OP_VIEW || dyn_v->ne[0] != Gn || dyn_v->ne[1] != K || dyn_v->ne[2] != T) {
            return false;
        }
        const ggml_tensor * dyn_t = dyn_v->src[0];
        if (!dyn_t || dyn_t->type != GGML_TYPE_F32) {
            return false;
        }
        if (dyn_v->view_offs % sizeof(float) != 0 ||
            dyn_v->nb[0] != sizeof(float) ||
            dyn_v->nb[1] % sizeof(float) != 0 ||
            dyn_v->nb[2] % sizeof(float) != 0) {
            return false;
        }

        // Ensure all 8 intermediate compute nodes are single-use inside this subgraph
        // (views/reshapes are zero-cost metadata; check the actual compute nodes).
        ggml_tensor * pad1 = const_cast<ggml_tensor *>(pad1_c);
        for (const ggml_tensor * u : { (const ggml_tensor *) cont_c, (const ggml_tensor *) rep,
                                       (const ggml_tensor *) w_all, (const ggml_tensor *) cont0,
                                       (const ggml_tensor *) t0, (const ggml_tensor *) cont1,
                                       (const ggml_tensor *) pad1, (const ggml_tensor *) t1,
                                       (const ggml_tensor *) out, v0, v1, prev_v, base_v, dyn_v }) {
            internal.insert(u);
        }
        // Also allow any reshape wrappers feeding our ops
        for (const ggml_tensor * u : { t0->src[0], t0->src[1], t1->src[0], t1->src[1], rep->src[0], w_all->src[0], w_all->src[1] }) {
            const ggml_tensor * p = u;
            while (p && p->op == GGML_OP_RESHAPE) {
                internal.insert(p);
                p = p->src[0];
            }
        }
        for (ggml_tensor * sk : { cont_c, rep, w_all, cont0, t0, cont1, pad1, t1 }) {
            if (!tensor_only_used_by(cgraph, sk, internal)) {
                return false;
            }
        }

        m.out               = out;
        m.hidden            = blocks_0;
        m.dynamic           = dyn_t;
        m.base              = base_t;
        m.hidden_sz         = H;
        m.n_tokens          = T;
        m.n_blocks          = n_blocks;
        m.block_sz          = B;
        m.n_groups          = Gn;
        m.grp_sz            = G;
        m.dyn_side_off_f32  = (int64_t)(dyn_v->view_offs / sizeof(float));
        m.dyn_stride_k_f32  = (int64_t)(dyn_v->nb[1] / sizeof(float));
        m.dyn_stride_t_f32  = (int64_t)(dyn_v->nb[2] / sizeof(float));
        m.base_side_off_f32 = (int64_t)(base_v->view_offs / sizeof(float));
        m.n_skip            = 8;
        m.skip_nodes[0]     = cont_c;
        m.skip_nodes[1]     = rep;
        m.skip_nodes[2]     = w_all;
        m.skip_nodes[3]     = cont0;
        m.skip_nodes[4]     = t0;
        m.skip_nodes[5]     = cont1;
        m.skip_nodes[6]     = pad1;
        m.skip_nodes[7]     = t1;
        return true;
    };

    return try_order(s0, s1) || try_order(s1, s0);
}

static inline void launch_dflash2_conv(ggml_backend_sycl_context & ctx, const dflash2_conv_match & m) {
    const float * hidden  = (const float *) m.hidden->data;
    const float * dyn     = (const float *) m.dynamic->data + m.dyn_side_off_f32;
    const float * base    = (const float *) m.base->data + m.base_side_off_f32;
    float *       out     = (float *) m.out->data;

    const int H       = (int) m.hidden_sz;
    const int B       = (int) m.block_sz;
    const int n_blk   = (int) m.n_blocks;
    const int G       = (int) m.grp_sz;
    const int d_stk   = (int) m.dyn_stride_t_f32;
    const int d_sk    = (int) m.dyn_stride_k_f32;

    const int total = H * n_blk;
    const int wg    = 256;
    const int n_wg  = (total + wg - 1) / wg;

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) {
                const int idx = (int) it.get_global_id(0);
                if (idx >= total) {
                    return;
                }
                const int blk = idx / H;
                const int h   = idx - blk * H;
                const int g   = h / G;

                const float b0 = base[h];
                const float b1 = base[H + h];
                const int t0   = blk * B;

                // Load full block column into registers first so in-place dst==hidden is safe.
                float x[32];
                for (int t = 0; t < B; ++t) {
                    x[t] = hidden[(size_t)(t0 + t) * H + h];
                }
                for (int t = 0; t < B; ++t) {
                    const int tg = t0 + t;
                    const float w0 = dyn[(size_t) tg * d_stk + g] + b0;
                    const float w1 = dyn[(size_t) tg * d_stk + d_sk + g] + b1;
                    float acc = w0 * x[t];
                    if (t > 0) {
                        acc += w1 * x[t - 1];
                    }
                    out[(size_t) tg * H + h] = acc;
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 2. Fused 5-op post_norm + mul + add + pre_norm + mul:
//      sum = rms_norm(x, eps1) * w1 + res
//      dst = rms_norm(sum, eps2) * w2
//    Keeps the entire row (2 float4 per thread for H=6656, WG=1024) in registers!
//    Writes BOTH `sum` (needed for next residual / t_layer_inp) and `dst`.
// ---------------------------------------------------------------------------

static inline void post_pre_rms_norm_f32(
        const float * x, const float * w1, const float * res, const float * w2,
        float * sum_out, float * dst_out,
        int ncols, float eps1, float eps2,
        const sycl::nd_item<1> & it, float * s_sum, int wg) {
    const int row = (int) it.get_group(0);
    const int tid = (int) it.get_local_id(0);
    const int n4  = ncols / 4;
    const size_t off = (size_t) row * ncols;

    const sycl::float4 * x4  = reinterpret_cast<const sycl::float4 *>(x + off);
    const sycl::float4 * r4  = reinterpret_cast<const sycl::float4 *>(res + off);
    const sycl::float4 * w14 = reinterpret_cast<const sycl::float4 *>(w1);
    const sycl::float4 * w24 = reinterpret_cast<const sycl::float4 *>(w2);
    sycl::float4 *       s4  = reinterpret_cast<sycl::float4 *>(sum_out + off);
    sycl::float4 *       d4  = reinterpret_cast<sycl::float4 *>(dst_out + off);

    sycl::float4 xv[2];
    float ss1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * wg;
        if (i < n4) {
            xv[k] = x4[i];
            ss1 += sycl::dot(xv[k], xv[k]);
        }
    }

    auto sg = it.get_sub_group();
    ss1 = sycl::reduce_over_group(sg, ss1, sycl::plus<float>());
    if (sg.get_local_linear_id() == 0) {
        s_sum[sg.get_group_linear_id()] = ss1;
    }
    sycl::group_barrier(it.get_group());
    const int nsg = wg / (int) sg.get_local_range().size();
    const int sg_lane = (int) sg.get_local_linear_id();
    float tot1 = 0.0f;
    for (int j = sg_lane; j < nsg; j += (int) sg.get_local_range().size()) {
        tot1 += s_sum[j];
    }
    tot1 = sycl::reduce_over_group(sg, tot1, sycl::plus<float>());
    const float sc1 = sycl::rsqrt(tot1 / (float) ncols + eps1);

    // Compute sum = sc1 * x * w1 + res in registers, store sum, accumulate ss2
    sycl::float4 sv[2];
    float ss2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * wg;
        if (i < n4) {
            const sycl::float4 v = sc1 * xv[k] * w14[i] + r4[i];
            sv[k] = v;
            s4[i] = v;
            ss2 += sycl::dot(v, v);
        }
    }

    ss2 = sycl::reduce_over_group(sg, ss2, sycl::plus<float>());
    sycl::group_barrier(it.get_group()); // ensure all SGs finished reading ss1 from s_sum
    if (sg_lane == 0) {
        s_sum[sg.get_group_linear_id()] = ss2;
    }
    sycl::group_barrier(it.get_group());
    float tot2 = 0.0f;
    for (int j = sg_lane; j < nsg; j += (int) sg.get_local_range().size()) {
        tot2 += s_sum[j];
    }
    tot2 = sycl::reduce_over_group(sg, tot2, sycl::plus<float>());
    const float sc2 = sycl::rsqrt(tot2 / (float) ncols + eps2);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * wg;
        if (i < n4) {
            d4[i] = sc2 * sv[k] * w24[i];
        }
    }
}

static inline bool try_post_pre_rms_norm_fused(ggml_backend_sycl_context & ctx,
                                               ggml_cgraph * cgraph, int i) {
    if (i + 4 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * rms1 = cgraph->nodes[i];
    ggml_tensor * mul1 = cgraph->nodes[i + 1];
    ggml_tensor * add1 = cgraph->nodes[i + 2];
    ggml_tensor * rms2 = cgraph->nodes[i + 3];
    ggml_tensor * mul2 = cgraph->nodes[i + 4];

    if (rms1->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL ||
        add1->op != GGML_OP_ADD || rms2->op != GGML_OP_RMS_NORM ||
        mul2->op != GGML_OP_MUL) {
        return false;
    }
    if (mul1->src[0] != rms1 && mul1->src[1] != rms1) return false;
    if (add1->src[0] != mul1 && add1->src[1] != mul1) return false;
    if (rms2->src[0] != add1) return false;
    if (mul2->src[0] != rms2 && mul2->src[1] != rms2) return false;

    ggml_tensor * x   = rms1->src[0];
    ggml_tensor * w1  = (mul1->src[0] == rms1) ? mul1->src[1] : mul1->src[0];
    ggml_tensor * res = (add1->src[0] == mul1) ? add1->src[1] : add1->src[0];
    ggml_tensor * w2  = (mul2->src[0] == rms2) ? mul2->src[1] : mul2->src[0];

    const int64_t ncols = x->ne[0];
    const int64_t nrows = x->ne[1];
    const int wg = 1024;
    if (x->ne[2] != 1 || x->ne[3] != 1 || ncols < 1024 || ncols % 4 != 0 || ncols > 8 * (int64_t) wg) {
        return false;
    }
    if (w1->ne[0] != ncols || w1->ne[1] != 1 || w2->ne[0] != ncols || w2->ne[1] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(x, res) || !ggml_are_same_shape(x, add1) || !ggml_are_same_shape(x, mul2)) {
        return false;
    }
    for (const ggml_tensor * t : { x, w1, res, w2, add1, mul2 }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ((uintptr_t) t->data % 16) != 0) {
            return false;
        }
    }
    // Single-use check for rms1, mul1, rms2 (add1 MAY be reused later — we write it out!)
    for (int j = i + 2; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * c = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (j >= i + 3 && c->src[s] == mul1) return false;
            if (j >= i + 2 && c->src[s] == rms1) return false;
            if (j >= i + 5 && c->src[s] == rms2) return false;
        }
    }
    // Check mul2 doesn't alias add1/res/x while reading: we write sum_out at add1 and dst_out at mul2
    // after all reads of x and res into registers are complete!
    // Wait: safe as long as sum_out doesn't overlap x/res before load (it loads x first, then reads res elementwise
    // before writing s4[i] at the same index i!).
    // What if dst_out aliases sum_out? Safe (sv is in registers before writing d4!).
    // What if w1/w2 alias dst/sum? Very unlikely (model weights), guard just in case.
    if (add1->data == w1->data || add1->data == w2->data || mul2->data == w1->data || mul2->data == w2->data) {
        return false;
    }

    float eps1 = 0.0f, eps2 = 0.0f;
    std::memcpy(&eps1, rms1->op_params, sizeof(float));
    std::memcpy(&eps2, rms2->op_params, sizeof(float));
    if (!(eps1 >= 0.0f) || !(eps2 >= 0.0f)) {
        return false;
    }

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * xp  = (const float *) x->data;
    const float * w1p = (const float *) w1->data;
    const float * rp  = (const float *) res->data;
    const float * w2p = (const float *) w2->data;
    float *       sp  = (float *) add1->data;
    float *       dp  = (float *) mul2->data;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(wg / 16), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) nrows * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                post_pre_rms_norm_f32(xp, w1p, rp, w2p, sp, dp, (int) ncols, eps1, eps2,
                                      it, s_sum.get_multi_ptr<sycl::access::decorated::no>().get(), wg);
            });
    });
    return true;
}

// ---------------------------------------------------------------------------
// 3. Fused Q/K RMS_NORM (head_dim=128) + MUL(w) + ROPE (neox or norm)
//    One SG=16 handles one (head, token) row entirely in registers (8 floats/lane).
// ---------------------------------------------------------------------------

template <bool IS_NEOX>
static inline void rms_norm_mul_rope_128_kernel(
        const float * x, const float * w, const int32_t * pos, float * dst,
        int n_head, int n_tok,
        int64_t x_s1, int64_t x_s2,
        int64_t d_s1, int64_t d_s2,
        int64_t w_s1, int64_t w_s2,
        float eps, float freq_scale, float theta_scale, float attn_factor,
        const sycl::nd_item<1> & it) {
    auto sg = it.get_sub_group();
    const int lane    = (int) sg.get_local_linear_id(); // 0..15
    const int row_id  = (int) it.get_group(0) * (int) sg.get_group_linear_range() + (int) sg.get_group_linear_id();
    const int n_rows  = n_head * n_tok;
    if (row_id >= n_rows) {
        return;
    }
    const int tok  = row_id / n_head;
    const int head = row_id - tok * n_head;

    const float * xr = x + (int64_t) head * x_s1 + (int64_t) tok * x_s2;
    const float * wr = w + (int64_t)(head % 1) * w_s1 + (int64_t)(tok % 1) * w_s2; // broadcast w[128]
    (void) wr;
    float * dr = dst + (int64_t) head * d_s1 + (int64_t) tok * d_s2;

    float v0[4], v1[4];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = lane + k * 16; // 0..63
        if constexpr (IS_NEOX) {
            v0[k] = xr[p];
            v1[k] = xr[p + 64];
        } else {
            v0[k] = xr[2 * p];
            v1[k] = xr[2 * p + 1];
        }
        ss += v0[k] * v0[k] + v1[k] * v1[k];
    }
    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
    const float sc = sycl::rsqrt(ss * (1.0f / 128.0f) + eps);
    const float p_tok = (float) pos[tok];

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = lane + k * 16; // 0..63
        float x0, x1;
        if constexpr (IS_NEOX) {
            x0 = v0[k] * sc * w[p];
            x1 = v1[k] * sc * w[p + 64];
        } else {
            x0 = v0[k] * sc * w[2 * p];
            x1 = v1[k] * sc * w[2 * p + 1];
        }
        const float theta = p_tok * dpct::pow(theta_scale, (float) p) * freq_scale;
        const float c = sycl::cos(theta) * attn_factor;
        const float s = sycl::sin(theta) * attn_factor;
        const float o0 = x0 * c - x1 * s;
        const float o1 = x0 * s + x1 * c;
        if constexpr (IS_NEOX) {
            dr[p]      = o0;
            dr[p + 64] = o1;
        } else {
            dr[2 * p]     = o0;
            dr[2 * p + 1] = o1;
        }
    }
}

// Match RMS_NORM -> MUL(w) -> ROPE(neox or norm) for head_dim=128, ext_factor=0, no freq_factors.
static inline bool try_qk_norm_rope_fused(ggml_backend_sycl_context & ctx,
                                          ggml_cgraph * cgraph, int i) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * rms  = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * rope = cgraph->nodes[i + 2];
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }
    if ((mul->src[0] != rms && mul->src[1] != rms) || rope->src[0] != mul) {
        return false;
    }
    ggml_tensor * x = rms->src[0];
    ggml_tensor * w = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[0] != 128 || x->ne[3] != 1 || w->ne[0] != 128 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (rope->src[2] != nullptr || !rope->src[1] || rope->src[1]->type != GGML_TYPE_I32) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || rope->nb[0] != sizeof(float)) {
        return false;
    }
    const int32_t * rp = (const int32_t *) rope->op_params;
    const int n_dims     = rp[1];
    const int mode       = rp[2];
    const int n_offs     = rp[15];
    float freq_base, freq_scale, ext_factor, attn_factor;
    std::memcpy(&freq_base,   rp + 5, sizeof(float));
    std::memcpy(&freq_scale,  rp + 6, sizeof(float));
    std::memcpy(&ext_factor,  rp + 7, sizeof(float));
    std::memcpy(&attn_factor, rp + 8, sizeof(float));
    const bool is_neox  = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope = (mode & (GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) != 0;
    if (is_mrope || n_dims != 128 || n_offs != 0 || ext_factor != 0.0f) {
        return false;
    }
    if (!ggml_are_same_shape(x, mul) || !ggml_are_same_shape(mul, rope)) {
        return false;
    }
    // Single-use check for rms and mul
    for (int j = i + 2; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * c = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (j >= i + 3 && c->src[s] == mul) return false;
            if (j >= i + 2 && c->src[s] == rms) return false;
        }
    }
    float eps = 0.0f;
    std::memcpy(&eps, rms->op_params, sizeof(float));
    if (!(eps >= 0.0f)) return false;

    const float theta_scale = std::pow(freq_base, -2.0f / (float) n_dims);
    const int n_head = (int) x->ne[1];
    const int n_tok  = (int) x->ne[2];
    const int n_rows = n_head * n_tok;
    const int sg_per_wg = 8; // 128 threads/WG
    const int n_wg = (n_rows + sg_per_wg - 1) / sg_per_wg;
    const int wg = sg_per_wg * 16;

    const float *   xp   = (const float *) x->data;
    const float *   wp   = (const float *) w->data;
    const int32_t * pos  = (const int32_t *) rope->src[1]->data;
    float *         dp   = (float *) rope->data;
    const int64_t   xs1  = (int64_t)(x->nb[1] / sizeof(float));
    const int64_t   xs2  = (int64_t)(x->nb[2] / sizeof(float));
    const int64_t   ds1  = (int64_t)(rope->nb[1] / sizeof(float));
    const int64_t   ds2  = (int64_t)(rope->nb[2] / sizeof(float));

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    if (is_neox) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wg * wg), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    rms_norm_mul_rope_128_kernel<true>(xp, wp, pos, dp, n_head, n_tok,
                                                       xs1, xs2, ds1, ds2, 0, 0,
                                                       eps, freq_scale, theta_scale, attn_factor, it);
                });
        });
    } else {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wg * wg), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    rms_norm_mul_rope_128_kernel<false>(xp, wp, pos, dp, n_head, n_tok,
                                                        xs1, xs2, ds1, ds2, 0, 0,
                                                        eps, freq_scale, theta_scale, attn_factor, it);
                });
        });
    }
    return true;
}

} // namespace ggml_sycl_muse
