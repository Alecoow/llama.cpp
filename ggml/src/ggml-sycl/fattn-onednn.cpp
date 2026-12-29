#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <optional>
#include <unordered_map>
#include <vector>

#include "fattn-onednn.hpp"
#include "fattn-tile.hpp"
#include "convert.hpp"

// set minimum query length to treat as prefill (32)
#define GGML_SYCL_FA_ONEDNN_MIN_Q 32

bool ggml_sycl_fattn_onednn_binds_kv(const ggml_tensor * K, const ggml_tensor * V) {
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    auto bindable = [](const ggml_tensor * t) {
        return t->nb[0] == sizeof(sycl::half) && t->nb[1] % sizeof(sycl::half) == 0 &&
               t->nb[2] % sizeof(sycl::half) == 0 && t->nb[3] % sizeof(sycl::half) == 0;
    };
    return bindable(K) && bindable(V);
}

#if GGML_SYCL_DNNL
// per device: set once a oneDNN SDPA execute throws, so dispatch stops picking oneDNN there
static std::atomic<bool> g_ggml_sycl_fa_onednn_failed[GGML_SYCL_MAX_DEVICES] = {};
#endif

bool ggml_sycl_flash_attn_ext_onednn_failed(int device) {
#if GGML_SYCL_DNNL
    return g_ggml_sycl_fa_onednn_failed[device].load(std::memory_order_relaxed);
#else
    GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_sycl_flash_attn_ext_onednn_supported(const ggml_tensor * dst, bool use_shape_limit) {
#if !GGML_SYCL_DNNL
    GGML_UNUSED(dst);
    GGML_UNUSED(use_shape_limit);
    return false;
#else
    if (!g_ggml_sycl_fa_onednn) {
        return false;
    }
    // without a fused SDPA kernel oneDNN falls back to the same matmul, so reuse the check
    if (!ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
        return false;
    }
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    // F16 KV: native SDPA at any KV length.
    // Non-F16: dequant to F16 then SDPA at prefill lengths. Only the
    // standard quantized KV cache types (Q4_0-Q8_0) and F32 are accepted
    // because their to_fp16_sycl conversion is verified. BF16 and IQ*
    // are excluded: BF16 needs a strided conversion kernel that does not
    // exist yet; IQ types are model-weight-only quants with no dequant
    // registration and are never used as KV caches.
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        auto kt = K->type, vt = V->type;
        bool k_ok = kt == GGML_TYPE_F32 || kt == GGML_TYPE_Q4_0 || kt == GGML_TYPE_Q4_1 ||
                    kt == GGML_TYPE_Q5_0 || kt == GGML_TYPE_Q5_1 || kt == GGML_TYPE_Q8_0;
        bool v_ok = vt == GGML_TYPE_F32 || vt == GGML_TYPE_Q4_0 || vt == GGML_TYPE_Q4_1 ||
                    vt == GGML_TYPE_Q5_0 || vt == GGML_TYPE_Q5_1 || vt == GGML_TYPE_Q8_0;
        if (!k_ok || !v_ok) {
            return false;
        }
        if (use_shape_limit && (Q->ne[1] < 32 || K->ne[1] < 1024)) {
            return false;
        }
        for (const ggml_tensor * t : {K, V}) {
            if (t->type == GGML_TYPE_F16 && t->nb[1] % (t->ne[0] * 2) != 0) {
                return false;
            }
        }
    }
    // Optional KV-length ceiling (GGML_SYCL_FA_ONEDNN_MAX_KV, 0 = unlimited). Escape hatch:
    // very long sequences make the fused SDPA slow enough to risk the xe driver watchdog on
    // some stacks; past the cap we fall back to the native FA kernel instead.
    if (g_ggml_sycl_fa_onednn_max_kv > 0 && K->ne[1] > g_ggml_sycl_fa_onednn_max_kv) {
        return false;
    }
    // gate for the following cases
    // 1. the mask is optional: without one the SDPA graph has no Add node (e.g. vision encoders)
    // 2. types other than f16 need different logical_tensor declaration
    // 3. the mask must be shape [1, 1, q, seq]
    // 4. sinks: excludes attention sink (Xiao et al., 2024) that can't be modeled by oneDNN graph
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) {
        return false;
    }
    if (sinks) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // K and V must share head_dim: the SDPA graph uses a single `d` for both.
    const int64_t d = K->ne[0];
    if (V->ne[0] != d || Q->ne[3] != 1) {
        return false;
    }
    // GQA must divide evenly.
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Prefill only.
    if (use_shape_limit && Q->ne[1] < GGML_SYCL_FA_ONEDNN_MIN_Q) {
        return false;
    }
    return true;
#endif
}

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include "oneapi/dnnl/dnnl_graph.hpp"   // graph API lives only under oneapi/dnnl/, not at the include root

using namespace dnnl;
using namespace dnnl::graph;

// strided src (f16 or f32) -> contiguous f16 [ne0,ne1,ne2,ne3] (ne0 innermost). nb* are BYTE strides.
template <typename src_t>
static void cont_to_f16_sycl(const char * src, sycl::half * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3, dpct::queue_ptr stream) {
    // oneDNN SDPA is single-sequence. Map the launch directly to its three
    // nontrivial axes, avoiding several 64-bit divisions per scalar element.
    static const int vector_io = ggml_sycl_get_env("GGML_SYCL_SDPA_VECTOR_IO", 0);
    using src4 = sycl::vec<src_t, 4>;
    using dst4 = sycl::vec<sycl::half, 4>;
    if (vector_io && ne3 == 1 && ne0 % 4 == 0 &&
        ((uintptr_t) src | nb1 | nb2) % alignof(src4) == 0 && (uintptr_t) dst % alignof(dst4) == 0) {
        const size_t width = ne0 / 4;
        stream->parallel_for(sycl::range<3>(ne2, ne1, width), [=](sycl::id<3> ix) {
            const src4 v = ((const src4 *) (src + ix[0] * nb2 + ix[1] * nb1))[ix[2]];
            dst4 result;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                result[i] = (sycl::half) v[i];
            }
            ((dst4 *) dst)[(ix[0] * ne1 + ix[1]) * width + ix[2]] = result;
        });
        return;
    }
    const int64_t n = ne0 * ne1 * ne2 * ne3;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t i0 = i % ne0; i /= ne0;
        const int64_t i1 = i % ne1; i /= ne1;
        const int64_t i2 = i % ne2; const int64_t i3 = i / ne2;
        const src_t * p = (const src_t *) (src + i1 * nb1 + i2 * nb2 + i3 * nb3) + i0;
        dst[gid] = (sycl::half) (*p);
    });
}

// oneDNN SDPA out (f16 contiguous [mb,H,q,d]) -> ggml dst (f32 [head_dim,H,n_tok,mb], contiguous).
static void permute_sdpa_out_sycl(const sycl::half * out, float * dst,
        int64_t mb, int64_t H, int64_t q, int64_t d, dpct::queue_ptr stream) {
    static const int vector_io = ggml_sycl_get_env("GGML_SYCL_SDPA_VECTOR_IO", 0);
    if (vector_io && mb == 1 && d % 4 == 0 &&
        (uintptr_t) out % alignof(sycl::half4) == 0 && (uintptr_t) dst % alignof(sycl::float4) == 0) {
        const size_t width = d / 4;
        stream->parallel_for(sycl::range<3>(H, q, width), [=](sycl::id<3> ix) {
            const auto v = ((const sycl::half4 *) out)[(ix[0] * q + ix[1]) * width + ix[2]];
            ((sycl::float4 *) dst)[(ix[1] * H + ix[0]) * width + ix[2]] =
                v.template convert<float, sycl::rounding_mode::automatic>();
        });
        return;
    }
    const int64_t n = mb * H * q * d;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t e = i % d; i /= d;
        const int64_t t = i % q; i /= q;
        const int64_t h = i % H; const int64_t b = i / H;
        dst[e + h * d + t * d * H + b * d * H * q] = (float) out[gid];
    });
}

// Exact GPU verification that an F16 attention mask is pure bottom-right causal:
// mask[r, c] == 0.0 iff c <= (seq - q) + r, else -inf.
static bool is_bottom_right_causal_mask_sycl(
        ggml_backend_sycl_context & ctx, const ggml_tensor * mask, int64_t q, int64_t seq, dpct::queue_ptr stream) {
    if (!mask || mask->type != GGML_TYPE_F16 || q < 64 || seq < q || seq < 2048 ||
        mask->nb[0] != sizeof(sycl::half) || mask->nb[1] % sizeof(sycl::half) != 0) {
        return false;
    }
    auto it = ctx.sdpa_causal_cache.find(mask->data);
    if (it != ctx.sdpa_causal_cache.end()) {
        return it->second;
    }

    const sycl::half * m_ptr = (const sycl::half *) mask->data;
    const int64_t row_elems  = (int64_t) (mask->nb[1] / sizeof(sycl::half));
    const int64_t diag_off   = seq - q;
    const int64_t seq4       = (seq + 3) / 4;
    constexpr int WG         = 256;
    const size_t  gx         = (size_t) ((seq4 + WG - 1) / WG) * WG;

    ggml_sycl_pool_alloc<int> mismatch_buf(ctx.pool(), 1);
    int * mismatch_dev = mismatch_buf.get();
    stream->memset(mismatch_dev, 0, sizeof(int));
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) q, gx), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
            const int64_t r  = (int64_t) item.get_global_id(0);
            const int64_t c0 = (int64_t) item.get_global_id(1) * 4;
            if (c0 >= seq) {
                return;
            }
            const sycl::half * row = m_ptr + r * row_elems;
            const int64_t lim = diag_off + r;
            bool bad = false;
            if (c0 + 3 < seq && ((uintptr_t) (row + c0) % 8 == 0)) {
                const sycl::ushort4 v4 = *reinterpret_cast<const sycl::ushort4 *>(row + c0);
                const uint16_t raw[4] = { v4[0], v4[1], v4[2], v4[3] };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const bool want_zero = (c0 + k) <= lim;
                    // F16 +0.0 is 0x0000, -0.0 is 0x8000, -inf is 0xFC00
                    const bool ok = want_zero ? ((raw[k] & 0x7FFFu) == 0u) : (raw[k] == 0xFC00u);
                    bad = bad || !ok;
                }
            } else {
                for (int k = 0; k < 4 && c0 + k < seq; ++k) {
                    const uint16_t raw = sycl::bit_cast<uint16_t>(row[c0 + k]);
                    const bool want_zero = (c0 + k) <= lim;
                    const bool ok = want_zero ? ((raw & 0x7FFFu) == 0u) : (raw == 0xFC00u);
                    bad = bad || !ok;
                }
            }
            if (bad) {
                *mismatch_dev = 1;
            }
        });
    int mismatch = 1;
    stream->memcpy(&mismatch, mismatch_dev, sizeof(int)).wait();
    const bool is_causal = (mismatch == 0);
    ctx.sdpa_causal_cache.emplace(mask->data, is_causal);
    return is_causal;
}

// Build + compile the contiguous-input GQA SDPA graph, f16 out (f32 converted in permute).
// mask_mode: 0 = no mask, 1 = explicit f16 mask (Add), 2 = implicit bottom-right causal (GenIndex+Add+Sub+GE+Select).
static sdpa_partition build_sdpa(const engine & eng, int H, int Hkv, int q, int seq, int d, int mask_mode,
                                 const std::array<int64_t, 5> & k_str, const std::array<int64_t, 5> & v_str) try {
    using ltype = logical_tensor::layout_type;
    using ptype = logical_tensor::property_type;
    using dt    = logical_tensor::data_type;
    using ldims = logical_tensor::dims;
    const dt    fi = dt::f32, t = dt::f16;
    const int   rep = H / Hkv;
    const ldims q_sz = {1, Hkv, rep, q, d}, kv_sz = {1, Hkv, 1, seq, d}, s_sz = {1, Hkv, rep, q, seq},
                sc = {1, 1, 1, 1, 1}, msk = {1, 1, 1, q, seq}, o_sz = {1, Hkv, rep, q, d};
    const ldims k_st(k_str.begin(), k_str.end()), v_st(v_str.begin(), v_str.end());
    int64_t        id = 0;
    sdpa_partition E;

    auto query  = logical_tensor(id++, t,  q_sz, ltype::strided);
    auto key    = logical_tensor(id++, t,  kv_sz, k_st);
    auto score  = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto bmm1   = op(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);          // key is [.., seq, d]
    bmm1.add_inputs({query, key}); bmm1.add_outputs({score});

    dnnl::graph::graph g(eng.get_kind());
    g.add_op(bmm1);

    logical_tensor scale;
    auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
    if (mask_mode == 2) {
        scale = logical_tensor(id++, fi, 0, ltype::strided, ptype::host_scalar);
        auto smul = op(id++, op::kind::Multiply, "scale_mul");
        smul.add_inputs({score, scale}); smul.add_outputs({scaled});
        g.add_op(smul);
    } else {
        scale = logical_tensor(id++, t, sc, ltype::strided);
        auto sdiv = op(id++, op::kind::Divide, "scale_div");     // score / (1/kq_scale) == score * kq_scale
        sdiv.add_inputs({score, scale}); sdiv.add_outputs({scaled});
        g.add_op(sdiv);
    }

    logical_tensor mask, seq_kv, seq_q, neg_inf;
    logical_tensor smax_in = scaled;
    if (mask_mode == 1) {
        mask    = logical_tensor(id++, t,  msk,  ltype::strided);
        smax_in = logical_tensor(id++, fi, s_sz, ltype::strided);
        auto madd = op(id++, op::kind::Add, "mask_add");
        madd.add_inputs({scaled, mask}); madd.add_outputs({smax_in});
        g.add_op(madd);
    } else if (mask_mode == 2) {
        auto row_idx = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto g_row   = op(id++, op::kind::GenIndex, "gen_index_row");
        g_row.set_attr<int64_t>(op::attr::axis, -2);
        g_row.add_inputs({scaled}); g_row.add_outputs({row_idx});

        seq_kv       = logical_tensor(id++, dt::s32, 0, ltype::strided, ptype::host_scalar);
        auto add_out = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto m_add   = op(id++, op::kind::Add, "mask_add");
        m_add.add_inputs({row_idx, seq_kv}); m_add.add_outputs({add_out});

        seq_q        = logical_tensor(id++, dt::s32, 0, ltype::strided, ptype::host_scalar);
        auto sub_out = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto m_sub   = op(id++, op::kind::Subtract, "mask_sub");
        m_sub.add_inputs({add_out, seq_q}); m_sub.add_outputs({sub_out});

        auto col_idx = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto g_col   = op(id++, op::kind::GenIndex, "gen_index_col");
        g_col.set_attr<int64_t>(op::attr::axis, -1);
        g_col.add_inputs({scaled}); g_col.add_outputs({col_idx});

        auto cond    = logical_tensor(id++, dt::boolean, s_sz, ltype::strided);
        auto m_ge    = op(id++, op::kind::GreaterEqual, "mask_ge");
        m_ge.add_inputs({sub_out, col_idx}); m_ge.add_outputs({cond});

        neg_inf      = logical_tensor(id++, fi, 0, ltype::strided, ptype::host_scalar);
        smax_in      = logical_tensor(id++, fi, s_sz, ltype::strided);
        auto m_sel   = op(id++, op::kind::Select, "mask_select");
        m_sel.add_inputs({cond, scaled, neg_inf}); m_sel.add_outputs({smax_in});

        g.add_op(g_row); g.add_op(m_add); g.add_op(m_sub);
        g.add_op(g_col); g.add_op(m_ge);  g.add_op(m_sel);
    }

    auto probs  = logical_tensor(id++, t,  s_sz, ltype::strided);
    auto smax   = op(id++, op::kind::SoftMax, "softmax");
    smax.set_attr<int64_t>(op::attr::axis, -1);
    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    smax.add_inputs({smax_in}); smax.add_outputs({probs});

    auto value  = logical_tensor(id++, t,  kv_sz, v_st);
    auto output = logical_tensor(id++, t,  o_sz, ltype::strided);
    auto bmm2   = op(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({probs, value}); bmm2.add_outputs({output});

    g.add_op(smax); g.add_op(bmm2);
    g.finalize();

    auto parts = g.get_partitions();
    if (parts.size() != 1 || !parts[0].is_supported()) {
        GGML_LOG_WARN("%s: oneDNN did not fuse the SDPA graph; falling back to TILE kernel\n", __func__);
        return E;
    }
    E.ins        = parts[0].get_input_ports();
    E.out        = parts[0].get_output_ports()[0];
    E.cp         = parts[0].compile(E.ins, {E.out}, eng);
    E.out        = E.cp.query_logical_tensor(E.out.get_id());
    E.id_q       = query.get_id(); E.id_k = key.get_id(); E.id_v = value.get_id();
    E.id_scale   = scale.get_id();
    E.id_mask    = mask_mode == 1 ? mask.get_id() : 0;
    E.id_seq_kv  = mask_mode == 2 ? seq_kv.get_id() : 0;
    E.id_seq_q   = mask_mode == 2 ? seq_q.get_id() : 0;
    E.id_neg_inf = mask_mode == 2 ? neg_inf.get_id() : 0;
    E.mask_mode  = mask_mode;
    E.has_mask   = mask_mode == 1;
    E.ok         = true;
    return E;
}
catch (const std::exception & e) {
    // compile() can reject a stride set the partitioner never inspects; memoise the failure so the
    // fallback costs one build rather than one per call.
    GGML_LOG_WARN("%s: oneDNN SDPA partition build failed (%s); falling back to TILE kernel\n", __func__, e.what());
    return {};
}

void ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t d   = K->ne[0];   // head_dim
    const int64_t seq = K->ne[1];   // n_kv
    const int64_t Hkv = K->ne[2];   // n_head_kv
    const int64_t H   = Q->ne[2];   // n_head
    const int64_t q   = Q->ne[1];   // n_tok
    const int64_t mb  = Q->ne[3];   // batch (== 1, gated)

    float kq_scale = 1.0f;
    memcpy(&kq_scale, (const float *) dst->op_params + 0, sizeof(float));

    dpct::queue_ptr stream = ctx.stream();
    dnnl::engine    eng    = ctx.engine_dnnl(stream);
    dnnl::stream    strm   = ctx.stream_dnnl(stream);

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);

    // Q: always f32 -- copy to dense f16.
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Qf_pool;
    sycl::half * Qf_ptr = (sycl::half *) extra.Q_buffer_ptr;
    if (!Qf_ptr) {
        Qf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        Qf_ptr = Qf_pool->get();
    }
    cont_to_f16_sycl<float>((const char *) Q->data, Qf_ptr, d, q, H, mb, Q->nb[1], Q->nb[2], Q->nb[3], stream);

    // K/V: bind the f16 cache in place. llama.cpp permutes it to [token][head][dim], so its head
    // plane is strided rather than dense, which is what an explicit stride vector expresses.
    // Quantized and f32 KV still stage a dense copy -- the layout the k_str/v_str defaults describe.
    sycl::half * K_ptr = nullptr;
    sycl::half * V_ptr = nullptr;
    std::array<int64_t, 5> k_str{ Hkv * seq * d, seq * d, seq * d, d, 1 };
    std::array<int64_t, 5> v_str = k_str;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Kf_pool;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Vf_pool;
    // Helper: hand out reserved space, or fall back to the pool.
    auto stage_k = [&](size_t n) { if (extra.K_buffer_ptr) { return (sycl::half *) extra.K_buffer_ptr; }
                                  Kf_pool.emplace(ctx.pool(), n); return Kf_pool->get(); };
    auto stage_v = [&](size_t n) { if (extra.V_buffer_ptr) { return (sycl::half *) extra.V_buffer_ptr; }
                                  Vf_pool.emplace(ctx.pool(), n); return Vf_pool->get(); };

    auto elem_strides = [](const ggml_tensor * t) {
        const int64_t s1 = (int64_t) (t->nb[1] / t->nb[0]);
        const int64_t s2 = (int64_t) (t->nb[2] / t->nb[0]);
        const int64_t s3 = (int64_t) (t->nb[3] / t->nb[0]);
        // dims are {mb=1, Hkv, rep=1, seq, d}; the size-1 dims at 0 and 2 never advance an address.
        return std::array<int64_t, 5>{ s3, s2, s2, s1, 1 };
    };

    if (ggml_sycl_fattn_onednn_binds_kv(K, V)) {
        K_ptr = (sycl::half *) K->data;
        V_ptr = (sycl::half *) V->data;
        k_str = elem_strides(K);
        v_str = elem_strides(V);
    } else if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
        K_ptr = stage_k((size_t) Hkv * seq * d);
        V_ptr = stage_v((size_t) Hkv * seq * d);
        cont_to_f16_sycl<sycl::half>((const char *) K->data, K_ptr, d, seq, Hkv, mb, K->nb[1], K->nb[2], K->nb[3], stream);
        cont_to_f16_sycl<sycl::half>((const char *) V->data, V_ptr, d, seq, Hkv, mb, V->nb[1], V->nb[2], V->nb[3], stream);
    } else if (ggml_is_quantized(K->type)) {
        // Quantized K/V: dequant to dense F16 using pool, same lifetime as F16 path.
        K_ptr = stage_k((size_t) ggml_nelements(K));
        {
            const char * K_data = (const char *)K->data;
            const bool k_non_dense = ((int64_t)K->ne[1] * K->nb[1] != K->nb[2]) && K->ne[2] > 1;
            if (ggml_is_contiguously_allocated(K) && !k_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(K->type, dst);
                to_fp16(K_data, K_ptr, ggml_nelements(K), stream);
            } else {
                const size_t ts = ggml_type_size(K->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(K->type);
                to_fp16(K_data, K_ptr,
                        K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                        (int64_t)K->nb[1] / ts, (int64_t)K->nb[2] / ts, (int64_t)K->nb[3] / ts, stream);
            }
        }
        // Quantized V: always dequant separately. Even when K and V share
        // the same underlying allocation (V is a view of K with the same
        // data pointer), their logical values differ because the quantized
        // elements at different positions/offsets represent different K/V
        // data. Master's F16 path also never aliases K and V.
        V_ptr = stage_v((size_t) ggml_nelements(V));
        {
            const char * V_data = (const char *)V->data;
            const bool v_non_dense = ((int64_t)V->ne[1] * V->nb[1] != V->nb[2]) && V->ne[2] > 1;
            if (ggml_is_contiguously_allocated(V) && !v_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(V->type, dst);
                to_fp16(V_data, V_ptr, ggml_nelements(V), stream);
            } else {
                const size_t ts = ggml_type_size(V->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(V->type);
                to_fp16(V_data, V_ptr,
                        V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                        (int64_t)V->nb[1] / ts, (int64_t)V->nb[2] / ts, (int64_t)V->nb[3] / ts, stream);
            }
        }
    } else {
        // F32: strided copy to dense F16 via cont_to_f16_sycl<float>.
        K_ptr = stage_k((size_t) ggml_nelements(K));
        cont_to_f16_sycl<float>((const char *) K->data, K_ptr, K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                                K->nb[1], K->nb[2], K->nb[3], stream);
        V_ptr = stage_v((size_t) ggml_nelements(V));
        cont_to_f16_sycl<float>((const char *) V->data, V_ptr, V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                                V->nb[1], V->nb[2], V->nb[3], stream);
    }

    // divide-by-(1/scale) reproduces ggml's score *= kq_scale on the proven probe graph.
    //
    // The scale must not be uploaded with an async memcpy from a stack local: on the in-order
    // queue that copy waits behind the K/V staging kernels, and once those take long enough
    // (n_kv >= ~26k on B70) the host frame is recycled before the copy runs, feeding the SDPA a
    // garbage scale (output collapses to a repeated token). Write the scalar from a kernel
    // instead -- the value is captured into the command, so no host memory has to outlive the
    // call, and the enqueue stays async.
    const sycl::half scale_h = (sycl::half) (1.0f / kq_scale);
    std::optional<ggml_sycl_pool_alloc<sycl::half>> scbuf;
    sycl::half * scale_dev = (sycl::half *) extra.scale_buffer_ptr;
    if (!scale_dev) {
        scbuf.emplace(ctx.pool(), 1);
        scale_dev = scbuf->get();
    }
    stream->single_task([=]() { *scale_dev = scale_h; });

    // f16 contiguous SDPA out [mb,H,q,d]
    std::optional<ggml_sycl_pool_alloc<sycl::half>> outf_pool;
    sycl::half * outf_ptr = (sycl::half *) extra.out_buffer_ptr;
    if (!outf_ptr) {
        outf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        outf_ptr = outf_pool->get();
    }

    static const int implicit_causal_env = ggml_sycl_get_env("GGML_SYCL_SDPA_IMPLICIT_CAUSAL", 0);
    int mask_mode = 0;
    if (mask != nullptr) {
        if (implicit_causal_env && is_bottom_right_causal_mask_sycl(ctx, mask, q, seq, stream)) {
            mask_mode = 2;
        } else {
            mask_mode = 1;
        }
    }

    // compile once per (shape, mask mode, KV strides) in this device's context, reuse across layers/calls.
    char keyb[256];
    snprintf(keyb, sizeof(keyb), "%lld:%lld:%lld:%lld:%lld:%d:%lld:%lld:%lld:%lld:%lld:%lld",
             (long long) H, (long long) Hkv, (long long) q, (long long) seq, (long long) d, mask_mode,
             (long long) k_str[0], (long long) k_str[1], (long long) k_str[3],
             (long long) v_str[0], (long long) v_str[1], (long long) v_str[3]);
    auto it = ctx.sdpa_partitions.find(keyb);
    if (it == ctx.sdpa_partitions.end()) {
        it = ctx.sdpa_partitions.emplace(keyb, build_sdpa(eng, (int) H, (int) Hkv, (int) q, (int) seq, (int) d, mask_mode, k_str, v_str)).first;
    }
    sdpa_partition & E = it->second;
    if (!E.ok) {
        // oneDNN can decline a shape or a stride set that _supported() never sees; build_sdpa warns per key.
        ggml_sycl_flash_attn_ext_tile(ctx, dst);
        return;
    }

    float   sc_host   = kq_scale;
    int32_t kv_host   = (int32_t) seq;
    int32_t q_host    = (int32_t) q;
    float   ninf_host = -INFINITY;

    std::vector<tensor> ti;
    ti.reserve(E.ins.size());
    for (auto & lt : E.ins) {
        const size_t r = lt.get_id();
        if (r == E.id_q) {
            ti.emplace_back(lt, eng, Qf_ptr);
        } else if (r == E.id_k) {
            ti.emplace_back(lt, eng, K_ptr);
        } else if (r == E.id_v) {
            ti.emplace_back(lt, eng, V_ptr);
        } else if (r == E.id_scale) {
            if (E.mask_mode == 2) {
                ti.push_back(tensor::make_scalar_tensor(lt, &sc_host));
            } else {
                ti.emplace_back(lt, eng, scale_dev);
            }
        } else if (E.mask_mode == 1 && r == E.id_mask) {
            ti.emplace_back(lt, eng, (void *) mask->data);
        } else if (E.mask_mode == 2 && r == E.id_seq_kv) {
            ti.push_back(tensor::make_scalar_tensor(lt, &kv_host));
        } else if (E.mask_mode == 2 && r == E.id_seq_q) {
            ti.push_back(tensor::make_scalar_tensor(lt, &q_host));
        } else if (E.mask_mode == 2 && r == E.id_neg_inf) {
            ti.push_back(tensor::make_scalar_tensor(lt, &ninf_host));
        }
    }
    tensor to(E.out, eng, outf_ptr);
    E.cp.execute(strm, ti, {to});

    permute_sdpa_out_sycl(outf_ptr, (float *) dst->data, mb, H, q, d, stream);
    // Single device needs no sync: the dnnl stream wraps this same in-order queue, so the SDPA
    // serializes with the staging kernels before it and the permute/pool reuse after it. The
    // garbage output formerly blamed on the missing sync here was the scale use-after-return
    // fixed above. Keep the conservative wait for multi-GPU, where other devices' streams can
    // race the pool:
    if (ggml_sycl_info().device_count > 1) {
        stream->wait_and_throw();
    }
}
catch (const std::exception & e) {
    // any oneDNN/SYCL failure is non-fatal: warn once, stop picking oneDNN on this device, run TILE instead
    if (!g_ggml_sycl_fa_onednn_failed[ctx.device].exchange(true)) {
        GGML_LOG_WARN("%s: oneDNN SDPA failed (%s); falling back to TILE kernel\n", __func__, e.what());
    }
    ggml_sycl_flash_attn_ext_tile(ctx, dst);
}

#endif // GGML_SYCL_DNNL
