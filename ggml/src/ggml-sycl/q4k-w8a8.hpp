#ifndef GGML_SYCL_Q4K_W8A8_HPP
#define GGML_SYCL_Q4K_W8A8_HPP

// L2-strip W8A8 (s8 x s8 DPAS) prefill GEMM for SoA-reordered Q4_K weights on Xe2 (B70/BMG).
// Opt-in via GGML_SYCL_Q4K_W8A8_PREFILL=1.
// Features:
//   - GGML_SYCL_Q4K_W8A8_MIN_N (default 512): minimum N_tok (avoids slowing small N where dense_esimd wins)
//   - GGML_SYCL_Q4K_W8A8_STRIP_MB (default 160): max Wq scratch per strip (avoids L2 Aq thrashing on down_proj)
//   - GGML_SYCL_Q4K_W8A8_LAYOUT (0=transB 8x4, 1=VNNI-B 8x4, 2=VNNI-B 4x8)
//   - GGML_SYCL_Q4K_W8A8_STREAM_DST (default 0): streaming cache hint on F32 dst stores
//   - GGML_SYCL_Q4K_W8A8_CACHE_ACT (default 1): skip duplicate quant_act for shared src1 (gate/up, Q/K/V)

#include "common.hpp"
#include "xmx-compat.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>

#if GGML_SYCL_DNNL
#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#endif

namespace ggml_sycl_q4k_w8a8 {

struct act_cache_t {
    const void *    src1_ptr  = nullptr;
    size_t          src1_bytes = 0;
    int64_t         N_tok     = 0;
    int64_t         K         = 0;
    dpct::queue_ptr stream    = nullptr;
    int8_t *        Aq        = nullptr;
    float *         xs        = nullptr;
    size_t          Aq_cap    = 0;
    size_t          xs_cap    = 0;
    bool            valid     = false;
};

static inline act_cache_t & get_act_cache(int device) {
    static act_cache_t caches[GGML_SYCL_MAX_DEVICES];
    return caches[device];
}

static inline void invalidate_cache(int device) {
    get_act_cache(device).valid = false;
}

static inline void invalidate_cache_if_overlaps(int device, const void * dst_ptr, size_t dst_bytes) {
    act_cache_t & c = get_act_cache(device);
    if (!c.valid || !dst_ptr) {
        return;
    }
    const uintptr_t a0 = (uintptr_t) c.src1_ptr;
    const uintptr_t a1 = a0 + c.src1_bytes;
    const uintptr_t b0 = (uintptr_t) dst_ptr;
    const uintptr_t b1 = b0 + dst_bytes;
    if (b0 < a1 && a0 < b1) {
        c.valid = false;
    }
}

ESIMD_INLINE void quant_act_chunk(int8_t * Aq,
                                  const sycl::ext::intel::esimd::simd<float, 64> & xv,
                                  float inv,
                                  int   n,
                                  int   K,
                                  int   g,
                                  int   off) {
    using namespace sycl::ext::intel::esimd;
    simd<float, 64>   s  = rnde<float>(simd<float, 64>(xv * inv));
    simd<int32_t, 64> qi = convert<int32_t>(s);
    qi = sycl::ext::intel::esimd::min<int32_t>(sycl::ext::intel::esimd::max<int32_t>(qi, -127), 127);
    block_store<int8_t, 64>(Aq + (size_t) n * K + g * 256 + off, convert<int8_t>(qi));
}

struct quant_act_kernel {
    const float * X;
    int8_t *      Aq;
    float *       xs;
    int           N_tok;
    int           N_pad;
    int           K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int gid = it.get_global_id(0);
        const int g   = gid / N_pad;
        const int n   = gid - g * N_pad;
        if (n >= N_tok) {
            simd<int8_t, 64> z = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                block_store<int8_t, 64>(Aq + (size_t) n * K + g * 256 + i * 64, z);
            }
            xs[(size_t) g * N_pad + n] = 0.0f;
            return;
        }
        const float *   xp  = X + (size_t) n * K + g * 256;
        simd<float, 64> x0  = block_load<float, 64>(xp + 0);
        simd<float, 64> x1  = block_load<float, 64>(xp + 64);
        simd<float, 64> x2  = block_load<float, 64>(xp + 128);
        simd<float, 64> x3  = block_load<float, 64>(xp + 192);
        simd<float, 64> a01 = sycl::ext::intel::esimd::max<float>(abs(x0), abs(x1));
        simd<float, 64> a23 = sycl::ext::intel::esimd::max<float>(abs(x2), abs(x3));
        simd<float, 64> am  = sycl::ext::intel::esimd::max<float>(a01, a23);
        float amax  = hmax<float>(am);
        float scale = amax / 127.0f;
        float inv   = amax > 0.0f ? (127.0f / amax) : 0.0f;
        xs[(size_t) g * N_pad + n] = scale;
        quant_act_chunk(Aq, x0, inv, n, K, g, 0);
        quant_act_chunk(Aq, x1, inv, n, K, g, 64);
        quant_act_chunk(Aq, x2, inv, n, K, g, 128);
        quant_act_chunk(Aq, x3, inv, n, K, g, 192);
    }
};

struct quant_act_onednn_g128_kernel {
    const float * X;
    int8_t *      Aq;   // [N_tok][K] row-major (ab)
    float *       sa;   // [N_tok][K/128] row-major (ab)
    int           N_tok;
    int           K;
    int           ng;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int gid = it.get_global_id(0);
        const int n   = gid / ng;
        const int g   = gid - n * ng;
        const float *   xp  = X + (size_t) n * K + g * 128;
        simd<float, 64> x0  = block_load<float, 64>(xp + 0);
        simd<float, 64> x1  = block_load<float, 64>(xp + 64);
        simd<float, 64> am  = sycl::ext::intel::esimd::max<float>(abs(x0), abs(x1));
        float amax  = hmax<float>(am);
        float scale = amax / 127.0f;
        float inv   = amax > 0.0f ? (127.0f / amax) : 0.0f;
        sa[(size_t) n * ng + g] = scale;
        simd<int32_t, 64> q0 = sycl::ext::intel::esimd::min<int32_t>(
            sycl::ext::intel::esimd::max<int32_t>(convert<int32_t>(rnde<float>(simd<float, 64>(x0 * inv))), -127), 127);
        simd<int32_t, 64> q1 = sycl::ext::intel::esimd::min<int32_t>(
            sycl::ext::intel::esimd::max<int32_t>(convert<int32_t>(rnde<float>(simd<float, 64>(x1 * inv))), -127), 127);
        block_store<int8_t, 64>(Aq + (size_t) n * K + g * 128 + 0,  convert<int8_t>(q0));
        block_store<int8_t, 64>(Aq + (size_t) n * K + g * 128 + 64, convert<int8_t>(q1));
    }
};

struct dequant_q4k_s8_onednn_g128_kernel {
    const uint8_t *    qs;
    const uint8_t *    sc;
    const sycl::half * dm;
    int8_t *           Wq;   // [M_out][K] row-major (ba as {K, M_out})
    float *            sb;   // [2*bpr][M_out] row-major (ab as {2*bpr, M_out})
    int                M_out;
    int                bpr;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int    gid  = it.get_global_id(0);
        const int    m    = gid / bpr;
        const int    g    = gid - m * bpr;
        const int    K    = bpr * 256;
        const size_t bi   = (size_t) m * bpr + g;

        const uint32_t *   scp  = (const uint32_t *) (sc + bi * 12);
        const uint32_t     w0   = scp[0];
        const uint32_t     w1   = scp[1];
        const uint32_t     w2   = scp[2];
        const sycl::half * dmp  = dm + bi * 2;
        const float        dall = (float) dmp[0];
        const float        dmin = (float) dmp[1];

        simd<uint8_t, 128> qraw = block_load<uint8_t, 128>(qs + bi * 128);
        simd<float, 256>   wf;
        float              amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int      jj = j & 3;
            const uint32_t sq = (j < 4) ? ((w0 >> (8 * jj)) & 63u)
                                        : (((w2 >> (8 * jj)) & 0xFu) | (((w0 >> (8 * jj + 6)) & 3u) << 4));
            const uint32_t sm = (j < 4) ? ((w1 >> (8 * jj)) & 63u)
                                        : (((w2 >> (8 * jj + 4)) & 0xFu) | (((w1 >> (8 * jj + 6)) & 3u) << 4));
            const float        dj = (float) sq * dall;
            const float        mj = (float) sm * dmin;
            simd<uint8_t, 32>  qb = qraw.template select<32, 1>(32 * (j / 2));
            simd<uint8_t, 32>  qn = (j & 1) ? (qb >> 4) : (qb & (uint8_t) 0xF);
            simd<float, 32>    w  = convert<float>(qn) * dj - mj;
            wf.template select<32, 1>(j * 32) = w;
            const float h = hmax<float>(abs(w));
            if (j < 4) { amax0 = h > amax0 ? h : amax0; }
            else       { amax1 = h > amax1 ? h : amax1; }
        }
        const float s0 = amax0 / 127.0f, inv0 = amax0 > 0.0f ? (127.0f / amax0) : 0.0f;
        const float s1 = amax1 / 127.0f, inv1 = amax1 > 0.0f ? (127.0f / amax1) : 0.0f;
        sb[(size_t) (2 * g + 0) * M_out + m] = s0;
        sb[(size_t) (2 * g + 1) * M_out + m] = s1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float inv = (i < 2) ? inv0 : inv1;
            simd<float, 64>   s  = rnde<float>(simd<float, 64>(wf.template select<64, 1>(i * 64) * inv));
            simd<int32_t, 64> qi = sycl::ext::intel::esimd::min<int32_t>(
                sycl::ext::intel::esimd::max<int32_t>(convert<int32_t>(s), -127), 127);
            block_store<int8_t, 64>(Wq + (size_t) m * K + g * 256 + i * 64, convert<int8_t>(qi));
        }
    }
};

struct quant_act_onednn_kernel {
    const float * X;
    int8_t *      Aq;   // [N_tok][K] row-major (ab)
    float *       sa;   // [N_tok][bpr] row-major (ab)
    int           N_tok;
    int           K;
    int           bpr;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int gid = it.get_global_id(0);
        const int n   = gid / bpr;
        const int g   = gid - n * bpr;
        const float *   xp  = X + (size_t) n * K + g * 256;
        simd<float, 64> x0  = block_load<float, 64>(xp + 0);
        simd<float, 64> x1  = block_load<float, 64>(xp + 64);
        simd<float, 64> x2  = block_load<float, 64>(xp + 128);
        simd<float, 64> x3  = block_load<float, 64>(xp + 192);
        simd<float, 64> a01 = sycl::ext::intel::esimd::max<float>(abs(x0), abs(x1));
        simd<float, 64> a23 = sycl::ext::intel::esimd::max<float>(abs(x2), abs(x3));
        simd<float, 64> am  = sycl::ext::intel::esimd::max<float>(a01, a23);
        float amax  = hmax<float>(am);
        float scale = amax / 127.0f;
        float inv   = amax > 0.0f ? (127.0f / amax) : 0.0f;
        sa[(size_t) n * bpr + g] = scale;
        quant_act_chunk(Aq, x0, inv, n, K, g, 0);
        quant_act_chunk(Aq, x1, inv, n, K, g, 64);
        quant_act_chunk(Aq, x2, inv, n, K, g, 128);
        quant_act_chunk(Aq, x3, inv, n, K, g, 192);
    }
};

struct dequant_q4k_s8_onednn_kernel {
    const uint8_t *    qs;
    const uint8_t *    sc;
    const sycl::half * dm;
    int8_t *           Wq;   // [M_out][K] row-major (ba as {K, M_out})
    float *            sb;   // [bpr][M_out] row-major (ab as {bpr, M_out} - oneDNN ignores ba tag on scales!)
    int                M_out;
    int                bpr;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int    gid  = it.get_global_id(0);
        const int    m    = gid / bpr;
        const int    g    = gid - m * bpr;
        const int    K    = bpr * 256;
        const size_t bi   = (size_t) m * bpr + g;

        const uint32_t *   scp  = (const uint32_t *) (sc + bi * 12);
        const uint32_t     w0   = scp[0];
        const uint32_t     w1   = scp[1];
        const uint32_t     w2   = scp[2];
        const sycl::half * dmp  = dm + bi * 2;
        const float        dall = (float) dmp[0];
        const float        dmin = (float) dmp[1];

        simd<uint8_t, 128> qraw = block_load<uint8_t, 128>(qs + bi * 128);
        simd<float, 256>   wf;
        float              amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int      jj = j & 3;
            const uint32_t sq = (j < 4) ? ((w0 >> (8 * jj)) & 63u)
                                        : (((w2 >> (8 * jj)) & 0xFu) | (((w0 >> (8 * jj + 6)) & 3u) << 4));
            const uint32_t sm = (j < 4) ? ((w1 >> (8 * jj)) & 63u)
                                        : (((w2 >> (8 * jj + 4)) & 0xFu) | (((w1 >> (8 * jj + 6)) & 3u) << 4));
            const float        dj = (float) sq * dall;
            const float        mj = (float) sm * dmin;
            simd<uint8_t, 32>  qb = qraw.template select<32, 1>(32 * (j / 2));
            simd<uint8_t, 32>  qn = (j & 1) ? (qb >> 4) : (qb & (uint8_t) 0xF);
            simd<float, 32>    w  = convert<float>(qn) * dj - mj;
            wf.template select<32, 1>(j * 32) = w;
            const float h = hmax<float>(abs(w));
            amax          = h > amax ? h : amax;
        }
        const float scale = amax / 127.0f;
        const float inv   = amax > 0.0f ? (127.0f / amax) : 0.0f;
        sb[(size_t) g * M_out + m] = scale;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            simd<float, 64>   s  = rnde<float>(simd<float, 64>(wf.template select<64, 1>(i * 64) * inv));
            simd<int32_t, 64> qi = sycl::ext::intel::esimd::min<int32_t>(
                sycl::ext::intel::esimd::max<int32_t>(convert<int32_t>(s), -127), 127);
            block_store<int8_t, 64>(Wq + (size_t) m * K + g * 256 + i * 64, convert<int8_t>(qi));
        }
    }
};

// Reordered SoA Q4_K layout: [qs: nb*128] [scales: nb*12] [dm: nb*4]
// VNNI_B == false: writes Wq as row-major int8_t [strip_rows][K]
// VNNI_B == true : writes Wq as VNNI k-major uint32_t [K/4][strip_rows] (4 consec k packed per uint32_t)
template <bool VNNI_B>
struct dequant_q4k_s8_strip_kernel {
    const uint8_t *    qs;
    const uint8_t *    sc;
    const sycl::half * dm;
    int8_t *           Wq;
    float *            ws;
    int                m_base;
    int                strip_rows;
    int                bpr;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        const int    gid  = it.get_global_id(0);
        const int    ml   = gid / bpr;
        const int    g    = gid - ml * bpr;
        const int    m    = m_base + ml;
        const int    K    = bpr * 256;
        const size_t bi   = (size_t) m * bpr + g;

        const uint32_t *   scp  = (const uint32_t *) (sc + bi * 12);
        const uint32_t     w0   = scp[0];
        const uint32_t     w1   = scp[1];
        const uint32_t     w2   = scp[2];
        const sycl::half * dmp  = dm + bi * 2;
        const float        dall = (float) dmp[0];
        const float        dmin = (float) dmp[1];

        simd<uint8_t, 128> qraw = block_load<uint8_t, 128>(qs + bi * 128);
        simd<float, 256>   wf;
        float              amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int      jj = j & 3;
            const uint32_t sq = (j < 4) ? ((w0 >> (8 * jj)) & 63u)
                                        : (((w2 >> (8 * jj)) & 0xFu) | (((w0 >> (8 * jj + 6)) & 3u) << 4));
            const uint32_t sm = (j < 4) ? ((w1 >> (8 * jj)) & 63u)
                                        : (((w2 >> (8 * jj + 4)) & 0xFu) | (((w1 >> (8 * jj + 6)) & 3u) << 4));
            const float        dj = (float) sq * dall;
            const float        mj = (float) sm * dmin;
            simd<uint8_t, 32>  qb = qraw.template select<32, 1>(32 * (j / 2));
            simd<uint8_t, 32>  qn = (j & 1) ? (qb >> 4) : (qb & (uint8_t) 0xF);
            simd<float, 32>    w  = convert<float>(qn) * dj - mj;
            wf.template select<32, 1>(j * 32) = w;
            const float h = hmax<float>(abs(w));
            amax          = h > amax ? h : amax;
        }
        const float scale = amax / 127.0f;
        const float inv   = amax > 0.0f ? (127.0f / amax) : 0.0f;
        ws[(size_t) g * strip_rows + ml] = scale;
        if constexpr (!VNNI_B) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                simd<float, 64>   s  = rnde<float>(simd<float, 64>(wf.template select<64, 1>(i * 64) * inv));
                simd<int32_t, 64> qi = sycl::ext::intel::esimd::min<int32_t>(
                    sycl::ext::intel::esimd::max<int32_t>(convert<int32_t>(s), -127), 127);
                block_store<int8_t, 64>(Wq + (size_t) ml * K + g * 256 + i * 64, convert<int8_t>(qi));
            }
        } else {
            // Pack 4 consecutive k int8 values into one uint32_t stored at Wq_u32[(g*64 + r) * strip_rows + ml]
            uint32_t * Wq_u32 = (uint32_t *) Wq;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                simd<float, 64>   s  = rnde<float>(simd<float, 64>(wf.template select<64, 1>(i * 64) * inv));
                simd<int32_t, 64> qi = sycl::ext::intel::esimd::min<int32_t>(
                    sycl::ext::intel::esimd::max<int32_t>(convert<int32_t>(s), -127), 127);
                simd<int8_t, 64>  qb = convert<int8_t>(qi);
                simd<uint32_t, 16> pk = qb.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    Wq_u32[(size_t) (g * 64 + i * 16 + r) * strip_rows + ml] = pk[r];
                }
            }
        }
    }
};

template <int WG_M, int WG_N, int RASTER_G, bool VNNI_B, bool STREAM_DST>
struct w8a8_s8xs8_strip_gemm_kernel {
    const int8_t * Wq;
    const float *  ws;
    const int8_t * Aq;
    const float *  xs;
    float *        dst;
    int            m_base;
    int            strip_rows;
    int            M_out;
    int            N_tok;
    int            N_pad;
    int            K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        namespace xmx     = ggml_sycl_xmx::esimd;
        namespace syclexp = sycl::ext::oneapi::experimental;

        constexpr int NA  = 4;
        constexpr int NB  = 2;
        constexpr int TM  = NB * 16;
        constexpr int TN  = NA * 8;
        constexpr int WGM = WG_M * TM;
        constexpr int WGN = WG_N * TN;

        const int bpr = K / 256;
        const int nm  = strip_rows / WGM;
        const int nn  = N_pad / WGN;

        const int wid = it.get_group(0);
        const int g0  = (wid / (RASTER_G * nn)) * RASTER_G;
        const int gm  = RASTER_G < (nm - g0) ? RASTER_G : (nm - g0);
        const int t   = wid - g0 * nn;
        const int wm0 = (g0 + t % gm) * WGM;
        const int wn0 = (t / gm) * WGN;

        const int lid = it.get_local_id(0);
        const int lm  = lid & (WG_M - 1);
        const int ln  = lid / WG_M;
        const int m0  = wm0 + lm * TM;
        const int n0  = wn0 + ln * TN;

        const unsigned aq_w = (unsigned) K - 1u;
        const unsigned aq_h = (unsigned) N_pad - 1u;
        const unsigned aq_p = (unsigned) K - 1u;
        const unsigned w_w  = VNNI_B ? ((unsigned) strip_rows * 4u - 1u) : ((unsigned) K - 1u);
        const unsigned w_h  = VNNI_B ? ((unsigned) (K / 4) - 1u)         : ((unsigned) strip_rows - 1u);
        const unsigned w_p  = w_w;

        simd<float, 128> accf[NA][NB];
#pragma unroll
        for (int a = 0; a < NA; ++a) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                accf[a][b] = 0.0f;
            }
        }

        for (int g = 0; g < bpr; ++g) {
            if (g + 1 < bpr) {
                const int ng = g + 1;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        if constexpr (VNNI_B) {
                            prefetch_2d<uint32_t, 16, 16, 1>(
                                (const uint32_t *) Wq, w_w, w_h, w_p, m0 + b * 16, ng * 64 + s * 16,
                                syclexp::properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached> });
                        } else {
                            prefetch_2d<uint32_t, 8, 16, 1>(
                                (const uint32_t *) Wq, w_w, w_h, w_p, ng * 64 + s * 16, m0 + b * 16,
                                syclexp::properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached> });
                        }
                    }
                    prefetch_2d<uint32_t, 8, TN, 1>(
                        (const uint32_t *) Aq, aq_w, aq_h, aq_p, ng * 64 + s * 16, n0,
                        syclexp::properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached> });
                }
            }

            simd<int32_t, 128> acci[NA][NB];
#pragma unroll
            for (int a = 0; a < NA; ++a) {
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    acci[a][b] = 0;
                }
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                simd<uint32_t, 128> Braw[NB];
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if constexpr (VNNI_B) {
                        Braw[b] = xmx::load_2d<ggml_sycl_xmx::xe2, uint32_t, 16, 8, 1, false, false>(
                            (const uint32_t *) Wq, w_w, w_h, w_p, m0 + b * 16, g * 64 + j * 8);
                    } else {
                        Braw[b] = xmx::load_2d<ggml_sycl_xmx::xe2, uint32_t, 8, 16, 1, true, false>(
                            (const uint32_t *) Wq, w_w, w_h, w_p, g * 64 + j * 8, m0 + b * 16);
                    }
                }
                simd<uint32_t, TN * 8> Araw = xmx::load_2d<ggml_sycl_xmx::xe2, uint32_t, 8, TN, 1, false, false>(
                    (const uint32_t *) Aq, aq_w, aq_h, aq_p, g * 64 + j * 8, n0);
                simd<int8_t, TN * 32> A = Araw.template bit_cast_view<int8_t>();
#pragma unroll
                for (int a = 0; a < NA; ++a) {
                    simd<int8_t, 256> Aa = A.template select<256, 1>(a * 256);
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        simd<int8_t, 512> Bv = Braw[b].template bit_cast_view<int8_t>();
                        acci[a][b] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acci[a][b], Bv, Aa);
                    }
                }
            }
            simd<float, TN> xsv = block_load<float, TN>(xs + (size_t) g * N_pad + n0);
            simd<float, 16> wsv[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                wsv[b] = block_load<float, 16>(ws + (size_t) g * strip_rows + m0 + b * 16);
            }
#pragma unroll
            for (int a = 0; a < NA; ++a) {
                simd<float, 128> xsr = xsv.template select<8, 1>(a * 8).template replicate_vs_w_hs<8, 1, 16, 0>(0);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    accf[a][b] += convert<float>(acci[a][b]) * (xsr * wsv[b].template replicate<8>());
                }
            }
        }

#pragma unroll
        for (int a = 0; a < NA; ++a) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int tok = n0 + a * 8 + r;
                if (tok < N_tok) {
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        if constexpr (STREAM_DST) {
                            block_store<float, 16>(dst + (size_t) tok * M_out + m_base + m0 + b * 16,
                                                   accf[a][b].template select<16, 1>(r * 16),
                                                   syclexp::properties{ cache_hint_L1<cache_hint::streaming>,
                                                                        cache_hint_L2<cache_hint::uncached> });
                        } else {
                            block_store<float, 16>(dst + (size_t) tok * M_out + m_base + m0 + b * 16,
                                                   accf[a][b].template select<16, 1>(r * 16));
                        }
                    }
                }
            }
        }
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> };
    }
};

} // namespace ggml_sycl_q4k_w8a8

static inline bool ggml_sycl_q4k_w8a8_prefill(ggml_backend_sycl_context & ctx,
                                              const void *      src0_data,
                                              const float *     src1_data,
                                              float *           dst_data,
                                              int64_t           M_out,
                                              int64_t           N_tok,
                                              int64_t           K,
                                              ggml_sycl_pool &  pool,
                                              dpct::queue_ptr   stream) {
    const int device = ctx.device;
    static const int enabled    = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_PREFILL", 0);
    static const int use_onednn = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_ONEDNN", 1);
    static const int grp_sz     = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_GROUP", 128);
    static const int use_det    = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_DET", 1);
    static const int min_n      = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_MIN_N", 128);
    static const int strip_mb   = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_STRIP_MB", 160);
    static const int layout     = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_LAYOUT", 0);
    static const int stream_dst = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_STREAM_DST", 0);
    static const int cache_act  = ggml_sycl_get_env("GGML_SYCL_Q4K_W8A8_CACHE_ACT", 0);
    if (!enabled || N_tok < min_n || M_out < 256 || K < 256 || (M_out % 256) != 0 || (K % 256) != 0) {
        return false;
    }
    const gpu_arch arch = ggml_sycl_info().devices[device].hw_info.arch;
    if (arch != gpu_arch::intel_gpu_bmg_g21 && arch != gpu_arch::intel_gpu_bmg_g31 &&
        arch != gpu_arch::intel_gpu_lnl_m && arch != gpu_arch::intel_gpu_ptl_h &&
        arch != gpu_arch::intel_gpu_ptl_u && arch != gpu_arch::intel_gpu_wcl) {
        return false;
    }
    if (((uintptr_t) src0_data % 64) != 0 || ((uintptr_t) src1_data % 16) != 0 || ((uintptr_t) dst_data % 16) != 0) {
        return false;
    }

    const int          bpr = (int) (K / 256);
    const size_t       nb  = (size_t) M_out * bpr;
    const uint8_t *    qs  = (const uint8_t *) src0_data;
    const uint8_t *    sc  = qs + nb * (QK_K / 2);
    const sycl::half * dm  = (const sycl::half *) (sc + nb * 12);

#if GGML_SYCL_DNNL
    if (use_onednn) {
        try {
            using namespace dnnl;
            const int eff_grp = (grp_sz == 128) ? 128 : 256;
            const int ng      = (int) (K / eff_grp);
            struct mm_key {
                int device;
                int64_t M, N, K;
                int grp, det;
                bool operator==(const mm_key & o) const {
                    return device == o.device && M == o.M && N == o.N && K == o.K && grp == o.grp && det == o.det;
                }
            };
            struct mm_hash {
                size_t operator()(const mm_key & k) const {
                    size_t h = (size_t) k.device ^ ((size_t) k.grp << 16) ^ ((size_t) k.det << 24);
                    h ^= (size_t) k.M * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
                    h ^= (size_t) k.N * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
                    h ^= (size_t) k.K * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
                    return h;
                }
            };
            struct mm_entry {
                matmul prim;
                memory::desc a_md, b_md, c_md, sa_md, sb_md;
            };
            static std::unordered_map<mm_key, mm_entry, mm_hash> cache;

            engine eng  = ctx.engine_dnnl(stream);
            dnnl::stream strm = ctx.stream_dnnl(stream);

            mm_key key{ device, N_tok, M_out, K, eff_grp, use_det };
            auto it = cache.find(key);
            if (it == cache.end()) {
                memory::desc a_md({N_tok, K}, memory::data_type::s8, memory::format_tag::ab);
                memory::desc b_md({K, M_out}, memory::data_type::s8, memory::format_tag::ba);
                memory::desc c_md({N_tok, M_out}, memory::data_type::f32, memory::format_tag::ab);
                memory::desc sa_md({N_tok, ng}, memory::data_type::f32, memory::format_tag::ab);
                memory::desc sb_md({ng, M_out}, memory::data_type::f32, memory::format_tag::ab);
                primitive_attr attr;
                if (use_det) {
                    attr.set_deterministic(true);
                }
                attr.set_scales(DNNL_ARG_SRC, 3, {1, eff_grp}, memory::data_type::f32);
                attr.set_scales(DNNL_ARG_WEIGHTS, 3, {eff_grp, 1}, memory::data_type::f32);
                auto pd = matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
                it = cache.emplace(key, mm_entry{ matmul(pd), a_md, b_md, c_md, sa_md, sb_md }).first;
            }

            ggml_sycl_pool_alloc<int8_t> Aq_buf(pool, (size_t) N_tok * K);
            ggml_sycl_pool_alloc<float>  sa_buf(pool, (size_t) N_tok * ng);
            ggml_sycl_pool_alloc<int8_t> Wq_buf(pool, (size_t) M_out * K);
            ggml_sycl_pool_alloc<float>  sb_buf(pool, (size_t) M_out * ng);

            int8_t * Aq = Aq_buf.get();
            float *  sa = sa_buf.get();
            int8_t * Wq = Wq_buf.get();
            float *  sb = sb_buf.get();

            if (eff_grp == 128) {
                stream->submit([&](sycl::handler & cgh) {
                    cgh.parallel_for(sycl::nd_range<1>((size_t) N_tok * ng, 1),
                                     ggml_sycl_q4k_w8a8::quant_act_onednn_g128_kernel{
                                         src1_data, Aq, sa, (int) N_tok, (int) K, ng });
                });
                stream->submit([&](sycl::handler & cgh) {
                    cgh.parallel_for(sycl::nd_range<1>((size_t) M_out * bpr, 1),
                                     ggml_sycl_q4k_w8a8::dequant_q4k_s8_onednn_g128_kernel{
                                         qs, sc, dm, Wq, sb, (int) M_out, bpr });
                });
            } else {
                stream->submit([&](sycl::handler & cgh) {
                    cgh.parallel_for(sycl::nd_range<1>((size_t) N_tok * bpr, 1),
                                     ggml_sycl_q4k_w8a8::quant_act_onednn_kernel{
                                         src1_data, Aq, sa, (int) N_tok, (int) K, bpr });
                });
                stream->submit([&](sycl::handler & cgh) {
                    cgh.parallel_for(sycl::nd_range<1>((size_t) M_out * bpr, 1),
                                     ggml_sycl_q4k_w8a8::dequant_q4k_s8_onednn_kernel{
                                         qs, sc, dm, Wq, sb, (int) M_out, bpr });
                });
            }

            auto & e = it->second;
            memory am(e.a_md, eng, Aq);
            memory bm(e.b_md, eng, Wq);
            memory cm(e.c_md, eng, dst_data);
            memory sam(e.sa_md, eng, sa);
            memory sbm(e.sb_md, eng, sb);
            e.prim.execute(strm, {
                {DNNL_ARG_SRC, am},
                {DNNL_ARG_WEIGHTS, bm},
                {DNNL_ARG_DST, cm},
                {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, sam},
                {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, sbm},
            });
            return true;
        } catch (const std::exception & ex) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("q4k_w8a8 oneDNN s8xs8 failed (%s); falling back to ESIMD\n", ex.what());
            }
        }
    }
#endif

    const int64_t N_pad = ((N_tok + 127) / 128) * 128;
    if (K > 16 * 1024 * 1024 || (size_t) N_pad * (size_t) K > (size_t) 512 * 1024 * 1024) {
        return false;
    }

    int strip_max = (int) (((int64_t) strip_mb * 1024 * 1024) / K);
    strip_max     = std::max(256, (strip_max / 256) * 256);
    if (strip_max > M_out) {
        strip_max = (int) M_out;
    }
    // Check alignment for VNNI-B (layout 1/2): strip_rows*4 <= 16 MiB (always true)
    const bool vnni_b = (layout == 1 || layout == 2);

    int8_t * Aq = nullptr;
    float *  xs = nullptr;
    std::optional<ggml_sycl_pool_alloc<int8_t>> Aq_pool;
    std::optional<ggml_sycl_pool_alloc<float>>  xs_pool;
    bool need_quant = true;

    const size_t Aq_need = (size_t) N_pad * K;
    const size_t xs_need = (size_t) bpr * N_pad;
    if (cache_act) {
        auto & c = ggml_sycl_q4k_w8a8::get_act_cache(device);
        if (c.Aq_cap < Aq_need) {
            if (c.Aq) {
                sycl::free(c.Aq, *stream);
            }
            c.Aq     = sycl::malloc_device<int8_t>(Aq_need, *stream);
            c.Aq_cap = Aq_need;
            c.valid  = false;
        }
        if (c.xs_cap < xs_need) {
            if (c.xs) {
                sycl::free(c.xs, *stream);
            }
            c.xs     = sycl::malloc_device<float>(xs_need, *stream);
            c.xs_cap = xs_need;
            c.valid  = false;
        }
        Aq = c.Aq;
        xs = c.xs;
        if (c.valid && c.src1_ptr == src1_data && c.N_tok == N_tok && c.K == K && c.stream == stream) {
            need_quant = false;
        } else {
            c.src1_ptr   = src1_data;
            c.src1_bytes = (size_t) N_tok * (size_t) K * sizeof(float);
            c.N_tok      = N_tok;
            c.K          = K;
            c.stream     = stream;
            c.valid      = true;
        }
    } else {
        Aq_pool.emplace(pool, Aq_need);
        xs_pool.emplace(pool, xs_need);
        Aq = Aq_pool->get();
        xs = xs_pool->get();
    }

    if (need_quant) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<1>((size_t) N_pad * bpr, 1),
                             ggml_sycl_q4k_w8a8::quant_act_kernel{ src1_data, Aq, xs, (int) N_tok, (int) N_pad, (int) K });
        });
    }

    ggml_sycl_pool_alloc<int8_t> Wq_buf(pool, (size_t) strip_max * K);
    ggml_sycl_pool_alloc<float>  ws_buf(pool, (size_t) bpr * strip_max);
    int8_t * Wq = Wq_buf.get();
    float *  ws = ws_buf.get();

    for (int m_base = 0; m_base < (int) M_out; m_base += strip_max) {
        const int strip_rows = std::min(strip_max, (int) M_out - m_base);
        stream->submit([&](sycl::handler & cgh) {
            if (vnni_b) {
                cgh.parallel_for(sycl::nd_range<1>((size_t) strip_rows * bpr, 1),
                                 ggml_sycl_q4k_w8a8::dequant_q4k_s8_strip_kernel<true>{
                                     qs, sc, dm, Wq, ws, m_base, strip_rows, bpr });
            } else {
                cgh.parallel_for(sycl::nd_range<1>((size_t) strip_rows * bpr, 1),
                                 ggml_sycl_q4k_w8a8::dequant_q4k_s8_strip_kernel<false>{
                                     qs, sc, dm, Wq, ws, m_base, strip_rows, bpr });
            }
        });

        const bool use_4x8 = (layout == 2) && (N_pad % 256 == 0);
        if (use_4x8) {
            const size_t wgs = (size_t) (strip_rows / 128) * (size_t) (N_pad / 256);
            stream->submit([&](sycl::handler & cgh) {
                if (stream_dst) {
                    cgh.parallel_for(sycl::nd_range<1>(wgs * 32, 32),
                                     ggml_sycl_q4k_w8a8::w8a8_s8xs8_strip_gemm_kernel<4, 8, 8, true, true>{
                                         Wq, ws, Aq, xs, dst_data, m_base, strip_rows, (int) M_out, (int) N_tok, (int) N_pad, (int) K });
                } else {
                    cgh.parallel_for(sycl::nd_range<1>(wgs * 32, 32),
                                     ggml_sycl_q4k_w8a8::w8a8_s8xs8_strip_gemm_kernel<4, 8, 8, true, false>{
                                         Wq, ws, Aq, xs, dst_data, m_base, strip_rows, (int) M_out, (int) N_tok, (int) N_pad, (int) K });
                }
            });
        } else if (vnni_b) {
            const size_t wgs = (size_t) (strip_rows / 256) * (size_t) (N_pad / 128);
            stream->submit([&](sycl::handler & cgh) {
                if (stream_dst) {
                    cgh.parallel_for(sycl::nd_range<1>(wgs * 32, 32),
                                     ggml_sycl_q4k_w8a8::w8a8_s8xs8_strip_gemm_kernel<8, 4, 8, true, true>{
                                         Wq, ws, Aq, xs, dst_data, m_base, strip_rows, (int) M_out, (int) N_tok, (int) N_pad, (int) K });
                } else {
                    cgh.parallel_for(sycl::nd_range<1>(wgs * 32, 32),
                                     ggml_sycl_q4k_w8a8::w8a8_s8xs8_strip_gemm_kernel<8, 4, 8, true, false>{
                                         Wq, ws, Aq, xs, dst_data, m_base, strip_rows, (int) M_out, (int) N_tok, (int) N_pad, (int) K });
                }
            });
        } else {
            const size_t wgs = (size_t) (strip_rows / 256) * (size_t) (N_pad / 128);
            stream->submit([&](sycl::handler & cgh) {
                if (stream_dst) {
                    cgh.parallel_for(sycl::nd_range<1>(wgs * 32, 32),
                                     ggml_sycl_q4k_w8a8::w8a8_s8xs8_strip_gemm_kernel<8, 4, 8, false, true>{
                                         Wq, ws, Aq, xs, dst_data, m_base, strip_rows, (int) M_out, (int) N_tok, (int) N_pad, (int) K });
                } else {
                    cgh.parallel_for(sycl::nd_range<1>(wgs * 32, 32),
                                     ggml_sycl_q4k_w8a8::w8a8_s8xs8_strip_gemm_kernel<8, 4, 8, false, false>{
                                         Wq, ws, Aq, xs, dst_data, m_base, strip_rows, (int) M_out, (int) N_tok, (int) N_pad, (int) K });
                }
            });
        }
    }
    return true;
}

#endif // GGML_SYCL_Q4K_W8A8_HPP
