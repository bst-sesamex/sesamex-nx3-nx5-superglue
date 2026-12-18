#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define OPS_HAS_NEON 1
#else
#define OPS_HAS_NEON 0
#endif

namespace {

#if OPS_HAS_NEON
inline float32x4_t NeonExp4(float32x4_t x) {
    static const float32x4_t v_lo = vdupq_n_f32(-87.0f);
    static const float32x4_t v_hi = vdupq_n_f32(88.0f);
    static const float32x4_t v_log2e = vdupq_n_f32(1.4426950408889634f);
    static const float32x4_t v_ln2_hi = vdupq_n_f32(0.693145751953125f);
    static const float32x4_t v_ln2_lo = vdupq_n_f32(1.42860682030941723212e-6f);
    static const float32x4_t c1 = vdupq_n_f32(1.0f);
    static const float32x4_t c2 = vdupq_n_f32(0.5f);
    static const float32x4_t c3 = vdupq_n_f32(0.16666666666666666f);
    static const float32x4_t c4 = vdupq_n_f32(0.041666666666666664f);
    static const float32x4_t c5 = vdupq_n_f32(0.008333333333333333f);
    static const float32x4_t c6 = vdupq_n_f32(0.001388888888888889f);

    x = vminq_f32(vmaxq_f32(x, v_lo), v_hi);
    const int32x4_t k = vcvtnq_s32_f32(vmulq_f32(x, v_log2e));
    const float32x4_t kf = vcvtq_f32_s32(k);
    float32x4_t r = vfmsq_f32(x, kf, v_ln2_hi);
    r = vfmsq_f32(r, kf, v_ln2_lo);

    float32x4_t p = vfmaq_f32(c5, c6, r);
    p = vfmaq_f32(c4, p, r);
    p = vfmaq_f32(c3, p, r);
    p = vfmaq_f32(c2, p, r);
    p = vfmaq_f32(c1, p, r);
    p = vfmaq_f32(c1, p, r);

    const int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
}
#endif

}  // namespace

extern "C" {

void log_sinkhorn_f32(const float* scores, int M, int N, float alpha, int iters, float* out) {
    const int M1 = M + 1;
    const int N1 = N + 1;
    const float norm = -std::log(static_cast<float>(M + N));

    std::vector<float> log_mu(static_cast<size_t>(M1), norm);
    std::vector<float> log_nu(static_cast<size_t>(N1), norm);
    log_mu[M] = std::log(static_cast<float>(std::max(N, 1))) + norm;
    log_nu[N] = std::log(static_cast<float>(std::max(M, 1))) + norm;

    for (int i = 0; i < M; ++i) {
        std::memcpy(out + i * N1, scores + i * N, static_cast<size_t>(N) * sizeof(float));
        out[i * N1 + N] = alpha;
    }
    std::fill(out + M * N1, out + M1 * N1, alpha);

    std::vector<float> u(static_cast<size_t>(M1), 0.0f);
    std::vector<float> v(static_cast<size_t>(N1), 0.0f);
    std::vector<float> col_max(static_cast<size_t>(N1), 0.0f);
    std::vector<float> col_sum(static_cast<size_t>(N1), 0.0f);

    for (int it = 0; it < iters; ++it) {
        // Row update: u[i] = log_mu[i] - logsumexp_j(out[i, j] + v[j])
        for (int i = 0; i < M1; ++i) {
            const float* __restrict__ row = out + i * N1;
            const float* __restrict__ vp = v.data();
            float mval = -std::numeric_limits<float>::infinity();
            int j = 0;
#if OPS_HAS_NEON
            float32x4_t vmax4 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
            for (; j + 4 <= N1; j += 4) {
                vmax4 = vmaxq_f32(vmax4, vaddq_f32(vld1q_f32(row + j), vld1q_f32(vp + j)));
            }
            mval = std::max(mval, vmaxvq_f32(vmax4));
#endif
            for (; j < N1; ++j) {
                mval = std::max(mval, row[j] + vp[j]);
            }

            float s = 0.0f;
            j = 0;
#if OPS_HAS_NEON
            const float32x4_t vm = vdupq_n_f32(mval);
            float32x4_t vsum4 = vdupq_n_f32(0.0f);
            for (; j + 4 <= N1; j += 4) {
                const float32x4_t d = vsubq_f32(vaddq_f32(vld1q_f32(row + j), vld1q_f32(vp + j)), vm);
                vsum4 = vaddq_f32(vsum4, NeonExp4(d));
            }
            s = vaddvq_f32(vsum4);
#endif
            for (; j < N1; ++j) {
                s += std::exp((row[j] + vp[j]) - mval);
            }
            u[i] = log_mu[i] - (mval + std::log(s));
        }

        // Column update: v[j] = log_nu[j] - logsumexp_i(out[i, j] + u[i])
        std::fill(col_max.begin(), col_max.end(), -std::numeric_limits<float>::infinity());
        for (int i = 0; i < M1; ++i) {
            const float* __restrict__ row = out + i * N1;
            const float ui = u[i];
            float* __restrict__ cm = col_max.data();
            int j = 0;
#if OPS_HAS_NEON
            const float32x4_t vui = vdupq_n_f32(ui);
            for (; j + 4 <= N1; j += 4) {
                vst1q_f32(cm + j, vmaxq_f32(vld1q_f32(cm + j), vaddq_f32(vld1q_f32(row + j), vui)));
            }
#endif
            for (; j < N1; ++j) {
                cm[j] = std::max(cm[j], row[j] + ui);
            }
        }

        std::fill(col_sum.begin(), col_sum.end(), 0.0f);
        for (int i = 0; i < M1; ++i) {
            const float* __restrict__ row = out + i * N1;
            const float ui = u[i];
            const float* __restrict__ cm = col_max.data();
            float* __restrict__ cs = col_sum.data();
            int j = 0;
#if OPS_HAS_NEON
            const float32x4_t vui = vdupq_n_f32(ui);
            for (; j + 4 <= N1; j += 4) {
                const float32x4_t d = vsubq_f32(vaddq_f32(vld1q_f32(row + j), vui), vld1q_f32(cm + j));
                vst1q_f32(cs + j, vaddq_f32(vld1q_f32(cs + j), NeonExp4(d)));
            }
#endif
            for (; j < N1; ++j) {
                cs[j] += std::exp((row[j] + ui) - cm[j]);
            }
        }

        for (int j = 0; j < N1; ++j) {
            v[j] = log_nu[j] - (col_max[j] + std::log(col_sum[j]));
        }
    }

    for (int i = 0; i < M1; ++i) {
        float* __restrict__ row = out + i * N1;
        const float* __restrict__ vp = v.data();
        const float ui_norm = u[i] - norm;
        int j = 0;
#if OPS_HAS_NEON
        const float32x4_t vu = vdupq_n_f32(ui_norm);
        for (; j + 4 <= N1; j += 4) {
            vst1q_f32(row + j, vaddq_f32(vld1q_f32(row + j), vaddq_f32(vu, vld1q_f32(vp + j))));
        }
#endif
        for (; j < N1; ++j) {
            row[j] += ui_norm + vp[j];
        }
    }
}

}  // extern "C"
