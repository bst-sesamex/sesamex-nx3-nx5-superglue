#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "sg_match.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
namespace {
/* Cody-Waite range reduction + degree-5 polynomial expf, vector width 4. */
inline float32x4_t neon_exp4_f32(float32x4_t x) {
    const float32x4_t v_max = vdupq_n_f32(88.0f);
    const float32x4_t v_min = vdupq_n_f32(-88.0f);
    x = vminq_f32(vmaxq_f32(x, v_min), v_max);
    const float32x4_t v_log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t v_ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t v_ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t n = vrndnq_f32(vmulq_f32(x, v_log2e));
    float32x4_t r = vfmsq_f32(x, n, v_ln2_hi);
    r = vfmsq_f32(r, n, v_ln2_lo);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}
}  // namespace
#endif

int sg_match_post(const float* scores, int n0, int n1,
                  float bin_score, int sinkhorn_iters, float thresh,
                  const sg_feat_t* feat0, const sg_feat_t* feat1,
                  sg_matches_t* out)
{
    if (!scores || !feat0 || !feat1 || !out) return -1;
    memset(out, 0, sizeof(sg_matches_t));
    if (n0 <= 0 || n1 <= 0) return 0;
    if (n0 > SG_MAX_KPTS) n0 = SG_MAX_KPTS;
    if (n1 > SG_MAX_KPTS) n1 = SG_MAX_KPTS;

    const int m1 = n0 + 1;
    const int n1p = n1 + 1;
    std::vector<float> couplings((size_t)m1 * (size_t)n1p, bin_score);
    for (int i = 0; i < n0; i++) {
        memcpy(&couplings[(size_t)i * n1p], &scores[(size_t)i * n1], (size_t)n1 * sizeof(float));
    }

    const float norm = -logf((float)(n0 + n1));
    std::vector<float> log_mu(m1, norm);
    log_mu[n0] = logf((float)n1) + norm;
    std::vector<float> log_nu(n1p, norm);
    log_nu[n1] = logf((float)n0) + norm;

    std::vector<float> u(m1, 0.0f);
    std::vector<float> v(n1p, 0.0f);
    std::vector<float> col_max(n1p);
    std::vector<float> col_sum(n1p);

    for (int it = 0; it < sinkhorn_iters; it++) {
        /* Row logsumexp: u[i] = log_mu[i] - logsumexp_j(couplings[i,j] + v[j]) */
        for (int i = 0; i < m1; i++) {
            const float* row = &couplings[(size_t)i * n1p];
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vmax = vdupq_n_f32(-1e30f);
            int j = 0;
            for (; j + 4 <= n1p; j += 4) {
                vmax = vmaxq_f32(vmax, vaddq_f32(vld1q_f32(row + j), vld1q_f32(&v[j])));
            }
            float mx = vmaxvq_f32(vmax);
            for (; j < n1p; j++) {
                float val = row[j] + v[j];
                if (val > mx) mx = val;
            }
            float32x4_t vmx = vdupq_n_f32(mx);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            j = 0;
            for (; j + 4 <= n1p; j += 4) {
                float32x4_t d = vsubq_f32(vaddq_f32(vld1q_f32(row + j), vld1q_f32(&v[j])), vmx);
                vsum = vaddq_f32(vsum, neon_exp4_f32(d));
            }
            float sum = vaddvq_f32(vsum);
            for (; j < n1p; j++) {
                sum += expf((row[j] + v[j]) - mx);
            }
#else
            float mx = row[0] + v[0];
            for (int j = 1; j < n1p; j++) {
                float val = row[j] + v[j];
                if (val > mx) mx = val;
            }
            float sum = 0.0f;
            for (int j = 0; j < n1p; j++) {
                sum += expf((row[j] + v[j]) - mx);
            }
#endif
            u[i] = log_mu[i] - (mx + logf(sum));
        }

        /* Col logsumexp: v[j] = log_nu[j] - logsumexp_i(couplings[i,j] + u[i]) */
        std::fill(col_max.begin(), col_max.end(), -1e30f);
        for (int i = 0; i < m1; i++) {
            const float* row = &couplings[(size_t)i * n1p];
            const float ui = u[i];
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vui = vdupq_n_f32(ui);
            int j = 0;
            for (; j + 4 <= n1p; j += 4) {
                float32x4_t val = vaddq_f32(vld1q_f32(row + j), vui);
                float32x4_t cm = vld1q_f32(&col_max[j]);
                vst1q_f32(&col_max[j], vmaxq_f32(cm, val));
            }
            for (; j < n1p; j++) {
                float val = row[j] + ui;
                if (val > col_max[j]) col_max[j] = val;
            }
#else
            for (int j = 0; j < n1p; j++) {
                float val = row[j] + ui;
                if (val > col_max[j]) col_max[j] = val;
            }
#endif
        }
        std::fill(col_sum.begin(), col_sum.end(), 0.0f);
        for (int i = 0; i < m1; i++) {
            const float* row = &couplings[(size_t)i * n1p];
            const float ui = u[i];
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vui = vdupq_n_f32(ui);
            int j = 0;
            for (; j + 4 <= n1p; j += 4) {
                float32x4_t d = vsubq_f32(vaddq_f32(vld1q_f32(row + j), vui), vld1q_f32(&col_max[j]));
                float32x4_t cs = vaddq_f32(vld1q_f32(&col_sum[j]), neon_exp4_f32(d));
                vst1q_f32(&col_sum[j], cs);
            }
            for (; j < n1p; j++) {
                col_sum[j] += expf((row[j] + ui) - col_max[j]);
            }
#else
            for (int j = 0; j < n1p; j++) {
                col_sum[j] += expf((row[j] + ui) - col_max[j]);
            }
#endif
        }
        for (int j = 0; j < n1p; j++) {
            v[j] = log_nu[j] - (col_max[j] + logf(col_sum[j]));
        }
    }

    /* Argmax over valid [0..n0-1] x [0..n1-1] */
    int max0[SG_MAX_KPTS];
    float max0_val[SG_MAX_KPTS];
    int max1[SG_MAX_KPTS];
    float max1_val[SG_MAX_KPTS];
    for (int j = 0; j < n1; j++) {
        max1[j] = 0;
        max1_val[j] = -1e30f;
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    const int32x4_t v_step4 = {0, 1, 2, 3};
    const int32x4_t v_four = vdupq_n_s32(4);
#endif
    for (int i = 0; i < n0; i++) {
        const float* row = &couplings[(size_t)i * n1p];
        const float ui_norm = u[i] - norm;
        int best_j = 0;
        float best_val = -1e30f;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t v_uin = vdupq_n_f32(ui_norm);
        const int32x4_t v_i = vdupq_n_s32(i);
        float32x4_t v_bval = vdupq_n_f32(-1e30f);
        int32x4_t v_bidx = vdupq_n_s32(0);
        int32x4_t v_j = v_step4;
        int j = 0;
        for (; j + 4 <= n1; j += 4) {
            float32x4_t z = vaddq_f32(vaddq_f32(vld1q_f32(row + j), v_uin), vld1q_f32(&v[j]));
            uint32x4_t gt0 = vcgtq_f32(z, v_bval);
            v_bval = vbslq_f32(gt0, z, v_bval);
            v_bidx = vbslq_s32(gt0, v_j, v_bidx);
            float32x4_t m1v = vld1q_f32(&max1_val[j]);
            int32x4_t m1i = vld1q_s32(&max1[j]);
            uint32x4_t gt1 = vcgtq_f32(z, m1v);
            vst1q_f32(&max1_val[j], vbslq_f32(gt1, z, m1v));
            vst1q_s32(&max1[j], vbslq_s32(gt1, v_i, m1i));
            v_j = vaddq_s32(v_j, v_four);
        }
        float bvals[4];
        int bidxs[4];
        vst1q_f32(bvals, v_bval);
        vst1q_s32(bidxs, v_bidx);
        for (int lane = 0; lane < 4; ++lane) {
            if (bvals[lane] > best_val || (bvals[lane] == best_val && bidxs[lane] < best_j)) {
                best_val = bvals[lane];
                best_j = bidxs[lane];
            }
        }
        for (; j < n1; j++) {
            float z = row[j] + ui_norm + v[j];
            if (z > best_val) { best_val = z; best_j = j; }
            if (z > max1_val[j]) { max1_val[j] = z; max1[j] = i; }
        }
#else
        for (int j = 0; j < n1; j++) {
            float z = row[j] + ui_norm + v[j];
            if (z > best_val) {
                best_val = z;
                best_j = j;
            }
            if (z > max1_val[j]) {
                max1_val[j] = z;
                max1[j] = i;
            }
        }
#endif
        max0[i] = best_j;
        max0_val[i] = best_val;
    }

    for (int i = 0; i < n0; i++) {
        int j = max0[i];
        if (j < 0 || j >= n1) continue;
        if (max1[j] != i) continue;
        float conf = expf(max0_val[i]);
        if (conf <= thresh) continue;
        int k = out->count++;
        out->idx0[k] = i;
        out->idx1[k] = j;
        out->score[k] = conf;
        out->pts0[k * 2 + 0] = feat0->kpts[i * 2 + 0];
        out->pts0[k * 2 + 1] = feat0->kpts[i * 2 + 1];
        out->pts1[k * 2 + 0] = feat1->kpts[j * 2 + 0];
        out->pts1[k * 2 + 1] = feat1->kpts[j * 2 + 1];
    }
    return out->count;
}
