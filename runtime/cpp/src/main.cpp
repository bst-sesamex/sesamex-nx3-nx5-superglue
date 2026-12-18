#include <algorithm>
#include <chrono>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "sg_types.h"
#include "sg_npu.h"
#include "sg_feature.h"
#include "sg_match.h"
#include "sg_draw.h"

typedef struct {
    const char* model1;
    const char* model2;
    const char* feat0;
    const char* feat1;
    const char* img0;
    const char* img1;
    const char* output;
    const char* result_dir;
    float bin_score;
    float threshold;
    int sinkhorn_iters;
    int max_draw;
    int warmup;
    int loop;
    int save;
    int core_mask;
    int die_sel;
} sg_args_t;

static double elapsed_ms(const std::chrono::steady_clock::time_point& a,
                         const std::chrono::steady_clock::time_point& b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static double median_val(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

static inline int16_t clamp_i16(float q)
{
    if (q >  32767.0f) return  32767;
    if (q < -32768.0f) return -32768;
    return (int16_t)q;
}

static inline int8_t clamp_i8(float q)
{
    if (q >  127.0f) return  127;
    if (q < -128.0f) return -128;
    return (int8_t)q;
}

static void fill_mask_tensor(sg_npu_t* npu, const char* name, int n_valid)
{
    const bsnn_tensor_attr* attr = sg_npu_find_input(npu, name);
    BSNN_MEM mem = sg_npu_input_mem(npu, name);
    if (!attr || !mem || !mem->va) return;
    float scale = sg_attr_scale(attr, 1.0f / 1024.0f);
    memset(mem->va, 0, attr->size);
    size_t p0 = attr->pitches[0] > 0 ? (size_t)attr->pitches[0] : 1u;
    for (int i = n_valid; i < SG_MAX_KPTS; i++) {
        size_t idx = (attr->dorder == BSNN_TENSOR_NHWC) ? (size_t)i * p0 : (size_t)i;
        float q = floorf(SG_MASK_NEG_BIAS / scale + 0.5f);
        if (attr->dtype == BSNN_TENSOR_INT16)      ((int16_t*)mem->va)[idx] = clamp_i16(q);
        else if (attr->dtype == BSNN_TENSOR_FP32)  ((float*)mem->va)[idx]   = SG_MASK_NEG_BIAS;
        else                                       ((int8_t*)mem->va)[idx]  = clamp_i8(q);
    }
}

static bool bridge_part1_to_part2(const sg_npu_t* npu1, sg_npu_t* npu2, int n0, int n1)
{
    const bsnn_tensor_attr* src_attr = sg_npu_find_output(npu1, "desc_out");
    BSNN_MEM src_mem = sg_npu_output_mem(npu1, "desc_out");
    const bsnn_tensor_attr* dst_attr = sg_npu_find_input(npu2, "desc");
    BSNN_MEM dst_mem = sg_npu_input_mem(npu2, "desc");
    if (!src_attr || !src_mem || !dst_attr || !dst_mem) {
        printf("[bridge] missing desc_out or desc tensor\n");
        return false;
    }

    const float s1 = sg_attr_scale(src_attr, 1.0f);
    const float s2 = sg_attr_scale(dst_attr, 1.0f);

    /* Fast path: identical layout, dtype, size, and scale -> zero-overhead memcpy */
    if (src_attr->dorder == dst_attr->dorder &&
        src_attr->dtype == dst_attr->dtype &&
        src_attr->size == dst_attr->size &&
        src_attr->pitches[0] == dst_attr->pitches[0] &&
        src_attr->pitches[1] == dst_attr->pitches[1] &&
        fabsf(s1 - s2) <= 1e-9f) {
        memcpy(dst_mem->va, src_mem->va, dst_attr->size);
    } else if (src_attr->dorder == dst_attr->dorder &&
               src_attr->pitches[0] == dst_attr->pitches[0] &&
               src_attr->pitches[1] == dst_attr->pitches[1] &&
               src_attr->pitches[2] == dst_attr->pitches[2]) {
        /* Same layout, requantize element-wise */
        size_t elem_size_src = (src_attr->dtype == BSNN_TENSOR_INT16) ? 2u : (src_attr->dtype == BSNN_TENSOR_FP32 ? 4u : 1u);
        size_t count = src_attr->size / elem_size_src;
        const float ratio = s1 / s2;
        if (src_attr->dtype == BSNN_TENSOR_INT8 && dst_attr->dtype == BSNN_TENSOR_INT8) {
            const int8_t* sp = (const int8_t*)src_mem->va;
            int8_t* dp = (int8_t*)dst_mem->va;
            for (size_t i = 0; i < count; i++) dp[i] = clamp_i8(floorf((float)sp[i] * ratio + 0.5f));
        } else if (src_attr->dtype == BSNN_TENSOR_INT16 && dst_attr->dtype == BSNN_TENSOR_INT16) {
            const int16_t* sp = (const int16_t*)src_mem->va;
            int16_t* dp = (int16_t*)dst_mem->va;
            for (size_t i = 0; i < count; i++) dp[i] = clamp_i16(floorf((float)sp[i] * ratio + 0.5f));
        } else if (src_attr->dtype == BSNN_TENSOR_INT16 && dst_attr->dtype == BSNN_TENSOR_INT8) {
            const int16_t* sp = (const int16_t*)src_mem->va;
            int8_t* dp = (int8_t*)dst_mem->va;
            for (size_t i = 0; i < count; i++) dp[i] = clamp_i8(floorf((float)sp[i] * ratio + 0.5f));
        } else {
            const int8_t* sp = (const int8_t*)src_mem->va;
            int16_t* dp = (int16_t*)dst_mem->va;
            for (size_t i = 0; i < count; i++) dp[i] = clamp_i16(floorf((float)sp[i] * ratio + 0.5f));
        }
    } else {
        /* General 4D [1, C=256, H=2, W=512] layout conversion */
        memset(dst_mem->va, 0, dst_attr->size);
        const int C = 256, H = 2, W = SG_MAX_KPTS;
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t si = (src_attr->dorder == BSNN_TENSOR_NHWC)
                        ? (((size_t)h * src_attr->pitches[1] + (size_t)w) * src_attr->pitches[0] + (size_t)c)
                        : (((size_t)c * src_attr->pitches[1] + (size_t)h) * src_attr->pitches[0] + (size_t)w);
                    size_t di = (dst_attr->dorder == BSNN_TENSOR_NHWC)
                        ? (((size_t)h * dst_attr->pitches[1] + (size_t)w) * dst_attr->pitches[0] + (size_t)c)
                        : (((size_t)c * dst_attr->pitches[1] + (size_t)h) * dst_attr->pitches[0] + (size_t)w);
                    float val = (src_attr->dtype == BSNN_TENSOR_INT16)
                        ? ((float)((const int16_t*)src_mem->va)[si] * s1)
                        : ((float)((const int8_t*)src_mem->va)[si] * s1);
                    float q = floorf(val / s2 + 0.5f);
                    if (dst_attr->dtype == BSNN_TENSOR_INT16) ((int16_t*)dst_mem->va)[di] = clamp_i16(q);
                    else ((int8_t*)dst_mem->va)[di] = clamp_i8(q);
                }
            }
        }
    }

    fill_mask_tensor(npu2, "mask0", n0);
    fill_mask_tensor(npu2, "mask1", n1);
    return sg_npu_sync_inputs(npu2) == 0;
}

static void usage(const char* prog)
{
    printf("Usage: %s [options]\n"
           "  --model          <path>   SuperGlue part1 (or single-stage) .meta path\n"
           "  --model2         <path>   SuperGlue part2 .meta path (optional for 2-stage split)\n"
           "  --feat0          <path>   Image 0 SGF1 feature file\n"
           "  --feat1          <path>   Image 1 SGF1 feature file\n"
           "  --img0           <path>   Image 0 prepared PNG\n"
           "  --img1           <path>   Image 1 prepared PNG\n"
           "  --bin-score      <float>  SuperGlue dustbin score (outdoor=4.41238, indoor=2.34571)\n"
           "  --sinkhorn-iters <int>    Sinkhorn iterations (default 20)\n"
           "  --threshold      <float>  Match confidence threshold (default 0.2)\n"
           "  --max-draw       <int>    Max matches to draw (default 512)\n"
           "  --warmup         <int>    Warmup iterations (default 3)\n"
           "  --loop           <int>    Timed iterations (default 10)\n"
           "  --save           [0|1]    Save visualization image (default 1)\n"
           "  --output         <path>   Output image path (default superglue_outdoor_inferresult.jpg)\n"
           "  --result-dir     <path>   Result directory (default result-c1200)\n"
           "  --core-mask      <int>    bsnn_init core_mask (default 0)\n"
           "  --die-sel        <0|1>    Dual-die selector (-1 default)\n", prog);
}

static bool extract_scores_float(const sg_npu_t* npu, int n0, int n1, std::vector<float>* out)
{
    const bsnn_tensor_attr* attr = sg_npu_find_output(npu, "scores");
    BSNN_MEM mem = sg_npu_output_mem(npu, "scores");
    if (!attr || !mem || !mem->va) {
        printf("[npu] output tensor 'scores' not found\n");
        return false;
    }
    const float scale = sg_attr_scale(attr, 1.0f / 256.0f);
    out->resize((size_t)n0 * (size_t)n1);
    float* dst = out->data();

    auto read_val = [&](size_t flat_idx) -> float {
        if (attr->dtype == BSNN_TENSOR_INT16)      return (float)((const int16_t*)mem->va)[flat_idx] * scale;
        else if (attr->dtype == BSNN_TENSOR_INT8)  return (float)((const int8_t*)mem->va)[flat_idx] * scale;
        else if (attr->dtype == BSNN_TENSOR_FP32)  return ((const float*)mem->va)[flat_idx];
        return (float)((const int8_t*)mem->va)[flat_idx] * scale;
    };

    if (attr->dorder == BSNN_TENSOR_NHWC) {
        size_t p0 = attr->pitches[0] > 0 ? (size_t)attr->pitches[0] : 1u;
        size_t p1 = attr->pitches[1] >= SG_MAX_KPTS ? (size_t)attr->pitches[1] : (size_t)SG_MAX_KPTS;
        for (int i = 0; i < n0; i++) {
            size_t row_off = (size_t)i * p1 * p0;
            for (int j = 0; j < n1; j++) {
                dst[(size_t)i * n1 + j] = read_val(row_off + (size_t)j * p0);
            }
        }
    } else {
        size_t p0 = attr->pitches[0] >= SG_MAX_KPTS ? (size_t)attr->pitches[0] : (size_t)SG_MAX_KPTS;
        for (int i = 0; i < n0; i++) {
            size_t row_off = (size_t)i * p0;
            for (int j = 0; j < n1; j++) {
                dst[(size_t)i * n1 + j] = read_val(row_off + (size_t)j);
            }
        }
    }
    return true;
}

int main(int argc, char* argv[])
{
    sg_args_t args;
    memset(&args, 0, sizeof(args));
    args.model1 = "../../model/c1200/superglue_outdoor-part1-c1200/superglue_outdoor-part1.meta";
    args.model2 = "../../model/c1200/superglue_outdoor-part2-c1200/superglue_outdoor-part2.meta";
    args.feat0  = "../../test_data/feat0.bin";
    args.feat1  = "../../test_data/feat1.bin";
    args.img0   = "../../test_data/image0_prepared.png";
    args.img1   = "../../test_data/image1_prepared.png";
    args.output = "superglue_outdoor_inferresult.jpg";
    args.result_dir = "result-c1200";
    args.bin_score = SG_BIN_SCORE_OUTDOOR;
    args.threshold = 0.2f;
    args.sinkhorn_iters = 20;
    args.max_draw = SG_MAX_KPTS;
    args.warmup = 3;
    args.loop = 10;
    args.save = 1;
    args.die_sel = -1;

    int model2_explicit = 0;
    for (int i = 1; i < argc; i++) {
        const char* k = argv[i];
        const char* v = (i + 1 < argc) ? argv[i + 1] : NULL;
        int consumed = 0;
        if      ((strcmp(k, "--model") == 0 || strcmp(k, "--m1") == 0) && v) { args.model1 = v; consumed = 1; }
        else if ((strcmp(k, "--model2") == 0 || strcmp(k, "--m2") == 0) && v) { args.model2 = v; model2_explicit = 1; consumed = 1; }
        else if (strcmp(k, "--single") == 0)              { args.model2 = NULL; model2_explicit = 1; }
        else if (strcmp(k, "--feat0") == 0 && v)          { args.feat0 = v; consumed = 1; }
        else if (strcmp(k, "--feat1") == 0 && v)          { args.feat1 = v; consumed = 1; }
        else if (strcmp(k, "--img0") == 0 && v)           { args.img0 = v; consumed = 1; }
        else if (strcmp(k, "--img1") == 0 && v)           { args.img1 = v; consumed = 1; }
        else if (strcmp(k, "--output") == 0 && v)         { args.output = v; consumed = 1; }
        else if (strcmp(k, "--result-dir") == 0 && v)     { args.result_dir = v; consumed = 1; }
        else if (strcmp(k, "--bin-score") == 0 && v)      { args.bin_score = (float)atof(v); consumed = 1; }
        else if (strcmp(k, "--threshold") == 0 && v)      { args.threshold = (float)atof(v); consumed = 1; }
        else if (strcmp(k, "--sinkhorn-iters") == 0 && v) { args.sinkhorn_iters = atoi(v); consumed = 1; }
        else if (strcmp(k, "--max-draw") == 0 && v)       { args.max_draw = atoi(v); consumed = 1; }
        else if (strcmp(k, "--warmup") == 0 && v)         { args.warmup = atoi(v); consumed = 1; }
        else if (strcmp(k, "--loop") == 0 && v)           { args.loop = atoi(v); consumed = 1; }
        else if (strcmp(k, "--core-mask") == 0 && v)      { args.core_mask = (int)strtol(v, NULL, 0); consumed = 1; }
        else if (strcmp(k, "--die-sel") == 0 && v)        { args.die_sel = atoi(v); consumed = 1; }
        else if (strcmp(k, "--save") == 0) {
            args.save = 1;
            if (v && (strcmp(v, "0") == 0 || strcmp(v, "1") == 0)) { args.save = atoi(v); consumed = 1; }
        } else { usage(argv[0]); return 1; }
        if (consumed) i++;
    }
    (void)model2_explicit;
    const bool two_stage = (args.model2 != NULL && args.model2[0] != '\0');

    int core_mask = args.core_mask;
    if (args.die_sel == 0) core_mask = (core_mask & ~(BSNN_CORE_MASK_DIE_0 | BSNN_CORE_MASK_DIE_1)) | BSNN_CORE_MASK_DIE_0;
    else if (args.die_sel == 1) core_mask = (core_mask & ~(BSNN_CORE_MASK_DIE_0 | BSNN_CORE_MASK_DIE_1)) | BSNN_CORE_MASK_DIE_1;

    sg_feat_t* feat0 = NULL;
    sg_feat_t* feat1 = NULL;
    sg_images_t images;
    sg_npu_t npu1, npu2;
    memset(&images, 0, sizeof(images));
    memset(&npu1, 0, sizeof(npu1));
    memset(&npu2, 0, sizeof(npu2));

    if (sg_feat_load(args.feat0, &feat0) != 0 ||
        sg_feat_load(args.feat1, &feat1) != 0 ||
        sg_images_load(args.img0, args.img1, &images) != 0 ||
        sg_npu_init(&npu1, args.model1, core_mask) != 0) {
        goto cleanup_err;
    }
    if (two_stage) {
        if (sg_npu_init(&npu2, args.model2, core_mask) != 0) goto cleanup_err;
    }

    {
        std::vector<float> scores_f32;
        sg_matches_t matches;
        memset(&matches, 0, sizeof(matches));

        for (int w = 0; w < args.warmup; w++) {
            if (sg_fill_inputs(&npu1, feat0, images.w0, images.h0, feat1, images.w1, images.h1) != 0 ||
                sg_npu_sync_inputs(&npu1) != 0 ||
                sg_npu_run(&npu1) != 0) {
                printf("[warmup] part1 failed at iter %d\n", w);
                goto cleanup_err;
            }
            if (two_stage) {
                if (!bridge_part1_to_part2(&npu1, &npu2, feat0->n, feat1->n) ||
                    sg_npu_run(&npu2) != 0) {
                    printf("[warmup] part2 failed at iter %d\n", w);
                    goto cleanup_err;
                }
            }
        }

        std::vector<double> pre_times, p1_times, br_times, p2_times, npu_times, post_times, e2e_times;
        for (int it = 0; it < args.loop; it++) {
            auto t0 = std::chrono::steady_clock::now();
            if (sg_fill_inputs(&npu1, feat0, images.w0, images.h0, feat1, images.w1, images.h1) != 0 ||
                sg_npu_sync_inputs(&npu1) != 0) goto cleanup_err;
            auto t1 = std::chrono::steady_clock::now();
            if (sg_npu_run(&npu1) != 0) goto cleanup_err;
            auto t2 = std::chrono::steady_clock::now();

            double br_ms = 0.0, p2_ms = 0.0;
            if (two_stage) {
                if (!bridge_part1_to_part2(&npu1, &npu2, feat0->n, feat1->n)) goto cleanup_err;
                auto t2b = std::chrono::steady_clock::now();
                if (sg_npu_run(&npu2) != 0) goto cleanup_err;
                auto t2c = std::chrono::steady_clock::now();
                br_ms = elapsed_ms(t2, t2b);
                p2_ms = elapsed_ms(t2b, t2c);
            }
            auto t3 = std::chrono::steady_clock::now();

            const sg_npu_t* final_npu = two_stage ? &npu2 : &npu1;
            if (!extract_scores_float(final_npu, feat0->n, feat1->n, &scores_f32)) goto cleanup_err;
            if (sg_match_post(scores_f32.data(), feat0->n, feat1->n,
                              args.bin_score, args.sinkhorn_iters, args.threshold,
                              feat0, feat1, &matches) < 0) goto cleanup_err;
            auto t4 = std::chrono::steady_clock::now();

            pre_times.push_back(elapsed_ms(t0, t1));
            p1_times.push_back(elapsed_ms(t1, t2));
            br_times.push_back(br_ms);
            p2_times.push_back(p2_ms);
            npu_times.push_back(elapsed_ms(t1, t3));
            post_times.push_back(elapsed_ms(t3, t4));
            e2e_times.push_back(elapsed_ms(t0, t4));
        }

        double med_pre  = median_val(pre_times);
        double med_p1   = median_val(p1_times);
        double med_br   = median_val(br_times);
        double med_p2   = median_val(p2_times);
        double med_npu  = median_val(npu_times);
        double med_post = median_val(post_times);
        double med_e2e  = median_val(e2e_times);

        printf("[summary] warmup=%d loop=%d kpts=(%d,%d) matches=%d (threshold=%.2f bin_score=%.4f iters=%d)\n",
               args.warmup, args.loop, feat0->n, feat1->n, matches.count,
               args.threshold, args.bin_score, args.sinkhorn_iters);
        if (two_stage) {
            printf("[summary] median part1=%.3f ms | bridge=%.3f ms | part2=%.3f ms | total_NPU=%.3f ms (%.2f FPS)\n",
                   med_p1, med_br, med_p2, med_npu, med_npu > 0 ? 1000.0 / med_npu : 0.0);
        }
        printf("[summary] median preprocess=%.3f ms | NPU=%.3f ms (%.2f FPS) | post=%.3f ms | E2E=%.3f ms (%.2f FPS)\n",
               med_pre, med_npu, med_npu > 0 ? 1000.0 / med_npu : 0.0,
               med_post, med_e2e, med_e2e > 0 ? 1000.0 / med_e2e : 0.0);
        printf("-> bsnn model inference time : %.3f ms\n", med_npu);

        if (args.save) {
            std::string out_path(args.output);
            if (out_path.find('/') == std::string::npos) {
                if (mkdir(args.result_dir, 0755) != 0 && errno != EEXIST) {
                    printf("[save] cannot create %s: %s\n", args.result_dir, strerror(errno));
                    goto cleanup_err;
                }
                out_path = std::string(args.result_dir) + "/" + out_path;
            }
            if (sg_draw_matches(&images, feat0->n, feat1->n, &matches, args.max_draw, out_path.c_str()) != 0)
                goto cleanup_err;
            printf("[save] wrote visualization to %s\n", out_path.c_str());
        }
    }

    sg_npu_deinit(&npu2);
    sg_npu_deinit(&npu1);
    sg_images_free(&images);
    sg_feat_free(feat0);
    sg_feat_free(feat1);
    return 0;

cleanup_err:
    sg_npu_deinit(&npu2);
    sg_npu_deinit(&npu1);
    sg_images_free(&images);
    sg_feat_free(feat0);
    sg_feat_free(feat1);
    return 1;
}
