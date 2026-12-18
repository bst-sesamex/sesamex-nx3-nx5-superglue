#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sg_feature.h"

#define SG_FEAT_MAGIC "SGF1"

int sg_feat_load(const char* path, sg_feat_t** out)
{
    FILE* fp;
    char magic[4];
    int header[3];
    int n, dim;
    sg_feat_t* f;

    *out = NULL;
    fp = fopen(path, "rb");
    if (fp == NULL) {
        printf("[feat] cannot open %s\n", path);
        return -1;
    }
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, SG_FEAT_MAGIC, 4) != 0 ||
        fread(header, 4, 3, fp) != 3) {
        printf("[feat] bad SGF1 header in %s\n", path);
        fclose(fp);
        return -1;
    }
    n = header[0];
    dim = header[1];
    if (n <= 0 || n > SG_MAX_KPTS || dim != SG_DESC_DIM) {
        printf("[feat] unsupported n=%d dim=%d in %s (expect 1..%d, dim=%d)\n",
               n, dim, path, SG_MAX_KPTS, SG_DESC_DIM);
        fclose(fp);
        return -1;
    }

    f = (sg_feat_t*)calloc(1, sizeof(sg_feat_t));
    if (f == NULL) {
        fclose(fp);
        return -1;
    }
    f->n = n;

    if (fread(f->kpts,   4, (size_t)(n * 2), fp)   != (size_t)(n * 2) ||
        fread(f->scores, 4, (size_t)n, fp)         != (size_t)n ||
        fread(f->desc,   4, (size_t)(n * dim), fp) != (size_t)(n * dim)) {
        printf("[feat] truncated payload in %s\n", path);
        free(f);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *out = f;
    return 0;
}

void sg_feat_free(sg_feat_t* f)
{
    if (f) free(f);
}

static inline int16_t quant_i16(float v, float scale)
{
    float q = floorf(v / scale + 0.5f);
    if (q >  32767.0f) q =  32767.0f;
    if (q < -32768.0f) q = -32768.0f;
    return (int16_t)q;
}

static inline int8_t quant_i8(float v, float scale)
{
    float q = floorf(v / scale + 0.5f);
    if (q >  127.0f) q =  127.0f;
    if (q < -128.0f) q = -128.0f;
    return (int8_t)q;
}

/* Write a single float value at logical (c, h=0, w) respecting dorder & dtype. */
static inline void write_tensor_elem(void* base, const bsnn_tensor_attr* attr,
                                     float scale, int c, int w, float val)
{
    size_t idx;
    if (attr->dorder == BSNN_TENSOR_NHWC) {
        /* DWH: dims=[D, W, H, N], pitches[0]=D_stride, pitches[1]=W_stride */
        size_t p0 = attr->pitches[0] > 0 ? (size_t)attr->pitches[0] : (size_t)attr->dims[0];
        idx = (size_t)w * p0 + (size_t)c;
    } else {
        /* WHD (NCHW): dims=[W, H, D, N], pitches[0]=W_stride, pitches[1]=H_stride */
        size_t p0 = attr->pitches[0] > 0 ? (size_t)attr->pitches[0] : (size_t)attr->dims[0];
        size_t p1 = attr->pitches[1] > 0 ? (size_t)attr->pitches[1] : 1u;
        idx = (size_t)c * (p0 * p1) + (size_t)w;
    }

    if (attr->dtype == BSNN_TENSOR_INT16) {
        ((int16_t*)base)[idx] = quant_i16(val, scale);
    } else if (attr->dtype == BSNN_TENSOR_INT8) {
        ((int8_t*)base)[idx] = quant_i8(val, scale);
    } else if (attr->dtype == BSNN_TENSOR_FP32) {
        ((float*)base)[idx] = val;
    } else {
        ((int8_t*)base)[idx] = quant_i8(val, scale);
    }
}

static int fill_one_image(sg_npu_t* npu, int img_id,
                          const sg_feat_t* f, int w, int h)
{
    char name[32];
    const bsnn_tensor_attr* attr;
    BSNN_MEM mem;
    float scale;
    int n = f ? f->n : 0;
    if (n > SG_MAX_KPTS) n = SG_MAX_KPTS;

    const float cx = (float)w * 0.5f;
    const float cy = (float)h * 0.5f;
    const float norm_scale = (float)(w > h ? w : h) * 0.7f;

    /* 1. kpts{0,1}: normalized [1, 2, 1, K] */
    snprintf(name, sizeof(name), "kpts%d", img_id);
    attr = sg_npu_find_input(npu, name);
    mem  = sg_npu_input_mem(npu, name);
    if (!attr || !mem) { printf("[feat] missing input %s\n", name); return -1; }
    scale = sg_attr_scale(attr, 1.0f / 32768.0f);
    memset(mem->va, 0, attr->size);
    for (int i = 0; i < n; i++) {
        float xn = (f->kpts[i * 2 + 0] - cx) / norm_scale;
        float yn = (f->kpts[i * 2 + 1] - cy) / norm_scale;
        write_tensor_elem(mem->va, attr, scale, 0, i, xn);
        write_tensor_elem(mem->va, attr, scale, 1, i, yn);
    }

    /* 2. scores{0,1}: [1, 1, 1, K] */
    snprintf(name, sizeof(name), "scores%d", img_id);
    attr = sg_npu_find_input(npu, name);
    mem  = sg_npu_input_mem(npu, name);
    if (!attr || !mem) { printf("[feat] missing input %s\n", name); return -1; }
    scale = sg_attr_scale(attr, 1.0f / 32768.0f);
    memset(mem->va, 0, attr->size);
    for (int i = 0; i < n; i++) {
        write_tensor_elem(mem->va, attr, scale, 0, i, f->scores[i]);
    }

    /* 3. desc{0,1}: [1, 256, 1, K] */
    snprintf(name, sizeof(name), "desc%d", img_id);
    attr = sg_npu_find_input(npu, name);
    mem  = sg_npu_input_mem(npu, name);
    if (!attr || !mem) { printf("[feat] missing input %s\n", name); return -1; }
    scale = sg_attr_scale(attr, 1.0f / 256.0f);
    memset(mem->va, 0, attr->size);
    if (attr->dorder == BSNN_TENSOR_NHWC && attr->dtype == BSNN_TENSOR_INT8) {
        size_t p0 = attr->pitches[0] > 0 ? (size_t)attr->pitches[0] : (size_t)SG_DESC_DIM;
        int8_t* dst = (int8_t*)mem->va;
        for (int i = 0; i < n; i++) {
            const float* src_row = f->desc + (size_t)i * SG_DESC_DIM;
            int8_t* dst_row = dst + (size_t)i * p0;
            for (int c = 0; c < SG_DESC_DIM; c++) {
                dst_row[c] = quant_i8(src_row[c], scale);
            }
        }
    } else {
        for (int i = 0; i < n; i++) {
            const float* src_row = f->desc + (size_t)i * SG_DESC_DIM;
            for (int c = 0; c < SG_DESC_DIM; c++) {
                write_tensor_elem(mem->va, attr, scale, c, i, src_row[c]);
            }
        }
    }

    /* 4. mask{0,1}: [1, 1, 1, K], 0.0 for valid [0..n-1], -32.0 for padded [n..K-1] */
    snprintf(name, sizeof(name), "mask%d", img_id);
    attr = sg_npu_find_input(npu, name);
    mem  = sg_npu_input_mem(npu, name);
    if (!attr || !mem) { printf("[feat] missing input %s\n", name); return -1; }
    scale = sg_attr_scale(attr, 1.0f / 1024.0f);
    memset(mem->va, 0, attr->size);
    for (int i = n; i < SG_MAX_KPTS; i++) {
        write_tensor_elem(mem->va, attr, scale, 0, i, SG_MASK_NEG_BIAS);
    }

    return 0;
}

int sg_fill_inputs(sg_npu_t* npu,
                   const sg_feat_t* f0, int w0, int h0,
                   const sg_feat_t* f1, int w1, int h1)
{
    if (fill_one_image(npu, 0, f0, w0, h0) != 0) return -1;
    if (fill_one_image(npu, 1, f1, w1, h1) != 0) return -1;
    return 0;
}
