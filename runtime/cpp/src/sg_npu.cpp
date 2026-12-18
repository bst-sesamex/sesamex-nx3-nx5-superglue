#include <stdio.h>
#include <string.h>
#include "sg_npu.h"

#define SG_INFER_TIMEOUT_MS 10000

float sg_attr_scale(const bsnn_tensor_attr* attr, float def_scale)
{
    if (attr && attr->quant && attr->quant->quantized && attr->quant->channel_count > 0)
        return attr->quant->quant_infos[0].scale;
    return def_scale;
}

const bsnn_tensor_attr* sg_npu_find_input(const sg_npu_t* npu, const char* name)
{
    for (int i = 0; i < npu->inp_num; i++) {
        if ((npu->inp[i].name && strcmp(npu->inp[i].name, name) == 0) ||
            (npu->inp[i].tensor_name && strcmp(npu->inp[i].tensor_name, name) == 0))
            return &npu->inp[i];
    }
    return NULL;
}

const bsnn_tensor_attr* sg_npu_find_output(const sg_npu_t* npu, const char* name)
{
    for (int i = 0; i < npu->out_num; i++) {
        if ((npu->out[i].name && strcmp(npu->out[i].name, name) == 0) ||
            (npu->out[i].tensor_name && strcmp(npu->out[i].tensor_name, name) == 0))
            return &npu->out[i];
    }
    return NULL;
}

BSNN_MEM sg_npu_input_mem(const sg_npu_t* npu, const char* name)
{
    const bsnn_tensor_attr* a = sg_npu_find_input(npu, name);
    if (a == NULL) return NULL;
    int idx = (int)(a - npu->inp);
    if (idx < 0 || idx >= npu->inp_num) return NULL;
    return npu->in_mem[idx];
}

BSNN_MEM sg_npu_output_mem(const sg_npu_t* npu, const char* name)
{
    const bsnn_tensor_attr* a = sg_npu_find_output(npu, name);
    if (a == NULL) return NULL;
    int idx = (int)(a - npu->out);
    if (idx < 0 || idx >= npu->out_num) return NULL;
    return npu->out_mem[idx];
}

int sg_npu_init(sg_npu_t* npu, const char* meta_path, int core_mask)
{
    BSNN_RET ret;
    bsnn_sdk_version ver;

    memset(npu, 0, sizeof(sg_npu_t));
    ret = bsnn_init(&npu->ctx, meta_path, 0, 0, core_mask);
    if (ret != BSNN_SUCCESS) {
        printf("[npu] bsnn_init failed: %d\n", (int)ret);
        return -1;
    }

    bsnn_query(npu->ctx, BSNN_QUERY_SDK_VERSION, &ver, sizeof(ver));
    printf("[npu] sdk version: %s\n", ver.so_version);

    bsnn_query(npu->ctx, BSNN_QUERY_MODEL_INPUTS_NUMS,  &npu->inp_num, sizeof(int));
    bsnn_query(npu->ctx, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &npu->out_num, sizeof(int));
    npu->task_num = 1;
    bsnn_query(npu->ctx, BSNN_QUERY_TASK_COUNT, &npu->task_num, sizeof(int));
    if (npu->task_num <= 0) npu->task_num = 1;
    printf("[npu] inputs=%d outputs=%d tasks=%d\n", npu->inp_num, npu->out_num, npu->task_num);

    if (npu->inp_num > SG_MAX_TENSORS) npu->inp_num = SG_MAX_TENSORS;
    if (npu->out_num > SG_MAX_TENSORS) npu->out_num = SG_MAX_TENSORS;

    bsnn_query(npu->ctx, BSNN_QUERY_MODEL_INPUTS_ATTR,  npu->inp,
               sizeof(bsnn_tensor_attr) * SG_MAX_TENSORS);
    bsnn_query(npu->ctx, BSNN_QUERY_MODEL_OUTPUTS_ATTR, npu->out,
               sizeof(bsnn_tensor_attr) * SG_MAX_TENSORS);

    for (int i = 0; i < npu->inp_num; i++) {
        npu->in_mem[i] = bsnn_mem_create(npu->ctx, npu->inp[i].size);
        if (npu->in_mem[i] == NULL || npu->in_mem[i]->va == NULL ||
            bsnn_set_input_mem(npu->ctx, npu->inp[i].id, 0, npu->in_mem[i]) != BSNN_SUCCESS) {
            printf("[npu] set input mem %d failed\n", i);
            sg_npu_deinit(npu);
            return -1;
        }
        printf("[npu] in  [%d] %-10s size=%zu dtype=%d dorder=%d dims=[%u %u %u %u] pitch=[%u %u %u %u] scale=%.8g\n",
               i,
               npu->inp[i].tensor_name ? npu->inp[i].tensor_name : (npu->inp[i].name ? npu->inp[i].name : "?"),
               npu->inp[i].size,
               (int)npu->inp[i].dtype, (int)npu->inp[i].dorder,
               npu->inp[i].dims[0], npu->inp[i].dims[1], npu->inp[i].dims[2], npu->inp[i].dims[3],
               npu->inp[i].pitches[0], npu->inp[i].pitches[1], npu->inp[i].pitches[2], npu->inp[i].pitches[3],
               sg_attr_scale(&npu->inp[i], 1.0f));
    }

    for (int i = 0; i < npu->out_num; i++) {
        npu->out_mem[i] = bsnn_mem_create(npu->ctx, npu->out[i].size);
        if (npu->out_mem[i] == NULL || npu->out_mem[i]->va == NULL ||
            bsnn_set_output_mem(npu->ctx, npu->out[i].id, 0, npu->out_mem[i]) != BSNN_SUCCESS) {
            printf("[npu] set output mem %d failed\n", i);
            sg_npu_deinit(npu);
            return -1;
        }
        printf("[npu] out [%d] %-10s size=%zu dtype=%d dorder=%d dims=[%u %u %u %u] pitch=[%u %u %u %u] scale=%.8g\n",
               i,
               npu->out[i].tensor_name ? npu->out[i].tensor_name : (npu->out[i].name ? npu->out[i].name : "?"),
               npu->out[i].size,
               (int)npu->out[i].dtype, (int)npu->out[i].dorder,
               npu->out[i].dims[0], npu->out[i].dims[1], npu->out[i].dims[2], npu->out[i].dims[3],
               npu->out[i].pitches[0], npu->out[i].pitches[1], npu->out[i].pitches[2], npu->out[i].pitches[3],
               sg_attr_scale(&npu->out[i], 1.0f));
    }

    npu->dtu = bsnn_get_dataunit(npu->ctx);
    if (npu->dtu == NULL) {
        printf("[npu] bsnn_get_dataunit failed\n");
        sg_npu_deinit(npu);
        return -1;
    }
    return 0;
}

int sg_npu_sync_inputs(sg_npu_t* npu)
{
    for (int i = 0; i < npu->inp_num; i++) {
        BSNN_RET ret = bsnn_mem_sync(npu->ctx, npu->in_mem[i], BSNN_MEM_SYNC_TO_DEVICE);
        if (ret != BSNN_SUCCESS) {
            printf("[npu] sync input mem %d failed: %d\n", i, (int)ret);
            return -1;
        }
    }
    return 0;
}

int sg_npu_run(sg_npu_t* npu)
{
    bsnn_infer infer;
    memset(&infer, 0, sizeof(infer));
    infer.non_block  = 0;
    infer.timeout_ms = SG_INFER_TIMEOUT_MS;
    infer.dataunit   = npu->dtu;

    for (int i = 0; i < npu->task_num; i++) {
        infer.task_id = i;
        BSNN_RET ret = bsnn_run(npu->ctx, &infer);
        if (ret != BSNN_SUCCESS) {
            printf("[npu] bsnn_run task %d failed: %d\n", i, (int)ret);
            return -1;
        }
        ret = bsnn_wait(npu->ctx, &infer);
        if (ret != BSNN_SUCCESS) {
            printf("[npu] bsnn_wait task %d failed: %d\n", i, (int)ret);
            return -1;
        }
    }

    for (int i = 0; i < npu->out_num; i++) {
        BSNN_RET ret = bsnn_mem_sync(npu->ctx, npu->out_mem[i], BSNN_MEM_SYNC_FROM_DEVICE);
        if (ret != BSNN_SUCCESS) {
            printf("[npu] sync output mem %d failed: %d\n", i, (int)ret);
            return -1;
        }
    }
    return 0;
}

void sg_npu_deinit(sg_npu_t* npu)
{
    if (npu->ctx == NULL) return;
    if (npu->dtu != NULL) {
        bsnn_put_dataunit(npu->ctx, npu->dtu);
        npu->dtu = NULL;
    }
    for (int i = 0; i < npu->inp_num; i++) {
        if (npu->in_mem[i] != NULL) {
            bsnn_mem_destroy(npu->ctx, npu->in_mem[i]);
            npu->in_mem[i] = NULL;
        }
    }
    for (int i = 0; i < npu->out_num; i++) {
        if (npu->out_mem[i] != NULL) {
            bsnn_mem_destroy(npu->ctx, npu->out_mem[i]);
            npu->out_mem[i] = NULL;
        }
    }
    bsnn_deinit(npu->ctx);
    npu->ctx = NULL;
}
