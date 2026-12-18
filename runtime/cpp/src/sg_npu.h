#ifndef SG_NPU_H
#define SG_NPU_H

#include "bsnn.h"
#include "sg_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    BSNN_CTX         ctx;
    BSNN_DATAUNIT    dtu;
    int              inp_num;
    int              out_num;
    int              task_num;
    bsnn_tensor_attr inp[SG_MAX_TENSORS];
    bsnn_tensor_attr out[SG_MAX_TENSORS];
    BSNN_MEM         in_mem[SG_MAX_TENSORS];
    BSNN_MEM         out_mem[SG_MAX_TENSORS];
} sg_npu_t;

int  sg_npu_init(sg_npu_t* npu, const char* meta_path, int core_mask);
int  sg_npu_sync_inputs(sg_npu_t* npu);
int  sg_npu_run(sg_npu_t* npu);
void sg_npu_deinit(sg_npu_t* npu);

const bsnn_tensor_attr* sg_npu_find_input(const sg_npu_t* npu, const char* name);
const bsnn_tensor_attr* sg_npu_find_output(const sg_npu_t* npu, const char* name);
BSNN_MEM sg_npu_input_mem(const sg_npu_t* npu, const char* name);
BSNN_MEM sg_npu_output_mem(const sg_npu_t* npu, const char* name);
float    sg_attr_scale(const bsnn_tensor_attr* attr, float def_scale);

#ifdef __cplusplus
}
#endif

#endif /* SG_NPU_H */
