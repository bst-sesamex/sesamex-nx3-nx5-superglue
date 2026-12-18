#ifndef SG_FEATURE_H
#define SG_FEATURE_H

#include "sg_types.h"
#include "sg_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

int  sg_feat_load(const char* path, sg_feat_t** out);
void sg_feat_free(sg_feat_t* f);

int  sg_fill_inputs(sg_npu_t* npu,
                    const sg_feat_t* f0, int w0, int h0,
                    const sg_feat_t* f1, int w1, int h1);

#ifdef __cplusplus
}
#endif

#endif /* SG_FEATURE_H */
