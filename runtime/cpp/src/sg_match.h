#ifndef SG_MATCH_H
#define SG_MATCH_H

#include "sg_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Run SuperGlue log-space Sinkhorn Optimal Transport + mutual-best-match + thresholding.
 * scores: row-major float[n0 * n1] pre-Sinkhorn similarity scores (valid slice only).
 */
int sg_match_post(const float* scores, int n0, int n1,
                  float bin_score, int sinkhorn_iters, float thresh,
                  const sg_feat_t* feat0, const sg_feat_t* feat1,
                  sg_matches_t* out);

#ifdef __cplusplus
}
#endif

#endif /* SG_MATCH_H */
