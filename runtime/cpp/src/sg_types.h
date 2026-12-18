#ifndef SG_TYPES_H
#define SG_TYPES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SG_MAX_KPTS     512
#define SG_DESC_DIM     256
#define SG_MAX_TENSORS  16
#define SG_MASK_NEG_BIAS (-32.0f)

/* Default SuperGlue learned dustbin scores */
#define SG_BIN_SCORE_OUTDOOR 4.41237974f
#define SG_BIN_SCORE_INDOOR  2.34571481f

/* Feature set loaded from an SGF1 file. */
typedef struct {
    int   n;                                   /* Number of valid keypoints. */
    float kpts[SG_MAX_KPTS * 2];               /* Interleaved x,y pixel coords in prepared image. */
    float scores[SG_MAX_KPTS];                 /* SuperPoint keypoint detection confidence. */
    float desc[SG_MAX_KPTS * SG_DESC_DIM];     /* L2-normalized descriptors [n, 256]. */
} sg_feat_t;

/* Matched keypoint pairs and confidence scores. */
typedef struct {
    int   count;
    int   idx0[SG_MAX_KPTS];
    int   idx1[SG_MAX_KPTS];
    float score[SG_MAX_KPTS];
    float pts0[SG_MAX_KPTS * 2];
    float pts1[SG_MAX_KPTS * 2];
} sg_matches_t;

#ifdef __cplusplus
}
#endif

#endif /* SG_TYPES_H */
