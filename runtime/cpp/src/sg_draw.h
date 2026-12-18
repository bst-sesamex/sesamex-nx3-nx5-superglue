#ifndef SG_DRAW_H
#define SG_DRAW_H

#include "sg_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void* impl;
    int w0;
    int h0;
    int w1;
    int h1;
} sg_images_t;

int  sg_images_load(const char* img0_path, const char* img1_path, sg_images_t* images);
void sg_images_free(sg_images_t* images);
int  sg_draw_matches(const sg_images_t* images,
                     int n_kpts0, int n_kpts1,
                     const sg_matches_t* m, int max_draw,
                     const char* out_path);

#ifdef __cplusplus
}
#endif

#endif /* SG_DRAW_H */
