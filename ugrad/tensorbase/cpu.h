#ifndef CPU_H
#define CPU_H
#include "tensor.h"

inline int storage_idx(Tensor* t, int logical_idx){
    int idx = t->offset;
    int q, r;

    for (int i = t->ndim - 1; i >= 0; i--){
        q = logical_idx / t->shape[i];
        r = logical_idx % t->shape[i];
        logical_idx = q;
        idx += r * t->strides[i];
    }
    return idx;
}

Storage *create_cpu_storage(int nbytes);
Storage *clone_cpu_storage(Storage *s);
void *get_item_cpu(Tensor *t, int idx);
Tensor *sum_cpu(Tensor *t, int axis);
Tensor *max_cpu(Tensor *t, int axis);
Tensor *argmax_cpu(Tensor *t, int axis);
Tensor *gt_cpu(Tensor *t, Tensor *t2);
Tensor *eq_cpu(Tensor *t, Tensor *t2);
Tensor *add_cpu(Tensor *t, Tensor *t2);
Tensor *mul_cpu(Tensor *t, Tensor *t2);
void assign_cpu(Tensor *t, Tensor *t2);
void add_at_cpu(Tensor *t, Tensor *idx, Tensor *t2);
void uniform_cpu(Tensor *t, double a, double b);
Tensor *maximum_cpu(Tensor *t, Tensor *t2);
Tensor *mul_reduce_cpu(Tensor *t, Tensor *t2, int axis);
Tensor *pow_cpu(Tensor *t, double x);
Tensor *exp_cpu(Tensor *t);
Tensor *log_cpu(Tensor *t);
Tensor *tanh_cpu(Tensor *t);
Tensor *contiguous_cpu(Tensor *t);
Tensor *arange_cpu(Tensor *t, int start, int stop, int step);

#endif