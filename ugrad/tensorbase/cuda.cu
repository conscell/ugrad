#include "cuda.h"
#include "dispatch.h"
#include <curand_kernel.h>


void inline checkCudaError() {
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        exit(-1);
    }
}

Tensor *to_cuda(Tensor *t, int device) {
    Storage *storage = create_storage(t->storage->nbytes, device);
    Tensor *res = create_tensor(storage, t->shape, t->strides, t->ndim, t->offset, t->dtype);

    cudaMemcpy(res->storage->data, t->storage->data, res->storage->nbytes, cudaMemcpyHostToDevice);
    checkCudaError();

    return res;
}

Tensor *to_cpu(Tensor *t) {
    Storage *storage = create_storage(t->storage->nbytes, CPU_DEVICE);
    Tensor *res = create_tensor(storage, t->shape, t->strides, t->ndim, t->offset, t->dtype);

    cudaMemcpy(res->storage->data, t->storage->data, res->storage->nbytes, cudaMemcpyDeviceToHost);
    checkCudaError();

    return res;
}

void cuda_free(void *ptr){
    cudaFree(ptr);
    checkCudaError();
}

Storage *create_cuda_storage(int nbytes, int device){
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    if (device >= deviceCount) {
        fprintf(stderr, "Failed to create storage on device %d; only %d devices are available\n", device, deviceCount);
        exit(1);
    }
    cudaSetDevice(device); 

    Storage *storage = (Storage *) malloc(sizeof(Storage));
    if (storage == NULL) {
        perror("malloc");
        exit(1);
    }
    storage->nbytes = nbytes;
    storage->nshares = -1;
    storage->device = device;
    
    cudaMalloc((void **)&storage->data, storage->nbytes);
    checkCudaError();

    return storage;
}

Storage *clone_cuda_storage(Storage *s){
    Storage *storage = create_cuda_storage(s->nbytes, s->device);
    cudaMemcpy(storage->data, s->data, storage->nbytes, cudaMemcpyDeviceToDevice);
    checkCudaError();
    
    return storage;
}

__host__ TensorParams *copy_tensor_params(Tensor *t){
    size_t shape_offset = sizeof(TensorParams);
    size_t strides_offset = shape_offset + t->ndim * sizeof(int);
    size_t total_size = strides_offset + t->ndim * sizeof(int);

    TensorParams *tp = (TensorParams *) malloc(total_size);
    if (tp == NULL) {
        perror("malloc");
        exit(1);
    }

    tp->ndim = t->ndim;
    tp->offset = t->offset;
    tp->numel = t->numel;

    auto *tp_base = (unsigned char *) tp;

    memcpy(tp_base + shape_offset, t->shape, t->ndim * sizeof(int));
    memcpy(tp_base + strides_offset, t->strides, t->ndim * sizeof(int));

    TensorParams *tpcuda;
    cudaMalloc((void **)&tpcuda, total_size);

    auto *tpcuda_base = (unsigned char *) tpcuda;
    tp->shape = (int *)(tpcuda_base + shape_offset);
    tp->strides = (int *)(tpcuda_base + strides_offset);

    cudaMemcpy(tpcuda, tp, total_size, cudaMemcpyHostToDevice);
    free(tp);
    checkCudaError();

    return tpcuda;

}

__device__ __forceinline__ int cu_storage_idx(TensorParams *t, int logical_idx){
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

void *get_item_cuda(Tensor *t, int idx){
    void *data = NULL;
    switch(t->dtype) {
        case DOUBLE_DTYPE: {
            data = malloc(sizeof(double));
            if (data == NULL) {
                perror("malloc");
                exit(1);
            }
            cudaMemcpy(data, (void *) ((double *) t->storage->data + idx), sizeof(double), cudaMemcpyDeviceToHost);
            break;
        }
        case LONG_DTYPE: {
            data = malloc(sizeof(long));
            if (data == NULL) {
                perror("malloc");
                exit(1);
            }
            cudaMemcpy(data, (void *) ((long *) t->storage->data + idx), sizeof(long), cudaMemcpyDeviceToHost);
            break;
        }

    }
    return data;
}


__global__ void sum_kernel_cuda(auto *tptr, auto *resptr, int axis, TensorParams *t, TensorParams *res){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < res->numel) {
        int logical_idx = i;
        int idx = t->offset;
        int q, r;

        for (int k = t->ndim - 1; k >= 0; k--){
            q = logical_idx / res->shape[k];
            r = logical_idx % res->shape[k];
            logical_idx = q;
            idx += r * t->strides[k];
        }

        using restype = std::remove_pointer_t<decltype(resptr)>;
        restype acc = 0;

        const int n = t->shape[axis];
        const int s = t->strides[axis];

        for (int j = 0; j < n; j++) {
            acc += tptr[idx];
            idx += s;
        }

        resptr[i] = acc;
    }
}

void launch_sum_kernel_cuda(auto *tptr, auto *resptr, int axis, Tensor *t, Tensor *res) {
    TensorParams *tp = copy_tensor_params(t), *resp = copy_tensor_params(res);
    int number_of_blocks = (res->numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    sum_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, axis, tp, resp);

    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(resp);
    checkCudaError();
}

Tensor *sum_cuda(Tensor *t, int axis){
    return dispatch(t,
        [](auto... args){return dispatch_unary_reduce_op(args...);},
        [](auto... args){launch_sum_kernel_cuda(args...);},
        axis
    );
}


__global__ void max_kernel_cuda(double *tptr, double *resptr, int axis, TensorParams *t, TensorParams *res){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < res->numel) {
        int logical_idx = i;
        int idx = t->offset;
        int q, r;

        for (int k = t->ndim - 1; k >= 0; k--){
            q = logical_idx / res->shape[k];
            r = logical_idx % res->shape[k];
            logical_idx = q;
            idx += r * t->strides[k];
        }

        double maximum = -INFINITY;

        const int n = t->shape[axis];
        const int s = t->strides[axis];

        for (int j = 0; j < n; j++) {
            if(tptr[idx] > maximum)
                maximum = tptr[idx];
            idx += s;
        }

        resptr[i] = maximum;
    }
}

__global__ void max_kernel_cuda(long *tptr, long *resptr, int axis, TensorParams *t, TensorParams *res){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < res->numel) {
        int logical_idx = i;
        int idx = t->offset;
        int q, r;

        for (int k = t->ndim - 1; k >= 0; k--){
            q = logical_idx / res->shape[k];
            r = logical_idx % res->shape[k];
            logical_idx = q;
            idx += r * t->strides[k];
        }

        long maximum = -__LONG_MAX__-1;

        const int n = t->shape[axis];
        const int s = t->strides[axis];

        for (int j = 0; j < n; j++) {
            if(tptr[idx] > maximum)
                maximum = tptr[idx];
            idx += s;
        }

        resptr[i] = maximum;
    }
}

void launch_max_kernel_cuda(auto *tptr, auto *resptr, int axis, Tensor *t, Tensor *res) {
    TensorParams *tp = copy_tensor_params(t), *resp = copy_tensor_params(res);
    int number_of_blocks = (res->numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    max_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, axis, tp, resp);

    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(resp);
    checkCudaError();
}

Tensor *max_cuda(Tensor *t, int axis){
    return dispatch(t,
        [](auto... args){return dispatch_unary_reduce_op(args...);},
        [](auto... args){launch_max_kernel_cuda(args...);},
        axis
    );
}


__global__ void argmax_kernel_cuda(double *tptr, long *resptr, int axis, TensorParams *t, TensorParams *res){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < res->numel) {
        int logical_idx = i;
        int idx = t->offset;
        int q, r;

        for (int k = t->ndim - 1; k >= 0; k--){
            q = logical_idx / res->shape[k];
            r = logical_idx % res->shape[k];
            logical_idx = q;
            idx += r * t->strides[k];
        }

        double maximum = -INFINITY;
        long argmax = 0;

        const int n = t->shape[axis];
        const int s = t->strides[axis];

        for (int j = 0; j < n; j++) {
            if(tptr[idx] > maximum){
                maximum = tptr[idx];
                argmax = j;
            }
            idx += s;
        }

        resptr[i] = argmax;
    }
}

__global__ void argmax_kernel_cuda(long *tptr, long *resptr, int axis, TensorParams *t, TensorParams *res){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < res->numel) {
        int logical_idx = i;
        int idx = t->offset;
        int q, r;

        for (int k = t->ndim - 1; k >= 0; k--){
            q = logical_idx / res->shape[k];
            r = logical_idx % res->shape[k];
            logical_idx = q;
            idx += r * t->strides[k];
        }

        long maximum = -__LONG_MAX__-1;;
        long argmax = 0;

        const int n = t->shape[axis];
        const int s = t->strides[axis];

        for (int j = 0; j < n; j++) {
            if(tptr[idx] > maximum){
                maximum = tptr[idx];
                argmax = j;
            }
            idx += s;
        }

        resptr[i] = argmax;
    }
}

void launch_argmax_kernel_cuda(auto *tptr, long *resptr, int axis, Tensor *t, Tensor *res){
    TensorParams *tp = copy_tensor_params(t), *resp = copy_tensor_params(res);
    int number_of_blocks = (res->numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    argmax_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, axis, tp, resp);

    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(resp);
    checkCudaError();
}

Tensor *argmax_cuda(Tensor *t, int axis){
    return dispatch(t,
        [](auto... args){return dispatch_unary_reduce_op_l(args...);},
        [](auto... args){launch_argmax_kernel_cuda(args...);},
        axis
    );
}


__global__ void gt_kernel_cuda(auto *tptr, auto *t2ptr, long *resptr, TensorParams *t, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = tptr[cu_storage_idx(t, i)] > t2ptr[cu_storage_idx(t2, i)] ? 1 : 0;
    }
}

void launch_gt_kernel_cuda(auto *tptr, auto *t2ptr, long *resptr, Tensor *t, Tensor *t2, int numel) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    gt_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, t2ptr, resptr, tp, tp2, numel);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    checkCudaError();
}

Tensor *gt_cuda(Tensor *t, Tensor *t2) {
    return dispatch(t, t2,
        [](auto... args){return dispatch_binary_op_l(args...);},
        [](auto... args){launch_gt_kernel_cuda(args...);}
    );
}


__global__ void eq_kernel_cuda(auto *tptr, auto *t2ptr, long *resptr, TensorParams *t, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = tptr[cu_storage_idx(t, i)] == t2ptr[cu_storage_idx(t2, i)] ? 1 : 0;
    }
}

void launch_eq_kernel_cuda(auto *tptr, auto *t2ptr, long *resptr, Tensor *t, Tensor *t2, int numel) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    eq_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, t2ptr, resptr, tp, tp2, numel);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    checkCudaError();
}

Tensor *eq_cuda(Tensor *t, Tensor *t2) {
    return dispatch(t, t2,
        [](auto... args){return dispatch_binary_op_l(args...);},
        [](auto... args){launch_eq_kernel_cuda(args...);}
    );
}


__global__ void add_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, TensorParams *t, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = tptr[cu_storage_idx(t, i)] + t2ptr[cu_storage_idx(t2, i)];
    }
}

void launch_add_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, Tensor *t, Tensor *t2, int numel) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    add_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, t2ptr, resptr, tp, tp2, numel);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    checkCudaError();
}

Tensor *add_cuda(Tensor *t, Tensor *t2) {
    return dispatch(t, t2,
        [](auto... args){return dispatch_binary_op(args...);},
        [](auto... args){launch_add_kernel_cuda(args...);}
    );
}


__global__ void mul_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, TensorParams *t, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = tptr[cu_storage_idx(t, i)] * t2ptr[cu_storage_idx(t2, i)];
    }
}

void launch_mul_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, Tensor *t, Tensor *t2, int numel) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    mul_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, t2ptr, resptr, tp, tp2, numel);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    checkCudaError();
}

Tensor *mul_cuda(Tensor *t, Tensor *t2) {
    return dispatch(t, t2,
        [](auto... args){return dispatch_binary_op(args...);},
        [](auto... args){launch_mul_kernel_cuda(args...);}
    );
}


__global__ void assign_kernel_cuda(auto *tptr, auto *t2ptr, TensorParams *t, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        tptr[cu_storage_idx(t, i)] = t2ptr[cu_storage_idx(t2, i)];
    }
}

void launch_assign_kernel_cuda(auto *tptr, auto *t2ptr, Tensor *t, Tensor *t2, int numel) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    assign_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, t2ptr, tp, tp2, numel);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    checkCudaError();
}

void assign_cuda(Tensor *t, Tensor *t2) {
    dispatch(t, t2,
        [](auto... args){return dispatch_binary_inplace_op(args...);},
        [](auto... args){launch_assign_kernel_cuda(args...);}
    );
}


__global__ void add_at_kernel_cuda(long *tptr, long *idxptr, auto *t2ptr, TensorParams *t, TensorParams *idx, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
    #if __LONG_MAX__ == 0x7fffffffffffffffL
        atomicAdd((unsigned long long *) &tptr[cu_storage_idx(t, idxptr[cu_storage_idx(idx, i)])], (unsigned long long) (long) t2ptr[cu_storage_idx(t2, i)]);
    #elif __LONG_MAX__ == 0x7fffffffL
        atomicAdd((unsigned int *) &tptr[cu_storage_idx(t, idxptr[cu_storage_idx(idx, i)])], (unsigned int) (int) t2ptr[cu_storage_idx(t2, i)]);
    #endif
    }
}

__global__ void add_at_kernel_cuda(double *tptr, auto *idxptr, auto *t2ptr, TensorParams *t, TensorParams *idx, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        atomicAdd(&tptr[cu_storage_idx(t, idxptr[cu_storage_idx(idx, i)])], (double) t2ptr[cu_storage_idx(t2, i)]);
    }
}

void launch_add_at_kernel_cuda(auto *tptr, auto *t2ptr, Tensor *t, Tensor *t2, int numel, Tensor *idx) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2), *idxp = copy_tensor_params(idx);
    auto *idxptr = (long *) idx->storage->data;
    auto numel_idx = idx->numel;
    int number_of_blocks = (numel_idx + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    add_at_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, idxptr, t2ptr, tp, idxp, tp2, numel_idx);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    cudaFree(idxp);
    checkCudaError();
}

void add_at_cuda(Tensor *t, Tensor *idx, Tensor *t2){
    dispatch(t, t2,
        [](auto... args){return dispatch_binary_inplace_op(args...);}, 
        [](auto... args){launch_add_at_kernel_cuda(args...);},
        idx
    );
}


__global__ void uniform_kernel_cuda(auto *tptr, TensorParams *t, int numel, double a, double b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        curandState state;
        curand_init(clock64(), i, 0, &state);
        tptr[i] = a + (b - a) * ((double) curand(&state) / ((double) UINT_MAX + 1.0));
    }
}

void launch_uniform_kernel_cuda(auto *tptr, Tensor *t, int numel, double a, double b) {
    TensorParams *tp = copy_tensor_params(t);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    uniform_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, tp, numel, a, b);

    cudaDeviceSynchronize();
    cudaFree(tp);
    checkCudaError();
}

void uniform_cuda(Tensor *t, double a, double b){
    dispatch(t,
        [](auto... args){return dispatch_unary_inplace_op(args...);}, 
        [](auto... args){launch_uniform_kernel_cuda(args...);},
        a, b
    );
}


__global__ void maximum_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, TensorParams *t, TensorParams *t2, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        auto v1 = tptr[cu_storage_idx(t, i)];
        auto v2 = t2ptr[cu_storage_idx(t2, i)];
        resptr[i] = v1 > v2 ? v1 : v2;
    }
}

void launch_maximum_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, Tensor *t, Tensor *t2, int numel) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    maximum_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, t2ptr, resptr, tp, tp2, numel);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    checkCudaError();
}

Tensor *maximum_cuda(Tensor *t, Tensor *t2) {
    return dispatch(t, t2,
        [](auto... args){return dispatch_binary_op(args...);},
        [](auto... args){launch_maximum_kernel_cuda(args...);}
    );
}


__global__ void mul_reduce_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, int axis, TensorParams *t, TensorParams *t2, TensorParams *res){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < res->numel) {
        int logical_idx = i;
        int idx = t->offset;
        int idx2 = t2->offset;
        int q, r;

        for (int k = t->ndim - 1; k >= 0; k--){
            q = logical_idx / res->shape[k];
            r = logical_idx % res->shape[k];
            logical_idx = q;
            idx += r * t->strides[k];
            idx2 += r * t2->strides[k];
        }

        using restype = std::remove_pointer_t<decltype(resptr)>;
        restype acc = 0;

        const int n = t->shape[axis];
        const int s = t->strides[axis];
        const int s2 = t2->strides[axis];

        for (int j = 0; j < n; j++) {
            acc += tptr[idx] * t2ptr[idx2];
            idx += s;
            idx2 += s2;
        }

        resptr[i] = acc;
    }
}

void launch_mul_reduce_kernel_cuda(auto *tptr, auto *t2ptr, auto *resptr, int axis, Tensor *t, Tensor *t2, Tensor *res) {
    TensorParams *tp = copy_tensor_params(t), *tp2 = copy_tensor_params(t2), *resp = copy_tensor_params(res);
    int number_of_blocks = (res->numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    mul_reduce_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, t2ptr, resptr, axis, tp, tp2, resp);
    
    cudaDeviceSynchronize();
    cudaFree(tp);
    cudaFree(tp2);
    cudaFree(resp);
    checkCudaError();
}

Tensor *mul_reduce_cuda(Tensor *t, Tensor *t2, int axis) {
    return dispatch(t, t2,
        [](auto... args){return dispatch_binary_reduce_op(args...);},
        [](auto... args){launch_mul_reduce_kernel_cuda(args...);},
        axis
    );
}


__global__ void pow_kernel_cuda(auto *tptr, double *resptr, TensorParams *t, int numel, double x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = pow((double)tptr[cu_storage_idx(t, i)], x);
    }
}

void launch_pow_kernel_cuda(auto *tptr, double *resptr, Tensor *t, int numel, double x) {
    TensorParams *tp = copy_tensor_params(t);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    pow_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, tp, numel, x);

    cudaDeviceSynchronize();
    cudaFree(tp);
    checkCudaError();
}

Tensor *pow_cuda(Tensor *t, double x) {
    return dispatch(t,
        [](auto... args){return dispatch_unary_op_d(args...);}, 
        [](auto... args){launch_pow_kernel_cuda(args...);},
        x
    );
}


__global__ void exp_kernel_cuda(auto *tptr, double *resptr, TensorParams *t, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = exp((double)tptr[cu_storage_idx(t, i)]);
    }
}

void launch_exp_kernel_cuda(auto *tptr, double *resptr, Tensor *t, int numel) {
    TensorParams *tp = copy_tensor_params(t);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    exp_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, tp, numel);

    cudaDeviceSynchronize();
    cudaFree(tp);
    checkCudaError();
}

Tensor *exp_cuda(Tensor *t) {
    return dispatch(t,
        [](auto... args){return dispatch_unary_op_d(args...);}, 
        [](auto... args){launch_exp_kernel_cuda(args...);}
    );
}


__global__ void log_kernel_cuda(auto *tptr, double *resptr, TensorParams *t, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = log((double)tptr[cu_storage_idx(t, i)]);
    }
}

void launch_log_kernel_cuda(auto *tptr, double *resptr, Tensor *t, int numel) {
    TensorParams *tp = copy_tensor_params(t);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    log_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, tp, numel);

    cudaDeviceSynchronize();
    cudaFree(tp);
    checkCudaError();
}

Tensor *log_cuda(Tensor *t) {
    return dispatch(t,
        [](auto... args){return dispatch_unary_op_d(args...);}, 
        [](auto... args){launch_log_kernel_cuda(args...);}
    );
}


__global__ void tanh_kernel_cuda(auto *tptr, double *resptr, TensorParams *t, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = tanh((double)tptr[cu_storage_idx(t, i)]);
    }
}

void launch_tanh_kernel_cuda(auto *tptr, double *resptr, Tensor *t, int numel) {
    TensorParams *tp = copy_tensor_params(t);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    tanh_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, tp, numel);

    cudaDeviceSynchronize();
    cudaFree(tp);
    checkCudaError();
}

Tensor *tanh_cuda(Tensor *t) {
    return dispatch(t,
        [](auto... args){return dispatch_unary_op_d(args...);}, 
        [](auto... args){launch_tanh_kernel_cuda(args...);}
    );
}


__global__ void contiguous_kernel_cuda(auto *tptr, auto *resptr, TensorParams *t, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        resptr[i] = tptr[cu_storage_idx(t, i)];
    }
}

void launch_contiguous_kernel_cuda(auto *tptr, auto *resptr, Tensor *t, int numel) {
    TensorParams *tp = copy_tensor_params(t);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    contiguous_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, resptr, tp, numel);

    cudaDeviceSynchronize();
    cudaFree(tp);
    checkCudaError();
}

Tensor *contiguous_cuda(Tensor *t) {
    return dispatch(t,
        [](auto... args){return dispatch_unary_op(args...);}, 
        [](auto... args){launch_contiguous_kernel_cuda(args...);}
    );
}


__global__ void arange_kernel_cuda(auto *tptr, TensorParams *t, int numel, int start, int stop, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        tptr[i] = start + i * step;
    }
}

void launch_arange_kernel_cuda(auto *tptr, Tensor *t, int numel, int start, int stop, int step) {
    TensorParams *tp = copy_tensor_params(t);
    int number_of_blocks = (numel + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    if (number_of_blocks > 0){
        arange_kernel_cuda<<<number_of_blocks, THREADS_PER_BLOCK>>>(tptr, tp, numel, start, stop, step);
    }

    cudaDeviceSynchronize();
    cudaFree(tp);
    checkCudaError();
}

Tensor *arange_cuda(Tensor *t, int start, int stop, int step) {
    return dispatch(t,
        [](auto... args){return dispatch_unary_inplace_op(args...);}, 
        [](auto... args){launch_arange_kernel_cuda(args...);},
        start, stop, step
    );
}
