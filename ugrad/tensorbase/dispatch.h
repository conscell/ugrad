#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <variant>
#include <type_traits>
#include "tensor.h"

using ptrvariant = std::variant<double *, long *>;

inline ptrvariant fromvoidptr(void *ptr, int type){
    switch (type){
        case DOUBLE_DTYPE:
            return (double *) ptr;
        case LONG_DTYPE:
            return (long *) ptr;
        default:
            perror("Incorrect type");
            exit(1);  
    }
}

constexpr int type_code(auto value) { return ptrvariant{&value}.index();}

Tensor *dispatch(Tensor *t, auto op, auto func, auto...args){
    ptrvariant ptr = fromvoidptr(t->storage->data, t->dtype);
    return std::visit([&](auto *tptr) -> Tensor *{
        return op(tptr, t, func, args...);
    }, ptr);
}

Tensor *dispatch(Tensor *t, Tensor *t2, auto op, auto func, auto...args){
    ptrvariant ptr = fromvoidptr(t->storage->data, t->dtype);
    ptrvariant ptr2 = fromvoidptr(t2->storage->data, t2->dtype);
    return std::visit([&](auto *tptr, auto *tptr2) -> Tensor *{
        return op(tptr, tptr2, t, t2, func, args...);
    }, ptr, ptr2);
}

Tensor *dispatch_unary_reduce_op(auto *tptr, Tensor *t, auto func, int axis){
    int numel = t->numel / t->shape[axis];
    int *shape = (int *) malloc(t->ndim * sizeof(int));
    if (shape == NULL && t->ndim) {
        perror("malloc");
        exit(1);
    }
    memcpy(shape, t->shape, t->ndim * sizeof(int));
    shape[axis] = 1;

    using restype = std::remove_pointer_t<decltype(tptr)>;
    Tensor *res = create_tensor(create_storage(numel * sizeof(restype), t->device), shape, t->ndim, type_code(restype{}));
    free(shape);

    auto resptr = (restype *) res->storage->data;

    func(tptr, resptr, axis, t, res);

    return res;
}

Tensor *dispatch_argmax(auto *tptr, Tensor *t, auto func, int axis){
    int numel = t->numel / t->shape[axis];
    int *shape = (int *) malloc(t->ndim * sizeof(int));
    if (shape == NULL && t->ndim) {
        perror("malloc");
        exit(1);
    }
    memcpy(shape, t->shape, t->ndim * sizeof(int));
    shape[axis] = 1;

    using max_ttype = std::remove_pointer_t<decltype(tptr)>;
    Tensor *res = create_tensor(create_storage(numel * sizeof(long), t->device), shape, t->ndim, type_code(long{}));
    Tensor *max_t = create_tensor(create_storage(numel * sizeof(max_ttype), t->device), shape, t->ndim, type_code(max_ttype{}));
    free(shape);

    auto *resptr = (long *) res->storage->data;
    auto *max_tptr = (max_ttype *) max_t->storage->data;

    func(tptr, resptr, max_tptr, axis, t, res);

    delete_tensor(max_t);

    return res;
}

Tensor *dispatch_unary_op(auto *tptr, Tensor *t, auto func){
    using restype = std::remove_pointer_t<decltype(tptr)>;
    Tensor *res = create_tensor(create_storage(t->numel * sizeof(restype), t->device), t->shape, t->ndim, type_code(restype{}));
    auto *resptr = (restype *) res->storage->data;

    func(tptr, resptr, t, res->numel);

    return res;
}

Tensor *dispatch_unary_op_d(auto *tptr, Tensor *t, auto func, auto... args){
    Tensor *res = create_tensor(create_storage(t->numel * sizeof(double), t->device), t->shape, t->ndim, type_code(double{}));
    auto *resptr = (double *) res->storage->data;

    func(tptr, resptr, t, res->numel, args...);

    return res;
}

Tensor *dispatch_unary_inplace_op(auto *tptr, Tensor *t, auto func, auto... args){
    func(tptr, t, t->numel, args...);

    return t;
}

Tensor *dispatch_binary_reduce_op(auto *tptr, auto *t2ptr, Tensor *t, Tensor *t2, auto func, int axis) {
    int numel = t->numel / t->shape[axis];
    int *shape = (int *) malloc(t->ndim * sizeof(int));
    if (shape == NULL && t->ndim) {
        perror("malloc");
        exit(1);
    }
    memcpy(shape, t->shape, t->ndim * sizeof(int));
    shape[axis] = 1;
    
    using restype = std::common_type_t<std::remove_pointer_t<decltype(tptr)>, std::remove_pointer_t<decltype(t2ptr)>>;
    Tensor *res = create_tensor(create_storage(numel * sizeof(restype), t->device), shape, t->ndim, type_code(restype{}));
    free(shape);
    auto *resptr = (restype *) res->storage->data;

    func(tptr, t2ptr, resptr, axis, t, t2, res);

    return res;
}

Tensor *dispatch_binary_op(auto *tptr, auto *t2ptr, Tensor *t, Tensor *t2, auto func) {
    using restype = std::common_type_t<std::remove_pointer_t<decltype(tptr)>, std::remove_pointer_t<decltype(t2ptr)>>;
    Tensor *res = create_tensor(create_storage(t->numel * sizeof(restype), t->device), t->shape, t->ndim, type_code(restype{}));
    auto *resptr = (restype *) res->storage->data;

    func(tptr, t2ptr, resptr, t, t2, res->numel);

    return res;
}

Tensor *dispatch_binary_op_l(auto *tptr, auto *t2ptr, Tensor *t, Tensor *t2, auto func) {
    Tensor *res = create_tensor(create_storage(t->numel * sizeof(long), t->device), t->shape, t->ndim, type_code(long{}));
    auto *resptr = (long *) res->storage->data;

    func(tptr, t2ptr, resptr, t, t2, res->numel);

    return res;
}

Tensor *dispatch_binary_inplace_op(auto *tptr, auto *t2ptr, Tensor *t, Tensor *t2, auto func, auto... args) {
    func(tptr, t2ptr, t, t2, t->numel, args...);

    return t;
}