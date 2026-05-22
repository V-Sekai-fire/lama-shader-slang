#include <lean/lean.h>
#include <math.h>

LEAN_EXPORT lean_obj_res lean_float_to_int(double x) {
    return lean_int64_to_int((int64_t)x);
}

LEAN_EXPORT double lean_int_to_float(b_lean_obj_arg i) {
    return (double)lean_int64_of_int(i);
}

LEAN_EXPORT double lean_float_log2(double x) {
    return log2(x);
}

LEAN_EXPORT double lean_float_sin(double x) {
    return sin(x);
}

LEAN_EXPORT double lean_float_sqrt(double x) {
    return sqrt(x);
}

LEAN_EXPORT double lean_float_trunc(double x) {
    return trunc(x);
}

LEAN_EXPORT double lean_float_floor(double x) {
    return floor(x);
}

LEAN_EXPORT double lean_float_pow(double x, double y) {
    return pow(x, y);
}

LEAN_EXPORT lean_obj_res lean_int_xor(b_lean_obj_arg a, b_lean_obj_arg b) {
    return lean_int64_to_int(lean_int64_of_int(a) ^ lean_int64_of_int(b));
}

LEAN_EXPORT lean_obj_res lean_int_and(b_lean_obj_arg a, b_lean_obj_arg b) {
    return lean_int64_to_int(lean_int64_of_int(a) & lean_int64_of_int(b));
}

LEAN_EXPORT lean_obj_res lean_int_or(b_lean_obj_arg a, b_lean_obj_arg b) {
    return lean_int64_to_int(lean_int64_of_int(a) | lean_int64_of_int(b));
}

LEAN_EXPORT lean_obj_res lean_int_shl(b_lean_obj_arg a, b_lean_obj_arg b) {
    return lean_int64_to_int(lean_int64_of_int(a) << lean_int64_of_int(b));
}

LEAN_EXPORT lean_obj_res lean_int_shr(b_lean_obj_arg a, b_lean_obj_arg b) {
    return lean_int64_to_int(lean_int64_of_int(a) >> lean_int64_of_int(b));
}
