/* route.h's launch checks, callable from the tests. */
#include "../../../zig/kernels/cuda/dsv41_card/route.h"
#define V(n) int v_##n(const tf_ds_card_##n##_args* a) { return tf_ds_card_##n##_ok(a); }
V(gate_route) V(gate_parts) V(gate_logits) V(route_parts) V(moe_add) V(head_argmax) V(head_topk)
int v_swiglu_rot(const tf_ds_card_swiglu_args* a) { return tf_ds_card_swiglu_rot_ok(a); }
