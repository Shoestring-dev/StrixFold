/* The headers' launch checks on the CPU alone, no kernel runs: a launch of a real round passes, and with one thing wrong it is refused.
 * dense.h's have a test of their own (dense/plan_test.c). Exit 0: all as expected. */
#include <stdio.h>
#include <string.h>
#include "attn.h"
#include "dense.h"
#include "index_abi.h"
#include "link.h"
#include "mix_abi.h"
#include "route.h"
static int bad, right, wrong;
#define A 4096 /* an address that suits every field */
#define OK(what, call) do { ++right; if (!(call)) { ++bad; printf("FAIL refused: %s\n", what); } } while (0)
#define NO(type, good, check, change) do { type a = good; change; ++wrong; if (check) { ++bad; printf("FAIL taken: %s\n", #change); } } while (0)
static tf_ds_card_poll_args sum(uint32_t g, uint32_t l, uint32_t R) { return tf_ds_card_poll_sum(A, A, 1, 1, g, l, R, A); }
static tf_ds_card_poll_args engram(uint32_t g, uint32_t j, uint32_t start, uint32_t R) { return tf_ds_card_poll_engram(A, A, 1, 1, g, 1, j, start, R, A); }
static tf_ds_card_publish_args pub(uint32_t g, uint32_t l, uint32_t R) { return tf_ds_card_publish_x(A, A, 1, g, l, R, A, A, A); }
static tf_ds_card_publish_args taps(uint32_t g, uint32_t start, uint32_t R) { return tf_ds_card_publish_taps(A, A, 1, g, start, R, A); }
static tf_ds_card_publish_args head(uint32_t start, uint32_t R, uint32_t mode) { return tf_ds_card_publish_head(A, A, 1, 1, start, R, mode, A); }

int main(void) {
    /* attention: 64 heads, 144 slots, a round of 16 rows whose stream has 16 positions in it */
    const tf_ds_card_attn_args t = {.q = A, .ring = A, .codes = A, .scales = A + 1, .idx = A, .pos = A, .rbase = A, .cbase = A, .sink = A + 4, .scores = A, .out = A,
        .cos = A, .sin = A, .suh = A, .xh = A, .rows = 8, .heads = 64, .ring_size = 144, .n_idx = 512, .gh = 8, .flags = 1};
    OK("attention", tf_ds_card_attn_args_ok(&t, 16));
    OK("attention, 17 positions", tf_ds_card_attn_args_ok(&t, 17));
#define T(change, span) NO(tf_ds_card_attn_args, t, tf_ds_card_attn_args_ok(&a, span), change)
    T((void)0, 18); T((void)0, 0); T(a.ring_size = 142, 16); T(a.ring_size = 127, 1); T(a.rows = 0, 16); T(a.heads = 48, 16); T(a.n_idx = 513, 16); T(a.n_idx = -1, 16);
    T(a.q += 8, 16); T(a.ring += 8, 16); T(a.scores += 8, 16); T(a.codes += 8, 16); T(a.idx += 4, 16); T(a.cbase += 4, 16); T(a.pos += 4, 16); T(a.rbase += 4, 16);
    T(a.out += 4, 16); T(a.sink += 2, 16); T(a.cos += 4, 16); T(a.sin += 4, 16); T(a.suh += 4, 16); T(a.xh += 4, 16); T(a.gh = 0, 16); T(a.gh = -8, 16); T(a.gh = 24, 16);
    {
        tf_ds_card_attn_args a = t;
        a.n_idx = a.gh = a.flags = 0; a.codes = a.idx = a.cbase = a.cos = a.xh = 1;
        OK("attention, the window alone and no rotation: their fields are not read", tf_ds_card_attn_args_ok(&a, 16));
    }
    const tf_ds_card_q_kv_norm_args n = {.x = A, .w = A, .out = A, .s0 = A, .h0 = A, .s1 = A, .h1 = A, .y = A, .wk = A, .cos = A, .sin = A, .pos = A, .ring = A, .slots = A,
        .xs = 1280, .rows = 8};
    OK("q_kv_norm", tf_ds_card_q_kv_norm_args_ok(&n));
#define N(change) NO(tf_ds_card_q_kv_norm_args, n, tf_ds_card_q_kv_norm_args_ok(&a), change)
    N(a.x += 4); N(a.w += 4); N(a.out += 4); N(a.s0 += 4); N(a.h0 += 4); N(a.s1 += 4); N(a.h1 += 4); N(a.h1 = 0); N(a.y += 4); N(a.wk += 4); N(a.cos += 4); N(a.sin += 4);
    N(a.pos += 4); N(a.kout = 4); N(a.ring += 4); N(a.slots += 4); N(a.xs = 1276); N(a.xs = 1282); N(a.rows = 0);
    const tf_ds_card_kv_store_args k = {.kv = A, .gate = A, .raw_kv = A, .raw_score = A, .rslot = A, .gi = A, .w = A, .lat = A, .cos = A, .sin = A, .gpos = A, .codes = A,
        .scales = A + 1, .target = A, .rows = 8, .d = 512, .flags = 2};
    OK("kv_store", tf_ds_card_kv_store_args_ok(&k));
#define V(change) NO(tf_ds_card_kv_store_args, k, tf_ds_card_kv_store_args_ok(&a), change)
    V(a.kv += 8); V(a.gate += 8); V(a.gate = 0); V(a.raw_kv += 8); V(a.raw_score = 0); V(a.rslot += 4); V(a.gi += 4); V(a.w += 4); V(a.lat += 4); V(a.cos += 4); V(a.sin += 4);
    V(a.gpos += 4); V(a.target += 4); V(a.codes += 2); V(a.d = 256); V(a.rows = 0); V((a.flags = 0, a.kv += 4));
    {
        tf_ds_card_kv_store_args a = k;
        a.flags = 0; a.d = 128; a.gate = a.raw_kv = a.raw_score = a.rslot = a.gi = 0; a.kv += 8;
        OK("kv_store of index keys", tf_ds_card_kv_store_args_ok(&a));
    }
    const tf_ds_card_rope_qd_args d = {.x = A, .out = A, .cos = A, .sin = A, .pos = A, .rows = 8};
    OK("rope_qd", tf_ds_card_rope_qd_args_ok(&d));
#define Q(change) NO(tf_ds_card_rope_qd_args, d, tf_ds_card_rope_qd_args_ok(&a), change)
    Q(a.x += 4); Q(a.out += 4); Q(a.cos += 4); Q(a.sin += 4); Q(a.pos += 4); Q(a.rows = 0);
    const tf_ds_card_rope_heads_args h = {.x = A, .cos = A + 4, .sin = A + 4, .pos = A, .rows = 8, .h = 64, .hd = 512, .rd = 64};
    OK("rope_heads", tf_ds_card_rope_heads_args_ok(&h));
#define H(change) NO(tf_ds_card_rope_heads_args, h, tf_ds_card_rope_heads_args_ok(&a), change)
    H(a.rd = 60); H(a.rd = 4); H(a.rd = 0); H(a.rd = 520); H(a.hd = 516); H(a.x += 8); H(a.pos += 4); H(a.cos += 2); H(a.h = 0); H(a.rows = 0);

    /* the index: 8 rows of 262,144 keys, the pool's candidates, the selection */
    const tf_ds_card_index_args i = {.q = A, .k = A, .ks = A, .w = A, .vis = A, .base = A, .out = A, .tmax = A, .bmax = A, .err = A, .rows = 8, .n = 262144, .rb = 4};
    OK("index_score_t2", tf_ds_card_index_ok(&i, 4));
#define I(change, rb) NO(tf_ds_card_index_args, i, tf_ds_card_index_ok(&a, rb), change)
    I(a.q += 8, 4); I(a.out += 8, 4); I(a.tmax += 8, 4); I(a.bmax += 8, 4); I(a.k += 4, 4); I(a.vis += 4, 4); I(a.base += 4, 4); I(a.ks += 2, 4); I(a.err += 2, 4); I(a.w += 1, 4);
    I(a.rb = 0, 4); I(a.rb = 5, 4); I(a.rb = 9, 8); I(a.rows = 0, 4); I(a.n = 0, 4); I(a.n = 2097153, 4); I((void)0, 0); I(a.cblk = A + 2, 0);
    {
        tf_ds_card_index_args a = i;
        a.cblk = A; a.rb = 0;
        OK("index_cand", tf_ds_card_index_ok(&a, 0));
        a.rb = 8;
        OK("index_score_t4", tf_ds_card_index_ok(&a, 8));
    }
    const tf_ds_card_index_select_args s = {.score = A, .tmax = A, .bmax = A, .vis = A, .out = A, .pool = A, .rows = 8, .n = 262144, .k = 512};
    OK("index_select", tf_ds_card_index_select_ok(&s));
#define S(change) NO(tf_ds_card_index_select_args, s, tf_ds_card_index_select_ok(&a), change)
    S(a.score += 8); S(a.tmax += 8); S(a.bmax += 8); S(a.bmax = 0); S(a.vis += 4); S(a.out += 4); S(a.pool += 2); S(a.cblk = A + 2); S(a.k = 256); S(a.rows = 0); S(a.n = 2097153);

    /* row strides shorter than a row */
    const tf_ds_card_hc_args m = {.tap = A, .tap_ld = 3 * 5120, .rows = 8};
    OK("hc with a tap", tf_ds_card_hc_ok(&m));
    NO(tf_ds_card_hc_args, m, tf_ds_card_hc_ok(&a), a.tap_ld = 5116);
    const tf_ds_card_rmsnorm_args r = {.xs = 512, .os = 512, .rows = 8, .d = 512};
    OK("rmsnorm", tf_ds_card_rmsnorm_ok(&r));
    NO(tf_ds_card_rmsnorm_args, r, tf_ds_card_rmsnorm_ok(&a), a.xs = 508);
    NO(tf_ds_card_rmsnorm_args, r, tf_ds_card_rmsnorm_ok(&a), a.os = 508);
    const tf_ds_card_collapse_args c = {.ld = 5120, .rows = 8};
    OK("collapse", tf_ds_card_collapse_ok(&c));
    NO(tf_ds_card_collapse_args, c, tf_ds_card_collapse_ok(&a), a.ld = 5116);
    const tf_ds_card_gate_route_args gr = {.xs = 5120, .rows = 8, .topk = 6, .slots = 6};
    OK("gate_route", tf_ds_card_gate_route_ok(&gr));
    NO(tf_ds_card_gate_route_args, gr, tf_ds_card_gate_route_ok(&a), a.xs = 5112);
    const tf_ds_card_gate_parts_args gp = {.xs = 5120, .rows = 8};
    OK("gate_parts", tf_ds_card_gate_parts_ok(&gp));
    NO(tf_ds_card_gate_parts_args, gp, tf_ds_card_gate_parts_ok(&a), a.xs = 5112);
    const tf_ds_card_gate_logits_args gl = {.xs = 5120, .rows = 8};
    OK("gate_logits", tf_ds_card_gate_logits_ok(&gl));
    NO(tf_ds_card_gate_logits_args, gl, tf_ds_card_gate_logits_ok(&a), a.xs = 5112);
    const tf_ds_card_swiglu_args sw = {.ld = 2304, .ldh = 2304, .rows = 8, .width = 2304};
    OK("swiglu_rot", tf_ds_card_swiglu_rot_ok(&sw));
    NO(tf_ds_card_swiglu_args, sw, tf_ds_card_swiglu_rot_ok(&a), a.ld = 2300);
    NO(tf_ds_card_swiglu_args, sw, tf_ds_card_swiglu_rot_ok(&a), a.ldh = 2300);
    const tf_ds_card_head_argmax_args ha = {.ld = 129280, .n = 129280, .rows = 8};
    OK("head_argmax", tf_ds_card_head_argmax_ok(&ha));
    NO(tf_ds_card_head_argmax_args, ha, tf_ds_card_head_argmax_ok(&a), a.ld = 129279);
    const tf_ds_card_head_topk_args ht = {.ld = 129280, .stride = 528, .n = 129280, .rows = 8, .want = 64};
    OK("head_topk", tf_ds_card_head_topk_ok(&ht));
    NO(tf_ds_card_head_topk_args, ht, tf_ds_card_head_topk_ok(&a), a.ld = 129279);
    const tf_ds_card_head_finite_args hf = {.ld = 129280, .n = 129280, .rows = 8};
    OK("head_finite", tf_ds_card_head_finite_ok(&hf));
#define F(change) NO(tf_ds_card_head_finite_args, hf, tf_ds_card_head_finite_ok(&a), change)
    F(a.ld = 129279); F(a.out = 2); F(a.logits = 2); F(a.rows = 17); F(a.rows = 0); F(a.n = 131073); F(a.n = 0);

    /* the link: every group, layer and row count of a round, then what the slab has no place for */
    for (uint32_t R = 1; R <= 16; ++R)
        for (uint32_t g = 0; g < 2; ++g) {
            const uint32_t first = (R + 1) / 2, start = g ? first : 0, count = g ? R - first : first;
            if (!count) continue;
            for (uint32_t l = 0; l < 40; ++l) {
                const tf_ds_card_poll_args p = sum(g, l, count);
                const tf_ds_card_publish_args x = pub(g, l, count);
                OK("poll_sum and publish_x of a round", tf_ds_card_poll_ok(&p) && tf_ds_card_publish_ok(&x));
            }
            const tf_ds_card_poll_args e = engram(g, 1, start, count);
            const tf_ds_card_publish_args o = taps(g, start, count), a = head(start, count, 0), b = head(start, count, 1), z = head(start, count, 3);
            OK("poll_engram, taps and heads of a round", tf_ds_card_poll_ok(&e) && tf_ds_card_publish_ok(&o) && tf_ds_card_publish_ok(&a) && tf_ds_card_publish_ok(&b) && tf_ds_card_publish_ok(&z));
        }
#define P(made) NO(tf_ds_card_poll_args, made, tf_ds_card_poll_ok(&a), (void)#made)
#define B(made, change) NO(tf_ds_card_publish_args, made, tf_ds_card_publish_ok(&a), change)
    P(sum(0, 0, 9)); P(sum(0, 0, 0)); P(sum(2, 0, 1)); P(sum(0, 40, 1)); P(engram(0, 0, 9, 8)); P(engram(0, 0, 16, 1)); P(engram(0, 2, 0, 1)); P(engram(0, 0, 0xffffffffu, 8));
    B(pub(0, 0, 9), (void)0); B(pub(0, 0, 0), (void)0); B(pub(2, 0, 1), (void)0); B(pub(0, 40, 1), (void)0);
    B(taps(0, 9, 8), (void)0); B(taps(0, 0, 9), (void)0); B(taps(0, 16, 1), (void)0); B(taps(2, 0, 1), (void)0);
    B(head(9, 8, 1), (void)0); B(head(0, 9, 3), (void)0); B(head(16, 1, 0), (void)0); B(head(0, 1, 2), (void)0);
    B(pub(0, 0, 8), a.part[1].dst -= 4);                    /* the picks over x's last row */
    B(pub(0, 0, 8), a.part[2].dst = a.part[1].dst);         /* weights over picks */
    B(pub(0, 0, 8), a.part[0].bytes += 4);
    printf("guards, CPU only: %d right launches taken, %d wrong ones refused, %d failures\n", right, wrong, bad);
    return bad != 0;
}
