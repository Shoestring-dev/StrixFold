// card_test DIR [--spoil]: card.hip's kernels on one iGPU, with CPU threads as the card and the link. No model, no peer, no CUDA.
// A round is queued as card/igpu.zig queues it (take, decode, give; then the tails), with stand.hip's kernel in decode's
// place, and every byte that crosses is checked. Prints one line a check; exit 0 only if all pass. --spoil: one bit of one
// part 1 is flipped behind the check's back; the test must then fail.
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "../../../zig/kernels/dsv41_card_slab.h"

#define HC(x) do { hipError_t e_ = (x); if (e_) { printf("driver: %s in %s\n", hipGetErrorString(e_), #x); exit(2); } } while (0)
constexpr uint32_t D = TF_DS_CARD_D, S = TF_DS_CARD_SLOTS, L = TF_DS_CARD_LAYERS, V = TF_DS_CARD_VOCAB, CS = TF_DS_CARD_CAND_STRIDE;
constexpr uint32_t ROWS = TF_DS_CARD_ROWS, TAPS_ROW = TF_DS_CARD_TAPS * D * 2;
constexpr uint32_t PUB = TF_DS_CARD_PUB_OFF, RET = TF_DS_CARD_RET_OFF, R1 = TF_DS_CARD_R1_OFF, TAPS = TF_DS_CARD_TAPSF_OFF, HEAD = TF_DS_CARD_HEADF_OFF;
static uint8_t* H;              // the slab
static void* G;                 // the same for the GPU
static hipFunction_t f_take, f_give, f_give1, f_tail, f_stand, f_busy;
static hipStream_t st, st2;
static void *d_x, *d_pick, *d_wts, *d_own, *d_taps, *d_tok, *d_cand, *d_logits, *d_busy;
static bool spoil = false;
static int failures = 0;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint32_t mix(uint32_t a, uint32_t b) { uint32_t h = a * 2654435761u ^ (b + 0x9e3779b9u) * 2246822519u; h ^= h >> 15; h *= 3266489917u; return h ^ h >> 13; }
static float value(uint32_t h) { const uint32_t u = (h & 0x807fffffu) | (120 + (h >> 23 & 7)) << 23; float f; memcpy(&f, &u, 4); return f; }  // finite, 2^-7 .. 2
static uint32_t* flag(uint32_t off, uint32_t g, uint32_t i) { return (uint32_t*)(H + tf_ds_card_flag_at(off, g, i)); }
static void raise(uint32_t* f, uint32_t e) { __atomic_store_n(f, e, __ATOMIC_RELEASE); }
static bool up(uint32_t* f, uint32_t e) { return tf_ds_card_reached(__atomic_load_n(f, __ATOMIC_ACQUIRE), e); }
static tf_ds_card_slab_fault* line(uint32_t by) { return (tf_ds_card_slab_fault*)(H + TF_DS_CARD_FAULT_OFF) + (by - 1); }
static bool faulted() { for (uint32_t b = 1; b <= 4; ++b) if (__atomic_load_n(&line(b)->why, __ATOMIC_ACQUIRE)) return true; return false; }
static tf_ds_card_slab_desc* desc() { return (tf_ds_card_slab_desc*)(H + TF_DS_CARD_DESC_OFF); }
static void say(bool ok, const char* what, const std::string& more = "") { printf("%s  %s%s%s\n", ok ? "ok  " : "FAIL", what, more.empty() ? "" : ": ", more.c_str()); if (!ok) ++failures; }
static std::string fmt(const char* f, double a, double b = 0, double c = 0, double d = 0) { char s[256]; snprintf(s, sizeof s, f, a, b, c, d); return s; }

static void init(uint32_t rank, uint64_t wait_ns, uint32_t before) {
    memset(H, 0, TF_DS_CARD_X_OFF);
    tf_ds_card_slab_head h{}; h.magic = TF_DS_CARD_SLAB_MAGIC; h.version = TF_DS_CARD_SLAB_VERSION; h.bytes = TF_DS_CARD_SLAB_BYTES; h.wait_ns = wait_ns; h.rank = rank;
    memcpy(H, &h, sizeof h);
    for (uint32_t off : {PUB, RET, R1}) for (uint32_t g = 0; g < 2; ++g) for (uint32_t i = 0; i < L; ++i) *flag(off, g, i) = before;
    for (uint32_t off : {TAPS, HEAD}) for (uint32_t g = 0; g < 2; ++g) *flag(off, g, 0) = before;
}
static void publish(uint32_t epoch, uint32_t rows, uint32_t head) {
    auto* d = desc(); const uint32_t old = d->epoch; tf_ds_card_slab_desc x{};
    x.epoch = old; x.rows = rows; x.groups = rows == 1 ? 1 : 2; x.count[0] = (rows + 1) / 2; x.start[1] = x.count[0]; x.count[1] = rows - x.count[0]; x.head = head; x.want = head == 3 ? 64 : 0; x.taps = 1; x.streams = 1;
    memcpy(d, &x, sizeof x); raise(&d->epoch, epoch);
}

// ---- the values: functions of the round, layer, group, row and place ----
struct Data { std::vector<uint16_t> x; std::vector<int32_t> pick; std::vector<float> wts, own, p1, sum; };
static void make(Data& d, uint32_t e, uint32_t l, uint32_t g, uint32_t n) {
    const uint32_t k = mix(e, l * 2 + g);
    d.x.resize(n * D); d.pick.resize(n * S); d.wts.resize(n * S); d.own.resize(n * D); d.p1.resize(n * D); d.sum.resize(n * D);
    for (uint32_t i = 0; i < n * S; ++i) { d.pick[i] = mix(k, i) % 384; d.wts[i] = value(mix(k, i + 1000)); }
    for (uint32_t i = 0; i < n * D; ++i) {
        const float f = value(mix(k, i + 5000)); uint32_t u; memcpy(&u, &f, 4); d.x[i] = u >> 16; u &= 0xffff0000u; float a; memcpy(&a, &u, 4);
        const uint32_t r = i / D, q = r * S + i % D % S;
        const float m = a * d.wts[q]; d.own[i] = m + (float)d.pick[q]; d.p1[i] = value(mix(k, i + 900000)) * 300.f; d.sum[i] = d.own[i] + d.p1[i];
    }
}
static uint8_t* in(uint32_t off, uint32_t g) { return H + off + (size_t)g * TF_DS_CARD_X_STEP; }
static uint8_t* part(uint32_t off, uint32_t g) { return H + off + (size_t)g * TF_DS_CARD_P_STEP; }

struct Withhold { uint32_t off = 0, g = 0, l = 0; };  // the flag nobody raises
static void lift(const Withhold& w, uint32_t off, uint32_t g, uint32_t l, uint32_t e) { if (w.off != off || w.g != g || w.l != l) raise(flag(off, g, l), e); }
static bool wait_flag(uint32_t off, uint32_t g, uint32_t l, uint32_t e, double limit) {
    const double t0 = now();
    for (uint32_t n = 0; !up(flag(off, g, l), e); ++n) { if (n % 64 == 63 && (faulted() || now() - t0 > limit)) return false; __builtin_ia32_pause(); }
    return true;
}

static void launch(hipFunction_t f, uint32_t rows, void** a, hipStream_t s = st) { HC(hipModuleLaunchKernel(f, rows, 1, 1, 256, 1, 1, 0, s, a, nullptr)); }
static uint32_t queue(uint32_t rank) {  // card/igpu.zig's queue
    const auto* d = desc(); uint32_t n = 0;
    for (uint32_t l = 0; l < L; ++l) for (uint32_t g = 0; g < d->groups; ++g) {
        void* a[] = {&G, &g, &l, &d_x, &d_pick, &d_wts}; launch(f_take, d->count[g], a);
        static uint64_t pad[31]; void* b[] = {&d_x, &d_pick, &d_wts, &d_own, pad}; for (int k = 0; k < 2; ++k) launch(f_stand, d->count[g], b);  // (decode is two launches)
        void* c[] = {&G, &g, &l, &d_own}; launch(rank ? f_give1 : f_give, d->count[g], c); n += 4;
    }
    for (uint32_t g = 0; g < d->groups; ++g, ++n) { void* a[] = {&G, &g, &d_taps, &d_tok, &d_cand, &d_logits}; launch(f_tail, d->count[g], a); }
    return n;
}

struct Out { double issue = 0, total = 0; bool good = true; uint32_t launches = 0; };
static std::vector<uint8_t> down(void* p, size_t n) { std::vector<uint8_t> v(n); HC(hipMemcpyDtoH(v.data(), p, n)); return v; }
static bool all(const uint8_t* p, size_t n, uint8_t v) { for (size_t i = 0; i < n; ++i) if (p[i] != v) return false; return true; }

// One round with every byte checked. The players start only once the whole round is queued: queue must not need them.
static Out round(uint32_t rank, uint32_t rows, uint32_t head, uint32_t e, Withhold w = {}) {
    Out o; publish(e, rows, head);
    for (auto& p : {std::pair<void*, size_t>{d_taps, ROWS * (size_t)TAPS_ROW}, {d_tok, ROWS * 4}, {d_cand, 2 * ROWS * CS}}) HC(hipMemset(p.first, 0xa5, p.second));
    if (head == 0) HC(hipMemset(d_logits, 0xa5, ROWS * (size_t)V * 4));
    const auto* d = desc(); const uint32_t groups = d->groups;
    const double t0 = now(); o.launches = queue(rank); o.issue = now() - t0;
    std::atomic<bool> good{true};
    std::vector<uint8_t> tail(ROWS * (size_t)(TAPS_ROW + 4 + CS));
    for (size_t i = 0; i < tail.size(); i += 4) { const uint32_t v = mix(e + 77, (uint32_t)i); memcpy(&tail[i], &v, 4); }
    const uint8_t *t_taps = tail.data(), *t_tok = t_taps + ROWS * (size_t)TAPS_ROW, *t_cand = t_tok + ROWS * 4;
    auto lg = [&](uint32_t r, uint32_t i) { return mix(e + r, i); };
    // publishes x (the card; on rank 1 the link's receiver), then takes back what the iGPU made of it
    std::thread card([&] {
        Data v[2];
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t g = 0; g < groups; ++g) { const uint32_t n = d->count[g]; make(v[g], e, l, g, n); memcpy(in(TF_DS_CARD_X_OFF, g), v[g].x.data(), n * D * 2); memcpy(in(TF_DS_CARD_PICK_OFF, g), v[g].pick.data(), n * S * 4); memcpy(in(TF_DS_CARD_WTS_OFF, g), v[g].wts.data(), n * S * 4); lift(w, PUB, g, l, e); }
            for (uint32_t g = 0; g < groups; ++g) {
                if (!wait_flag(rank ? R1 : RET, g, l, e, 20)) return;
                const auto& want = rank ? v[g].own : v[g].sum;
                if (memcmp(part(rank ? TF_DS_CARD_P1_OFF : TF_DS_CARD_SUM_OFF, g), want.data(), want.size() * 4)) good = false;
            }
        }
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t s = d->start[g], n = d->count[g];
            memcpy(H + TF_DS_CARD_TAPS_OFF + (size_t)s * TAPS_ROW, t_taps + (size_t)s * TAPS_ROW, (size_t)n * TAPS_ROW); lift(w, TAPS, g, 0, e);
            if (rank) continue;
            memcpy(H + TF_DS_CARD_TOK_OFF + s * 4, t_tok + s * 4, n * 4); memcpy(H + TF_DS_CARD_CAND_OFF + s * CS, t_cand + s * CS, n * CS);
            if (head == 0) for (uint32_t r = s; r < s + n; ++r) for (uint32_t i = 0; i < V; ++i) ((uint32_t*)(H + TF_DS_CARD_LOGITS_OFF))[(size_t)r * V + i] = lg(r, i);
            lift(w, HEAD, g, 0, e);
        }
    });
    std::thread link([&] {  // rank 0: part 1 from the other rank, once x is out
        Data v; if (rank) return;
        for (uint32_t l = 0; l < L; ++l) for (uint32_t g = 0; g < groups; ++g) {
            if (!wait_flag(PUB, g, l, e, 20)) return;
            make(v, e, l, g, d->count[g]); memcpy(part(TF_DS_CARD_P1_OFF, g), v.p1.data(), v.p1.size() * 4);
            if (spoil && l == 20 && g == 0) part(TF_DS_CARD_P1_OFF, g)[1234] ^= 1;
            lift(w, R1, g, l, e);
        }
    });
    HC(hipStreamSynchronize(st)); o.total = now() - t0; card.join(); link.join();
    if (w.off) { o.good = good; return o; }
    if (faulted()) good = false;
    // the tail: the round's rows, and nothing past them
    const auto taps = down(d_taps, ROWS * (size_t)TAPS_ROW), tok = down(d_tok, ROWS * 4), cand = down(d_cand, 2 * ROWS * CS);
    const size_t tn = rows * (size_t)TAPS_ROW;
    if (memcmp(taps.data(), t_taps, tn) || !all(&taps[tn], taps.size() - tn, 0xa5)) good = false;
    const uint32_t kn = !rank && head == 1 ? rows * 4 : 0;
    if (memcmp(tok.data(), t_tok, kn) || !all(tok.data() + kn, tok.size() - kn, 0xa5)) good = false;
    if (head != 3) { if (!all(cand.data(), cand.size(), 0xa5)) good = false; }
    else {
        for (uint32_t k = 0; k < 2; ++k) for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* c = &cand[(k * rows + r) * CS];
            if (rank) { if (!all(c, 8, 0) || !all(c + 8, CS - 8, 0xa5)) good = false; continue; }
            if (k == 0) { if (memcmp(c, t_cand + r * CS, CS)) good = false; continue; }
            if (!all(c, 8, 0) || !all(c + CS - 8, 8, 0)) good = false;
            for (uint32_t j = 0; j < 64; ++j) { uint32_t p[2]; memcpy(p, c + 8 + 8 * j, 8); if (p[0] != 0xff800000u || p[1] != 0xffffffffu) good = false; }
        }
        if (!all(&cand[2 * rows * CS], cand.size() - 2 * rows * CS, 0xa5)) good = false;
    }
    if (head == 0) {
        const auto lo = down(d_logits, ROWS * (size_t)V * 4); const uint32_t* p = (const uint32_t*)lo.data();
        for (uint32_t r = 0; r < ROWS && good; ++r) for (uint32_t i = 0; i < V; ++i) if (p[(size_t)r * V + i] != (!rank && r < rows ? lg(r, i) : 0xa5a5a5a5u)) { good = false; break; }
    }
    o.good = good; return o;
}

// A flag that never comes: the iGPU's line names it, the round drains, and nothing is touched after it.
static void withheld(const char* what, uint32_t rank, Withhold w, uint32_t at) {
    const uint32_t e = 9; init(rank, 150'000'000, e - 1); Out o = round(rank, 7, 1, e, w);
    const auto* f = line(TF_DS_CARD_BY_IGPU); bool ok = o.good && f->why == tf_ds_card_fault(TF_DS_CARD_WHY_TIMEOUT, at, w.g, w.l) && f->epoch == e;
    for (uint32_t b : {TF_DS_CARD_BY_HOST, TF_DS_CARD_BY_CARD, TF_DS_CARD_BY_LINK}) ok &= line(b)->why == 0;
    const uint32_t groups = 2, count[2] = {4, 3}, start[2] = {0, 4};
    // answers up to the withheld flag, none from it on
    for (uint32_t l = 0; l < L; ++l) for (uint32_t g = 0; g < groups; ++g) {
        const bool before = at >= TF_DS_CARD_AT_TAPS || l * 2 + g < w.l * 2 + w.g; if (up(flag(rank ? R1 : RET, g, l), e) != before) ok = false;
    }
    if (at == TF_DS_CARD_AT_PUB || at == TF_DS_CARD_AT_R1) {
        const uint32_t k = w.l * 2 + w.g - (at == TF_DS_CARD_AT_PUB); Data v; make(v, e, k / 2, k % 2, count[k % 2]);  // the last take that ran
        ok &= down(d_x, v.x.size() * 2) == std::vector<uint8_t>((uint8_t*)v.x.data(), (uint8_t*)(v.x.data() + v.x.size()));
        ok &= down(d_pick, v.pick.size() * 4) == std::vector<uint8_t>((uint8_t*)v.pick.data(), (uint8_t*)(v.pick.data() + v.pick.size()));
        if (rank == 0 && w.l > 0) { make(v, e, w.l - 1, w.g, count[w.g]); ok &= !memcmp(part(TF_DS_CARD_SUM_OFF, w.g), v.sum.data(), v.sum.size() * 4); }  // the layer before's sum
    }
    const auto taps = down(d_taps, 7 * (size_t)TAPS_ROW), tok = down(d_tok, 7 * 4);
    for (uint32_t g = at >= TF_DS_CARD_AT_TAPS ? w.g : 0; g < groups; ++g) ok &= all(&taps[start[g] * (size_t)TAPS_ROW], count[g] * (size_t)TAPS_ROW, 0xa5) && all(&tok[start[g] * 4], count[g] * 4, 0xa5);
    ok &= o.total > 0.14 && o.total < 2;
    char s[128]; snprintf(s, sizeof s, "fault word 0x%08x, the round ended after %.0f ms (limit 150)", f->why, o.total * 1e3); say(ok, what, s);
}

// The time from x's flag to the sum's as the card sees it, on constant data, part 1 there at once.
static void pace(uint32_t rows) {
    init(0, 2'000'000'000, 0); std::vector<double> rt, ga, issue;
    memset(H + TF_DS_CARD_X_OFF, 0, 2 * TF_DS_CARD_X_STEP); memset(H + TF_DS_CARD_P1_OFF, 0, 2 * TF_DS_CARD_P_STEP);
    uint32_t n = 0; const int rounds = 60;
    for (int k = 1; k <= rounds; ++k) {
        publish(k, rows, 1); const uint32_t groups = desc()->groups;
        for (uint32_t g = 0; g < groups; ++g) { for (uint32_t l = 0; l < L; ++l) raise(flag(R1, g, l), k); raise(flag(TAPS, g, 0), k); raise(flag(HEAD, g, 0), k); }
        const double t0 = now(); n = queue(0); issue.push_back(now() - t0);
        double last = 0;
        for (uint32_t l = 0; l < L; ++l) for (uint32_t g = 0; g < groups; ++g) {
            const double a = now(); raise(flag(PUB, g, l), k); if (!wait_flag(RET, g, l, k, 3)) { say(false, "pace", "a round stopped"); HC(hipStreamSynchronize(st)); return; }
            const double b = now(); if (l) rt.push_back(b - a); if (last) ga.push_back(b - last); last = b;
        }
        HC(hipStreamSynchronize(st));
    }
    auto pct = [](std::vector<double>& v, double p) { std::sort(v.begin(), v.end()); return v[(size_t)(p * (v.size() - 1))] * 1e6; };
    char s[256]; snprintf(s, sizeof s, "%u rows: %u launches queued in %.0f us (%.2f us each, worst round %.0f); PUB to RET median %.1f us, p99 %.1f, worst %.1f", rows, n, pct(issue, .5), pct(issue, .5) / n, pct(issue, 1), pct(rt, .5), pct(rt, .99), pct(rt, 1));
    say(!faulted(), "pace (take + stand-in + give; not decode)", s);
}

int main(int c, char** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0); const std::string dir = c > 1 ? v[1] : "."; spoil = c > 2 && !strcmp(v[2], "--spoil"); const double t0 = now();
    HC(hipInit(0)); hipDeviceProp_t p; HC(hipGetDeviceProperties(&p, 0)); printf("device: %s %s\n", p.name, p.gcnArchName);
    H = (uint8_t*)mmap(nullptr, TF_DS_CARD_SLAB_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (H == MAP_FAILED) { perror("mmap"); return 2; }
    HC(hipHostRegister(H, TF_DS_CARD_SLAB_BYTES, hipHostRegisterMapped)); HC(hipHostGetDevicePointer(&G, H, 0));
    printf("the slab: %u bytes registered\n", TF_DS_CARD_SLAB_BYTES);
    hipModule_t m, m2; HC(hipModuleLoad(&m, (dir + "/card.hsaco").c_str())); HC(hipModuleLoad(&m2, (dir + "/stand.hsaco").c_str()));
    HC(hipModuleGetFunction(&f_take, m, "tf_ds_card_take")); HC(hipModuleGetFunction(&f_give, m, "tf_ds_card_give")); HC(hipModuleGetFunction(&f_give1, m, "tf_ds_card_give1")); HC(hipModuleGetFunction(&f_tail, m, "tf_ds_card_tail"));
    HC(hipModuleGetFunction(&f_stand, m2, "card_test_stand")); HC(hipModuleGetFunction(&f_busy, m2, "card_test_busy"));
    HC(hipStreamCreate(&st)); HC(hipStreamCreate(&st2));
    HC(hipMalloc(&d_x, 8 * D * 2)); HC(hipMalloc(&d_pick, 256)); HC(hipMalloc(&d_wts, 256)); HC(hipMalloc(&d_own, 8 * D * 4)); HC(hipMalloc(&d_taps, ROWS * (size_t)TAPS_ROW)); HC(hipMalloc(&d_tok, 256)); HC(hipMalloc(&d_cand, 2 * ROWS * CS)); HC(hipMalloc(&d_logits, ROWS * (size_t)V * 4)); HC(hipMalloc(&d_busy, 1 << 20));

    for (uint32_t rank = 0; rank < 2; ++rank) {
        init(rank, 5'000'000'000, 0); uint32_t e = 0; bool ok = true; std::string bad;
        for (uint32_t rows = 1; rows <= ROWS; ++rows) if (!round(rank, rows, 1, ++e).good) { ok = false; bad += " " + std::to_string(rows); }
        for (uint32_t head : {0u, 3u}) for (uint32_t rows : {1u, 2u, 7u, 16u}) if (!round(rank, rows, head, ++e).good) { ok = false; bad += " " + std::to_string(rows) + "/head" + std::to_string(head); }
        say(ok, rank ? "rank 1: 1 to 16 rows, every head: part 1, taps, the cleared flags" : "rank 0: 1 to 16 rows, every head: sums, taps, tokens, candidates, logits", bad.empty() ? "24 rounds, every byte" : "wrong at rows" + bad);
    }
    if (!spoil) {
        init(0, 5'000'000'000, 0xfffffffdu); bool ok = true; for (uint32_t k = 0; k < 5; ++k) ok &= round(0, 5, 1, 0xfffffffeu + k).good; say(ok, "the epoch's wrap: rounds 0xfffffffe to 2");
        init(0, 5'000'000'000, 0); double t = now(); uint32_t n = 0; ok = true; while (now() - t < 6) ok &= round(0, 16, 1, ++n).good; say(ok, "the same buffers over and over, 16 rows", fmt("%.0f rounds, %.0f layer steps, every byte", n, n * 80.0));
        withheld("rank 0: x never published (group 1, layer 3)", 0, {PUB, 1, 3}, TF_DS_CARD_AT_PUB);
        withheld("rank 0: part 1 never there (group 0, layer 5)", 0, {R1, 0, 5}, TF_DS_CARD_AT_R1);
        withheld("rank 0: no taps (group 1)", 0, {TAPS, 1, 0}, TF_DS_CARD_AT_TAPS);
        withheld("rank 0: no head output (group 0)", 0, {HEAD, 0, 0}, TF_DS_CARD_AT_HEAD);
        withheld("rank 1: x never arrives (group 0, layer 39)", 1, {PUB, 0, 39}, TF_DS_CARD_AT_PUB);
        withheld("rank 1: no taps (group 0)", 1, {TAPS, 0, 0}, TF_DS_CARD_AT_TAPS);
        init(0, 5'000'000'000, 0); ok = round(0, 16, 1, 1).good; say(ok, "a good round after those (the block counter is back at zero)");
        for (uint32_t by : {TF_DS_CARD_BY_HOST, TF_DS_CARD_BY_CARD, TF_DS_CARD_BY_LINK}) {  // another writer's fault, 50 ms into a wait of 5 s
            init(0, 5'000'000'000, 0); publish(1, 16, 1); const uint32_t n = queue(0); std::this_thread::sleep_for(std::chrono::milliseconds(50)); const double a = now(); raise(&line(by)->why, tf_ds_card_fault(TF_DS_CARD_WHY_PEER, 0, 0, 0)); HC(hipStreamSynchronize(st));
            const double ms = (now() - a) * 1e3; const auto* f = line(TF_DS_CARD_BY_IGPU); ok = ms < 200 && f->why == tf_ds_card_fault(TF_DS_CARD_WHY_STOPPED, TF_DS_CARD_AT_PUB, 0, 0) && f->epoch == 1; for (uint32_t l = 0; l < L; ++l) ok &= *flag(RET, 0, l) == 0 && *flag(RET, 1, l) == 0;
            say(ok, "another's fault ends the round's waits", fmt("writer %.0f, %.1f ms for all %.0f launches", by, ms, n));
        }
        {   // the fault there before the round's first launch: the same line
            init(0, 5'000'000'000, 0); publish(1, 16, 1); raise(&line(TF_DS_CARD_BY_CARD)->why, tf_ds_card_fault(TF_DS_CARD_WHY_DRIVER, 0, 0, 0)); queue(0); HC(hipStreamSynchronize(st));
            say(line(TF_DS_CARD_BY_IGPU)->why == tf_ds_card_fault(TF_DS_CARD_WHY_STOPPED, TF_DS_CARD_AT_PUB, 0, 0), "a round queued after a fault says where it stopped");
        }
        {   // a waiting round must not hold up the iGPU's other streams
            auto busy = [&] { uint32_t it = 200000; void* a[] = {&d_busy, &it}; const double t1 = now(); for (int k = 0; k < 20; ++k) launch(f_busy, 64, a, st2); HC(hipStreamSynchronize(st2)); return (now() - t1) * 1e3; };
            busy(); const double alone = busy(); init(0, 5'000'000'000, 0); publish(1, 16, 1); queue(0); std::this_thread::sleep_for(std::chrono::milliseconds(20)); const double beside = busy(); const bool waiting = !faulted() && *flag(RET, 0, 0) == 0;
            raise(&line(TF_DS_CARD_BY_HOST)->why, tf_ds_card_fault(TF_DS_CARD_WHY_CLOSED, 0, 0, 0)); HC(hipStreamSynchronize(st)); say(waiting && beside < 3 * alone + 20, "a second stream's work beside a waiting round", fmt("%.1f ms alone, %.1f ms beside it", alone, beside));
        }
        for (uint32_t rows : {1u, 2u, 5u, 10u, 16u}) pace(rows);
    }
    printf("%s: %d failures, %.1f s\n", failures ? "FAILED" : "PASSED", failures, now() - t0); return failures != 0;
}
