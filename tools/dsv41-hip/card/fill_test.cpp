// fill_test DIR [--spoil] [--quick]: card_fill.hip's kernels on one iGPU, with CPU threads as the card and the link: every byte that crosses,
// the waits' ends, and the times. No model, no peer, no CUDA. A chunk is queued as fill_api.zig orders it (take, stand-in, give a
// part and layer; layer 20's takes; back), whole, before the first flag is up. One line a check; exit 0 only if all pass.
// --spoil: one bit of one x is flipped behind the check's back; the test must then fail. --quick: fewer counts and rounds
// (build.sh cpu, where the kernels are host code and the times mean nothing).
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "../../../zig/kernels/dsv41_card_fill_slab.h"

#define HC(x) do { hipError_t e_ = (x); if (e_) { printf("driver: %s in %s\n", hipGetErrorString(e_), #x); exit(2); } } while (0)
constexpr uint32_t D = TF_DS_CARD_D, L = TF_DS_FILL_LAYERS, PARTS = TF_DS_FILL_PARTS, PR = TF_DS_FILL_PART_ROWS, BR = TF_DS_FILL_BACK_ROWS;
constexpr size_t XR = D * 2, OR = D * 4, HR = (size_t)TF_DS_FILL_HC * D * 2;
constexpr double LIMIT = 40; // seconds: past it nothing new starts, and the run fails
static uint8_t* H; static void* G;  // the slab, for the host and for the GPU
static hipFunction_t f_take, f_give, f_back, f_stand, f_a, f_b, f_c, f_busy;
static hipStream_t st, st2;
static void *d_x[PARTS], *d_own, *d_h, *d_pre, *d_busy;
static bool spoil = false, quick = false;
static int failures = 0;
static double T0;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool late() { return !quick && now() - T0 > LIMIT; }
static void nap(double ms) { std::this_thread::sleep_for(std::chrono::microseconds((long)(ms * 1000))); }
static uint32_t mix(uint32_t a, uint32_t b) { uint32_t h = a * 2654435761u ^ (b + 0x9e3779b9u) * 2246822519u; h ^= h >> 15; h *= 3266489917u; return h ^ h >> 13; }
static uint32_t* flag(uint32_t off, uint32_t p, uint32_t i) { return (uint32_t*)(H + tf_ds_card_flag_at(off, p, i)); }
static void raise(uint32_t* f, uint32_t e) { __atomic_store_n(f, e, __ATOMIC_RELEASE); }
static bool up(uint32_t* f, uint32_t e) { return tf_ds_card_reached(__atomic_load_n(f, __ATOMIC_ACQUIRE), e); }
static tf_ds_card_slab_fault* line(uint32_t by) { return (tf_ds_card_slab_fault*)(H + TF_DS_CARD_FAULT_OFF) + (by - 1); }
static bool faulted() { for (uint32_t b = 1; b <= 4; ++b) if (__atomic_load_n(&line(b)->why, __ATOMIC_ACQUIRE)) return true; return false; }
static bool wait_flag(uint32_t* f, uint32_t e, double limit = 5) {
    const double t = now();
    for (uint32_t n = 0; !up(f, e); ++n) { if (n % 64 == 63 && (faulted() || now() - t > limit)) return false; __builtin_ia32_pause(); }
    return true;
}
static void say(bool ok, const std::string& what, const std::string& more = "") { printf("%s  %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), more.empty() ? "" : ": ", more.c_str()); if (!ok) ++failures; }
template <class... A> static std::string fmt(const char* f, A... a) { char s[400]; snprintf(s, sizeof s, f, a...); return s; }

// ---- the slab, as fill_slab.zig's Fill has it ----
static void set_flags(uint32_t e) { for (uint32_t off = TF_DS_FILL_XFF_OFF; off <= TF_DS_FILL_BACKF_OFF; off += PARTS * TF_DS_CARD_FLAG_GROUP) for (uint32_t p = 0; p < PARTS; ++p) for (uint32_t i = 0; i <= L; ++i) raise(flag(off, p, i), e); }
static void init(uint32_t rank, uint64_t wait_ns, uint32_t before) {
    memset(H, 0, TF_DS_FILL_XF_OFF); tf_ds_card_slab_head h{}; h.magic = TF_DS_FILL_MAGIC; h.version = TF_DS_FILL_VERSION; h.bytes = TF_DS_FILL_BYTES; h.wait_ns = wait_ns; h.rank = rank;
    memcpy(H, &h, sizeof h); set_flags(before);
}
struct Shape { uint32_t parts, cut[PARTS + 1], back; uint32_t n(uint32_t p) const { return cut[p + 1] - cut[p]; } };
static Shape shape(uint32_t rows, uint32_t back) { // fill_slab.describe
    Shape s{rows >= 1536 ? 3u : 2u, {rows, rows, rows, rows}, back}; const uint32_t steps = (rows + 127) / 128; uint32_t at = 0;
    for (uint32_t p = 0; p < s.parts; ++p) { s.cut[p] = at * 128; at += (steps - at + s.parts - p - 1) / (s.parts - p); }
    return s;
}
static void publish(uint32_t e, const Shape& s) {
    if (e % (1u << 30) == 0) set_flags(e - 1);
    auto* d = (tf_ds_fill_chunk*)(H + TF_DS_FILL_DESC_OFF); tf_ds_fill_chunk x{}; x.epoch = d->epoch; x.rows = s.cut[s.parts]; x.parts = s.parts; x.back_count = s.back; x.back_first = x.rows - s.back; memcpy(x.cut, s.cut, sizeof x.cut);
    memcpy(d, &x, sizeof x); raise(&d->epoch, e);
}

// ---- the values: x from the epoch, layer, part and place; own from every value of x, as fill_stand.hip makes it ----
static uint32_t key(uint32_t e, uint32_t l, uint32_t p) { return mix(e, l * 8 + p); }
static inline uint32_t word(uint32_t k, uint32_t i) { const uint32_t h = (i ^ k) * 2654435761u; return h ^ h >> 16; }
__attribute__((noinline)) static void put(uint32_t* __restrict d, uint32_t k, uint32_t from, uint32_t to) { for (uint32_t i = from; i < to; ++i) d[i] = word(k, i); }
__attribute__((noinline)) static bool is(const uint32_t* d, uint32_t k, uint32_t n) { uint32_t bad = 0; for (uint32_t i = 0; i < n; ++i) bad |= d[i] ^ word(k, i); return bad == 0; }
__attribute__((noinline)) static bool is_own(const uint32_t* d, uint32_t k, uint32_t n) { // n values, two of a word of x
    uint32_t bad = 0;
    for (uint32_t i = 0; i < n / 2; ++i) { const uint32_t w = word(k, i), a = w & 0xffff, b = w >> 16; bad |= d[2 * i] ^ ((a << 16 | a) ^ (2 * i * 2654435761u + k)); bad |= d[2 * i + 1] ^ ((b << 16 | b) ^ ((2 * i + 1) * 2654435761u + k)); }
    return bad == 0;
}
static bool all(const uint8_t* p, size_t n, uint8_t v) { return n == 0 || (p[0] == v && !memcmp(p, p + 1, n - 1)); }
static std::vector<uint8_t> down(void* p, size_t n) { std::vector<uint8_t> v(n); HC(hipMemcpyDtoH(v.data(), p, n)); return v; }
static uint8_t* xf(const Shape& s, uint32_t p) { return H + TF_DS_FILL_XF_OFF + s.cut[p] * XR; }
static uint8_t* own(uint32_t rank, const Shape& s, uint32_t p) { return H + (rank ? TF_DS_FILL_OWN1_OFF : TF_DS_FILL_OWN0_OFF) + s.cut[p] * OR; }
static uint32_t* own_flag(uint32_t rank, uint32_t p, uint32_t l) { return flag(rank ? TF_DS_FILL_OWN1F_OFF : TF_DS_FILL_OWN0F_OFF, p, l); }
static uint32_t* xf_flag(uint32_t p, uint32_t l) { return flag(TF_DS_FILL_XFF_OFF, p, l); }

// ---- the launches, as fill_igpu.zig makes them ----
static void launch(hipFunction_t f, uint32_t grid, uint32_t block, void** a, hipStream_t s = st) { HC(hipModuleLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, s, a, nullptr)); }
static void take(const Shape& s, uint32_t p, uint32_t l) { uint32_t first = s.cut[p]; void* a[] = {&G, &p, &l, &first, &d_x[p]}; launch(f_take, s.n(p), 256, a); }
static void give(uint32_t rank, const Shape& s, uint32_t p, uint32_t l) {
    uint32_t first = s.cut[p], off = rank ? TF_DS_FILL_OWN1_OFF : TF_DS_FILL_OWN0_OFF, fl = rank ? TF_DS_FILL_OWN1F_OFF : TF_DS_FILL_OWN0F_OFF;
    void* a[] = {&G, &p, &l, &first, &off, &fl, &d_own}; launch(f_give, s.n(p), 256, a);
}
static void stand(const Shape& s, uint32_t p, uint32_t k) { void* a[] = {&d_x[p], &d_own, &k}; launch(f_stand, s.n(p), 256, a); }
static void back(uint32_t n) { void* a[] = {&G, &d_h, &d_pre}; launch(f_back, n, 256, a); }
static uint32_t queue(uint32_t rank, uint32_t e, const Shape& s) {
    uint32_t n = 0;
    for (uint32_t l = 0; l <= L; ++l) for (uint32_t p = 0; p < s.parts; ++p) { take(s, p, l); ++n; if (l < L) { stand(s, p, key(e, l, p)); give(rank, s, p, l); n += 2; } }
    if (s.back) { back(s.back); ++n; }
    return n;
}

// Writes without end where the link's receiver would, so that the kernels do not have the memory for themselves.
struct Noise {
    std::atomic<bool> stop{false}; std::thread t;
    Noise(uint32_t rank) : t([this, rank] { uint8_t* to = H + (rank ? TF_DS_FILL_EG1_OFF : TF_DS_FILL_OWN1_OFF); const size_t n = 2 * (size_t)TF_DS_FILL_EG_STEP; for (uint8_t v = 1; !stop; ++v) for (size_t i = 0; i < n && !stop; i += 1 << 18) memset(to + i, v, 1 << 18); }) {}
    ~Noise() { stop = true; t.join(); }
};

struct Withhold { uint32_t p = 9, l = 99; };  // the xf flag nobody raises; l = L + 1: back's
// One chunk, every byte checked; the card starts once all of it is queued.
static bool chunk(uint32_t rank, uint32_t e, const Shape& s, Withhold w = {}) {
    publish(e, s); for (uint32_t p = 0; p < PARTS; ++p) HC(hipMemset(d_x[p], 0xa5, (PR + 1) * XR));
    HC(hipMemset(d_h, 0xa5, (BR + 1) * HR)); HC(hipMemset(d_pre, 0xa5, (BR + 1) * 16)); queue(rank, e, s);
    std::atomic<bool> good{true};
    auto partial = [&](uint32_t p, uint32_t l) {
        if (!wait_flag(own_flag(rank, p, l), e)) return false;
        if (!is_own((uint32_t*)own(rank, s, p), key(e, l, p), s.n(p) * D)) good = false;
        memset(own(rank, s, p), 0x5a, s.n(p) * OR); return true;
    };
    std::thread card([&] {
        for (uint32_t l = 0; l <= L; ++l) for (uint32_t p = 0; p < s.parts; ++p) {
            if (l && !partial(p, l - 1)) return;
            put((uint32_t*)xf(s, p), key(e, l, p), 0, s.n(p) * D / 2);
            if (spoil && l == 7 && p == 1) xf(s, p)[12345] ^= 4;
            if (w.p != p || w.l != l) raise(xf_flag(p, l), e);
        }
        if (!s.back) return;
        put((uint32_t*)(H + TF_DS_FILL_BACK_H_OFF), key(e, 30, 0), 0, s.back * HR / 4); put((uint32_t*)(H + TF_DS_FILL_BACK_PRE_OFF), key(e, 31, 0), 0, s.back * 4);
        if (w.l != L + 1) raise(flag(TF_DS_FILL_BACKF_OFF, 0, 0), e);
    });
    HC(hipStreamSynchronize(st)); card.join();
    if (w.p != 9) return good;
    for (uint32_t p = 0; p < s.parts; ++p) { const size_t n = s.n(p) * XR; const auto x = down(d_x[p], (PR + 1) * XR); if (!is((uint32_t*)x.data(), key(e, L, p), n / 4) || !all(&x[n], x.size() - n, 0xa5)) good = false; }
    const auto h = down(d_h, (BR + 1) * HR), pre = down(d_pre, (BR + 1) * 16); const size_t hn = s.back * HR, pn = s.back * 16;
    if (!is((uint32_t*)h.data(), key(e, 30, 0), hn / 4) || !all(&h[hn], h.size() - hn, 0xa5) || !is((uint32_t*)pre.data(), key(e, 31, 0), pn / 4) || !all(&pre[pn], pre.size() - pn, 0xa5)) good = false;
    return good && !faulted();
}

// ---- checks ----
static void counts(uint32_t rank) { // the second part has every count from 512 to 1,024 rows
    init(rank, 2'000'000'000, 0); std::string bad; uint32_t e = 0, done = 0;
    for (uint32_t n = 512; n <= PR && !late(); n += quick ? 128 : 1, ++done) {
        const Shape s{2, {0, 1024, 1024 + n, 1024 + n}, 0}; const uint32_t l = n % L; publish(++e, s);
        uint8_t* o = own(rank, s, 1); const size_t on = n * OR; memset(o - OR, 0x5a, OR); if (n < PR) memset(o + on, 0x5a, OR);
        put((uint32_t*)xf(s, 1), key(e, l, 1), 0, n * D / 2); HC(hipMemset((uint8_t*)d_x[1] + n * XR, 0xa5, XR));
        take(s, 1, l); stand(s, 1, key(e, l, 1)); give(rank, s, 1, l); raise(xf_flag(1, l), e);
        bool ok = wait_flag(own_flag(rank, 1, l), e) && is_own((uint32_t*)o, key(e, l, 1), n * D);
        HC(hipStreamSynchronize(st)); ok &= all(o - OR, OR, 0x5a) && (n == PR || all(o + on, OR, 0x5a)); const auto tail = down((uint8_t*)d_x[1] + n * XR, XR); ok &= all(tail.data(), XR, 0xa5) && !faulted();
        if (!ok) { bad += " " + std::to_string(n); if (faulted()) break; }
    }
    say(bad.empty() && (quick || done == PR - 511), fmt("rank %u: take and give, each row count from 512 to 1,024", rank), bad.empty() ? fmt("%u counts, every byte and the rows beside", done) : "wrong at" + bad);
}
static void chunks(uint32_t rank, double seconds) {
    init(rank, 5'000'000'000, 0); const uint32_t rows[] = {2048, 1536, 1024, 1535, 1027, 1999, 1793, 1280}; uint32_t e = 0; bool ok = true; const double t = now();
    { Noise noise(rank); do { ok &= chunk(rank, e + 1, shape(rows[e % 8], e % 3 == 2 ? 0 : 128 - e * 37 % 128)); ++e; } while (ok && !late() && now() - t < seconds); }
    say(ok, fmt("rank %u: whole chunks through the same places, 20 layers and the hand-back", rank), fmt("%u chunks beside a thread that writes, every byte", e));
}
static bool fault_is(uint32_t why, uint32_t at, uint32_t p, uint32_t l, uint32_t e) { const auto* f = line(TF_DS_CARD_BY_IGPU); return f->why == tf_ds_card_fault(why, at, p, l) && f->epoch == e; }
static void withheld(const char* what, Withhold w) {
    const uint32_t e = 9; const Shape s = shape(2048, 100); init(1, 150'000'000, e - 1); const double t = now(); bool ok = chunk(1, e, s, w); const double ms = (now() - t) * 1e3;
    const bool is_back = w.l > L; ok &= is_back ? fault_is(TF_DS_CARD_WHY_TIMEOUT, TF_DS_FILL_AT_BACK, 0, L, e) : fault_is(TF_DS_CARD_WHY_TIMEOUT, TF_DS_FILL_AT_XF, w.p, w.l, e);
    for (uint32_t l = 0; l < L; ++l) for (uint32_t p = 0; p < s.parts; ++p) ok &= up(own_flag(1, p, l), e) == (l * PARTS + p < w.l * PARTS + w.p);  // partials up to the flag, none from it on
    if (!is_back && w.l) { const auto x = down(d_x[w.p], s.n(w.p) * XR); ok &= is((uint32_t*)x.data(), key(e, w.l - 1, w.p), (uint32_t)x.size() / 4); }  // still the layer before's
    if (!is_back) ok &= all(own(1, s, w.p), s.n(w.p) * OR, 0x5a);
    const auto h = down(d_h, BR * HR), pre = down(d_pre, BR * 16); ok &= all(h.data(), h.size(), 0xa5) && all(pre.data(), pre.size(), 0xa5) && ms > 145 && (quick || ms < 2000);
    say(ok, what, fmt("fault word 0x%08x, ended after %.0f ms (limit 150)", line(TF_DS_CARD_BY_IGPU)->why, ms));
}
static void others() { // another writer's fault, 50 ms into a wait of 5 s, then before the first launch
    const Shape s = shape(2048, 100);
    for (uint32_t by : {TF_DS_CARD_BY_HOST, TF_DS_CARD_BY_CARD, TF_DS_CARD_BY_LINK}) for (bool first : {false, true}) {
        init(1, 5'000'000'000, 0); publish(1, s); auto hit = [&] { raise(&line(by)->why, tf_ds_card_fault(TF_DS_CARD_WHY_PEER, 0, 0, 0)); };
        if (first) hit();
        const uint32_t n = queue(1, 1, s); if (!first) { nap(50); hit(); }
        const double a = now(); HC(hipStreamSynchronize(st)); const double ms = (now() - a) * 1e3; bool ok = (quick || ms < 300) && fault_is(TF_DS_CARD_WHY_STOPPED, TF_DS_FILL_AT_XF, 0, 0, 1);
        for (uint32_t l = 0; l < L; ++l) for (uint32_t p = 0; p < 3; ++p) ok &= *own_flag(1, p, l) == 0;
        say(ok, first ? "a chunk queued after another's fault" : "another's fault ends a chunk's waits", fmt("writer %u, %.1f ms for the %u launches", by, ms, n));
    }
}

// ---- times ----
static double pct(std::vector<double> v, double p) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[(size_t)(p * (double)(v.size() - 1))]; }
template <class F> static double each(F f) { // ms a launch, back to back, nothing to wait for; the median of 5 runs
    std::vector<double> v; const int n = quick ? 2 : 24;
    for (int k = 0; k < (quick ? 1 : 6); ++k) { HC(hipStreamSynchronize(st)); const double t = now(); for (int i = 0; i < n; ++i) f(); HC(hipStreamSynchronize(st)); if (k || quick) v.push_back((now() - t) * 1e3 / n); }
    return pct(v, .5);
}
static void times(bool beside) {
    init(0, 2'000'000'000, 0); uint32_t e = 1; Noise* noise = beside ? new Noise(0) : nullptr; const char* where = beside ? "beside a writing thread" : "alone";
    for (uint32_t n : {512u, 640u, 768u, 1024u}) {
        const Shape s{2, {0, n, 2 * n, 2 * n}, 128}; publish(e, s); set_flags(e);
        const double a = each([&] { take(s, 0, 0); }), b = each([&] { give(0, s, 0, 0); });
        // as the card sees it: from x's flag to own0's, both kernels queued before (no stand-in between)
        std::vector<double> rt;
        for (int k = 0; k < (quick ? 2 : 40); ++k) { publish(++e, s); take(s, 0, 0); give(0, s, 0, 0); nap(.3); const double t = now(); raise(xf_flag(0, 0), e); if (!wait_flag(own_flag(0, 0, 0), e)) { say(false, "times", "a flag did not come"); break; } rt.push_back((now() - t) * 1e3); }
        HC(hipStreamSynchronize(st));
        printf("time  %4u rows, %s: take %.3f ms (%.0f GB/s), give %.3f ms (%.0f GB/s), sum %.3f; from xf's flag to own0's: median %.3f, p95 %.3f, worst %.3f%s\n", n, where, a, n * XR / a * 1e-6, b, n * OR / b * 1e-6, a + b, pct(rt, .5), pct(rt, .95), pct(rt, 1),
               n == 1024 ? a + b <= 1 ? "  -> within the aim of 1 ms" : "  -> ABOVE the aim of 1 ms" : "");
    }
    publish(++e, {2, {0, 1024, 2048, 2048}, 128}); set_flags(e); const double c = each([&] { back(128); });
    printf("time  back, 128 rows, %s: %.3f ms (%.0f GB/s)\n", where, c, 128 * (HR + 16) / c * 1e-6);
    delete noise; if (faulted()) say(false, "times", "a fault was set");
}
static void widths() { // the same bytes with other blocks and accesses, no waits: is there a faster shape?
    void *x = (uint8_t*)G + TF_DS_FILL_XF_OFF, *o = (uint8_t*)G + TF_DS_FILL_OWN0_OFF;
    auto t = [&](hipFunction_t f, uint32_t grid, uint32_t block, void* to, void* from) { return each([&] { void* a[] = {&to, &from}; launch(f, grid, block, a); }); };
    printf("width 10.5 MB in:  128 threads x 16 B, 1,024 blocks %.3f ms; 256 x 16 B, 512 blocks %.3f; 256 x 8 B, 8 rows a block, 128 blocks %.3f; from device memory (256 x 16 B) %.3f\n", t(f_a, 1024, 128, d_own, x), t(f_b, 512, 256, d_own, x), t(f_c, 128, 256, d_own, x), t(f_b, 512, 256, d_own, d_x[0]));
    printf("width 21 MB out:   128 threads x 16 B, 2,048 blocks %.3f ms; 256 x 16 B, 1,024 blocks %.3f; 256 x 8 B, 4 rows a block, 256 blocks %.3f\n", t(f_a, 2048, 128, o, d_own), t(f_b, 1024, 256, o, d_own), t(f_c, 256, 256, o, d_own));
}
static void second_stream() { // what a waiting take leaves of the iGPU to another stream
    auto busy = [&] { uint32_t it = quick ? 200 : 200000; void* a[] = {&d_busy, &it}; const double t = now(); for (int k = 0; k < 10; ++k) launch(f_busy, 64, 256, a, st2); HC(hipStreamSynchronize(st2)); return (now() - t) * 1e3; };
    const Shape s = shape(2048, 0); busy(); const double alone = busy(); init(0, 5'000'000'000, 0); publish(1, s); take(s, 0, 0); nap(20);
    std::thread later([&] { nap(300); raise(xf_flag(0, 0), 1); }); const double beside = busy(); later.join(); HC(hipStreamSynchronize(st));
    say(!faulted(), "another stream's work beside a take that waits 300 ms ends", fmt("%.1f ms alone, %.1f beside it (300 or more: the waiting take holds the whole iGPU)", alone, beside));
}

int main(int c, char** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0); const std::string dir = c > 1 ? v[1] : "."; T0 = now(); for (int i = 2; i < c; ++i) { spoil |= !strcmp(v[i], "--spoil"); quick |= !strcmp(v[i], "--quick"); }
    HC(hipInit(0)); hipDeviceProp_t p; HC(hipGetDeviceProperties(&p, 0)); printf("device: %s %s\n", p.name, p.gcnArchName);
    H = (uint8_t*)mmap(nullptr, TF_DS_FILL_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0); if (H == MAP_FAILED) { perror("mmap"); return 2; }
    HC(hipHostRegister(H, TF_DS_FILL_BYTES, hipHostRegisterMapped)); HC(hipHostGetDevicePointer(&G, H, 0)); printf("the slab: %u bytes registered\n", TF_DS_FILL_BYTES);
    hipModule_t m, m2; HC(hipModuleLoad(&m, (dir + "/card_fill.hsaco").c_str())); HC(hipModuleLoad(&m2, (dir + "/fill_stand.hsaco").c_str()));
    HC(hipModuleGetFunction(&f_take, m, "tf_ds_card_fill_take")); HC(hipModuleGetFunction(&f_give, m, "tf_ds_card_fill_give")); HC(hipModuleGetFunction(&f_back, m, "tf_ds_card_fill_back"));
    HC(hipModuleGetFunction(&f_stand, m2, "fill_test_stand")); HC(hipModuleGetFunction(&f_busy, m2, "fill_test_busy"));
    HC(hipModuleGetFunction(&f_a, m2, "fill_test_copy16x128")); HC(hipModuleGetFunction(&f_b, m2, "fill_test_copy16x256")); HC(hipModuleGetFunction(&f_c, m2, "fill_test_copy8x256"));
    HC(hipStreamCreate(&st)); HC(hipStreamCreate(&st2));
    for (auto& x : d_x) HC(hipMalloc(&x, (PR + 1) * XR));
    HC(hipMalloc(&d_own, PR * OR)); HC(hipMalloc(&d_h, (BR + 1) * HR)); HC(hipMalloc(&d_pre, (BR + 1) * 16)); HC(hipMalloc(&d_busy, 1 << 20));
    HC(hipMemset(d_own, 0, PR * OR));

    if (spoil) { init(0, 5'000'000'000, 0); say(chunk(0, 1, shape(2048, 128)), "a chunk with one bit flipped"); }
    else {
        times(false); times(true); widths();
        withheld("x never published (part 1, layer 3)", {1, 3}); withheld("x never published (part 2, layer 20)", {2, 20}); withheld("no hand-back", {0, L + 1});
        others(); second_stream();
        { init(0, 5'000'000'000, 0xfffffffdu); bool ok = true; for (uint32_t k = 0; k < 4; ++k) ok &= chunk(0, 0xfffffffeu + k, shape(1024, 1)); say(ok, "the epoch's wrap: chunks 0xfffffffe to 1, after those faults"); }
        for (uint32_t rank = 0; rank < 2; ++rank) counts(rank);
        for (uint32_t rank = 0; rank < 2; ++rank) chunks(rank, quick ? 0 : 5);
        if (late()) say(false, "time", "past the limit: something above was cut short");
    }
    printf("%s: %d failures, %.1f s\n", failures ? "FAILED" : "PASSED", failures, now() - T0); fflush(stdout); _exit(failures != 0);
}
