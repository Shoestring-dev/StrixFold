// Read-only Engram replay; legacy positional arguments retain buffered behavior.
// Direct I/O bypasses the OS page cache per row; it is diagnostic, not an engine policy.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

using Clock = std::chrono::steady_clock;
struct alignas(64) Stats {
    uint64_t calls = 0, bytes = 0;
    std::array<uint64_t, 256> hist{};
};
struct Job {
    int fw, fs; uint64_t bw, bs; size_t rw, rs;
    const std::vector<int64_t>* ids; const std::vector<size_t>* tasks;
    std::vector<uint8_t>* w; std::vector<uint8_t>* s;
    bool direct = false, latency = false;
    std::atomic<size_t> next{0}; std::atomic<int> failure{0};
};
static unsigned bucket(uint64_t ns) {
    ns = std::max(uint64_t(1), ns);
    unsigned e = 63u - unsigned(__builtin_clzll(ns));
    uint64_t base = uint64_t(1) << e;
    return e * 4 + unsigned((ns - base) / std::max(uint64_t(1), base / 4));
}
static uint64_t percentile(const Stats& s, double q) {
    uint64_t count = std::accumulate(s.hist.begin(), s.hist.end(), uint64_t(0));
    if (!count) return 0;
    uint64_t target = std::max(uint64_t(1), uint64_t(count * q + .999999));
    uint64_t at = 0;
    for (size_t i = 0; i < s.hist.size(); ++i) {
        at += s.hist[i];
        if (at >= target) return (uint64_t(1) << (i / 4)) +
            std::max(uint64_t(1), (uint64_t(1) << (i / 4)) / 4) * (i % 4 + 1);
    }
    return UINT64_MAX;
}
static bool read_all(int fd, uint8_t* out, size_t n, uint64_t off, Stats& st) {
    while (n) {
        ssize_t got = pread(fd, out, n, off); ++st.calls;
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        st.bytes += uint64_t(got); out += got; n -= size_t(got); off += uint64_t(got);
    }
    return true;
}
static bool row_read(Job& j, int fd, uint8_t* out, size_t n, uint64_t off, void* scratch, Stats& st) {
    Clock::time_point start;
    if (j.latency) start = Clock::now();
    bool ok;
    if (j.direct) {
        const uint64_t base = off & ~uint64_t(4095);
        const size_t lead = size_t(off - base), span = (lead + n + 4095) & ~size_t(4095);
        ssize_t got;
        do { got = pread(fd, scratch, span, base); ++st.calls; } while (got < 0 && errno == EINTR);
        ok = got >= 0 && size_t(got) >= lead + n;
        if (got > 0) st.bytes += uint64_t(got);
        if (ok) std::memcpy(out, static_cast<uint8_t*>(scratch) + lead, n);
    } else ok = read_all(fd, out, n, off, st);
    if (j.latency) {
        uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        ++st.hist[std::min(unsigned(255), bucket(ns))];
    }
    return ok;
}
static void work(Job& j, Stats& st, void* scratch) {
    for (;;) {
        size_t t = j.next.fetch_add(1, std::memory_order_relaxed);
        if (t >= j.tasks->size()) break;
        size_t i = (*j.tasks)[t]; uint64_t id = (*j.ids)[i];
        if (!row_read(j, j.fw, j.w->data() + i*j.rw, j.rw, j.bw + id*j.rw, scratch, st) ||
            !row_read(j, j.fs, j.s->data() + i*j.rs, j.rs, j.bs + id*j.rs, scratch, st))
            j.failure.store(errno ? errno : EIO);
    }
}
struct Pool {
    std::mutex mu; std::condition_variable wake, done; std::vector<std::thread> th;
    std::vector<Stats> stats; std::vector<void*> scratch;
    size_t epoch = 0, finished = 0; bool stop = false; Job* job = nullptr;
    explicit Pool(size_t n): stats(n+1), scratch(n+1, nullptr) {
        for (auto& p : scratch) if (posix_memalign(&p, 4096, 8192)) throw std::bad_alloc();
        for (size_t k = 0; k < n; ++k) th.emplace_back([this,k] {
            size_t seen = 0;
            for (;;) {
                std::unique_lock<std::mutex> l(mu);
                wake.wait(l, [&]{return stop || epoch != seen;}); if (stop) return;
                seen = epoch; Job* j = job; l.unlock(); work(*j, stats[k], scratch[k]);
                l.lock(); ++finished; done.notify_one();
            }
        });
    }
    Stats run(Job& j) {
        { std::lock_guard<std::mutex> l(mu); job = &j; finished = 0; for(auto& s:stats)s={}; ++epoch; }
        wake.notify_all(); work(j, stats.back(), scratch.back());
        std::unique_lock<std::mutex> l(mu); done.wait(l, [&]{return finished == th.size();}); job = nullptr;
        if (j.failure.load()) throw std::runtime_error("pread failed errno=" + std::to_string(j.failure.load()));
        Stats total;
        for (auto& s : stats) { total.calls += s.calls; total.bytes += s.bytes;
            for (size_t i=0;i<s.hist.size();++i) total.hist[i] += s.hist[i]; }
        return total;
    }
    ~Pool() {
        { std::lock_guard<std::mutex> l(mu); stop = true; } wake.notify_all();
        for (auto& t : th) t.join(); for (auto p:scratch) free(p);
    }
};
static uint64_t physical_reads() {
    std::ifstream f("/proc/self/io"); std::string k; uint64_t v;
    while (f >> k >> v) if (k == "read_bytes:") return v; return 0;
}
static double cpu_seconds() {
    rusage u{}; getrusage(RUSAGE_SELF, &u);
    return u.ru_utime.tv_sec + u.ru_stime.tv_sec + (u.ru_utime.tv_usec + u.ru_stime.tv_usec)*1e-6;
}
static uint64_t hash(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s) {
    uint64_t h=14695981039346656037ull;
    for(auto x:w){h^=x;h*=1099511628211ull;} for(auto x:s){h^=x;h*=1099511628211ull;} return h;
}
int main(int argc,char** argv) try {
    if(argc<12) throw std::runtime_error("weight_file base_w row_w scale_file base_s row_s table_rows ids_file workers policy modes_csv [--io-mode buffered|direct] [--latency] [--dump-output NEW_FILE] [--verify-buffered]");
    bool direct=false, latency=false, verify=false; std::string dump;
    for(int a=12;a<argc;++a) {
        std::string opt=argv[a];
        if(opt=="--latency") latency=true;
        else if(opt=="--verify-buffered") verify=true;
        else if(opt=="--io-mode" && a+1<argc) { std::string m=argv[++a];
            if(m!="direct" && m!="buffered") throw std::runtime_error("bad I/O mode"); direct=m=="direct"; }
        else if(opt=="--dump-output" && a+1<argc) dump=argv[++a];
        else throw std::runtime_error("unknown option");
    }
    std::string policy=argv[10]; bool separate=policy.find("-separate")!=std::string::npos;
    int flags=O_RDONLY|O_CLOEXEC|(direct?O_DIRECT:0);
    int fw=open(argv[1],flags), fs=(!separate && std::string(argv[1])==argv[4])?fw:open(argv[4],flags);
    if(fw<0 || fs<0) throw std::runtime_error("open failed errno="+std::to_string(errno));
    uint64_t bw=std::stoull(argv[2]),bs=std::stoull(argv[5]),nr=std::stoull(argv[7]);
    size_t rw=std::stoul(argv[3]),rs=std::stoul(argv[6]),workers=std::stoul(argv[9]);
    if(workers>64 || !rw || rw>4096 || !rs || rs>256 || !nr) throw std::runtime_error("unbounded test");
    if(policy=="random" || policy=="random-separate") {
        if(posix_fadvise(fw,0,0,POSIX_FADV_RANDOM)||posix_fadvise(fs,0,0,POSIX_FADV_RANDOM)) throw std::runtime_error("fadvise failed");
    } else if(policy!="normal" && policy!="normal-separate") throw std::runtime_error("policy");
    std::ifstream f(argv[8],std::ios::binary|std::ios::ate);
    auto endpos=f.tellg(); if(endpos<=0 || uint64_t(endpos)%8 || uint64_t(endpos)>8*200000) throw std::runtime_error("ids size");
    std::vector<int64_t> ids(size_t(endpos)/8); f.seekg(0); f.read(reinterpret_cast<char*>(ids.data()),endpos);
    if(!f) throw std::runtime_error("ids read");
    for(auto id:ids) if(id<0 || uint64_t(id)>=nr) throw std::runtime_error("id out of bounds");
    // Account for physical pages independently of row IDs; scale pages often repeat.
    std::unordered_set<uint64_t> pages;
    struct stat sw{},ss{}; if(fstat(fw,&sw)||fstat(fs,&ss)) throw std::runtime_error("fstat failed");
    bool same=sw.st_dev==ss.st_dev && sw.st_ino==ss.st_ino;
    for(auto id:ids) for(int col=0;col<2;++col) {
        uint64_t off=(col?bs:bw)+uint64_t(id)*(col?rs:rw), len=col?rs:rw;
        for(uint64_t p=off/4096;p<=(off+len-1)/4096;++p) pages.insert((p<<1)|uint64_t(col && !same));
    }
    std::vector<uint8_t> w(ids.size()*rw),s(ids.size()*rs),want_w,want_s;
    Pool pool(workers); std::stringstream list(argv[11]); std::string mode; size_t trial=0;
    std::vector<std::string> output;
    while(std::getline(list,mode,',')) {
        auto prep=Clock::now(); double cpu0=cpu_seconds();
        std::vector<size_t> order(ids.size()); std::iota(order.begin(),order.end(),0);
        if(mode!="original") {
            if(mode=="dedup") {
                std::unordered_set<int64_t> seen; std::vector<size_t> unique;
                for(auto i:order) if(seen.insert(ids[i]).second) unique.push_back(i); order.swap(unique);
            } else if(mode=="sorted" || mode=="striped") {
                std::sort(order.begin(),order.end(),[&](size_t a,size_t b){return ids[a]<ids[b] || (ids[a]==ids[b] && a<b);});
                order.erase(std::unique(order.begin(),order.end(),[&](size_t a,size_t b){return ids[a]==ids[b];}),order.end());
                if(mode=="striped") {
                    std::vector<size_t> spread; size_t width=64,per=(order.size()+width-1)/width;
                    for(size_t j=0;j<per;j++) for(size_t k=0;k<width;k++) if(k*per+j<order.size()) spread.push_back(order[k*per+j]);
                    order.swap(spread);
                }
            } else throw std::runtime_error("mode");
        }
        auto prepared=Clock::now(); uint64_t before=physical_reads();
        Job j{fw,fs,bw,bs,rw,rs,&ids,&order,&w,&s,direct,latency}; Stats st=pool.run(j);
        auto read_done=Clock::now();
        if(mode!="original") {
            std::vector<size_t> sorted(ids.size()); std::iota(sorted.begin(),sorted.end(),0);
            std::sort(sorted.begin(),sorted.end(),[&](size_t a,size_t b){return ids[a]<ids[b] || (ids[a]==ids[b] && a<b);});
            size_t src=sorted[0];
            for(size_t k=1;k<sorted.size();k++) {size_t i=sorted[k]; if(ids[i]!=ids[src])src=i;else {
                std::memcpy(w.data()+i*rw,w.data()+src*rw,rw); std::memcpy(s.data()+i*rs,s.data()+src*rs,rs);}}
        }
        auto end=Clock::now(); uint64_t physical=physical_reads()-before; double cpu=cpu_seconds()-cpu0;
        if(trial && (w!=want_w || s!=want_s)) throw std::runtime_error("output mismatch");
        if(!trial){want_w=w;want_s=s;}
        auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
        std::ostringstream o;
        o<<"{\"mode\":\""<<mode<<"\",\"policy\":\""<<policy<<"\",\"trial\":"<<trial++<<",\"shared_descriptor\":"<<(fw==fs?"true":"false")
         <<",\"workers\":"<<workers<<",\"rows\":"<<ids.size()<<",\"read_rows\":"<<order.size()<<",\"physical_read_bytes\":"<<physical
         <<",\"logical_read_bytes\":"<<order.size()*(rw+rs)<<",\"prepare_ms\":"<<ms(prep,prepared)<<",\"read_ms\":"<<ms(prepared,read_done)
         <<",\"restore_ms\":"<<ms(read_done,end)<<",\"total_ms\":"<<ms(prep,end)<<",\"cpu_seconds\":"<<cpu<<",\"output_fnv64\":"<<hash(w,s)
         <<",\"exact_within_invocation\":true,\"io_mode\":\""<<(direct?"direct":"buffered")<<"\",\"pread_calls\":"<<st.calls
         <<",\"pread_returned_bytes\":"<<st.bytes<<",\"unique_pages\":"<<pages.size()<<",\"latency_enabled\":"<<(latency?"true":"false")
         <<",\"latency_p50_ns_upper\":"<<percentile(st,.50)<<",\"latency_p95_ns_upper\":"<<percentile(st,.95)
         <<",\"latency_p99_ns_upper\":"<<percentile(st,.99)<<",\"verified_buffered_after_timing\":"<<(verify?"true":"false")<<"}";
        output.push_back(o.str());
    }
    if(output.empty()) throw std::runtime_error("empty modes");
    if(verify) {
        int vw=open(argv[1],O_RDONLY|O_CLOEXEC),vs=open(argv[4],O_RDONLY|O_CLOEXEC); Stats st;
        if(vw<0||vs<0)throw std::runtime_error("reference open failed");
        std::vector<uint8_t> a(rw),b(rs);
        for(size_t i=0;i<ids.size();++i) {
            if(!read_all(vw,a.data(),rw,bw+uint64_t(ids[i])*rw,st)||!read_all(vs,b.data(),rs,bs+uint64_t(ids[i])*rs,st) ||
               std::memcmp(a.data(),w.data()+i*rw,rw)||std::memcmp(b.data(),s.data()+i*rs,rs)) throw std::runtime_error("independent buffered reference mismatch");
        } close(vw);close(vs);
    }
    if(!dump.empty()) {
        int fd=open(dump.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        if(fd<0)throw std::runtime_error("output file must be new");
        for(auto* bytes:{&w,&s}) {size_t at=0;while(at<bytes->size()){ssize_t n=write(fd,bytes->data()+at,bytes->size()-at);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("output write failed");at+=size_t(n);}}
        close(fd);
    }
    for(auto& line:output)std::cout<<line<<'\n';
    if(fs!=fw)close(fs);close(fw);return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
