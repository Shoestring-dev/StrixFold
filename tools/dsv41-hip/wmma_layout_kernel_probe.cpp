// Isolated real EXL3 gate/up kernel comparison. No model, Engram, service or configuration writes.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "abi.h"

#define HIP(x) do { auto rc=(x); if(rc!=hipSuccess){fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(rc));exit(2);} }while(0)
static std::vector<void*> allocations;
static uint64_t allocate(size_t n) {void* p=nullptr;HIP(hipMalloc(&p,n));allocations.push_back(p);return (uint64_t)p;}
template<class T> static uint64_t upload(const std::vector<T>& x) {
    auto p=allocate(x.size()*sizeof(T));HIP(hipMemcpy((void*)p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));return p;
}
static void repeat_pattern(uint64_t p,size_t n,const std::vector<uint32_t>& pattern) {
    const size_t chunk=pattern.size()*4;
    for(size_t offset=0;offset<n;offset+=chunk)HIP(hipMemcpy((void*)(p+offset),pattern.data(),std::min(chunk,n-offset),hipMemcpyHostToDevice));
}
static hipStream_t stream;
static void launch(hipFunction_t f,tf_ds_exl3_pf_args& a) {
    void* params[]={&a};
    HIP(hipModuleLaunchKernel(f,a.maxjobs*(a.i/128),1,1,256,1,1,0,stream,params,nullptr));
}
static double median(std::vector<double> v){std::sort(v.begin(),v.end());return(v[(v.size()-1)/2]+v[v.size()/2])*0.5;}

int main(int argc,char** argv) {
    if(argc!=3){fprintf(stderr,"usage: probe BASELINE.hsaco CANDIDATE.hsaco\n");return 2;}
    HIP(hipSetDevice(0));HIP(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    hipModule_t modules[2];hipFunction_t functions[2];
    for(int i=0;i<2;i++){HIP(hipModuleLoad(&modules[i],argv[i+1]));HIP(hipModuleGetFunction(&functions[i],modules[i],"tf_ds_exl3_pf_experts_gu64_k6"));}
    for(int mode=0;mode<2;mode++){int blocks=0;HIP(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,functions[mode],256,0));printf("{\"kind\":\"occupancy\",\"mode\":%d,\"blocks_per_cu\":%d}\n",mode,blocks);}
    constexpr int E=385,H=5120,I=1152,NMAX=64;
    constexpr size_t weight_bytes=(size_t)(H/16)*(I/16)*24*4; // K3: two 16-bit states packed per32-bit word
    constexpr size_t rowcap=(size_t)E*NMAX,output_bytes=rowcap*I*2;
    const auto weights=allocate(2*E*weight_bytes);
    std::vector<uint32_t> pattern(4*1024*1024);
    uint32_t state=20261205;
    for(auto& word:pattern){state^=state<<13;state^=state>>17;state^=state<<5;word=state;}
    repeat_pattern(weights,2*E*weight_bytes,pattern);
    std::vector<uint64_t> pointers(E),ups(E);
    for(int e=0;e<E;e++){pointers[e]=weights+e*weight_bytes;ups[e]=weights+(E+e)*weight_bytes;}
    tf_ds_exl3_pf_args a{};
    a.gate_ptr=upload(pointers);a.up_ptr=upload(ups);a.down_ptr=a.gate_ptr;
    a.gate_k2=upload(std::vector<int>(E,6));a.up_k2=a.down_k2=a.gate_k2;
    a.suh_g=upload(std::vector<uint16_t>((size_t)E*H,0x3000));a.suh_u=a.suh_g;
    a.svh_g=upload(std::vector<uint16_t>((size_t)E*I,0x3000));a.svh_u=a.svh_g;a.suh_d=a.svh_g;a.svh_d=a.suh_g;
    a.xg=allocate(rowcap*H*2);a.xu=allocate(rowcap*H*2);
    pattern.resize(256*1024);
    for(size_t j=0;j<pattern.size();j++)pattern[j]=((j*13)%2?0xa4002400u:0x2000a000u);
    repeat_pattern(a.xg,rowcap*H*2,pattern);
    for(auto& word:pattern)word^=0x80000000u;
    repeat_pattern(a.xu,rowcap*H*2,pattern);
    const auto out=allocate(output_bytes+128);a.xd=out+64;
    std::vector<int> order(rowcap);for(size_t j=0;j<rowcap;j++)order[j]=j;
    a.order=upload(order);a.jobs=allocate(3*E*sizeof(int));a.e=E;a.d=H;a.i=I;a.ldx=H;a.ldo=H;a.slots=1;a.nmax=64;a.limit=10;
    std::vector<int> jobs(3*E);
    auto shape=[&](int experts,int rows){a.maxjobs=experts;a.r=experts*rows;for(int e=0;e<experts;e++){jobs[3*e]=e;jobs[3*e+1]=e*rows;jobs[3*e+2]=rows;}HIP(hipMemcpy((void*)a.jobs,jobs.data(),jobs.size()*4,hipMemcpyHostToDevice));};
    // Complete outputs plus guard bytes, covering every RB dispatch and both sides of each16-row boundary.
    for(int n:{1,15,16,17,31,32,33,48,49,64}) {
        shape(32,n);const size_t bytes=(size_t)32*n*I*2;
        std::vector<uint8_t> results[2];
        for(int mode=0;mode<2;mode++) {
            HIP(hipMemset((void*)out,0xa7,output_bytes+128));launch(functions[mode],a);HIP(hipStreamSynchronize(stream));
            results[mode].resize(bytes);HIP(hipMemcpy(results[mode].data(),(void*)a.xd,bytes,hipMemcpyDeviceToHost));
            uint8_t guard[64];HIP(hipMemcpy(guard,(void*)out,64,hipMemcpyDeviceToHost));for(auto b:guard)if(b!=0xa7)return 3;
            HIP(hipMemcpy(guard,(void*)(a.xd+bytes),64,hipMemcpyDeviceToHost));for(auto b:guard)if(b!=0xa7)return 4;
        }
        if(results[0]!=results[1]){fprintf(stderr,"Exact kernel mismatch at n=%d\n",n);return 5;}
        size_t finite=0,nonzero=0;
        for(size_t j=0;j<bytes;j+=2){uint16_t value;memcpy(&value,results[0].data()+j,2);finite+=(value&0x7c00)!=0x7c00;nonzero+=(value&0x7fff)!=0;}
        if(finite!=bytes/2||!nonzero)return 6;
        printf("{\"kind\":\"correctness\",\"rows_per_expert\":%d,\"experts\":32,\"bytes\":%zu,\"nonzero\":%zu,\"exact\":true,\"guards\":true}\n",n,bytes,nonzero);fflush(stdout);
    }
    hipEvent_t begin,end;HIP(hipEventCreate(&begin));HIP(hipEventCreate(&end));
    for(int n:{16,32,48,64}) {
        shape(E,n);
        for(int j=0;j<4;j++){launch(functions[j%2],a);}HIP(hipStreamSynchronize(stream));
        std::vector<double> samples[2];
        for(int rep=0;rep<24;rep++)for(int at=0;at<2;at++) {
            int mode=rep%2?1-at:at;HIP(hipEventRecord(begin,stream));launch(functions[mode],a);HIP(hipEventRecord(end,stream));HIP(hipEventSynchronize(end));
            float ms;HIP(hipEventElapsedTime(&ms,begin,end));samples[mode].push_back(ms);
            printf("{\"kind\":\"kernel_sample\",\"rows_per_expert\":%d,\"experts\":%d,\"mode\":%d,\"repetition\":%d,\"milliseconds\":%.9f}\n",n,E,mode,rep,ms);
        }
        printf("{\"kind\":\"kernel_summary\",\"rows_per_expert\":%d,\"baseline_ms\":%.9f,\"candidate_ms\":%.9f,\"time_reduction_percent\":%.5f}\n",n,median(samples[0]),median(samples[1]),100*(1-median(samples[1])/median(samples[0])));fflush(stdout);
    }
    HIP(hipEventDestroy(begin));HIP(hipEventDestroy(end));
    for(auto p:allocations)HIP(hipFree(p));for(auto m:modules)HIP(hipModuleUnload(m));HIP(hipStreamDestroy(stream));return 0;
}
