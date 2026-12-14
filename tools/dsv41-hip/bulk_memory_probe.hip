// GPU-direct visibility/lifetime gate; run only with both models unloaded.
#define main legacy_memory_probe_main
#include "rdma_memory_probe.hip"
#undef main

__global__ void verify_guard(const uint32_t* p,size_t words,size_t offset,size_t count,uint32_t rank,uint32_t seq,unsigned* bad) {
    unsigned b=0;
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<words;i+=size_t(gridDim.x)*blockDim.x)
        if((i<offset || i>=offset+count) && p[i]!=pattern(rank,seq,i))++b;
    if(b)atomicAdd(bad,b);
}
struct DirectRegion {
    void* base=nullptr; int fd=-1; ibv_mr* mr=nullptr;
    DirectRegion(Nic& nic,size_t n) {
        hip(hipMalloc(&base,n)); uint64_t offset=0;
        check(hsa_amd_portable_export_dmabuf(base,n,&fd,&offset)==HSA_STATUS_SUCCESS,"HSA export");
        mr=ibv_reg_dmabuf_mr(nic.pd,offset,n,(uint64_t)base,fd,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);
        check(mr,"DMA-BUF registration");
    }
    ~DirectRegion() {if(mr)ibv_dereg_mr(mr);if(fd>=0)hsa_amd_portable_close_dmabuf(fd);if(base)hipFree(base);}
};
static void wait_event(hipEvent_t e) {
    auto start=Clock::now();
    for(;;){auto r=hipEventQuery(e);if(r==hipSuccess)return;check(r==hipErrorNotReady,"event query");check(us(start)<30000000,"event deadline");}
}
int main(int argc,char** argv) {
    try {
        check(argc==4,"usage: bulk-memory-probe RANK DEVICE PORT");
        int rank=atoi(argv[1]),fd=control(rank,atoi(argv[3]));hip(hipSetDevice(0));Nic nic(argv[2],fd);
        const size_t allocation=80*1024*1024+128*1024;
        hipStream_t stream;hip(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        hipEvent_t producer,consumed;
        hip(hipEventCreateWithFlags(&producer,hipEventDisableTiming|hipEventReleaseToSystem));
        hip(hipEventCreateWithFlags(&consumed,hipEventDisableTiming|hipEventReleaseToSystem));
        unsigned* bad=nullptr;hip(hipMalloc(&bad,sizeof(unsigned)));
        void *local_tx=nullptr,*local_rx=nullptr;hip(hipMalloc(&local_tx,allocation));hip(hipMalloc(&local_rx,allocation));
        uint32_t seq=1;unsigned cases=0;
        for(const char* mode:{"rdma_dma","rdma_dmabuf"}) {
            bool direct=std::string(mode)=="rdma_dmabuf";
            // Same finite buffer lifecycle as the intended engine, with no new registration per iteration.
            Buffer host_tx(nic,"host-register-shared",allocation),host_rx(nic,"host-register-shared",allocation);
            check(host_tx.mr&&host_rx.mr,"pinned host registration");
            DirectRegion device_tx(nic,allocation),device_rx(nic,allocation);
            auto tx_gpu=(uint8_t*)(direct?device_tx.base:local_tx);
            auto rx_gpu=(uint8_t*)(direct?device_rx.base:local_rx);
            for(size_t offset:{size_t(0),size_t(256),size_t(4096-256),size_t(65536+256)})
             for(size_t bytes:{size_t(64),size_t(4096),size_t(4*1024*1024-4),size_t(4*1024*1024+4),size_t(20*1024*1024),size_t(40*1024*1024),size_t(80*1024*1024)}) {
                std::vector<double> total,transfer;auto cpu=cpu_us();auto wall=Clock::now();
                Info mine{};mine.address=(uint64_t)(direct?rx_gpu+offset:(uint8_t*)host_rx.host+offset);mine.rkey=direct?device_rx.mr->rkey:host_rx.mr->rkey;
                auto peer=exchange(fd,mine);
                for(int rep=0;rep<12;++rep) {
                    ++seq;auto start=Clock::now();hip(hipMemsetAsync(bad,0,sizeof(unsigned),stream));
                    produce<<<80,256,0,stream>>>((uint32_t*)rx_gpu,allocation/4,rank,seq-1);
                    verify<<<80,256,0,stream>>>((uint32_t*)rx_gpu,allocation/4,rank,seq-1,bad); // prime receiver caches
                    produce<<<80,256,0,stream>>>((uint32_t*)(tx_gpu+offset),bytes/4,rank,seq);
                    if(!direct)hip(hipMemcpyAsync((uint8_t*)host_tx.host+offset,tx_gpu+offset,bytes,hipMemcpyDeviceToHost,stream));
                    hip(hipEventRecord(producer,stream));wait_event(producer);
                    // A receiver is safe only after its GPU's cache-prime/previous-use fence, independently of the sender.
                    check(exchange(fd,seq)==seq,"receiver READY");
                    auto net=Clock::now();nic.transfer(direct?tx_gpu+offset:(uint8_t*)host_tx.host+offset,direct?device_tx.mr:host_tx.mr,peer,bytes,seq);double net_us=us(net);
                    if(!direct)hip(hipMemcpyAsync(rx_gpu+offset,(uint8_t*)host_rx.host+offset,bytes,hipMemcpyHostToDevice,stream));
                    verify<<<80,256,0,stream>>>((uint32_t*)(rx_gpu+offset),bytes/4,1-rank,seq,bad);
                    verify_guard<<<80,256,0,stream>>>((uint32_t*)rx_gpu,allocation/4,offset/4,bytes/4,rank,seq-1,bad);
                    hip(hipGetLastError());unsigned errors=0;hip(hipMemcpyAsync(&errors,bad,sizeof(errors),hipMemcpyDeviceToHost,stream));
                    hip(hipEventRecord(consumed,stream));wait_event(consumed);check(errors==0,"GPU payload/cache/redzone verification");
                    double elapsed=us(start);check(exchange(fd,seq)==seq,"consumer release");
                    if(rep>=2){total.push_back(elapsed);transfer.push_back(net_us);}
                }
                ++cases;
                printf("{\"kind\":\"async_visibility\",\"mode\":\"%s\",\"rank\":%d,\"bytes\":%zu,\"offset\":%zu,\"reps\":10,\"gpu_errors\":0,\"median_total_us\":%.3f,\"median_rdma_us\":%.3f,\"cpu_us\":%.3f,\"wall_us\":%.3f,\"limits\":\"Includes GPU cache priming/verification and READY; not engine throughput\"}\n",mode,rank,bytes,offset,median(total),median(transfer),cpu_us()-cpu,us(wall));fflush(stdout);
             }
        }
        hip(hipStreamSynchronize(stream));hipFree(local_tx);hipFree(local_rx);hipFree(bad);hipEventDestroy(producer);hipEventDestroy(consumed);hipStreamDestroy(stream);close(fd);
        printf("{\"kind\":\"complete\",\"rank\":%d,\"cases\":%u,\"gpu_errors\":0}\n",rank,cases);return 0;
    }catch(const std::exception& e){fprintf(stderr,"bulk memory probe: %s\n",e.what());return 1;}
}
