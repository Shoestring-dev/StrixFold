// Isolated two-node capability/correctness probe. Never run beside a loaded model.
// GPU produces each pattern and verifies its peer's entire received buffer on every iteration.
#include <hip/hip_runtime.h>
#include <hsa/hsa_ext_amd.h>
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/resource.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double us(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now()-t).count(); }
static void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
static void hip(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
static double cpu_us() { rusage r{}; getrusage(RUSAGE_SELF,&r); return (r.ru_utime.tv_sec+r.ru_stime.tv_sec)*1e6+r.ru_utime.tv_usec+r.ru_stime.tv_usec; }
static void io_all(int fd, void* p, size_t n, bool write) {
    auto b = static_cast<char*>(p);
    while (n) { ssize_t k = write ? send(fd,b,n,MSG_NOSIGNAL) : recv(fd,b,n,0); if(k<0 && errno==EINTR)continue;
        check(k>0,"control socket closed or timed out"); b+=k; n-=k; }
}
template<class T> static T exchange(int fd, T mine) { T peer{}; io_all(fd,&mine,sizeof(mine),true); io_all(fd,&peer,sizeof(peer),false); return peer; }
static int control(int rank, int port) {
    int fd=socket(AF_INET,SOCK_STREAM,0); check(fd>=0,"socket"); timeval timeout{60,0};
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout)); setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
    sockaddr_in a{}; a.sin_family=AF_INET; a.sin_port=htons(port); inet_pton(AF_INET,"10.44.0.1",&a.sin_addr);
    if(rank==0) { int yes=1; setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes)); check(bind(fd,(sockaddr*)&a,sizeof(a))==0,"bind");
        check(listen(fd,1)==0,"listen"); int peer=accept(fd,nullptr,nullptr); close(fd); check(peer>=0,"accept"); fd=peer;
        setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout)); setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
    } else { bool connected=false; for(int i=0;i<300;++i) { if(connect(fd,(sockaddr*)&a,sizeof(a))==0) { connected=true; break; } usleep(100000); } check(connected,"connect"); }
    return fd;
}

struct Info { uint64_t address; uint32_t rkey, qpn, psn, mtu; ibv_gid gid; };
struct Nic {
    ibv_context* ctx=nullptr; ibv_pd* pd=nullptr; ibv_cq *sq=nullptr,*rq=nullptr; ibv_qp* qp=nullptr; Info local{};
    Nic(const char* name, int fd) {
        int n=0; ibv_device** list=ibv_get_device_list(&n); check(list,"device list");
        for(int i=0;i<n;++i)if(!strcmp(name,ibv_get_device_name(list[i])))ctx=ibv_open_device(list[i]); ibv_free_device_list(list); check(ctx,"open device");
        pd=ibv_alloc_pd(ctx); check(pd,"alloc pd"); sq=ibv_create_cq(ctx,64,nullptr,nullptr,0); rq=ibv_create_cq(ctx,64,nullptr,nullptr,0); check(sq&&rq,"create cq");
        ibv_qp_init_attr init{}; init.send_cq=sq; init.recv_cq=rq; init.qp_type=IBV_QPT_RC;
        init.cap.max_send_wr=32; init.cap.max_recv_wr=32; init.cap.max_send_sge=1; init.cap.max_recv_sge=1;
        qp=ibv_create_qp(pd,&init); check(qp,"create qp");
        ibv_qp_attr a{}; a.qp_state=IBV_QPS_INIT; a.port_num=1; a.pkey_index=0; a.qp_access_flags=IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE;
        check(ibv_modify_qp(qp,&a,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS)==0,"qp INIT");
        ibv_port_attr pa{}; check(ibv_query_port(ctx,1,&pa)==0,"query port"); check(ibv_query_gid(ctx,1,3,&local.gid)==0,"query gid3");
        local.qpn=qp->qp_num; local.psn=0x4612; local.mtu=pa.active_mtu;
        auto peer=exchange(fd,local); a={}; a.qp_state=IBV_QPS_RTR; a.path_mtu=(ibv_mtu)std::min(local.mtu,peer.mtu); a.dest_qp_num=peer.qpn;
        a.rq_psn=peer.psn; a.max_dest_rd_atomic=1; a.min_rnr_timer=12; a.ah_attr.is_global=1; a.ah_attr.port_num=1;
        a.ah_attr.grh.dgid=peer.gid; a.ah_attr.grh.sgid_index=3; a.ah_attr.grh.hop_limit=64;
        check(ibv_modify_qp(qp,&a,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER)==0,"qp RTR");
        a={}; a.qp_state=IBV_QPS_RTS; a.sq_psn=local.psn; a.timeout=14; a.retry_cnt=7; a.rnr_retry=6; a.max_rd_atomic=1;
        check(ibv_modify_qp(qp,&a,IBV_QP_STATE|IBV_QP_SQ_PSN|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_MAX_QP_RD_ATOMIC)==0,"qp RTS");
        for(int i=0;i<32;++i)receive();
    }
    void receive() { ibv_recv_wr wr{},*bad=nullptr; check(ibv_post_recv(qp,&wr,&bad)==0,"post recv"); }
    void transfer(void* tx, ibv_mr* mr, Info peer, size_t n, uint32_t sequence) {
        ibv_sge sge{(uint64_t)tx,(uint32_t)n,mr->lkey}; ibv_send_wr wr{},*bad=nullptr;
        wr.wr_id=sequence; wr.sg_list=&sge; wr.num_sge=1; wr.opcode=IBV_WR_RDMA_WRITE_WITH_IMM; wr.send_flags=IBV_SEND_SIGNALED;
        wr.imm_data=htonl(sequence); wr.wr.rdma.remote_addr=peer.address; wr.wr.rdma.rkey=peer.rkey;
        check(ibv_post_send(qp,&wr,&bad)==0,"post write"); bool sent=false,received=false; auto start=Clock::now();
        while(!sent || !received) {
            ibv_wc wc{}; int k=0;
            if(!sent) { k=ibv_poll_cq(sq,1,&wc); check(k>=0,"poll send"); if(k) { check(wc.status==IBV_WC_SUCCESS && wc.wr_id==sequence,"send completion"); sent=true; } }
            if(!received) { k=ibv_poll_cq(rq,1,&wc); check(k>=0,"poll receive"); if(k) {
                check(wc.status==IBV_WC_SUCCESS && wc.opcode==IBV_WC_RECV_RDMA_WITH_IMM && wc.imm_data==htonl(sequence) && wc.byte_len==n,"receive completion"); received=true; receive(); } }
            check(us(start)<30000000,"RDMA deadline");
        }
    }
    ~Nic() { if(qp)ibv_destroy_qp(qp); if(sq)ibv_destroy_cq(sq); if(rq)ibv_destroy_cq(rq); if(pd)ibv_dealloc_pd(pd); if(ctx)ibv_close_device(ctx); }
};

__host__ __device__ static uint32_t pattern(uint32_t rank, uint32_t sequence, size_t i) { return uint32_t(i)*2654435761u ^ sequence*131071u ^ (rank+1)*0xabcdefu; }
__global__ void produce(uint32_t* p, size_t n, uint32_t rank, uint32_t sequence) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)p[i]=pattern(rank,sequence,i);
}
__global__ void verify(const uint32_t* p, size_t n, uint32_t rank, uint32_t sequence, unsigned* bad) {
    unsigned b=0; for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)b+=(p[i]!=pattern(rank,sequence,i)); if(b)atomicAdd(bad,b);
}
__global__ void copy_words(uint32_t* dst,const uint32_t* src,size_t n) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)dst[i]=src[i];
}

struct Buffer {
    void *host=nullptr,*gpu=nullptr; ibv_mr* mr=nullptr; int dmabuf=-1; std::string mode; bool host_registered=false; int error=0;
    Buffer(Nic& nic, std::string m, size_t n):mode(m) {
        if(mode=="host-stage" || mode=="host-register-shared") {
            check(posix_memalign(&host,65536,n)==0,"aligned host allocation"); memset(host,0,n);
            if(mode=="host-register-shared") { hip(hipHostRegister(host,n,hipHostRegisterMapped)); host_registered=true; hip(hipHostGetDevicePointer(&gpu,host,0)); }
        } else if(mode=="hip-coherent-copy" || mode=="hip-coherent-shared") {
            hip(hipHostMalloc(&host,n,hipHostMallocMapped|hipHostMallocCoherent)); hip(hipHostGetDevicePointer(&gpu,host,0));
        } else if(mode=="managed") { hip(hipMallocManaged(&gpu,n)); host=gpu;
        } else { hip(hipMalloc(&gpu,n)); host=gpu; }
        errno=0;
        if(mode=="device-dmabuf") {
            uint64_t offset=0; auto status=hsa_amd_portable_export_dmabuf(gpu,n,&dmabuf,&offset);
            if(status!=HSA_STATUS_SUCCESS) { error=100000+status; return; }
            mr=ibv_reg_dmabuf_mr(nic.pd,offset,n,(uint64_t)gpu,dmabuf,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);
        } else mr=ibv_reg_mr(nic.pd,host,n,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);
        if(!mr)error=errno;
    }
    ~Buffer() { if(mr)ibv_dereg_mr(mr); if(dmabuf>=0)close(dmabuf);
        if(host_registered) { hipHostUnregister(host); free(host); }
        else if(mode=="host-stage")free(host);
        else if(mode=="hip-coherent-copy" || mode=="hip-coherent-shared")hipHostFree(host);
        else if(gpu)hipFree(gpu);
    }
};
static double median(std::vector<double> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }
int main(int argc,char** argv) {
    try {
        check(argc==4,"usage: probe RANK DEVICE CONTROL_PORT"); int rank=atoi(argv[1]); int fd=control(rank,atoi(argv[3])); hip(hipSetDevice(0));
        hipDeviceProp_t props{}; hip(hipGetDeviceProperties(&props,0)); int dmabuf=0,gdr_vmm=0;
        auto de=hipDeviceGetAttribute(&dmabuf,hipDeviceAttributeDmaBufSupported,0); auto ge=hipDeviceGetAttribute(&gdr_vmm,hipDeviceAttributeGPUDirectRDMAWithHipVMMSupported,0);
        printf("{\"kind\":\"capabilities\",\"rank\":%d,\"arch\":\"%s\",\"dmabuf\":%d,\"dmabuf_status\":%d,\"gdr_vmm\":%d,\"gdr_vmm_status\":%d}\n",rank,props.gcnArchName,dmabuf,de,gdr_vmm,ge); fflush(stdout);
        Nic nic(argv[2],fd); const size_t maximum=20*1024*1024; void *device_tx=nullptr,*device_rx=nullptr; unsigned* bad=nullptr;
        hip(hipMalloc(&device_tx,maximum)); hip(hipMalloc(&device_rx,maximum)); hip(hipMalloc(&bad,sizeof(unsigned)));
        hipStream_t stream; hip(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking)); uint32_t sequence=0;
        for(const char* mode:{"host-stage","hip-coherent-copy","hip-coherent-shared","host-register-shared","device","managed","device-dmabuf"}) {
            auto allocated=Clock::now(); Buffer tx(nic,mode,maximum),rx(nic,mode,maximum); double alloc_us=us(allocated);
            uint32_t ready=tx.mr && rx.mr; auto peer_ready=exchange(fd,ready);
            printf("{\"kind\":\"registration\",\"rank\":%d,\"mode\":\"%s\",\"success\":%s,\"peer_success\":%s,\"tx_error\":%d,\"rx_error\":%d,\"allocation_registration_us\":%.2f}\n",rank,mode,ready?"true":"false",peer_ready?"true":"false",tx.error,rx.error,alloc_us); fflush(stdout);
            if(!ready || !peer_ready)continue;
            Info mine{}; mine.address=(uint64_t)rx.host; mine.rkey=rx.mr->rkey; auto peer=exchange(fd,mine);
            bool staged=std::string(mode)=="host-stage" || std::string(mode)=="hip-coherent-copy";
            bool gpu_copy=std::string(mode)=="hip-coherent-copy";
            for(size_t bytes:{size_t(64),size_t(4096),size_t(65536),size_t(1048576),size_t(4194304),maximum}) {
                std::vector<double> rdma,end_to_end,stage,consume,sync;
                const int reps=bytes>=1048576?40:100; double cpu_start=cpu_us(); auto wall=Clock::now();
                for(int rep=0;rep<reps+5;++rep) {
                    ++sequence; auto all=Clock::now(); hip(hipMemsetAsync(bad,0,sizeof(unsigned),stream));
                    produce<<<80,256,0,stream>>>((uint32_t*)(staged?device_tx:tx.gpu),bytes/4,rank,sequence); hip(hipGetLastError());
                    auto st=Clock::now();
                    if(staged) {
                        if(gpu_copy)copy_words<<<80,256,0,stream>>>((uint32_t*)tx.gpu,(uint32_t*)device_tx,bytes/4);
                        else hip(hipMemcpyAsync(tx.host,device_tx,bytes,hipMemcpyDeviceToHost,stream));
                    }
                    auto sy=Clock::now(); hip(hipStreamSynchronize(stream)); double sync_us=us(sy),stage_us=us(st);
                    auto tr=Clock::now(); nic.transfer(tx.host,tx.mr,peer,bytes,sequence); double transfer_us=us(tr);
                    auto co=Clock::now();
                    if(staged) {
                        if(gpu_copy)copy_words<<<80,256,0,stream>>>((uint32_t*)device_rx,(uint32_t*)rx.gpu,bytes/4);
                        else hip(hipMemcpyAsync(device_rx,rx.host,bytes,hipMemcpyHostToDevice,stream));
                    }
                    verify<<<80,256,0,stream>>>((const uint32_t*)(staged?device_rx:rx.gpu),bytes/4,1-rank,sequence,bad);
                    hip(hipGetLastError()); unsigned errors=0; hip(hipMemcpyAsync(&errors,bad,sizeof(errors),hipMemcpyDeviceToHost,stream));
                    sy=Clock::now(); hip(hipStreamSynchronize(stream)); sync_us+=us(sy); double consume_us=us(co);
                    check(errors==0,"GPU-side data verification failed");
                    double elapsed=us(all);
                    // A send CQE does not mean the peer GPU consumed RX. Protect reuse explicitly.
                    check(exchange(fd,sequence)==sequence,"iteration barrier identity");
                    if(rep>=5) { rdma.push_back(transfer_us); end_to_end.push_back(elapsed); stage.push_back(stage_us); consume.push_back(consume_us); sync.push_back(sync_us); }
                }
                double wall_us=us(wall),used_cpu=cpu_us()-cpu_start;
                printf("{\"kind\":\"measurement\",\"rank\":%d,\"mode\":\"%s\",\"bytes\":%zu,\"reps\":%d,\"rdma_median_us\":%.3f,\"rdma_min_us\":%.3f,\"rdma_max_us\":%.3f,\"rdma_bidir_aggregate_gbps\":%.3f,\"end_to_end_median_us\":%.3f,\"stage_and_wait_median_us\":%.3f,\"consume_verify_wait_median_us\":%.3f,\"gpu_sync_wait_median_us\":%.3f,\"process_cpu_us\":%.3f,\"measured_wall_us\":%.3f,\"errors\":0}\n",rank,mode,bytes,reps,median(rdma),*std::min_element(rdma.begin(),rdma.end()),*std::max_element(rdma.begin(),rdma.end()),bytes*16.0/median(rdma)/1000,median(end_to_end),median(stage),median(consume),median(sync),used_cpu,wall_us); fflush(stdout);
            }
            exchange(fd,uint32_t(0xface));
        }
        hip(hipStreamDestroy(stream)); hip(hipFree(bad)); hip(hipFree(device_tx)); hip(hipFree(device_rx)); close(fd); return 0;
    } catch(const std::exception& e) { fprintf(stderr,"probe failure: %s (errno %d)\n",e.what(),errno); return 1; }
}
