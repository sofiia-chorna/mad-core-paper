// Each warp computes one squared Euclidean distance over 512 float32 features.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#define CHECK(expr) do { cudaError_t e=(expr); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1); } } while(0)
__global__ void update(const float *x, float *nearest, int n, int center) {
    int row = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    float sum = 0;
    #pragma unroll
    for(int j=lane; j<512; j+=32) {
        float delta=x[(size_t)row*512+j]-x[(size_t)center*512+j];
        sum=fmaf(delta,delta,sum);
    }
    for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane) nearest[row]=isfinite(sum) ? fminf(nearest[row],sum) : INFINITY;
}

// A null pointer for order requests fresh FPS. A supplied order replays accretion.
extern "C" void compare(int gpu, const float *anchor, int na, const float *cand,
                        int nc, const long long *order, int count, const char *path) {
    CHECK(cudaSetDevice(gpu));
    int n=na+nc;
    float *x, *nearest;
    CHECK(cudaMalloc(&x,(size_t)n*512*sizeof(float)));
    CHECK(cudaMalloc(&nearest,n*sizeof(float)));
    CHECK(cudaMemcpy(x,anchor,(size_t)na*512*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x+(size_t)na*512,cand,(size_t)nc*512*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemset(nearest,0x7f,n*sizeof(float)));
    using Pair=cub::KeyValuePair<int,float>;
    Pair *out, farthest;
    CHECK(cudaMalloc(&out,sizeof(Pair)));
    void *temp=nullptr;
    size_t bytes=0;
    CHECK(cub::DeviceReduce::ArgMax(temp,bytes,nearest,out,n));
    CHECK(cudaMalloc(&temp,bytes));
    FILE *f=fopen(path,"w");
    if(!f) {perror(path);exit(1);}
    fprintf(f,"n,id,sep,cov\n");
    float sep=INFINITY;
    int pick=0;
    for(int i=0;i<count;i++) {
        if(order) pick=order[i];
        if(pick<0 || pick>=n) exit(2);
        if(i) {
            float insertion;
            CHECK(cudaMemcpy(&insertion,nearest+pick,sizeof(float),cudaMemcpyDeviceToHost));
            sep=std::min(sep,insertion);
        }
        update<<<(n+7)/8,256>>>(x,nearest,n,pick);
        CHECK(cudaGetLastError());
        CHECK(cub::DeviceReduce::ArgMax(temp,bytes,nearest,out,n));
        CHECK(cudaMemcpy(&farthest,out,sizeof(Pair),cudaMemcpyDeviceToHost));
        if(!std::isfinite(farthest.value)) exit(3);
        fprintf(f,"%d,%d,%.10g,%.10g\n",i+1,pick,sqrt((double)sep),sqrt((double)farthest.value));
        if(!(i%256) || i==count-1) fflush(f);
        pick=farthest.key;
    }
    fclose(f);
    CHECK(cudaFree(temp)); CHECK(cudaFree(out)); CHECK(cudaFree(nearest)); CHECK(cudaFree(x));
}
