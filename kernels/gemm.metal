#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// A[M,K] and B[N,K], both bfloat16. C = A * B^T, FP32 accumulation,
// BF16 output. Each threadgroup stages a K-slab once for all 4 SIMDgroups.
// All dimensions aligned to the selected tiles; host rejects other shapes.
struct Shape { uint m,n,k,a_stride,b_stride,c_stride; };
template<bool F> struct FragmentType { using type=bfloat; };
template<> struct FragmentType<true> { using type=float; };
template<uint SM,uint SN,uint RM,uint RN,uint BK,uint PAD,bool MANUAL,bool PING=false,bool STRIPE=false,bool INTERLEAVE=false,bool PACKED=false,bool VECTOR=false,bool TAIL_FIRST=false,bool FLOAT_FRAG=false>
inline void tiled(device const bfloat* a, device const bfloat* b,
                  device bfloat* c, constant Shape& s,
                  uint2 g, uint tid, uint sg, uint lane,
                  threadgroup bfloat* astorage, threadgroup bfloat* bstorage,
                  device const uchar* packed=nullptr,device const bfloat* scales=nullptr,
                  device const bfloat* biases=nullptr,uint valid_k=0) {
    constexpr uint BM=SM*RM*8, BN=SN*RN*8, LD=BK+PAD, TH=SM*SN*32;
    if(STRIPE){
        uint gx=s.n/BN,gy=s.m/BM;
        uint stripe=(g.y/4)*4,height=min(4u,gy-stripe),idx=(g.y-stripe)*gx+g.x;
        g=uint2(idx/height,stripe+idx%height);
    }
    const uint row=g.y*BM, col=g.x*BN;
    const uint rr=(sg/SN)*(INTERLEAVE?8:RM*8), cc=(sg%SN)*(INTERLEAVE?8:RN*8);
    constexpr uint RS=(INTERLEAVE?SM:1)*8,CS=(INTERLEAVE?SN:1)*8;
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    simdgroup_matrix<float,8,8> acc[RM][RN];
    #pragma clang loop unroll(full)
    for(uint i=0;i<RM;++i)
        #pragma clang loop unroll(full)
        for(uint j=0;j<RN;++j) {
            acc[i][j].thread_elements()[0]=0;
            acc[i][j].thread_elements()[1]=0;
        }
    // For the unaligned-K PV reference path, visit the partial 16-wide
    // K tile first. The score mask already zeros invalid positions.
    // Physical row strides remain padded, so vector loads stay aligned.
    uint limit=TAIL_FIRST?((valid_k+BK-1)/BK)*BK:s.k;
    bool tail=TAIL_FIRST && valid_k%BK!=0;
    for(uint step=0;step<limit;step+=BK) {
        uint k0=tail?(step==0?limit-BK:step-BK):step;
        uint bank=PING?(k0/BK)&1:0;
        threadgroup bfloat* as=astorage+bank*BM*LD;
        threadgroup bfloat* bs=bstorage+bank*BN*LD;
        if(!PING) threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint v=tid;v<(BM+BN)*BK/8;v+=TH) {
            if(v<BM*BK/8) {
                uint r=v/(BK/8), k=(v%(BK/8))*8;
                *reinterpret_cast<threadgroup uint4*>(as+r*LD+k)=
                    *reinterpret_cast<device const uint4*>(a+(row+r)*s.k+k0+k);
            } else {
                uint u=v-BM*BK/8,r=u/(BK/8),k=(u%(BK/8))*8;
                if(PACKED){
                    // Same existing affine values, FP32 expansion rounded
                    // once to BF16 in threadgroup storage. No weight rewrite.
                    uint base=(col+r)*s.k+k0+k;
                    uint gi=base/64;
                    float sc=float(scales[gi]),bi=float(biases[gi]);
                    if(VECTOR){
                        uchar4 lo=*reinterpret_cast<device const uchar4*>(packed+base);
                        uchar4 hi=*reinterpret_cast<device const uchar4*>(packed+base+4);
                        *reinterpret_cast<threadgroup bfloat4*>(bs+r*LD+k)=bfloat4(float4(lo)*sc+bi);
                        *reinterpret_cast<threadgroup bfloat4*>(bs+r*LD+k+4)=bfloat4(float4(hi)*sc+bi);
                    }else{
                        #pragma clang loop unroll(full)
                        for(uint j=0;j<8;j++)bs[r*LD+k+j]=bfloat(float(packed[base+j])*sc+bi);
                    }
                }else{
                    *reinterpret_cast<threadgroup uint4*>(bs+r*LD+k)=
                        *reinterpret_cast<device const uint4*>(b+(col+r)*s.k+k0+k);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint k=0;k<BK;k+=8) {
            using Frag=typename FragmentType<FLOAT_FRAG>::type;
            simdgroup_matrix<Frag,8,8> af[RM],bf[RN];
            #pragma clang loop unroll(full)
            for(uint i=0;i<RM;++i) {
                if constexpr (MANUAL || FLOAT_FRAG) {
                    af[i].thread_elements()[0]=as[(rr+i*RS+fm)*LD+k+fn];
                    af[i].thread_elements()[1]=as[(rr+i*RS+fm)*LD+k+fn+1];
                } else simdgroup_load(af[i],as+(rr+i*RS)*LD+k,LD);
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<RN;++j) {
                if constexpr (MANUAL || FLOAT_FRAG) {
                    bf[j].thread_elements()[0]=bs[(cc+j*CS+fn)*LD+k+fm];
                    bf[j].thread_elements()[1]=bs[(cc+j*CS+fn+1)*LD+k+fm];
                } else simdgroup_load(bf[j],bs+(cc+j*CS)*LD+k,LD,ulong2(0),true);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<RM;++i)
                #pragma clang loop unroll(full)
                for(uint j=0;j<RN;++j)
                    simdgroup_multiply_accumulate(acc[i][j],af[i],bf[j],acc[i][j]);
        }
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<RM;++i)
        #pragma clang loop unroll(full)
        for(uint j=0;j<RN;++j) {
            uint ix=(row+rr+i*RS+fm)*s.n+col+cc+j*CS+fn;
            c[ix]=bfloat(acc[i][j].thread_elements()[0]);
            c[ix+1]=bfloat(acc[i][j].thread_elements()[1]);
        }
}
#define GEMM(NAME,SM,SN,RM,RN,BK,PAD,MANUAL) \
kernel void NAME(device const bfloat* a [[buffer(0)]],device const bfloat* b [[buffer(1)]],device bfloat* c [[buffer(2)]],constant Shape& s [[buffer(3)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup bfloat as[SM*RM*8*(BK+PAD)],bs[SN*RN*8*(BK+PAD)]; \
    tiled<SM,SN,RM,RN,BK,PAD,MANUAL>(a+g.z*s.a_stride,b+g.z*s.b_stride,c+g.z*s.c_stride,s,g.xy,tid,sg,lane,as,bs); \
}
// Packed checkpoint diagnostic: load affine G64 byte codes and expand
// only the live K tile. Dense BF16 kernels remain unchanged.
#define PACKED_GEMM(NAME,R) \
kernel void NAME(device const bfloat* a [[buffer(0)]],device const uchar* w [[buffer(1)]],device bfloat* c [[buffer(2)]],constant Shape& s [[buffer(3)]],device const bfloat* scales [[buffer(4)]],device const bfloat* biases [[buffer(5)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup bfloat as[2*R*8*40],bs[2*R*8*40]; \
    tiled<2,2,R,R,32,8,false,false,false,false,true>(a,nullptr,c,s,g.xy,tid,sg,lane,as,bs,w,scales,biases); \
}
PACKED_GEMM(packed64,4)
// Rectangular tiles reuse activation or weight loads across more outputs.
// Keep the same BF16 expansion and ascending K accumulation.
#define PACKED_RECT(NAME,SM,SN,RM,RN) \
kernel void NAME(device const bfloat* a [[buffer(0)]],device const uchar* w [[buffer(1)]],device bfloat* c [[buffer(2)]],constant Shape& s [[buffer(3)]],device const bfloat* scales [[buffer(4)]],device const bfloat* biases [[buffer(5)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup bfloat as[SM*RM*8*40],bs[SN*RN*8*40]; \
    tiled<SM,SN,RM,RN,32,8,false,false,false,false,true>(a,nullptr,c,s,g.xy,tid,sg,lane,as,bs,w,scales,biases); \
}
PACKED_RECT(packed128x64_4sg,2,2,8,4)
GEMM(gemm64,2,2,4,4,32,8,false)
GEMM(gemm128,2,2,8,4,32,8,false)
GEMM(dense64_8sg,2,4,4,2,32,8,false)
GEMM(dense128_8sg,4,2,4,4,32,8,false)
kernel void pv_tail16(device const bfloat* a [[buffer(0)]],device const bfloat* b [[buffer(1)]],device bfloat* c [[buffer(2)]],constant Shape& s [[buffer(3)]],constant uint& valid [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat as[64*24],bs[64*24];
    tiled<2,2,4,4,16,8,false,false,false,false,false,false,true>(a+g.z*s.a_stride,b+g.z*s.b_stride,c+g.z*s.c_stride,s,g.xy,tid,sg,lane,as,bs,nullptr,nullptr,nullptr,valid);
}
