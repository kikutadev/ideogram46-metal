// Requires gemm.metal and blocked_attention.metal in the same library.
// All storage and matrix inputs BF16; reductions FP32. No token pruning.
inline float row_rms(device const bfloat* x,uint d,uint tid,uint sg,uint lane,
                     threadgroup float* sums,threadgroup float& factor){
    float s=0;
    for(uint j=tid;j<d;j+=256){float a=float(x[j]);s+=a*a;}
    s=simd_sum(s);
    if(lane==0)sums[sg]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){s=0;for(uint i=0;i<8;i++)s+=sums[i];factor=rsqrt(s/float(d)+1e-5f);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return factor;
}
// Match MLX contiguous row reduction: four adjacent values per lane,
// then SIMD and cross-SIMD reduction. Mean is reciprocal multiply.
inline float reference_rms(device const bfloat* x,uint d,uint tid,uint sg,uint lane,
                           uint lsize,threadgroup float* sums,threadgroup float& factor,bool jit=false){
    float s=0;
    for(uint base=tid*4;base<d;base+=lsize*4){
        for(uint j=0;j<4 && base+j<d;j++){
            float a=float(x[base+j]);s=s+a*a;
        }
    }
    s=simd_sum(s);
    if(lane==0)sums[sg]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){
        float z=simd_sum(lane<lsize/32?sums[lane]:0.0f);
        if(lane==0){
            if(jit && d==4608){
                // Measured MLX 0.32.2 JIT scalar serialization.
                #pragma clang fp contract(off)
                float mean=z*as_type<float>(0x39638e3au);
                factor=metal::precise::rsqrt(mean+1e-5f);
            }else factor=metal::precise::rsqrt(z*(1.0f/float(d))+1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return factor;
}
// mod = precomputed per-block AdaLN (four BF16 vectors). This boundary
// isolates the large token-processing block from the small time MLP.
kernel void norm_scale(device const bfloat* x [[buffer(0)]],device const bfloat* w [[buffer(1)]],
 device const bfloat* mod [[buffer(2)]],device bfloat* y [[buffer(3)]],
 constant uint& d [[buffer(4)]],constant uint& reference [[buffer(5)]],
 uint r [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint lsize [[threads_per_threadgroup]]){
    threadgroup float sums[32],factor;
    float f=reference?reference_rms(x+r*d,d,tid,sg,lane,lsize,sums,factor,reference==2):row_rms(x+r*d,d,tid,sg,lane,sums,factor);
    for(uint j=tid;j<d;j+=lsize){
        bfloat a=bfloat((float(x[r*d+j])*f)*float(w[j]));
        y[r*d+j]=bfloat(float(a)*float(bfloat(1.0f+float(mod[j]))));
    }
}
kernel void norm_residual(device const bfloat* x [[buffer(0)]],device const bfloat* w [[buffer(1)]],
 device const bfloat* mod [[buffer(2)]],device const bfloat* residual [[buffer(3)]],
 device bfloat* y [[buffer(4)]],constant uint& d [[buffer(5)]],constant uint& reference [[buffer(6)]],
 uint r [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint lsize [[threads_per_threadgroup]]){
    threadgroup float sums[32],factor;
    float f=reference?reference_rms(x+r*d,d,tid,sg,lane,lsize,sums,factor,reference==2):row_rms(x+r*d,d,tid,sg,lane,sums,factor);
    for(uint j=tid;j<d;j+=lsize){
        bfloat a=bfloat((float(x[r*d+j])*f)*float(w[j]));
        bfloat g=bfloat(reference?metal::precise::tanh(float(mod[j])):metal::tanh(float(mod[j])));
        bfloat v=bfloat(float(a)*float(g));
        y[r*d+j]=bfloat(float(residual[r*d+j])+float(v));
    }
}
// Q and K normalization, MRoPE, and head-major layout. Scale Q for QK.
kernel void norm_rope(device const bfloat* x [[buffer(0)]],device const bfloat* w [[buffer(1)]],
 device const bfloat* co [[buffer(2)]],device const bfloat* si [[buffer(3)]],
 device bfloat* y [[buffer(4)]],constant uint& n [[buffer(5)]],constant uint& scaleq [[buffer(6)]],constant uint& reference [[buffer(7)]],
 uint r [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint lsize [[threads_per_threadgroup]]){
    threadgroup float sums[32],factor;threadgroup bfloat z[256];
    float f=reference?reference_rms(x+r*256,256,tid,sg,lane,lsize,sums,factor):row_rms(x+r*256,256,tid,sg,lane,sums,factor);
    for(uint j=tid;j<256;j+=lsize)z[j]=bfloat((float(x[r*256+j])*f)*float(w[j]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t=r/18,h=r%18;
    for(uint j=tid;j<256;j+=lsize){
        uint ix=t*256+j;
        bfloat a=bfloat(float(z[j])*float(co[ix]));
        float rot=j<128?-float(z[j+128]):float(z[j-128]);
        bfloat b=bfloat(rot*float(si[ix]));
        bfloat v=bfloat(float(a)+float(b));
        y[(h*n+t)*256+j]=scaleq?bfloat(float(v)*0.0625f):v;
    }
}
kernel void transpose_v(device const bfloat* x [[buffer(0)]],device bfloat* y [[buffer(1)]],
 constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint d=i%256,h=(i/256)%18,t=i/4608;
    y[(h*256+d)*n+t]=x[i];
}
kernel void merge_heads(device const bfloat* x [[buffer(0)]],device bfloat* y [[buffer(1)]],
 constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint d=i%256,h=(i/256)%18,t=i/4608;
    y[i]=x[(h*n+t)*256+d];
}
// Exact BF16-domain table generated by the installed MLX reference.
kernel void swiglu_lut(device const bfloat* gate [[buffer(0)]],device const bfloat* up [[buffer(1)]],
 device bfloat* out [[buffer(2)]],device const bfloat* table [[buffer(3)]],uint i [[thread_position_in_grid]]){
    out[i]=bfloat(table[as_type<ushort>(gate[i])]*up[i]);
}
// MLX-style four contiguous values per lane, SIMD reduction of
// group maxima/sums, and reciprocal multiplication. For >4096 valid
// keys use online partial normalizers with 1024 threads, as in MLX.
kernel void masked_softmax_reference(device bfloat* score [[buffer(0)]],
 constant uint& n [[buffer(1)]],constant uint& valid [[buffer(2)]],
 uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
 uint lsize [[threads_per_threadgroup]],uint groups [[simdgroups_per_threadgroup]]){
    threadgroup float maxima[32],sums[32];
    device bfloat* x=score+row*n;
    float m=-FLT_MAX,s=0;
    if(sg==0){maxima[lane]=-INFINITY;sums[lane]=0;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(valid<=4096){
        float a[4];
        for(uint j=0;j<4;j++){uint i=tid*4+j;a[j]=i<valid?float(x[i]):-INFINITY;m=max(m,a[j]);}
        m=simd_max(m);
        if(lane==0)maxima[sg]=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0){float z=simd_max(maxima[lane]);if(lane==0)maxima[0]=z;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m=maxima[0];
        for(uint j=0;j<4;j++){a[j]=metal::fast::exp(a[j]-m);s+=a[j];}
        s=simd_sum(s);
        if(lane==0)sums[sg]=s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0){float z=simd_sum(sums[lane]);if(lane==0)sums[0]=z;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv=1.0f/sums[0];
        for(uint j=0;j<4;j++){uint i=tid*4+j;if(i<valid)x[i]=bfloat(a[j]*inv);}
    }else{
        for(uint base=0;base<valid;base+=lsize*4){
            float a[4],old=m;
            for(uint j=0;j<4;j++){uint i=base+tid*4+j;a[j]=i<valid?float(x[i]):-INFINITY;m=max(m,a[j]);}
            s*=metal::fast::exp(old-m);
            for(uint j=0;j<4;j++)s+=metal::fast::exp(a[j]-m);
        }
        float old=m;m=simd_max(m);s*=metal::fast::exp(old-m);s=simd_sum(s);old=m;
        if(lane==0)maxima[sg]=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m=simd_max(maxima[lane]);s*=metal::fast::exp(old-m);
        if(lane==0)sums[sg]=s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv=1.0f/simd_sum(sums[lane]);
        for(uint base=0;base<valid;base+=lsize*4)
            for(uint j=0;j<4;j++){uint i=base+tid*4+j;if(i<valid)x[i]=bfloat(metal::fast::exp(float(x[i])-m)*inv);}
    }
    for(uint i=valid+tid;i<n;i+=lsize)x[i]=bfloat(0);
}
