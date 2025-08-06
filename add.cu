#include "add.cuh"

void add(int len,int block_size=1024)
{
    float *a;
    float *b;
    float *c;
    add_kernel<<<CEIL(len,block_size),block_size>>>(a,b,c,len);
    add_simd_kernel<<<CEIL(CEIL(len,4),block_size),block_size>>>(a,b,c,len);
}

__global__ void add_kernel(float* a, float* b, float* c,int len)
{
    auto tx = threadIdx.x;
    auto bx = blockIdx.x;
    auto id = bx * blockDim.x + tx;
    if (id<len)
    {
        c[id] = a[id] + b[id];
    }
}

void add_simd_kernel(float* a, float* b, float* c, int len)
{
    auto idx=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    if (idx+3<len)
    {
        auto a4=reinterpret_cast<float4*>(a+idx);
        auto b4=reinterpret_cast<float4*>(b+idx);
        float4 c4;
        c4.x=a4->x+b4->x;
        c4.y=a4->y+b4->y;
        c4.z=a4->z+b4->z;
        c4.w=a4->w+b4->w;
        auto c_new=reinterpret_cast<float4*>(c+idx);
        *c_new=c4;
    }
}
