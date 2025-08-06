#include "relu.cuh"

void relu(float* a, float* b, int len)
{
    relu_kernel<<<ceil1(len,1024),1024>>>(a,b,len);
    cudaDeviceSynchronize();
    cudaError_t err1 = cudaGetLastError();
    if (err1 != cudaSuccess)
        printf("relu_kernel error: %s\n", cudaGetErrorString(err1));

    relu_f4_kernel<<<ceil1(ceil1(len,4),1024),1024>>>(a,b,len);
    cudaDeviceSynchronize();
    cudaError_t err2 = cudaGetLastError();
    if (err2 != cudaSuccess)
        printf("relu_f4_kernel error: %s\n", cudaGetErrorString(err2));
}

void relu_kernel(float* a, float* b, int len)
{
    auto idx=blockDim.x*blockIdx.x+threadIdx.x;
    if (idx<len)
    {
        b[idx]=a[idx]>0?a[idx]:0;
    }
}

void relu_f4_kernel(float* a, float* b, int len)
{
    auto idx=(blockDim.x*blockIdx.x+threadIdx.x)*4;
    if (idx+3<len)
    {
        auto a4=reinterpret_cast<float4*> (a+idx);
        float4 b4;
        b4.x=a4->x>0?a4->x:0;
        b4.y=a4->y>0?a4->y:0;
        b4.z=a4->z>0?a4->z:0;
        b4.w=a4->w>0?a4->w:0;
        auto b4_p=reinterpret_cast<float4*> (b+idx);
        *b4_p=b4;
    }
}
