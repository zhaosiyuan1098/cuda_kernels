#include "reduce.cuh"

#include "matmul.cuh"

void reduce(float* x, float* y)
{

}

__global__ void reduce_kernel(float* x, float* y,int len)
{
    //又慢又复杂
    auto idx=2*threadIdx.x;
    for (auto stride=1;stride<len;stride*=2)
    {
        if (idx+stride<len&&threadIdx.x%stride==0)
        {
            x[idx]+=x[idx+stride];
        }
        __syncthreads();
    }
    if (threadIdx.x==0)
    {
        *y=x[0];
    }
}

    //错误
    // auto idx=2*(blockDim.x*blockIdx.x+threadIdx.x);
    // if (idx+1<len)
    // {
    //     for (auto stride=1;stride<len;stride*=2)
    //     {
    //         if ((blockDim.x+blockIdx.x+threadIdx.x)%stride==0)
    //         {
    //             x[idx]+=x[idx+stride];
    //         }
    //         __syncthreads();
    //     }
    //     if (blockDim.x*blockIdx.x+threadIdx.x==0)
    //     {
    //         *y=x[0];
    //     }
    // }


__global__ void reduce_atomic_kernel(float* x, float* y,int len)
{
    auto idx=blockDim.x*blockIdx.x+threadIdx.x;
    if (idx<len)
    {
        atomicAdd(y,x[idx]);
    }
}

__global__ void reduce_min_fasan_kernel(float* x, float* y)
{
    auto idx=threadIdx.x;
    for (auto stride=blockDim.x/2;stride>=1;stride/=2)
    {
        if (idx<stride)
        {
            x[idx]+=x[idx+stride];
        }
        __syncthreads();
    }
    if (idx==0)
    {
        *y=x[idx];
    }
}



__global__ void reduce_shared_kernel(float* x, float* y)
{
    extern __shared__ float x_s[];
    x_s[threadIdx.x]=x[threadIdx.x];
    __syncthreads();
    for (auto stride=blockDim.x/2;stride>=1;stride/=2)
    {
        if (threadIdx.x<stride)
        {
            x_s[threadIdx.x]+=x_s[threadIdx.x+stride];
        }
        __syncthreads();
    }
    if (threadIdx.x==0)
    {
        *y=x_s[0];
    }
}

__global__ void reduce_shared_kernel_segment(float* x, float* y)
{
    extern __shared__ float x_s[];
    auto s_i=threadIdx.x;
    auto segment=blockIdx.x*blockDim.x;
    x_s[s_i]=x[segment+s_i];
    for (auto stride=blockDim.x/2;stride>=1;stride/=2)
    {
        if (s_i<stride)
        {
            x_s[s_i]+=x_s[s_i+stride];
        }
        __syncthreads();
    }
    if (s_i==0)
    {
        atomicAdd(y,x_s[0]);
    }
}

#define course factor 2
 __global__ void reduce_shared_course_kernel(float* x, float* y)
{
    extern __shared__ float x_s[];
    auto segement=course_factor*blockDim.x*blockIdx.x;
    auto s_i=threadIdx.x;
    float sum=0.0f;
    for (auto i=0;i<course_factor;++i)
    {
        sum+=x[segement+s_i+i*blockDim.x];
    }
    x_s[s_i]=sum;
    __syncthreads();
    for (auto stride=blockDim.x/2;stride>=1;stride/=2)
    {
        if (s_i<stride)
        {
            x_s[s_i]+=x_s[s_i+stride];
        }
        __syncthreads();
    }
    if (s_i==0)
    {
        atomicAdd(y,x_s[0]);
    }
}


