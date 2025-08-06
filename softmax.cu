#include "softmax.cuh"

void softmax(float* a, float* b, int len)
{
    softmax(a,b,len);
}

void softmax_cpu(float* a, float* b, int len)
{
    auto a_max=std::numeric_limits<float>::lowest();
    auto sum=0;
    for (auto i=0;i<len;++i)
    {
        a_max=std::max(a_max,*(a+i));
    }
    for (auto i=0;i<len;++i)
    {
        *(b+i)=exp(*(a+i)-a_max);
        sum+=*(b+i);
    }
    if (sum!=0)
    {
        for (auto i=0;i<len;++i)
        {
            *(b+i)/=sum;
        }
    }
}

constexpr int course=2;
void max_kernel(float* a, float* b)
{
    extern __shared__ float a_s[];
    auto segment=course*blockDim.x*blockIdx.x;
    auto tid=threadIdx.x;
    float partial_max = std::numeric_limits<float>::lowest();
    for (auto i=0;i<course;++i)
    {
        int current_idx = segment + i * blockDim.x;
        partial_max = fmax(partial_max, a[current_idx]);
    }
    a_s[tid]=partial_max;
    __syncthreads();
    for (auto stride=blockDim.x/2;stride>=1;stride/=2)
    {
        if (tid<stride)
        {
            a_s[tid]==fmax(a_s[tid],a_s[tid+stride]);
        }
        __syncthreads();
    }
    if (tid==0)
    {
        b[blockIdx.x]=a_s[0];
    }
}

void reduce_kernel(flaot* a, float* b)
{
    extern  __shared__ float a_s[];
    auto segemnt=course*blockDim.x*blockIdx.x;
    auto tid=threadIdx.x;
    auto sum=0.0f;
    for (auto i=0;i<course;++i)
    {
        sum+=*(a+segemnt+i*blockDim.x+tid);
    }
    a_s[tid]=sum;
    __syncthreads();
    for (auto stride=blockDim.x/2;stride>=1;stride/=2)
    {
        if (tid<stride)
        {
            a_s[tid]+=a_s[tid+stride];
        }
        __syncthreads();
    }
    if (tid==0)
    {
        atomicAdd(b,a_s[tid]);
    }
}

void softmax_kernel(float* a, float* b)
{


}
