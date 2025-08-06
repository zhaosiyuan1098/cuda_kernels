#include "sigmoid.cuh"

void sigmoid(int len)
{
    float *x;
    float *y;
    sigmoid_kernel<<<CEIL(len,1024),1024>>>(x,y,len);
    sigmoid_fp4_kernel<<<CEIL(CEIL(len,4),1024),1024>>>(x,y,len);

}

void sigmoid_kernel(float* x, float* y, int len)
{
    auto idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx<len)
    {
        y[idx]=1.0f/(1.0f+expf(-x[idx]));
    }
}

void sigmoid_fp4_kernel(float* x, float* y, int len)
{
    auto idx=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    auto x4_ptr=reinterpret_cast<float4*>(x+idx);
    float4 y4;
    if (idx+3<len)
    {
        y4.x=1.0f/(1.0f+expf(-x4_ptr->x));
        y4.y=1.0f/(1.0f+expf(-x4_ptr->y));
        y4.z=1.0f/(1.0f+expf(-x4_ptr->z));
        y4.w=1.0f/(1.0f+expf(-x4_ptr->w));
        auto y4_ptr=reinterpret_cast<float4*> (y+idx);
        *y4_ptr=y4;
    }
}
