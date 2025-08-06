//
// Created by root on 25-8-6.
//


#include "transpose.cuh"


__global__ void transpse_kernel(float* input, float* output,int width,int height)
{
    auto row=blockDim.y*blockIdx.y+threadIdx.y;
    auto col=blockDim.x*blockIdx.x+threadIdx.x;

    if (row<height&&col<width)
    {
        output[col*height+row]=input[row*width+col];
    }
}

auto ceilxy=[](int x,int y)
{
    return (x+y-1)/y;
};
constexpr dim3  block(32,32);
#define TILE 32
constexpr dim3 grid(ceilxy(1024,32),ceilxy(1024,32));
__global__ void transpose_shared_kernel(float *input,float*output,int width,int height)
{
    __shared__ float s_mem[TILE][TILE+1];
    auto bx=blockDim.x*blockIdx.x;
    auto by=blockDim.y*blockIdx.y;
    auto col=threadIdx.x+bx;
    auto row=threadIdx.y+by;
    if (row<height&&col<width)
    {
        s_mem[threadIdx.y][threadIdx.x]=input[row*width+col];
    }
    __syncthreads();
    auto write_base_x=blockDim.y*blockIdx.y;
    auto write_base_y=blockDim.x*blockIdx.x;
    auto new_col=write_base_x+threadIdx.y;
    auto new_row=write_base_y+threadIdx.x;
    if (new_row<width&&new_col<height)
    {
        output[new_row*height+new_col]=s_mem[threadIdx.x][threadIdx.y];
    }
}

#define COURSEFACTOR 4
auto block_rows=TILE/COURSEFACTOR;
__global__  void transpose_co_lernel(float*input,float*output,int width,int height)
{
    __shared__ float s_mem[TILE][TILE+1];
    auto base_x=blockIdx.x*blockDim.x;
    auto base_y=blockIdx.y*blockDim.y;
    for (auto i=0;i<COURSEFACTOR;++i)
    {
        auto local_y=threadIdx.y+i*block_rows;
        int global_x=base_x+threadIdx.x;
        int global_y=base_y+local_y;
        if (global_x<width&&global_y<height)
        {
            s_mem[local_y][threadIdx.x]=input[global_y*width+global_x];
        }
    }
    __syncthreads();
    auto new_base_x=blockDim.y*blockIdx.y;
    auto new_base_y=blockDim.x*blockIdx.x;
    for (auto i=0;i<COURSEFACTOR;++i)
    {
        auto local_y=threadIdx.y+i*block_rows;
        auto new_global_x=new_base_x+local_y;
        auto new_global_y=new_base_y+threadIdx.x;
        if (new_global_x<height &&new_global_y<width)
        {
            output[new_global_y*height+new_global_x]=s_mem[threadIdx.x][local_y];
        }
    }
}
