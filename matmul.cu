#include "matmul.cuh"
#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <cmath>


__global__ void matmul(float* M, float* N, float* P, int width)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < width && col < width)
    {
        float p_temp = 0;
        for (auto i = 0; i < width; ++i)
        {
            p_temp += M[row * width + i] * N[i*width+col];
        }
        P[row * width + col] = p_temp;
    }
}

__global__ void matmul_shared_memory(float* M, float* N, float* P, int width)
{
    __shared__ float M_shared[block_width][block_width];
    __shared__ float N_shared[block_width][block_width];
    auto row = blockIdx.y * blockDim.y + threadIdx.y;
    auto col = blockIdx.x * blockDim.x + threadIdx.x;
    float P_temp = 0;
    for (auto i = 0; i < static_cast<int>(width / block_width); ++i)
    {
        M_shared[threadIdx.y][threadIdx.x] = M[row * width + i * block_width + threadIdx.x];
        N_shared[threadIdx.y][threadIdx.x] = N[(i * block_width + threadIdx.y) * width + col];
        __syncthreads();
        for (auto j = 0; j < block_width; ++j)
        {
            P_temp += M_shared[threadIdx.y][j] * N_shared[j][threadIdx.x];
        }
        __syncthreads();
    }
    P[row * width + col] = P_temp;
}

__global__ void matmul_shared_safe(float* M, float* N, float* P, int width)
{
    __shared__ float M_shared[block_width][block_width];
    __shared__ float N_shared[block_width][block_width];
    auto row = blockIdx.y * blockDim.y + threadIdx.y;
    auto col = blockIdx.x * blockDim.x + threadIdx.x;
    float P_temp = 0;
    for (auto i = 0; i < static_cast<int>(width / block_width); ++i)
    {
        if (row < width && (i * block_width + threadIdx.x < width))
        {
            M_shared[threadIdx.y][threadIdx.x] = M[row * width + i * block_width + threadIdx.x];
        }
        else
        {
            M_shared[threadIdx.y][threadIdx.x] = 0.0f;
        }
        if (col < width && (i * block_width + threadIdx.y) < width)
        {
            N_shared[threadIdx.y][threadIdx.x] = N[(i * block_width + threadIdx.y) * width + col];
        }
        else
        {
            N_shared[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        for (auto j = 0; j < block_width; ++j)
        {
            P_temp += M_shared[threadIdx.y][j] * N_shared[j][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < width && col < width)
    {
        P[row * width + col] = P_temp;
    }
}

__global__ void matmul_safe_course(float* M, float* N, float* P, int width)
{
    __shared__ float M_shared[block_width][block_width];
    __shared__ float N_shared[block_width][block_width];
    int row=blockDim.y*blockIdx.y+threadIdx.y;
    int col_start=blockDim.x*width*course_factor+threadIdx.x;
    float p_temp[course_factor]={0};
    for (auto i=0;i<width/block_width;++i)
    {
        M_shared[threadIdx.y][threadIdx.x]=M[row * width + i * block_width + threadIdx.x];
        for (auto j=0;j<course_factor;++j)
        {
            int col=col_start+j*block_width;
            N_shared[threadIdx.y][threadIdx.x] = N[(i * block_width + threadIdx.y) * width + col];
            __syncthreads();
            for (auto k=0;k<block_width;++k)
            {
                p_temp[j]+=M_shared[threadIdx.y][k]*N_shared[k][threadIdx.x];
            }
            __syncthreads();
        }
    }
    for (auto i=0;i<course_factor;++i)
    {
        auto col=col_start+i*block_width;
        P[row*width+col]=p_temp[i];
    }
}


void matmul_cpu(const std::vector<float>& M, const std::vector<float>& N, std::vector<float>& P, int width)
{
    for (int row = 0; row < width; ++row)
    {
        for (int col = 0; col < width; ++col)
        {
            float sum = 0;
            for (int i = 0; i < width; ++i)
            {
                sum += M[row * width + i] * N[col * width + i]; // 对应 CUDA 核函数的逻辑
            }
            P[row * width + col] = sum;
        }
    }
}

int matmul()
{
    const int width = 512;
    const int size = width * width;
    const size_t bytes = size * sizeof(float);

    // 2. 在主机 (CPU) 端初始化矩阵 M 和 N
    std::vector<float> h_M(size);
    std::vector<float> h_N(size);
    std::vector<float> h_P_gpu(size); // 用于存放从 GPU 传回的结果
    std::vector<float> h_P_cpu(size); // 用于存放 CPU 计算的结果

    // 使用随机数填充矩阵
    srand(time(0));
    for (int i = 0; i < size; ++i)
    {
        h_M[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
        h_N[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    }

    // 3. 在设备 (GPU) 端分配内存
    float *d_M, *d_N, *d_P;
    cudaError_t cuda_status;

    cuda_status = cudaMalloc(&d_M, bytes);
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "cudaMalloc failed for d_M: " << cudaGetErrorString(cuda_status) << std::endl;
        return 1;
    }
    cuda_status = cudaMalloc(&d_N, bytes);
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "cudaMalloc failed for d_N: " << cudaGetErrorString(cuda_status) << std::endl;
        cudaFree(d_M);
        return 1;
    }
    cuda_status = cudaMalloc(&d_P, bytes);
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "cudaMalloc failed for d_P: " << cudaGetErrorString(cuda_status) << std::endl;
        cudaFree(d_M);
        cudaFree(d_N);
        return 1;
    }


    // 4. 将主机数据拷贝到设备
    std::cout << "Copying data from host to device..." << std::endl;
    cuda_status = cudaMemcpy(d_M, h_M.data(), bytes, cudaMemcpyHostToDevice);
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "cudaMemcpy failed for M: " << cudaGetErrorString(cuda_status) << std::endl;
        return 1;
    }
    cuda_status = cudaMemcpy(d_N, h_N.data(), bytes, cudaMemcpyHostToDevice);
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "cudaMemcpy failed for N: " << cudaGetErrorString(cuda_status) << std::endl;
        return 1;
    }

    // 5. 设置核函数执行的配置
    const int block_size = 16; // 每个 block 包含 16x16=256个线程
    dim3 threads_per_block(block_size, block_size);
    dim3 num_blocks((width + block_size - 1) / block_size, (width + block_size - 1) / block_size);

    // 6. 调用 CUDA 核函数
    std::cout << "Launching CUDA kernel..." << std::endl;
    matmul_shared_memory<<<num_blocks, threads_per_block>>>(d_M, d_N, d_P, width);

    // 检查核函数启动是否出错
    cuda_status = cudaGetLastError();
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "Kernel launch failed: " << cudaGetErrorString(cuda_status) << std::endl;
        return 1;
    }

    // 同步设备以确保核函数执行完毕
    cuda_status = cudaDeviceSynchronize();
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "cudaDeviceSynchronize returned error: " << cudaGetErrorString(cuda_status) << std::endl;
        return 1;
    }


    // 7. 将计算结果从设备拷贝回主机
    std::cout << "Copying result from device to host..." << std::endl;
    cuda_status = cudaMemcpy(h_P_gpu.data(), d_P, bytes, cudaMemcpyDeviceToHost);
    if (cuda_status != cudaSuccess)
    {
        std::cerr << "cudaMemcpy failed for P: " << cudaGetErrorString(cuda_status) << std::endl;
        return 1;
    }


    // 8. 在 CPU 上执行计算以供验证
    std::cout << "Calculating result on CPU for verification..." << std::endl;
    matmul_cpu(h_M, h_N, h_P_cpu, width);

    // 9. 比较 GPU 和 CPU 的计算结果
    std::cout << "Verifying the result..." << std::endl;
    bool correct = true;
    const float tolerance = 5; // 设置一个小的容差来处理浮点数精度问题
    for (int i = 0; i < size; ++i)
    {
        if (fabs(h_P_gpu[i] - h_P_cpu[i]) > tolerance)
        {
            std::cerr << "Verification failed at index " << i << "! "
                << "GPU result: " << h_P_gpu[i]
                << ", CPU result: " << h_P_cpu[i] << std::endl;
            correct = false;
            break;
        }
    }

    if (correct)
    {
        std::cout << "Success! The GPU computation is correct." << std::endl;
    }
    else
    {
        std::cout << "Failure! The GPU computation is incorrect." << std::endl;
    }

    // 10. 释放设��内存
    cudaFree(d_M);
    cudaFree(d_N);
    cudaFree(d_P);

    std::cout << "Finished." << std::endl;
    return 0;
}