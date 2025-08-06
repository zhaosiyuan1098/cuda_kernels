#pragma once
#include <vector>

constexpr int block_width = 32;
constexpr int course_factor = 4;

// Forward declaration for the main function in matmul.cu
int matmul();

// Kernel declarations
__global__ void matmul(float* M, float* N, float* P, int width);
__global__ void matmul_shared_memory(float* M, float* N, float* P, int width);
__global__ void matmul_shared_safe(float* M, float* N, float* P, int width);
__global__ void matmul_safe_course(float* M, float* N, float* P, int width);

// CPU function declaration
void matmul_cpu(const std::vector<float>& M, const std::vector<float>& N, std::vector<float>& P, int width);
