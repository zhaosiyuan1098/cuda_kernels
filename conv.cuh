/**
 * @brief 基础卷积
 * @param kernel 卷积核
 * @param Matrix 卷积作用的矩阵
 * @param out 卷积结果
 * @param r 卷积核大小
 * @param width 矩阵边长
 * @return void
 */


__global__ void conv(float* kernel, float* Matrix, float* out, int r, int width)
{
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    float temp = 0;
    for (auto i = 0; i < 2 * r + 1; ++i)
    {
        for (auto j = 0; j < 2 * r + 1; ++j)
        {
            auto inrow = row - r + i;
            auto incol = col - r + j;
            if (inrow >= 0 && inrow < width && incol >= 0 && incol < width)
            {
                temp += kernel[i * (2 * r + 1) + j] * Matrix[inrow * width + incol];
            }
        }
    }
    out[row * width + col] = temp;
}
