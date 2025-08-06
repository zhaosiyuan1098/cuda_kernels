#define CEIL(a,b) ((a+b-1)/b)

void sigmoid(int len);

__global__ void sigmoid_kernel(float *x,float*y,int len);

__global__ void sigmoid_fp4_kernel(float *x,float*y,int len);