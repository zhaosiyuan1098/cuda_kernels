#include<limits>

void softmax(float*a,float*b,int len);

void softmax_cpu(float*a,float*b,int len);

__global__ void max_kernel(float *a,float*b);

__global__ void reduce_kernel(flaot *a,float*b);

__global__ void softmax_kernel(float*a,float*b);
