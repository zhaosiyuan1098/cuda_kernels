auto ceil1=[](int a,int b)
{
    return (a+b-1)/b;
};

void relu(int len);

__global__ void relu_kernel(float *a,float *b,int len);

__global__ void relu_f4_kernel(float *a,float*b,int len);
