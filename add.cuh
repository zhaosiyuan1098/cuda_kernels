#define CEIL(a,b) ((a+b-1)/b)

#define FLOAT4_PTR(ptr)(reinterpret_cast<float4*> ptr)

void add(int,int);

__global__ void add_kernel(float* a, float* b, float* c,int len);

__global__ void add_simd_kernel(float*a,float*b,float*c,int len);





