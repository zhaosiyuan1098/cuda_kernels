
void reduce(float*x,float*y);

__global__ void reduce_kernel(float*x,float*y,int len);

__global__ void reduce_atomic_kernel(float*x,float*y,int);

__global__ void reduce_min_fasan_kernel(float*x,float*y);

__global__ void reduce_shared_kernel(float*x,float *y);

__global__ void reduce_shared_kernel_segment(float*x,float *y);

__global__ void reduce_shared_course_kernel(float*x,float*y);