// Toolchain smoke test. Compiling this file for every configured arch keeps
// the CMAKE CUDA architecture list continuously verified; runtime launch is
// exercised by the first M1 tests.
#include <cuda_runtime.h>

namespace ocat::kernels {

__global__ void smoke_kernel(int* out) { *out = 1; }

void launch_smoke(int* device_out, cudaStream_t stream) {
  smoke_kernel<<<1, 1, 0, stream>>>(device_out);
}

}  // namespace ocat::kernels
