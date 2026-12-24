// P6 v2 True HBM-Resident Multi-Layer Ring Benchmark (M in {1, 4, 16, 128, 512, 2048}).
// Uses shared 3.000 bpw half2-SHMEM LUT GEMV and Drop-Tank kernels in p6v2_3bpw_common.cuh.
#include "p6v2_3bpw_common.cuh"

int main(int argc, char** argv) {
  const char* out_json = (argc > 1) ? argv[1] : nullptr;
  const int Ms[6] = {1, 4, 16, 128, 512, 2048};
  return run_p6v2_hbm_ring_benchmark(Ms, 6, 4, out_json);
}
