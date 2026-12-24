// WTD W3 G8 P6 v2 Speculative-Batch Crossover Sweep (M in {1, 2, 3, 4, 5, 6, 8, 12, 16, 32}).
// Uses shared 3.000 bpw half2-SHMEM LUT GEMV and Drop-Tank kernels in p6v2_3bpw_common.cuh.
#include "p6v2_3bpw_common.cuh"

int main(int argc, char** argv) {
  const char* out_json = (argc > 1) ? argv[1] : nullptr;
  const int Ms[10] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 32};
  return run_p6v2_hbm_ring_benchmark(Ms, 10, 8, out_json);
}
