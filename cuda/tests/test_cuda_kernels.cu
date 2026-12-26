#include "neuralbench_cuda.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

int main() {
    NBCUDADeviceInfo info{};
    int32_t st = nb_cuda_get_device_info(0, &info);
    if (st != 0) {
        std::printf("No CUDA device available (status=%d). Skipping GPU kernel tests.\n", st);
        return 0;
    }

    std::printf("=== NeuralBench CUDA Kernel Verification ===\n");
    std::printf("GPU: %s (CC %d.%d, %d SMs, %.1f GB VRAM, %.1f GB/s theoretical BW)\n",
                info.name, info.cc_major, info.cc_minor,
                info.sm_count, info.total_vram_gb, info.theoretical_bw_gbps);

    const int M = 512, N = 512, K = 512;
    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_out(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) A[i] = static_cast<float>((i * 17) % 101 - 50) / 50.0f;
    for (int i = 0; i < K * N; ++i) B[i] = static_cast<float>((i * 31) % 97 - 48) / 48.0f;

    /* cuBLAS reference */
    auto t_cublas = nb_cuda_sgemm(M, N, K, A.data(), B.data(), C_ref.data(), 3, 3, 10);
    std::printf("cuBLAS  : %.3f ms | %.1f GFLOP/s\n", t_cublas.kernel_ms, t_cublas.gflops);

    const char* names[] = {"Naive   ", "Tiled32 ", "Reg2D   "};
    int failed = 0;
    for (int v = 0; v < 3; ++v) {
        auto t = nb_cuda_sgemm(M, N, K, A.data(), B.data(), C_out.data(), v, 2, 10);
        float err = max_abs_diff(C_ref, C_out);
        bool ok = (t.status == 0 && err < 1e-2f);
        if (!ok) failed++;
        std::printf("%s: %.3f ms | %.1f GFLOP/s | max_err=%.2e | %s\n",
                    names[v], t.kernel_ms, t.gflops, err, ok ? "PASS" : "FAIL");
    }

    /* Transpose verification */
    std::vector<float> X(M * N), Xt0(M * N), Xt1(M * N);
    for (int i = 0; i < M * N; ++i) X[i] = static_cast<float>(i);
    auto tr0 = nb_cuda_transpose(M, N, X.data(), Xt0.data(), 0, 2, 10);
    auto tr1 = nb_cuda_transpose(M, N, X.data(), Xt1.data(), 1, 2, 10);
    float tr_err = max_abs_diff(Xt0, Xt1);
    std::printf("Transp  : naive=%.1f GB/s | padded=%.1f GB/s | err=%.2e | %s\n",
                tr0.bw_gbps, tr1.bw_gbps, tr_err, tr_err == 0.0f ? "PASS" : "FAIL");
    if (tr_err != 0.0f) failed++;

    /* Online softmax sanity check */
    std::vector<float> sm_out(M * N);
    auto sm = nb_cuda_softmax_online(M, N, A.data(), sm_out.data(), 2, 10);
    float row_sum_err = 0.0f;
    for (int r = 0; r < M; ++r) {
        float s = 0.0f;
        for (int c = 0; c < N; ++c) s += sm_out[r * N + c];
        row_sum_err = std::fmax(row_sum_err, std::fabs(s - 1.0f));
    }
    std::printf("Softmax : %.3f ms | %.1f GB/s | row_sum_err=%.2e | %s\n",
                sm.kernel_ms, sm.bw_gbps, row_sum_err, row_sum_err < 1e-4f ? "PASS" : "FAIL");
    if (row_sum_err >= 1e-4f) failed++;

    return failed == 0 ? 0 : 1;
}
