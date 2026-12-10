#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
constexpr int Width = 1920;
constexpr int Height = 1080;
constexpr int Pixels = Width * Height;

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

__global__ void blur(const float *source, float *destination) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Width || y >= Height) return;
    const int i = y * Width + x;
    if (x == 0 || y == 0 || x == Width - 1 || y == Height - 1) {
        destination[i] = source[i];
        return;
    }
    float value = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            value += source[i + dy * Width + dx];
        }
    }
    destination[i] = value / 9.0f;
}

static double job(float *source, float *destination) {
    const auto start = Clock::now();
    for (int iteration = 0; iteration < 32; iteration++) {
        blur<<<dim3((Width + 31) / 32, (Height + 7) / 8), dim3(32, 8)>>>(source, destination);
        std::swap(source, destination);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    return Seconds(Clock::now() - start).count();
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const std::string mode = argv[1];
    const double period = std::stod(argv[2]);
    const double duration = std::stod(argv[3]);
    FILE *output = std::fopen(argv[4], "w");
    if (output == nullptr || period <= 0 || duration <= 0) return 2;
    float *first = nullptr, *second = nullptr;
    check(cudaMalloc(&first, Pixels * sizeof(float)));
    check(cudaMalloc(&second, Pixels * sizeof(float)));
    std::vector<float> image(Pixels, .375f);
    check(cudaMemcpy(first, image.data(), Pixels * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < 10; i++) job(first, second);
    float test = 0;
    check(cudaMemcpy(&test, first + Width * 60 + 60, sizeof(float), cudaMemcpyDeviceToHost));
    if (std::abs(test - .375f) > 1e-6f) return 3;
    // Use a deterministic nonuniform numerical image for the timed workload.
    for (int i = 0; i < Pixels; i++) image[i] = static_cast<float>((i * 7) % 251) / 250.0f;
    check(cudaMemcpy(first, image.data(), Pixels * sizeof(float), cudaMemcpyHostToDevice));
    const auto origin = Clock::now();
    std::puts("READY");
    std::fflush(stdout);
    double deadline = period;
    for (double arrival = 0; arrival < duration; arrival += deadline) {
        deadline = mode == "burst" && static_cast<int>(arrival / 2) % 2 ? period * 10 : period;
        std::this_thread::sleep_until(origin + std::chrono::duration_cast<Clock::duration>(Seconds(arrival)));
        const double service = job(first, second);
        const double done = Seconds(Clock::now() - origin).count();
        std::fprintf(output, "{\"scheduled_s\":%.9f,\"finished_s\":%.9f,\"service_s\":%.9f,\"deadline_s\":%.9f}\n",
                     arrival, done, service, deadline);
        std::fflush(output);
    }
    std::fclose(output);
    check(cudaFree(first));
    check(cudaFree(second));
}
