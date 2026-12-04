#pragma once

#include <cuda_runtime.h>

#include <CuDiff/CuDiff.h>
#include <CuDiff/ext/glm.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#define CUDA_CHECK(expr)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t cuda_error_ = (expr);                                                                              \
        if(cuda_error_ != cudaSuccess)                                                                                 \
        {                                                                                                              \
            std::fprintf(stderr,                                                                                       \
                         "CUDA error '%s' at %s:%d\n",                                                                 \
                         cudaGetErrorString(cuda_error_),                                                              \
                         __FILE__,                                                                                     \
                         __LINE__);                                                                                    \
            std::exit(EXIT_FAILURE);                                                                                   \
        }                                                                                                              \
    } while(false)

// ---------------------------------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------------------------------

struct Config
{
    int width      = 2000;
    int height     = 2000;
    int iterations = 200;
    std::string filter;       // only run scenes whose name contains this substring (empty = all)
    bool jacobian = false;    // additionally write the full per-pixel Jacobian (memory bound)

    int64_t pixels() const { return static_cast<int64_t>(width) * static_cast<int64_t>(height); }
    bool selected(std::string_view scene) const { return filter.empty() || scene.find(filter) != std::string::npos; }
};

// ---------------------------------------------------------------------------------------------------------------------
// Timing and statistics
// ---------------------------------------------------------------------------------------------------------------------

template<typename T>
__device__ __forceinline__ void do_not_optimize_away(const T& value)
{
    asm volatile("" ::"l"(&value) : "memory");
}

class Timer
{
public:
    Timer() { reset(); }

    void reset() { _start = std::chrono::high_resolution_clock::now(); }

    float elapsedSeconds() const
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now() - _start)
                   .count() *
               0.001f * 0.001f * 0.001f;
    }

    float elapsedMillis() const { return elapsedSeconds() * 1000.0f; }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> _start;
};

struct Stats
{
    float min;
    float max;
    float average;
    float stddev;
    float median;
};

inline Stats compute_stats(const std::vector<float>& data)
{
    Stats s {};

    if(data.empty()) return s;

    auto [minIt, maxIt] = std::minmax_element(data.begin(), data.end());
    s.min               = *minIt;
    s.max               = *maxIt;

    float sum = std::accumulate(data.begin(), data.end(), 0.0f);
    s.average = sum / data.size();

    float sq_sum = std::accumulate(data.begin(),
                                   data.end(),
                                   0.0f,
                                   [&](float acc, float v)
                                   {
                                       float diff = v - s.average;
                                       return acc + diff * diff;
                                   });
    s.stddev     = std::sqrt(sq_sum / data.size());    // population stddev

    std::vector<float> temp = data;
    size_t n                = temp.size();
    auto mid                = temp.begin() + n / 2;

    std::nth_element(temp.begin(), mid, temp.end());
    if(n % 2 == 1)
    {
        s.median = *mid;
    }
    else
    {
        auto mid2 = temp.begin() + (n / 2 - 1);
        std::nth_element(temp.begin(), mid2, temp.end());
        s.median = (*mid + *mid2) / 2.0f;
    }

    return s;
}

constexpr int kNameWidth  = 40;
constexpr int kValueWidth = 12;

inline void print_stats_header()
{
    using std::setw;
    std::cout << std::left << setw(kNameWidth) << "Name [ms]" << std::right << setw(kValueWidth) << "Min"
              << setw(kValueWidth) << "Max" << setw(kValueWidth + 2) << "Avg(Std)" << setw(kValueWidth) << "Median"
              << "\n";
}

inline void print_stats_row(std::string_view name, const Stats& s)
{
    using std::setw;
    std::cout << std::left << setw(kNameWidth) << name << std::right << std::fixed << std::setprecision(3)
              << setw(kValueWidth) << s.min << setw(kValueWidth) << s.max << setw(kValueWidth) << s.average << "("
              << s.stddev << ")" << setw(kValueWidth) << s.median << "\n";
}

inline void print_scene_header(std::string_view scene, std::string_view description)
{
    std::cout << "\n== " << scene << " -- " << description << "\n";
}

template<typename Function>
float measure_execution_time(Function f)
{
    Timer timer;
    f();
    return timer.elapsedMillis();
}

/**
 * @brief Run f() for a few warm-up rounds and then cfg.iterations timed rounds. f has to synchronize the device.
 */
template<typename Function>
Stats benchmark(const Config& cfg, std::string_view name, Function f)
{
    for(int i = 0; i < 10; ++i)
        f();

    std::vector<float> timings(cfg.iterations);
    for(int i = 0; i < cfg.iterations; ++i)
    {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        timings[i] = measure_execution_time(f);
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }

    Stats stats = compute_stats(timings);
    print_stats_row(name, stats);
    return stats;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device memory and kernel launches
// ---------------------------------------------------------------------------------------------------------------------

constexpr int kThreadsPerBlock = 128;
constexpr int kWarpsPerBlock   = kThreadsPerBlock / 32;

inline int64_t num_blocks(const Config& cfg)
{
    return (cfg.pixels() + kThreadsPerBlock - 1) / kThreadsPerBlock;
}

class DeviceBuffer
{
public:
    explicit DeviceBuffer(size_t count) : _count(count)
    {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&_ptr), sizeof(float) * count));
        CUDA_CHECK(cudaMemset(_ptr, 0, sizeof(float) * count));
    }

    ~DeviceBuffer() { cudaFree(_ptr); }

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() const { return _ptr; }
    size_t size() const { return _count; }

    std::vector<float> download() const
    {
        std::vector<float> host(_count);
        CUDA_CHECK(cudaMemcpy(host.data(), _ptr, sizeof(float) * _count, cudaMemcpyDeviceToHost));
        return host;
    }

private:
    float* _ptr = nullptr;
    size_t _count;
};

/**
 * @brief Launch a per-pixel kernel with one thread per pixel and wait for it to finish.
 */
template<typename Kernel, typename... Args>
void launch_pixels(const Config& cfg, Kernel kernel, Args... args)
{
    kernel<<<static_cast<unsigned int>(num_blocks(cfg)), kThreadsPerBlock>>>(args...);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

#define FOR_EACH_PIXEL(pixel, num_pixels)                                                                              \
    for(int64_t pixel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; pixel < (num_pixels);           \
        pixel += static_cast<int64_t>(gridDim.x) * blockDim.x)

// ---------------------------------------------------------------------------------------------------------------------
// Kernel outputs
// ---------------------------------------------------------------------------------------------------------------------

/**
 * @brief Device-side view of the buffers a scene kernel writes.
 *
 * Every kernel writes its primal outputs (the "image", num_outputs planes). Derivative kernels additionally
 * accumulate the gradient of the loss L = 0.5 * sum_pixels sum_outputs value^2 with respect to the N parameters, as an
 * inverse renderer would: per block, the per-pixel contributions are reduced and written to gradient[block * N + i]
 * (a second reduction pass over the blocks is not part of the benchmark). Optionally, the full per-pixel Jacobian is
 * written as well: jacobian[(output * N + i) * num_pixels + pixel] = d output / d x_i.
 */
struct Outputs
{
    float* image       = nullptr;
    float* jacobian    = nullptr;    // optional
    float* gradient    = nullptr;    // num_blocks * N, only for derivative kernels
    int64_t num_pixels = 0;
};

/**
 * @brief Per-thread state for writing outputs and accumulating the loss gradient. N = 0 for primal kernels.
 * flush() must be called by all threads of the block after the pixel loop.
 */
template<int N>
struct OutputWriter
{
    float grad[N > 0 ? N : 1] = {};

    template<typename T>
    __device__ void store(const Outputs& out, int64_t pixel, int index, const T& x)
    {
        const float value                         = CuDiff::value_of(x);
        out.image[index * out.num_pixels + pixel] = value;
        if constexpr(CuDiff::is_dual_v<T>)
        {
            static_assert(CuDiff::dual_component_count<T>::num_variables == N, "OutputWriter<N> needs Dual<N, float>");
            for(int i = 0; i < N; ++i)
            {
                const float d = x.derivative(i);
                grad[i] += value * d;
                if(out.jacobian) out.jacobian[(index * N + i) * out.num_pixels + pixel] = d;
            }
        }
    }

    __device__ void flush(const Outputs& out)
    {
        if constexpr(N > 0)
        {
            __shared__ float partial[N][kWarpsPerBlock];
            const int lane = threadIdx.x % 32;
            const int warp = threadIdx.x / 32;
            for(int i = 0; i < N; ++i)
            {
                float sum = grad[i];
                for(int offset = 16; offset > 0; offset /= 2)
                {
                    sum += __shfl_down_sync(0xffffffffu, sum, offset);
                }
                if(lane == 0) partial[i][warp] = sum;
            }
            __syncthreads();
            if(threadIdx.x < N)
            {
                float sum = 0.0f;
                for(int w = 0; w < kWarpsPerBlock; ++w)
                {
                    sum += partial[threadIdx.x][w];
                }
                out.gradient[blockIdx.x * N + threadIdx.x] = sum;
            }
        }
    }
};

/**
 * @brief Host-side owner of the buffers behind an Outputs view.
 */
class OutputSet
{
public:
    OutputSet(const Config& cfg, int num_outputs, int num_vars)
        : _image(std::make_unique<DeviceBuffer>(static_cast<size_t>(num_outputs) * cfg.pixels()))
    {
        _view.image      = _image->get();
        _view.num_pixels = cfg.pixels();
        if(num_vars > 0)
        {
            _gradient      = std::make_unique<DeviceBuffer>(static_cast<size_t>(num_blocks(cfg)) * num_vars);
            _view.gradient = _gradient->get();
            if(cfg.jacobian)
            {
                _jacobian = std::make_unique<DeviceBuffer>(static_cast<size_t>(num_outputs) * num_vars * cfg.pixels());
                _view.jacobian = _jacobian->get();
            }
        }
    }

    const Outputs& view() const { return _view; }
    const DeviceBuffer& image() const { return *_image; }

private:
    std::unique_ptr<DeviceBuffer> _image;
    std::unique_ptr<DeviceBuffer> _gradient;
    std::unique_ptr<DeviceBuffer> _jacobian;
    Outputs _view;
};

inline std::string deriv_label(const Config& cfg, int num_vars)
{
    return std::string(cfg.jacobian ? "deriv+jac" : "deriv") + " (N=" + std::to_string(num_vars) + ")";
}

// ---------------------------------------------------------------------------------------------------------------------
// Primal correctness check
// ---------------------------------------------------------------------------------------------------------------------

struct PrimalCheck
{
    size_t mismatches = 0;
    size_t count      = 0;
    float max_diff    = 0.0f;
};

/**
 * @brief Compare the images (primal outputs) written by the plain and by the dual kernel.
 */
inline PrimalCheck check_primal_match(const DeviceBuffer& a, const DeviceBuffer& b)
{
    std::vector<float> ha = a.download();
    std::vector<float> hb = b.download();

    PrimalCheck result;
    result.count = std::min(ha.size(), hb.size());
    for(size_t i = 0; i < result.count; ++i)
    {
        const float x = ha[i];
        const float y = hb[i];
        if(!std::isfinite(x) || !std::isfinite(y))
        {
            if(!(std::isnan(x) && std::isnan(y)) && x != y) ++result.mismatches;
            continue;
        }
        const float diff = std::abs(x - y) / std::max(1.0f, std::abs(x));
        result.max_diff  = std::max(result.max_diff, diff);
        if(diff > 1e-3f) ++result.mismatches;
    }
    return result;
}

inline void print_check(const PrimalCheck& check)
{
    std::cout << "primal check: " << check.mismatches << "/" << check.count << " mismatches (max rel diff "
              << std::scientific << std::setprecision(1) << check.max_diff << ")" << std::fixed;
    if(check.mismatches > check.count / 1000) std::cout << "  WARNING";
}

inline void print_overhead(const Stats& primal, const Stats& deriv, const PrimalCheck* check = nullptr)
{
    std::cout << "  -> derivative overhead x" << std::fixed << std::setprecision(2) << deriv.median / primal.median
              << " (median)";
    if(check)
    {
        std::cout << ", ";
        print_check(*check);
    }
    std::cout << "\n";
}

/**
 * @brief Benchmark the primal/derivative kernel pair of one scene. Both launchers receive an Outputs view.
 */
template<typename PrimalLaunch, typename DerivLaunch>
void run_pair(const Config& cfg,
              std::string_view scene,
              int num_outputs,
              int num_vars,
              PrimalLaunch primal,
              DerivLaunch deriv)
{
    OutputSet primal_out(cfg, num_outputs, 0);
    OutputSet deriv_out(cfg, num_outputs, num_vars);

    std::string base(scene);
    Stats sp = benchmark(cfg, base + " primal", [&]() { primal(primal_out.view()); });
    Stats sd = benchmark(cfg, base + " " + deriv_label(cfg, num_vars), [&]() { deriv(deriv_out.view()); });

    PrimalCheck check = check_primal_match(primal_out.image(), deriv_out.image());
    print_overhead(sp, sd, &check);
}

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers shared by the scenes
// ---------------------------------------------------------------------------------------------------------------------

struct Ray
{
    glm::vec3 origin;
    glm::vec3 direction;
};

/**
 * @brief Pinhole camera at the origin looking down +z with a 60 degree vertical field of view.
 */
__device__ inline Ray camera_ray(int64_t pixel, int width, int height)
{
    const int px             = static_cast<int>(pixel % width);
    const int py             = static_cast<int>(pixel / width);
    const float aspect       = static_cast<float>(width) / static_cast<float>(height);
    const float tan_half_fov = 0.57735027f;
    const float u = ((static_cast<float>(px) + 0.5f) / static_cast<float>(width) * 2.0f - 1.0f) * aspect * tan_half_fov;
    const float v = (1.0f - (static_cast<float>(py) + 0.5f) / static_cast<float>(height) * 2.0f) * tan_half_fov;

    Ray ray;
    ray.origin    = glm::vec3(0.0f);
    ray.direction = glm::normalize(glm::vec3(u, v, 1.0f));
    return ray;
}

/**
 * @brief Cross product that works for any mix of glm::vec3 and Dual<N, glm::vec3> (the glm extension has no cross).
 */
template<typename A, typename B>
__device__ auto cross(const A& a, const B& b)
{
    auto [ax, ay, az] = CuDiff::unwrap(a);
    auto [bx, by, bz] = CuDiff::unwrap(b);
    return CuDiff::wrap(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
}
