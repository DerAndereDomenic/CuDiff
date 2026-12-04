#pragma once

#include "../Harness.cuh"

// Front-to-back alpha compositing of 2D Gaussian splats in screen space (as in 3D Gaussian splatting after
// projection). Derivatives of color and opacity with respect to the 9 parameters of one tracked splat: mean (2),
// conic / inverse 2D covariance (3), opacity (1) and color (3), N = 9. The other splats use plain floats, so the hot
// loop mixes dual and plain arithmetic on dual accumulators.

constexpr int kNumSplats    = 32;
constexpr int kTrackedSplat = kNumSplats / 2;

struct Splat
{
    glm::vec2 mean;     // in pixels
    glm::vec3 conic;    // (a, b, c) of the inverse covariance [[a, b], [b, c]]
    float opacity;
    glm::vec3 color;
};

__constant__ Splat c_splats[kNumSplats];

/**
 * @brief Composite one splat into the accumulators. All parameter types may independently be plain or dual.
 */
template<typename F, typename C, typename Mean, typename Conic, typename Opacity, typename Color>
__device__ void composite_splat(F& transmittance,
                                C& color,
                                const glm::vec2& pixel,
                                const Mean& mean,
                                const Conic& conic,
                                const Opacity& opacity,
                                const Color& splat_color)
{
    auto [dx, dy]   = CuDiff::unwrap(pixel - mean);
    auto [a, b, c]  = CuDiff::unwrap(conic);
    auto power      = -0.5f * (a * dx * dx + c * dy * dy) - b * dx * dy;
    if(CuDiff::value_of(power) > 0.0f) return;

    auto alpha = opacity * CuDiff::exp(power);
    using A    = decltype(alpha);
    if(CuDiff::value_of(alpha) < 1.0f / 255.0f) return;
    if(CuDiff::value_of(alpha) > 0.99f) alpha = A(0.99f);

    color         = color + splat_color * (alpha * transmittance);
    transmittance = transmittance * (1.0f - alpha);
}

template<bool Diff>
__global__ void splat_kernel(int width, int height, Outputs out)
{
    OutputWriter<Diff ? 9 : 0> writer;
    FOR_EACH_PIXEL(pixel, out.num_pixels)
    {
        const glm::vec2 pixel_pos(static_cast<float>(pixel % width) + 0.5f, static_cast<float>(pixel / width) + 0.5f);

        if constexpr(Diff)
        {
            const Splat& tracked = c_splats[kTrackedSplat];
            auto [mean, conic, opacity, splat_color] =
                CuDiff::make_variables<9>(tracked.mean, tracked.conic, tracked.opacity, tracked.color);

            using F = decltype(opacity);
            using C = decltype(splat_color);
            F transmittance(1.0f);
            C color(glm::vec3(0.0f));

            for(int k = 0; k < kNumSplats; ++k)
            {
                if(k == kTrackedSplat)
                {
                    composite_splat(transmittance, color, pixel_pos, mean, conic, opacity, splat_color);
                }
                else
                {
                    const Splat& s = c_splats[k];
                    composite_splat(transmittance, color, pixel_pos, s.mean, s.conic, s.opacity, s.color);
                }
            }

            auto [r, g, b] = CuDiff::unwrap(color);
            writer.store(out, pixel, 0, r);
            writer.store(out, pixel, 1, g);
            writer.store(out, pixel, 2, b);
            writer.store(out, pixel, 3, 1.0f - transmittance);
        }
        else
        {
            float transmittance = 1.0f;
            glm::vec3 color(0.0f);
            for(int k = 0; k < kNumSplats; ++k)
            {
                const Splat& s = c_splats[k];
                composite_splat(transmittance, color, pixel_pos, s.mean, s.conic, s.opacity, s.color);
            }

            writer.store(out, pixel, 0, color.x);
            writer.store(out, pixel, 1, color.y);
            writer.store(out, pixel, 2, color.z);
            writer.store(out, pixel, 3, 1.0f - transmittance);
        }
    }
    writer.flush(out);
}

inline void run_gaussian_splat(const Config& cfg)
{
    if(!cfg.selected("GaussianSplat")) return;
    print_scene_header("GaussianSplat",
                       "alpha compositing of 32 2D Gaussians, d/d(mean, conic, opacity, color of one splat), N=9");

    // Deterministic pseudo-random splats covering the image
    Splat splats[kNumSplats];
    uint32_t state = 12345u;
    auto rnd       = [&]()
    {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / static_cast<float>(1u << 24);
    };
    const float size = static_cast<float>(std::min(cfg.width, cfg.height));
    for(int k = 0; k < kNumSplats; ++k)
    {
        const float sx    = (0.1f + 0.2f * rnd()) * size;
        const float sy    = (0.1f + 0.2f * rnd()) * size;
        const float rho   = 0.8f * (rnd() - 0.5f);
        const float det   = sx * sx * sy * sy * (1.0f - rho * rho);
        const float cov_b = rho * sx * sy;
        splats[k].mean    = glm::vec2(rnd() * cfg.width, rnd() * cfg.height);
        splats[k].conic   = glm::vec3(sy * sy / det, -cov_b / det, sx * sx / det);
        splats[k].opacity = 0.3f + 0.6f * rnd();
        splats[k].color   = glm::vec3(rnd(), rnd(), rnd());
    }
    // Put the tracked splat in the middle of the image so it has many affected pixels
    splats[kTrackedSplat].mean = glm::vec2(0.5f * cfg.width, 0.5f * cfg.height);
    CUDA_CHECK(cudaMemcpyToSymbol(c_splats, splats, sizeof(splats)));

    run_pair(
        cfg,
        "GaussianSplat",
        4,
        9,
        [&](const Outputs& out) { launch_pixels(cfg, splat_kernel<false>, cfg.width, cfg.height, out); },
        [&](const Outputs& out) { launch_pixels(cfg, splat_kernel<true>, cfg.width, cfg.height, out); });
}
