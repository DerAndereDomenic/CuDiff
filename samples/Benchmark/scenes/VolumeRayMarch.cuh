#pragma once

#include "../Harness.cuh"

// Emission-absorption volume rendering (NeRF style): 64 ray-marching steps through a density field made of analytic
// Gaussian blobs, front-to-back compositing. Derivatives of color and opacity with respect to the global density
// scale (1), the blob radius (1) and the emission color (3), N = 5. The dual state (transmittance and accumulated
// color) is carried through a long loop.

constexpr int kVolumeBlobs = 4;
constexpr int kVolumeSteps = 64;

struct VolumeParams
{
    glm::vec3 blob_center[kVolumeBlobs];
    glm::vec3 blob_tint[kVolumeBlobs];
    float density_scale;
    float blob_radius;
    glm::vec3 emission;
    float t_near;
    float t_far;
};

/**
 * @brief Shared by the plain and the dual kernel. Float is float or Dual<N, float>, Vec3 is glm::vec3 or
 * Dual<N, glm::vec3>. Returns (color, opacity).
 */
template<typename Float, typename Vec3>
__device__ auto volume_scene(const Ray& ray,
                             const VolumeParams& params,
                             const Float& density_scale,
                             const Float& blob_radius,
                             const Vec3& emission)
{
    using F = Float;
    using C = Vec3;

    const float dt = (params.t_far - params.t_near) / static_cast<float>(kVolumeSteps);
    F inv_r2       = 1.0f / (blob_radius * blob_radius);

    F transmittance(1.0f);
    C color(glm::vec3(0.0f));

    for(int s = 0; s < kVolumeSteps; ++s)
    {
        const glm::vec3 x = ray.origin + (params.t_near + (static_cast<float>(s) + 0.5f) * dt) * ray.direction;

        F sigma(0.0f);
        C emitted(glm::vec3(0.0f));
        for(int b = 0; b < kVolumeBlobs; ++b)
        {
            const glm::vec3 diff = x - params.blob_center[b];
            F w                  = CuDiff::exp(-glm::dot(diff, diff) * inv_r2);
            sigma                = sigma + w;
            emitted              = emitted + w * params.blob_tint[b];
        }

        sigma   = density_scale * sigma;
        F alpha = 1.0f - CuDiff::exp(-(sigma * dt));
        color   = color + (transmittance * alpha) * (emitted * emission);
        transmittance = transmittance * (1.0f - alpha);
    }

    return CuDiff::Tuple<C, F>(color, 1.0f - transmittance);
}

template<bool Diff>
__global__ void volume_kernel(int width, int height, VolumeParams params, Outputs out)
{
    OutputWriter<Diff ? 5 : 0> writer;
    FOR_EACH_PIXEL(pixel, out.num_pixels)
    {
        const Ray ray = camera_ray(pixel, width, height);
        if constexpr(Diff)
        {
            auto [density_scale, blob_radius, emission] =
                CuDiff::make_variables<5>(params.density_scale, params.blob_radius, params.emission);
            auto [color, opacity] = volume_scene(ray, params, density_scale, blob_radius, emission);
            auto [r, g, b]        = CuDiff::unwrap(color);
            writer.store(out, pixel, 0, r);
            writer.store(out, pixel, 1, g);
            writer.store(out, pixel, 2, b);
            writer.store(out, pixel, 3, opacity);
        }
        else
        {
            auto [color, opacity] =
                volume_scene(ray, params, params.density_scale, params.blob_radius, params.emission);
            writer.store(out, pixel, 0, color.x);
            writer.store(out, pixel, 1, color.y);
            writer.store(out, pixel, 2, color.z);
            writer.store(out, pixel, 3, opacity);
        }
    }
    writer.flush(out);
}

inline void run_volume_ray_march(const Config& cfg)
{
    if(!cfg.selected("VolumeRayMarch")) return;
    print_scene_header("VolumeRayMarch",
                       "64-step emission-absorption marching, d/d(density scale, blob radius, emission), N=5");

    VolumeParams params {};
    params.blob_center[0] = glm::vec3(-0.6f, 0.3f, 4.0f);
    params.blob_center[1] = glm::vec3(0.7f, -0.2f, 4.5f);
    params.blob_center[2] = glm::vec3(0.0f, 0.8f, 5.0f);
    params.blob_center[3] = glm::vec3(0.2f, -0.7f, 3.5f);
    params.blob_tint[0]   = glm::vec3(1.0f, 0.3f, 0.2f);
    params.blob_tint[1]   = glm::vec3(0.2f, 1.0f, 0.4f);
    params.blob_tint[2]   = glm::vec3(0.3f, 0.4f, 1.0f);
    params.blob_tint[3]   = glm::vec3(0.9f, 0.9f, 0.2f);
    params.density_scale  = 2.0f;
    params.blob_radius    = 0.6f;
    params.emission       = glm::vec3(1.0f, 0.9f, 0.8f);
    params.t_near         = 2.0f;
    params.t_far          = 7.0f;

    run_pair(
        cfg,
        "VolumeRayMarch",
        4,
        5,
        [&](const Outputs& out) { launch_pixels(cfg, volume_kernel<false>, cfg.width, cfg.height, params, out); },
        [&](const Outputs& out) { launch_pixels(cfg, volume_kernel<true>, cfg.width, cfg.height, params, out); });
}
