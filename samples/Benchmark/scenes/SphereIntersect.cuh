#pragma once

#include "../Harness.cuh"

// Camera ray vs. sphere, shaded with a Lambert term. Derivatives with respect to the sphere center and radius, N = 4.
// Typical for optimizing analytic primitives (e.g. fitting spheres to an image).

struct SphereParams
{
    glm::vec3 center;
    float radius;
    glm::vec3 light_dir;
};

inline SphereParams default_sphere_params()
{
    return SphereParams {glm::vec3(0.2f, -0.1f, 4.0f), 1.5f, glm::normalize(glm::vec3(-1.0f, 1.0f, -1.0f))};
}

/**
 * @brief Shared by the plain and the dual kernel: Center is glm::vec3 or Dual<N, glm::vec3>, Radius is float or
 * Dual<N, float>. Returns (hit distance t, Lambert term), both zero on a miss.
 */
template<typename Center, typename Radius>
__device__ auto sphere_scene(const Ray& ray, const Center& center, const Radius& radius, const glm::vec3& light_dir)
{
    auto oc = ray.origin - center;
    auto b  = CuDiff::dot(oc, ray.direction);

    using F   = decltype(b);
    using Out = CuDiff::Tuple<F, F>;

    auto c    = CuDiff::dot(oc, oc) - radius * radius;
    auto disc = b * b - c;
    if(CuDiff::value_of(disc) < 0.0f)
    {
        return Out(F(0.0f), F(0.0f));
    }

    F t          = -b - CuDiff::sqrt(disc);
    auto hit     = ray.origin + t * ray.direction;
    auto normal  = CuDiff::normalize(hit - center);
    F lambert    = CuDiff::max(CuDiff::dot(normal, light_dir), 0.0f);
    return Out(t, lambert);
}

template<bool Diff>
__global__ void sphere_kernel(int width, int height, SphereParams params, Outputs out)
{
    OutputWriter<Diff ? 4 : 0> writer;
    FOR_EACH_PIXEL(pixel, out.num_pixels)
    {
        const Ray ray = camera_ray(pixel, width, height);
        if constexpr(Diff)
        {
            auto [center, radius] = CuDiff::make_variables<4>(params.center, params.radius);
            auto [t, lambert]     = sphere_scene(ray, center, radius, params.light_dir);
            writer.store(out, pixel, 0, t);
            writer.store(out, pixel, 1, lambert);
        }
        else
        {
            auto [t, lambert] = sphere_scene(ray, params.center, params.radius, params.light_dir);
            writer.store(out, pixel, 0, t);
            writer.store(out, pixel, 1, lambert);
        }
    }
    writer.flush(out);
}

inline void run_sphere_intersect(const Config& cfg)
{
    if(!cfg.selected("SphereIntersect")) return;
    print_scene_header("SphereIntersect", "ray/sphere + Lambert, d/d(center, radius), N=4");

    const SphereParams params = default_sphere_params();
    run_pair(
        cfg,
        "SphereIntersect",
        2,
        4,
        [&](const Outputs& out) { launch_pixels(cfg, sphere_kernel<false>, cfg.width, cfg.height, params, out); },
        [&](const Outputs& out) { launch_pixels(cfg, sphere_kernel<true>, cfg.width, cfg.height, params, out); });
}
