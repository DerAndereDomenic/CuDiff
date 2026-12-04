#pragma once

#include "../Harness.cuh"

// Moeller-Trumbore ray/triangle intersection. Derivatives of the hit distance and the barycentric coordinates with
// respect to all three vertex positions, N = 9. This is the core of mesh vertex optimization.

struct TriangleParams
{
    glm::vec3 v0;
    glm::vec3 v1;
    glm::vec3 v2;
};

/**
 * @brief Shared by the plain and the dual kernel: V is glm::vec3 or Dual<N, glm::vec3>.
 * Returns (t, b1, b2), all zero for rays parallel to the triangle.
 */
template<typename V>
__device__ auto triangle_scene(const Ray& ray, const V& v0, const V& v1, const V& v2)
{
    auto e1   = v1 - v0;
    auto e2   = v2 - v0;
    auto pvec = cross(ray.direction, e2);
    auto det  = CuDiff::dot(e1, pvec);

    using F   = decltype(det);
    using Out = CuDiff::Tuple<F, F, F>;

    if(fabsf(CuDiff::value_of(det)) < 1e-8f)
    {
        return Out(F(0.0f), F(0.0f), F(0.0f));
    }

    F inv_det = 1.0f / det;
    auto tvec = ray.origin - v0;
    F b1      = CuDiff::dot(tvec, pvec) * inv_det;
    auto qvec = cross(tvec, e1);
    F b2      = CuDiff::dot(ray.direction, qvec) * inv_det;
    F t       = CuDiff::dot(e2, qvec) * inv_det;
    return Out(t, b1, b2);
}

template<bool Diff>
__global__ void triangle_kernel(int width, int height, TriangleParams params, Outputs out)
{
    OutputWriter<Diff ? 9 : 0> writer;
    FOR_EACH_PIXEL(pixel, out.num_pixels)
    {
        const Ray ray = camera_ray(pixel, width, height);
        if constexpr(Diff)
        {
            auto [v0, v1, v2] = CuDiff::make_variables<9>(params.v0, params.v1, params.v2);
            auto [t, b1, b2]  = triangle_scene(ray, v0, v1, v2);
            writer.store(out, pixel, 0, t);
            writer.store(out, pixel, 1, b1);
            writer.store(out, pixel, 2, b2);
        }
        else
        {
            auto [t, b1, b2] = triangle_scene(ray, params.v0, params.v1, params.v2);
            writer.store(out, pixel, 0, t);
            writer.store(out, pixel, 1, b1);
            writer.store(out, pixel, 2, b2);
        }
    }
    writer.flush(out);
}

inline void run_triangle_intersect(const Config& cfg)
{
    if(!cfg.selected("TriangleIntersect")) return;
    print_scene_header("TriangleIntersect", "Moeller-Trumbore, d/d(v0, v1, v2), N=9");

    const TriangleParams params {glm::vec3(-1.5f, -1.0f, 4.0f), glm::vec3(1.5f, -1.2f, 4.5f), glm::vec3(0.1f, 1.4f, 3.5f)};
    run_pair(
        cfg,
        "TriangleIntersect",
        3,
        9,
        [&](const Outputs& out) { launch_pixels(cfg, triangle_kernel<false>, cfg.width, cfg.height, params, out); },
        [&](const Outputs& out) { launch_pixels(cfg, triangle_kernel<true>, cfg.width, cfg.height, params, out); });
}
