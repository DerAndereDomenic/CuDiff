#pragma once

#include "../Harness.cuh"

// Deferred shading of a procedural G-buffer with a Cook-Torrance BRDF (GGX distribution, Schlick Fresnel,
// Smith-Schlick-GGX geometry term) and a point light. Derivatives of the outgoing radiance with respect to
// albedo (3), roughness (1), metallic (1), light position (3) and light intensity (3), N = 11.
// Typical for material and lighting estimation.

struct MicrofacetParams
{
    glm::vec3 albedo;
    float roughness;
    float metallic;
    glm::vec3 light_position;
    glm::vec3 light_intensity;
};

struct GBufferSample
{
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec3 view;    // direction from the surface towards the camera
};

/**
 * @brief Procedural G-buffer: a wavy surface in the plane z = 4 seen by the pinhole camera.
 */
__device__ inline GBufferSample gbuffer_sample(int64_t pixel, int width, int height)
{
    const Ray ray = camera_ray(pixel, width, height);
    const float t = 4.0f / ray.direction.z;

    GBufferSample s;
    s.position = ray.origin + t * ray.direction;
    s.normal   = glm::normalize(glm::vec3(0.3f * sinf(3.0f * s.position.x), 0.3f * cosf(2.0f * s.position.y), -1.0f));
    s.view     = -ray.direction;
    return s;
}

/**
 * @brief Shared by the plain and the dual kernel. Vec3 is glm::vec3 or Dual<N, glm::vec3>, Float is float or
 * Dual<N, float>. Returns the outgoing radiance.
 */
template<typename Vec3, typename Float>
__device__ auto microfacet_scene(const GBufferSample& g,
                                 const Vec3& albedo,
                                 const Float& roughness,
                                 const Float& metallic,
                                 const Vec3& light_position,
                                 const Vec3& light_intensity)
{
    constexpr float pi = 3.14159265f;

    auto light_vec = light_position - g.position;
    auto dist2     = CuDiff::dot(light_vec, light_vec);
    auto L         = light_vec / CuDiff::sqrt(dist2);
    auto H         = CuDiff::normalize(L + g.view);

    auto NdotL = CuDiff::max(CuDiff::dot(g.normal, L), 1e-4f);
    auto NdotV = CuDiff::max(CuDiff::dot(g.normal, g.view), 1e-4f);
    auto NdotH = CuDiff::max(CuDiff::dot(g.normal, H), 0.0f);
    auto VdotH = CuDiff::max(CuDiff::dot(g.view, H), 0.0f);

    // GGX normal distribution
    auto alpha  = roughness * roughness;
    auto alpha2 = alpha * alpha;
    auto d      = NdotH * NdotH * (alpha2 - 1.0f) + 1.0f;
    auto D      = alpha2 / (pi * d * d);

    // Smith-Schlick-GGX geometry term
    auto k  = alpha * 0.5f;
    auto GL = NdotL / (NdotL * (1.0f - k) + k);
    auto GV = NdotV / (NdotV * (1.0f - k) + k);
    auto G  = GL * GV;

    // Schlick Fresnel. (1 - VdotH)^5 is spelled out because pow(dual, x) evaluates log(base), which is -inf at 0.
    auto F0     = glm::vec3(0.04f) * (1.0f - metallic) + albedo * metallic;
    auto one_m  = 1.0f - VdotH;
    auto one_m2 = one_m * one_m;
    auto F      = F0 + (glm::vec3(1.0f) - F0) * (one_m2 * one_m2 * one_m);

    auto specular = F * (D * G / (4.0f * NdotL * NdotV));
    auto diffuse  = (glm::vec3(1.0f) - F) * (1.0f - metallic) * albedo * (1.0f / pi);
    auto radiance = light_intensity / dist2;

    return (diffuse + specular) * radiance * NdotL;
}

template<bool Diff>
__global__ void microfacet_kernel(int width, int height, MicrofacetParams params, Outputs out)
{
    OutputWriter<Diff ? 11 : 0> writer;
    FOR_EACH_PIXEL(pixel, out.num_pixels)
    {
        const GBufferSample g = gbuffer_sample(pixel, width, height);
        if constexpr(Diff)
        {
            auto [albedo, roughness, metallic, light_position, light_intensity] =
                CuDiff::make_variables<11>(params.albedo,
                                           params.roughness,
                                           params.metallic,
                                           params.light_position,
                                           params.light_intensity);
            auto color = microfacet_scene(g, albedo, roughness, metallic, light_position, light_intensity);
            auto [r, gr, b] = CuDiff::unwrap(color);
            writer.store(out, pixel, 0, r);
            writer.store(out, pixel, 1, gr);
            writer.store(out, pixel, 2, b);
        }
        else
        {
            auto color = microfacet_scene(g,
                                          params.albedo,
                                          params.roughness,
                                          params.metallic,
                                          params.light_position,
                                          params.light_intensity);
            writer.store(out, pixel, 0, color.x);
            writer.store(out, pixel, 1, color.y);
            writer.store(out, pixel, 2, color.z);
        }
    }
    writer.flush(out);
}

inline void run_microfacet_shading(const Config& cfg)
{
    if(!cfg.selected("MicrofacetShading")) return;
    print_scene_header("MicrofacetShading",
                       "GGX/Schlick/Smith point-light shading, d/d(albedo, roughness, metallic, light pos, light "
                       "intensity), N=11");

    const MicrofacetParams params {glm::vec3(0.8f, 0.5f, 0.3f),
                                   0.35f,
                                   0.2f,
                                   glm::vec3(1.0f, 2.0f, 1.0f),
                                   glm::vec3(20.0f, 18.0f, 15.0f)};
    run_pair(
        cfg,
        "MicrofacetShading",
        3,
        11,
        [&](const Outputs& out) { launch_pixels(cfg, microfacet_kernel<false>, cfg.width, cfg.height, params, out); },
        [&](const Outputs& out) { launch_pixels(cfg, microfacet_kernel<true>, cfg.width, cfg.height, params, out); });
}
