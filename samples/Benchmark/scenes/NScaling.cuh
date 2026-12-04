#pragma once

#include "../Harness.cuh"
#include "SphereIntersect.cuh"

// The SphereIntersect computation instantiated with Dual<N, ...> for growing N. Only the first min(N, 4) slots are
// seeded (center xyz, radius); the remaining slots are zero but still carried through every operation, as they would be
// for parameters that do not influence this pixel. Shows how the cost grows with the size of the derivative array
// (arithmetic, register pressure, local memory spills).

template<int N>
__global__ void nscaling_kernel(int width, int height, SphereParams params, Outputs out)
{
    OutputWriter<N> writer;
    FOR_EACH_PIXEL(pixel, out.num_pixels)
    {
        const Ray ray = camera_ray(pixel, width, height);
        if constexpr(N == 0)
        {
            auto [t, lambert] = sphere_scene(ray, params.center, params.radius, params.light_dir);
            writer.store(out, pixel, 0, t);
            writer.store(out, pixel, 1, lambert);
        }
        else
        {
            CuDiff::Dual<N, glm::vec3> center(params.center);
            for(int i = 0; i < 3 && i < N; ++i)
            {
                center.mut_derivative(i)[i] = 1.0f;
            }
            CuDiff::Dual<N, float> radius(params.radius);
            if constexpr(N > 3)
            {
                radius.setDerivative(3, 1.0f);
            }

            auto [t, lambert] = sphere_scene(ray, center, radius, params.light_dir);
            writer.store(out, pixel, 0, t);
            writer.store(out, pixel, 1, lambert);
        }
    }
    writer.flush(out);
}

template<int N>
Stats run_nscaling_variant(const Config& cfg, const SphereParams& params, const DeviceBuffer& primal_image)
{
    OutputSet outputs(cfg, 2, N);
    std::string name = N == 0 ? std::string("NScaling primal") : "NScaling " + deriv_label(cfg, N);
    Stats stats      = benchmark(cfg,
                            name,
                            [&]()
                            { launch_pixels(cfg, nscaling_kernel<N>, cfg.width, cfg.height, params, outputs.view()); });
    if constexpr(N > 0)
    {
        PrimalCheck check = check_primal_match(primal_image, outputs.image());
        if(check.mismatches > 0)
        {
            std::cout << "  -> ";
            print_check(check);
            std::cout << "\n";
        }
    }
    return stats;
}

inline void run_nscaling(const Config& cfg)
{
    if(!cfg.selected("NScaling")) return;
    print_scene_header("NScaling", "SphereIntersect with Dual<N> for N = 1..32");

    const SphereParams params = default_sphere_params();

    OutputSet primal_out(cfg, 2, 0);
    Stats primal = benchmark(
        cfg,
        "NScaling primal",
        [&]() { launch_pixels(cfg, nscaling_kernel<0>, cfg.width, cfg.height, params, primal_out.view()); });

    const Stats deriv[] {run_nscaling_variant<1>(cfg, params, primal_out.image()),
                         run_nscaling_variant<2>(cfg, params, primal_out.image()),
                         run_nscaling_variant<4>(cfg, params, primal_out.image()),
                         run_nscaling_variant<8>(cfg, params, primal_out.image()),
                         run_nscaling_variant<16>(cfg, params, primal_out.image()),
                         run_nscaling_variant<32>(cfg, params, primal_out.image())};

    std::cout << "  -> derivative overhead (median) for N = 1, 2, 4, 8, 16, 32:" << std::fixed << std::setprecision(2);
    for(const Stats& s: deriv)
    {
        std::cout << "  x" << s.median / primal.median;
    }
    std::cout << "\n";
}
