#include "Harness.cuh"

#include "scenes/PlaneReflect.cuh"
#include "scenes/SphereIntersect.cuh"
#include "scenes/TriangleIntersect.cuh"
#include "scenes/MicrofacetShading.cuh"
#include "scenes/VolumeRayMarch.cuh"
#include "scenes/GaussianSplat.cuh"
#include "scenes/NScaling.cuh"

#include <cstring>

namespace
{
void print_usage(const char* program)
{
    std::cout << "Usage: " << program << " [--size W H] [--iterations K] [--filter SCENE] [--jacobian]\n"
              << "  --size W H       image resolution (default 2000 2000)\n"
              << "  --iterations K   timed runs per kernel (default 200)\n"
              << "  --filter SCENE   only run scenes whose name contains SCENE\n"
              << "  --jacobian       also write the full per-pixel Jacobian (default: only the per-block reduced\n"
              << "                   gradient of the loss 0.5 * sum(output^2))\n"
              << "Scenes: PlaneReflect, SphereIntersect, TriangleIntersect, MicrofacetShading, VolumeRayMarch,\n"
              << "        GaussianSplat, NScaling\n";
}

bool parse_args(int argc, char** argv, Config& cfg)
{
    for(int i = 1; i < argc; ++i)
    {
        const char* arg = argv[i];
        if(std::strcmp(arg, "--size") == 0 && i + 2 < argc)
        {
            cfg.width  = std::atoi(argv[++i]);
            cfg.height = std::atoi(argv[++i]);
        }
        else if(std::strcmp(arg, "--iterations") == 0 && i + 1 < argc)
        {
            cfg.iterations = std::atoi(argv[++i]);
        }
        else if(std::strcmp(arg, "--filter") == 0 && i + 1 < argc)
        {
            cfg.filter = argv[++i];
        }
        else if(std::strcmp(arg, "--jacobian") == 0)
        {
            cfg.jacobian = true;
        }
        else
        {
            return false;
        }
    }
    return cfg.width > 0 && cfg.height > 0 && cfg.iterations > 0;
}
}    // namespace

int main(int argc, char** argv)
{
    Config cfg;
    if(!parse_args(argc, argv, cfg))
    {
        print_usage(argv[0]);
        return 1;
    }

    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Device: " << prop.name << ", resolution " << cfg.width << "x" << cfg.height << ", "
              << cfg.iterations << " iterations per kernel, "
              << (cfg.jacobian ? "writing full per-pixel Jacobians" : "reducing the loss gradient per block") << "\n\n";

    print_stats_header();

    run_plane_reflect(cfg);
    run_sphere_intersect(cfg);
    run_triangle_intersect(cfg);
    run_microfacet_shading(cfg);
    run_volume_ray_march(cfg);
    run_gaussian_splat(cfg);
    run_nscaling(cfg);

    return 0;
}
