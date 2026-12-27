#pragma once
#include "scene.h"
#include "detector_kernels.h"
#include <iostream>
#include <memory>

// Renderers over a set of rooms that each contain one randomly assembled course
namespace rl_tools::racing::scene{
    template <typename T_TI, T_TI T_CAMERAS, T_TI T_BLUR_SAMPLES>
    struct RenderConfig: hyperlux::config::Default<float, T_TI>{
        static constexpr T_TI CAM_WIDTH = config::CAMERA::WIDTH, CAM_HEIGHT = config::CAMERA::HEIGHT, NUM_CAMERAS = T_CAMERAS;
        using SHADING = hyperlux::High;
        using OUTPUTS = hyperlux::outputs::List<hyperlux::outputs::RGB<>>;
        static constexpr bool ENABLE_MOTION_BLUR = true;
        static constexpr T_TI MOTION_BLUR_SAMPLES = T_BLUR_SAMPLES;
        static constexpr bool ENABLE_ANTI_ALIASING = true;
        static constexpr T_TI ANTI_ALIASING_GRID_SIZE = 2;
    };
    template <typename T_TI, T_TI T_CAMERAS, T_TI T_ROOMS, T_TI T_BLUR_SAMPLES = 4>
    struct Rooms{
        using TI = T_TI;
        static constexpr TI ROOMS = T_ROOMS, CAMERAS = T_CAMERAS;
        using SPEC = hyperlux::Specification<RenderConfig<TI, CAMERAS, T_BLUR_SAMPLES>>;
        hyperlux::AssetLibrary<SPEC> library;
        std::vector<std::unique_ptr<HyperLux<SPEC>>> renderers;
        std::vector<Pose<float>> sites;
        std::vector<Layout<float, config::COURSE::GATES>> layouts, surveys; // built course and its (slightly wrong) survey
    };
    template <typename DEVICE, typename TI, TI CAMERAS, TI ROOMS, TI BLUR>
    void malloc(DEVICE& device, Rooms<TI, CAMERAS, ROOMS, BLUR>& rooms, TI first_scene, unsigned seed){
        using namespace rl_tools;
        using ROOMS_TYPE = Rooms<TI, CAMERAS, ROOMS, BLUR>;
        using SPEC = typename ROOMS_TYPE::SPEC;
        rl_tools::malloc(device, rooms.library);
        hyperlux::datasets::procthor::Train200::Corpus corpus;
        enumerate(device, hyperlux::datasets::procthor::Train200{}, corpus);
        for(TI room_i = 0; room_i < ROOMS; room_i++){
            std::mt19937 rng(seed*7919 + room_i);
            hyperlux::Bundle<float> bundle;
#ifdef OPENRACE_SMOKE
            const char* scene_path = std::getenv("OPENRACE_SCENE");
            if(!scene_path){
                throw std::runtime_error("Set OPENRACE_SCENE to a local ProcTHOR GLB for smoke tests");
            }
            const std::string reference = scene_path;
#else
            const std::string reference = corpus.references[first_scene + room_i];
#endif
            if(!load<typename SPEC::SHADING, true>(device, bundle, reference)){
                throw std::runtime_error("cannot load " + reference);
            }
            const Site site = find_site(bundle.scene, rng, 1.0f, 1.3f);
            config::ENVIRONMENT environment;
            config::ENVIRONMENT::Parameters parameters;
            typename devices::DefaultCPU::SPEC::RANDOM::ENGINE<> engine;
            devices::DefaultCPU host;
            init(host, engine, seed*7919 + room_i);
            sample_initial_parameters(host, environment, parameters, engine);
            rooms.layouts.push_back(parameters.actual);
            rooms.surveys.push_back(parameters.surveyed);
            rooms.sites.push_back(add_course<config::COURSE>(host, bundle.scene, parameters.actual, site, rng));
            bundle.metadata.content_hash += "-course-" + std::to_string(seed) + "-" + std::to_string(room_i);
            const TI scene = insert(device, rooms.library, bundle);
            rooms.renderers.push_back(std::make_unique<HyperLux<SPEC>>());
            rl_tools::malloc(device, *rooms.renderers.back(), rooms.library);
            init(device, *rooms.renderers.back(), rooms.library, scene);
            if(site.obstructions > 0){
                std::cout << "room " << room_i << " has " << site.obstructions << " triangles inside the flight volume" << std::endl;
            }
        }
    }
    template <typename DEVICE, typename TI, TI CAMERAS, TI ROOMS, TI BLUR>
    void free(DEVICE& device, Rooms<TI, CAMERAS, ROOMS, BLUR>& rooms){
        for(auto& renderer: rooms.renderers){
            rl_tools::free(device, *renderer);
        }
        rl_tools::free(device, rooms.library);
    }
}
