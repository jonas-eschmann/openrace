#pragma once
#include "scene.h"
#include "detector_kernels.h"
#include <iostream>
#include <memory>
#ifdef __APPLE__
#include <future>
#endif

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
#ifndef __APPLE__
        hyperlux::AssetLibrary<SPEC> library;
#endif
        std::vector<std::unique_ptr<HyperLux<SPEC>>> renderers;
        std::vector<Pose<float>> sites;
        std::vector<Layout<float, config::COURSE::GATES>> layouts, surveys; // built course and its (slightly wrong) survey
    };
    template <typename DEVICE, typename TI, TI CAMERAS, TI ROOMS, TI BLUR>
    void malloc(DEVICE& device, Rooms<TI, CAMERAS, ROOMS, BLUR>& rooms, TI first_scene, unsigned seed){
        using namespace rl_tools;
        using ROOMS_TYPE = Rooms<TI, CAMERAS, ROOMS, BLUR>;
        using SPEC = typename ROOMS_TYPE::SPEC;
        hyperlux::datasets::procthor::Train200::Corpus corpus;
        enumerate(device, hyperlux::datasets::procthor::Train200{}, corpus);
        rooms.layouts.resize(ROOMS);
        rooms.surveys.resize(ROOMS);
        rooms.sites.resize(ROOMS);
        rooms.renderers.resize(ROOMS);
        std::vector<int> obstructions(ROOMS);
        const auto prepare = [&](DEVICE& device, TI room_i){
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
            rooms.layouts[room_i] = parameters.actual;
            rooms.surveys[room_i] = parameters.surveyed;
            rooms.sites[room_i] = add_course<config::COURSE>(host, bundle.scene, parameters.actual, site, rng);
            obstructions[room_i] = site.obstructions;
            auto& renderer = rooms.renderers[room_i];
            renderer = std::make_unique<HyperLux<SPEC>>();
#ifdef __APPLE__
            // HyperLux Metal uploads a separate copy per renderer and can release the host bundle after init.
            rl_tools::malloc(device, *renderer);
            init(device, *renderer, bundle);
#else
            bundle.metadata.content_hash += "-course-" + std::to_string(seed) + "-" + std::to_string(room_i);
            const TI scene = insert(device, rooms.library, bundle);
            rl_tools::malloc(device, *renderer, rooms.library);
            init(device, *renderer, rooms.library, scene);
#endif
        };
#ifdef __APPLE__
        // Bound concurrent GLB decodes. Each worker owns its device and writes disjoint room slots.
        constexpr TI workers = std::min<TI>(8, ROOMS);
        std::vector<std::future<void>> jobs;
        for(TI i = 0; i < workers; i++){
            jobs.emplace_back(std::async(std::launch::async, [&, i]{
                DEVICE local;
                init(local);
                local.logger.verbosity = device.logger.verbosity;
                for(TI room_i = i; room_i < ROOMS; room_i += workers) prepare(local, room_i);
            }));
        }
        for(auto& job: jobs) job.get();
#else
        rl_tools::malloc(device, rooms.library);
        for(TI room_i = 0; room_i < ROOMS; room_i++) prepare(device, room_i);
#endif
        for(TI room_i = 0; room_i < ROOMS; room_i++){
            if(obstructions[room_i] > 0){
                std::cout << "room " << room_i << " has " << obstructions[room_i] << " triangles inside the flight volume" << std::endl;
            }
        }
    }
    template <typename DEVICE, typename TI, TI CAMERAS, TI ROOMS, TI BLUR>
    void free(DEVICE& device, Rooms<TI, CAMERAS, ROOMS, BLUR>& rooms){
        for(auto& renderer: rooms.renderers){
            rl_tools::free(device, *renderer);
        }
#ifndef __APPLE__
        rl_tools::free(device, rooms.library);
#endif
    }
}
