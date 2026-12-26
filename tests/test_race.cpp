#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn/layers/dense/operations_generic.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include "../src/checkpoint.h"
#include "../src/pilot.h"
#include "hover_stress.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <thread>
#include <vector>

// test_race policy.tar [flights] [laps] [seed] [robust|measured|rotor] [finishes]: robust, measured or rotor is the preset the simulated aircraft come from, finishes a file for the states at the end of the races (train_stop --finishes); take-off, race and landing of the ground-station code with the model errors of src/stress.h
using namespace config;
struct Flight{
    std::string end = "timeout";
    T race_seconds = 0, top_speed = 0, mean_speed = 0, clearance = 1, estimate_error = 0;
    int passed = 0;
    bool finished = false;
    AIRCRAFT::State finish;
};
template <typename DEVICE, typename RNG>
Flight fly(DEVICE& device, pilot::Pilot& p, stress::Scenario& s, int laps, RNG& rng){
    using namespace rl_tools;
    Flight result;
    AIRCRAFT::State state;
    sample_initial_state(device, s.environment, s.parameters, state, rng);
    auto& body = state.vehicle.body;
    ground::Stand stand;
    const auto uniform = [&](T width){
        return random::uniform_real_distribution(device.random, -width, width, rng);
    };
    ground::place(device, stand, state, COURSE::start(0) + uniform((T)0.05), COURSE::start(1) + uniform((T)0.05), uniform((T)0.12));
    init(device, p, s.parameters.surveyed, laps);
    T command[4] = {0, 0, 0, 0};
    int racing_ticks = 0;
    for(int tick = 0; tick < 2000 + laps*1500; tick++){
        ground::step(device, s.parameters, stand, state, command);
        if(stand.airborne){
            stress::errors::disturb(device, s.parameters.disturbance, state.disturbance, body, ENVIRONMENT_SPEC::DT, rng);
        }
        const auto phase = p.phase;
        racing::Detection<T> detections[COURSE::MARKS + DETECTOR::MAX_OUTLIERS];
        const int n = sense(device, s.environment, s.parameters, state, detections, rng);
        const bool armed = step(device, p, detections, n, true, command, rng);
        if(phase == pilot::Phase::RACE && p.phase == pilot::Phase::RETURN){
            result.finished = true;
            result.finish = state;
            result.finish.estimator = p.tracker.estimator;
            result.finish.estimate = p.tracker.estimate;
            std::copy(&p.tracker.actions[0][0], &p.tracker.actions[0][0] + 4*ENVIRONMENT_SPEC::HISTORY, &result.finish.actions[0][0]);
        }
        if(p.phase == pilot::Phase::RACE){
            racing_ticks++;
            const T speed = racing::norm(device, body.linear_velocity);
            result.mean_speed += speed;
            result.top_speed = std::max(result.top_speed, speed);
            result.clearance = std::min(result.clearance, state.nearest);
            T miss = 0;
            for(int i = 0; i < 3; i++){
                miss += (body.position[i] - p.tracker.estimate.position[i])*(body.position[i] - p.tracker.estimate.position[i]);
            }
            result.estimate_error += miss;
            result.passed = p.passed;
        }
        // the real obstacles, not the smaller volume the policies are trained to stay in: gates, door, desk, fridge, bed
        const bool low = body.position[2] < (T)0.04 && (phase == pilot::Phase::RACE || phase == pilot::Phase::RETURN);
        if(stand.airborne && (low || state.nearest < VEHICLE::RADIUS || body.position[0] < (T)-1.40 || body.position[0] > (T)1.70 || body.position[1] < (T)-0.95 || body.position[1] > (T)0.85)){
            result.end = std::string("crash in ") + pilot::NAMES[(int)phase];
            break;
        }
        if(stand.airborne && !armed){
            result.end = phase == pilot::Phase::LAND ? (body.position[2] < (T)0.12 ? "landed" : "cut above the floor") : std::string("cut in ") + pilot::NAMES[(int)phase];
            break;
        }
    }
    result.race_seconds = racing_ticks*ENVIRONMENT_SPEC::DT;
    result.mean_speed /= std::max(1, racing_ticks);
    result.estimate_error = std::sqrt(result.estimate_error/std::max(1, racing_ticks));
    return result;
}
int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc < 2){
        std::fprintf(stderr, "Usage: %s policy.tar [flights] [laps] [seed] [robust|measured|rotor] [finishes]\n", argv[0]);
        return 2;
    }
    preset::follow(argv, argv[1]);
    const int flights = argc > 2 ? std::atoi(argv[2]) : 400, laps = argc > 3 ? std::atoi(argv[3]) : 1, first = argc > 4 ? std::atoi(argv[4]) : 1000;
    const std::string aircraft = argc > 5 ? argv[5] : "robust";
    if(!racing::presets::with<T>(aircraft, [](auto){})){
        std::fprintf(stderr, "unknown aircraft %s\n", aircraft.c_str());
        return 2;
    }
    std::ofstream finishes;
    if(argc > 6){
        finishes.open(argv[6], std::ios::binary);
    }
    int failures = 0;
    std::printf("%-14s %7s %8s %8s %8s %8s %9s  %s\n", "model errors", "failed", "lap", "mean", "top", "estimate", "clearance", "ends");
    for(int row = 0; row < stress::N + 4; row++){
        T level[stress::N] = {};
        std::string name = "training";
        if(row > 0 && row <= stress::N){
            level[row - 1] = 1;
            name = stress::errors::NAMES[row - 1];
        }
        else if(row > stress::N){
            const T all = (row - stress::N)*(T)0.25;
            std::fill(level, level + stress::N, all);
            name = "all at " + std::to_string((int)(100*all)) + " %";
        }
        std::vector<Flight> results(flights);
        std::vector<std::thread> threads;
        const int n_threads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
        for(int thread_i = 0; thread_i < n_threads; thread_i++){
            threads.emplace_back([&, thread_i]{
                devices::DefaultCPU device;
                devices::DefaultCPU::SPEC::RANDOM::ENGINE<> rng;
                init(device);
                pilot::Pilot p;
                malloc(device, p);
                load_policies(device, p, argv[1]);
                p.smoothness = 0.25;
                for(int flight = thread_i; flight < flights; flight += n_threads){
                    init(device, rng, first + flight);
                    stress::Scenario scenario;
                    racing::presets::with<T>(aircraft, [&](auto preset){
                        stress::sample<decltype(preset)>(device, scenario, level, rng);
                    });
                    results[flight] = fly(device, p, scenario, laps, rng);
                }
                free(device, p);
            });
        }
        for(auto& thread: threads){
            thread.join();
        }
        std::map<std::string, int> ends;
        std::vector<T> clearances;
        double seconds = 0, mean = 0, top = 0, estimate = 0;
        for(const auto& r: results){
            ends[r.end]++;
            if(r.finished && finishes.is_open()){
                finishes.write((const char*)&r.finish, sizeof(r.finish));
            }
            if(r.end == "landed"){
                seconds += r.race_seconds;
                mean += r.mean_speed;
                top += r.top_speed;
                estimate += r.estimate_error;
                clearances.push_back(r.clearance);
            }
        }
        std::sort(clearances.begin(), clearances.end());
        const int n = clearances.size(), failed = flights - n, m = std::max(1, n);
        std::printf("%-14s %5.1f %% %6.2f s %4.2f m/s %4.2f m/s %5.1f cm %6.1f cm ", name.c_str(), 100.0*failed/flights, seconds/m/laps, mean/m, top/m, 100*estimate/m, n ? 100*clearances[n/2] : 0);
        for(const auto& [end, count]: ends){
            std::printf(" %s %d,", end.c_str(), count);
        }
        std::printf("\n");
        std::fflush(stdout);
        failures += row <= stress::N + 1 && failed > 0.02*flights;
    }
    return failures;
}
