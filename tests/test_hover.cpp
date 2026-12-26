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
#include <map>
#include <thread>
#include <vector>

// test_hover hover.tar [flights] [seconds] [seed] [smoothness] [crossings] [pace]; "-" instead of the policy tests the position controller
//: take-off and hover with one model error at a time and with all of them
using namespace config;
int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc < 2){
        std::fprintf(stderr, "Usage: %s hover.tar|- [flights] [seconds] [seed] [smoothness] [crossings] [pace]\n", argv[0]);
        return 2;
    }
    const int flights = argc > 2 ? std::atoi(argv[2]) : 400;
    const T seconds = argc > 3 ? std::atof(argv[3]) : 12;
    const int first = argc > 4 ? std::atoi(argv[4]) : 1000; // random seed of the first flight
    const int crossings = argc > 6 ? std::atoi(argv[6]) : 0; // of the box, 16 s each
    int failures = 0;
    std::printf("%-22s %7s %9s %9s %9s %9s %9s  %s\n", "model errors", "failed", "error", "95 %", "estimate", "speed", "shaking", "ends");
    for(int row = 0; row < stress::N + 4; row++){
        T level[stress::N] = {};
        std::string name = "training";
        if(row > 0 && row <= stress::N){
            level[row - 1] = 1;
            name = stress::errors::NAMES[row - 1];
        }
        else if(row > stress::N){
            const T all = row == stress::N + 1 ? (T)0.5 : row == stress::N + 2 ? (T)0.75 : (T)1;
            std::fill(level, level + stress::N, all);
            name = "all at " + std::to_string((int)(100*all)) + " %";
        }
        std::vector<stress::Result> results(flights);
        std::vector<std::thread> threads;
        const int n_threads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
        for(int thread_i = 0; thread_i < n_threads; thread_i++){
            threads.emplace_back([&, thread_i]{
                devices::DefaultCPU device;
                devices::DefaultCPU::SPEC::RANDOM::ENGINE<> rng;
                init(device);
                pilot::Pilot p;
                malloc(device, p);
                p.smoothness = argc > 5 ? std::atof(argv[5]) : 0.5;
                p.pace = argc > 7 ? std::atof(argv[7]) : 1;
                p.learned_hover = std::string(argv[1]) != "-";
                if(p.learned_hover){
                    load_actor<HOVER_ENVIRONMENT::Observation>(device, p.hover_policy, argv[1]);
                }
                for(int flight = thread_i; flight < flights; flight += n_threads){
                    init(device, rng, first + flight);
                    stress::Scenario scenario;
                    stress::sample(device, scenario, level, rng);
                    results[flight] = stress::fly(device, p, scenario, seconds, rng, crossings);
                }
                free(device, p);
            });
        }
        for(auto& thread: threads){
            thread.join();
        }
        std::map<std::string, int> ends;
        std::vector<T> errors;
        double estimate = 0, speed = 0, shaking = 0;
        std::vector<T> clearances;
        for(const auto& r: results){
            ends[r.end]++;
            if(r.end == "hovering"){
                errors.push_back(r.settled_error);
                estimate += r.estimate_error;
                speed += r.speed;
                shaking += r.shaking;
                clearances.push_back(r.clearance);
            }
        }
        std::sort(errors.begin(), errors.end());
        const int n = errors.size(), failed = flights - n;
        std::printf("%-22s %5.1f %% %7.1f cm %6.1f cm %6.1f cm %5.2f m/s %4.2f m/s2 ", name.c_str(), 100.0*failed/flights, n ? 100*errors[n/2] : 0, n ? 100*errors[n*95/100] : 0, 100*estimate/std::max(1, n), speed/std::max(1, n), shaking/std::max(1, n));
        std::sort(clearances.begin(), clearances.end());
        if(crossings > 0 && n){
            std::printf(" clearance of the centre %.1f cm, 5 %% %.1f cm ", 100*clearances[n/2], 100*clearances[n/20]);
        }
        for(const auto& [end, count]: ends){
            std::printf(" %s %d", end.c_str(), count);
        }
        std::printf("\n");
        std::fflush(stdout);
        failures += row <= stress::N + 1 && failed > 0.02*flights;
    }
    return failures;
}
