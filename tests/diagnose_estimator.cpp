#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn/layers/dense/operations_generic.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include "../src/checkpoint.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

// Replays a trained policy on the CPU and prints the seconds before the estimate is lost
namespace rlt = rl_tools;
namespace r = rl_tools::racing;
using DEVICE = rlt::devices::DefaultCPU;
using namespace config;

int main(int argc, char** argv){
    using namespace rl_tools;
    DEVICE device;
    DEVICE::SPEC::RANDOM::ENGINE<> rng;
    init(device);
    init(device, rng, argc > 4 ? std::atoi(argv[4]) : 11);
    using ACTOR = actor::FORWARD<1>;
    ACTOR policy;
    ACTOR::Buffer<> buffer;
    malloc(device, policy);
    malloc(device, buffer);
    load_actor(device, policy, argv[1]);
    const int episodes = std::atoi(argv[2]), verbose = std::atoi(argv[3]);
    ENVIRONMENT environment;
    environment.hover_start = 1;
    environment.severity = 1;
    Tensor<tensor::Specification<T, TI, ACTOR::INPUT_SHAPE>> observation;
    Tensor<tensor::Specification<T, TI, ACTOR::OUTPUT_SHAPE>> action;
    Matrix<matrix::Specification<T, TI, 1, ENVIRONMENT::Observation::DIM>> observation_row;
    Matrix<matrix::Specification<T, TI, 1, ENVIRONMENT::ACTION_DIM>> action_row;
    malloc(device, observation_row);
    malloc(device, action_row);
    malloc(device, observation);
    malloc(device, action);
    int lost = 0, crashed = 0, lost_after_blackout = 0;
    double seconds = 0;
    std::vector<double> errors;
    for(int episode = 0; episode < episodes; episode++){
        ENVIRONMENT::Parameters p;
        ENVIRONMENT::State s, next;
        sample_initial_parameters(device, environment, p, rng);
        sample_initial_state(device, environment, p, s, rng);
        std::vector<std::string> lines;
        int since_blackout = 1000;
        for(int tick = 0; tick < 1500; tick++){
            observe(device, environment, p, s, ENVIRONMENT::Observation{}, observation_row, rng);
            for(TI i = 0; i < ENVIRONMENT::Observation::DIM; i++){
                set(device, observation, get(observation_row, 0, i), 0, 0, i);
            }
            evaluate(device, policy, observation, action, buffer, rng, Mode<mode::Evaluation<>>{});
            for(TI i = 0; i < ENVIRONMENT::ACTION_DIM; i++){
                set(action_row, 0, i, math::clamp(device.math, get(device, action, 0, 0, i), (T)-1, (T)1));
            }
            step(device, environment, p, s, action_row, next, rng);
            s = next;
            seconds += 0.01;
            since_blackout = s.blackout > 0 ? 0 : since_blackout + 1;
            const T* pose = s.poses[ENVIRONMENT_SPEC::LATENCY_TICKS];
            const auto& m = s.estimator.mean;
            const T e[3] = {m.position[0] - pose[0], m.position[1] - pose[1], m.position[2] - pose[2]};
            const T error = r::norm(device, e);
            T dot = 0;
            for(int i = 0; i < 4; i++){ dot += m.orientation[i]*pose[3 + i]; }
            char line[400];
            std::snprintf(line, sizeof(line), "  %5d pos %5.2f %5.2f %5.2f err %5.3f ang %5.3f std %5.3f used %2d blackout %2d v %4.2f verr %5.2f scale %4.2f rate %5.1f %5.1f %5.1f est %5.1f %5.1f %5.1f cmd %4.2f %5.1f %5.1f %5.1f t%d", tick, pose[0], pose[1], pose[2], error, 2*std::acos(std::fmin(1.f, std::fabs(dot))), r::uncertainty(device, s.estimator), s.marks_used, s.blackout, r::norm(device, s.vehicle.body.linear_velocity), r::norm(device, m.velocity) - r::norm(device, s.vehicle.body.linear_velocity), m.thrust_scale, s.vehicle.body.angular_velocity[0], s.vehicle.body.angular_velocity[1], s.vehicle.body.angular_velocity[2], s.estimator.mean.rate[0], s.estimator.mean.rate[1], s.estimator.mean.rate[2], get(action_row, 0, 0)*0.7+0.3, get(action_row, 0, 1)*12, get(action_row, 0, 2)*12, get(action_row, 0, 3)*12, s.target);
            lines.push_back(line);
            errors.push_back(error);
            if(error > 0.15f || s.crashed){
                const bool is_lost = error > 0.15f;
                lost += is_lost;
                crashed += !is_lost;
                lost_after_blackout += is_lost && since_blackout < 40;
                if(episode < verbose){
                    std::printf("episode %d %s\n", episode, is_lost ? "LOST" : "CRASHED WITH GOOD ESTIMATE");
                    for(size_t i = lines.size() > 45 ? lines.size() - 45 : 0; i < lines.size(); i += 2){
                        std::printf("%s\n", lines[i].c_str());
                    }
                }
                break;
            }
        }
    }
    std::sort(errors.begin(), errors.end());
    std::printf("%.0f s flown: lost %d (%d within 0.4 s of a blackout), crashed with a good estimate %d; error median %.3f p90 %.3f p99 %.3f\n", seconds, lost, lost_after_blackout, crashed, errors[errors.size()/2], errors[errors.size()*9/10], errors[errors.size()*99/100]);
}
