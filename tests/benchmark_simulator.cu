#define RL_TOOLS_OPERATIONS_CPU_MUX_INCLUDE_CUDA
#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/random/operations_generic_array.h>
#include "../src/config.h"
#include <rl_tools/rl/environments/batch/operations_cuda.h>
#include <metra/metra.h>
#include <chrono>
#include <iostream>

namespace rlt = rl_tools;
using namespace config;
using GPU = rlt::devices::DEVICE_FACTORY_CUDA<>;
constexpr TI N = 8192;

template <typename TASK_, typename DETECTOR_>
void run(const char* name){
    using namespace rl_tools;
    using SPEC = racing::Specification<T, TI, COURSE, VEHICLE, CAMERA, TASK_, DETECTOR_>;
    using ENV = racing::Environment<SPEC>;
    using BATCH = rl::environments::batch::Independent<rl::environments::batch::Specification<ENV, N>>;
    GPU device;
    init(device);
    devices::random::CUDA::ENGINE<devices::random::CUDA::Specification<TI, N>> rng;
    malloc(device, rng);
    init(device, rng, 1);
    BATCH environment;
    malloc(device, environment);
    init(device, environment);
    Tensor<tensor::Specification<typename ENV::Parameters, TI, tensor::Shape<TI, N>>> parameters;
    Tensor<tensor::Specification<typename ENV::State, TI, tensor::Shape<TI, N>>> states, next;
    Tensor<tensor::Specification<T, TI, tensor::Shape<TI, N, 4>>> actions;
    Tensor<tensor::Specification<T, TI, tensor::Shape<TI, N>>> rewards;
    Tensor<tensor::Specification<bool, TI, tensor::Shape<TI, N>>> flags;
    Tensor<tensor::Specification<T, TI, tensor::Shape<TI, N, ENV::Observation::DIM>>> observations;
    malloc(device, parameters);
    malloc(device, states);
    malloc(device, next);
    malloc(device, actions);
    malloc(device, rewards);
    malloc(device, flags);
    malloc(device, observations);
    set_all(device, actions, (T)-0.1);
    set_all(device, flags, true);
    const auto time = [&](const char* label, auto&& f){
        cudaDeviceSynchronize();
        const auto start = std::chrono::steady_clock::now();
        for(int i = 0; i < 50; i++){
            f();
        }
        cudaDeviceSynchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()/50;
        std::cout << name << " " << label << " " << ms << " ms" << std::endl;
        metra::log(std::string("drone-racing/simulator/") + name + "/" + label + "-ms", ms);
    };
    time("sample_initial_parameters", [&](){ sample_initial_parameters(device, environment, parameters, flags, rng); });
    time("sample_initial_state", [&](){ sample_initial_state(device, environment, parameters, states, flags, rng); });
    time("step", [&](){ step(device, environment, parameters, states, actions, next, rng); });
    time("step along a flight", [&](){
        step(device, environment, parameters, states, actions, next, rng);
        copy(device, device, next, states);
    });
    time("reward", [&](){ reward(device, environment, parameters, states, actions, next, rewards, rng); });
    time("observe", [&](){ observe(device, environment, parameters, states, typename ENV::Observation{}, observations, rng); });
}
struct WithoutEstimator: TASK{
    static constexpr bool ESTIMATOR_IN_LOOP = false;
};
struct WithoutDetections: DETECTOR{
    static constexpr T FRAME_LOSS = 1;
};
int main(){
    std::cout << "state " << sizeof(ENVIRONMENT::State) << " bytes, parameters " << sizeof(ENVIRONMENT::Parameters) << " bytes" << std::endl;
    run<WithoutEstimator, DETECTOR>("physics");
    run<TASK, WithoutDetections>("propagation");
    run<TASK, DETECTOR>("full");
}
