#ifndef __APPLE__
#define RL_TOOLS_OPERATIONS_CPU_MUX_INCLUDE_CUDA
#endif
#include <rl_tools/operations/cpu_mux.h>
#include <metra/metra.h>
#include <rl_tools/random/operations_generic_array.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#ifndef __APPLE__
#include <rl_tools/nn/optimizers/adam/instance/operations_cuda.h>
#endif
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn/layers/dense/operations_generic.h>
#ifndef __APPLE__
#include <rl_tools/nn/layers/dense/operations_cuda.h>
#endif
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_generic.h>
#ifndef __APPLE__
#include <rl_tools/nn/optimizers/adam/operations_cuda.h>
#endif
#include <rl_tools/nn/loss_functions/mse/operations_generic.h>
#ifndef __APPLE__
#include <rl_tools/nn/loss_functions/mse/operations_cuda.h>
#endif
#include "actor.h"
#include <rl_tools/rl/components/on_policy_runner/operations_cpu_mux.h>
#ifndef __APPLE__
#include <rl_tools/rl/algorithms/ppo/operations_cuda.h>
#endif
#include <rl_tools/rl/algorithms/ppo/operations_generic.h>
#include "training_config.h"
#include "checkpoint.h"
#ifdef __APPLE__
#include "metal_ppo.h"
#endif

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

namespace rlt = rl_tools;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
#ifdef __APPLE__
using DEVICE_GPU = DEVICE;
#else
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<>;
#endif
using namespace config;
#if defined(TRAIN_STOP)
using TRAINED = STOP_ENVIRONMENT;
constexpr const char *NAME = "/stop.tar", *CURVE = "/stop-curve.csv", *TRAJECTORIES = "/stop-trajectories.csv";
#elif defined(TRAIN_HOVER)
using TRAINED = HOVER_ENVIRONMENT;
constexpr const char *NAME = "/hover.tar", *CURVE = "/hover-curve.csv", *TRAJECTORIES = "/hover-trajectories.csv";
#else
using TRAINED = ENVIRONMENT;
constexpr const char *NAME = "/policy.tar", *CURVE = "/curve.csv", *TRAJECTORIES = "/trajectories.csv";
#endif
using TRAINED_TASK = TRAINED::SPEC::TASK;
using RNG = typename DEVICE::SPEC::RANDOM::ENGINE<>;
#ifdef __APPLE__
using RNG_GPU = rlt::devices::generic::random::ArrayENGINE<rlt::devices::generic::random::ArraySpecification<TI, N_ENVIRONMENTS, true>>;
#else
using RNG_GPU = rlt::devices::random::CUDA::ENGINE<rlt::devices::random::CUDA::Specification<TI, N_ENVIRONMENTS>>;
#endif
using BATCH = rlt::rl::environments::batch::Independent<rlt::rl::environments::batch::Specification<TRAINED, N_ENVIRONMENTS>>;
namespace models = rlt::nn_models;
using CRITIC_MODULE = models::sequential::Module<models::mlp::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, 1, 3, CRITIC_HIDDEN_DIM, actor::RELU, actor::IDENTITY>>>;
using CAPABILITY_ADAM = rlt::nn::capability::Gradient<rlt::nn::parameters::Adam, true>;
using ACTOR_TYPE = models::sequential::Build<CAPABILITY_ADAM, actor::MODULE, actor::INPUT_SHAPE<TRAINED::Observation, BATCH_SIZE>>;
using CRITIC_TYPE = models::sequential::Build<CAPABILITY_ADAM, CRITIC_MODULE, actor::INPUT_SHAPE<TRAINED::ObservationPrivileged, BATCH_SIZE>>;
using OPTIMIZER = rlt::nn::optimizers::Adam<rlt::nn::optimizers::adam::Specification<TYPE_POLICY, TI, ADAM_PARAMETERS, true>>;
using PPO_SPEC = rlt::rl::algorithms::ppo::Specification<TYPE_POLICY, TI, BATCH, ACTOR_TYPE, CRITIC_TYPE, PPO_PARAMETERS>;
using PPO_TYPE = rlt::rl::algorithms::PPO<PPO_SPEC>;
using PPO_BUFFERS = rlt::rl::algorithms::ppo::Buffers<rlt::rl::algorithms::ppo::BufferSpecification<PPO_SPEC, true>>;
namespace on_policy_runner = rlt::rl::components::on_policy_runner;
using RUNNER_SPEC = on_policy_runner::Specification<TYPE_POLICY, BATCH, typename ACTOR_TYPE::template State<true>, TRAINED::Observation, TRAINED::ObservationPrivileged, T, T, TRAINED::EPISODE_STEP_LIMIT, false, true, PPO_PARAMETERS::BOOTSTRAP_TRUNCATIONS>;
using RUNNER = rlt::rl::components::OnPolicyRunner<RUNNER_SPEC>;
using RUNNER_BUFFER = on_policy_runner::Buffer<RUNNER_SPEC>;
using DATASET_SPEC = on_policy_runner::DatasetSpecification<RUNNER_SPEC, ROLLOUT_STEPS, true>;
using DATASET = on_policy_runner::Dataset<DATASET_SPEC>;
using HOST_STATES = rlt::Tensor<rlt::tensor::Specification<TRAINED::State, TI, rlt::tensor::Shape<TI, N_ENVIRONMENTS>>>;

double seconds_since(const std::chrono::steady_clock::time_point& start){
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

T speed_limit = TRAINED_TASK::SPEED_LIMIT, errors = 1, draughts = 1, crash_factor = 1; // --speed, --errors, --draughts, --crash
TI iterations = ITERATIONS; // --iterations
std::vector<TRAINED::State> finishes; // --finishes
TRAINED::State* finishes_gpu = nullptr;
void configure(BATCH& batch, T hover_start, T severity, T caution = 1, T smoothest = 1){
    std::vector<TRAINED> environments(N_ENVIRONMENTS);
    for(auto& environment: environments){
        environment.hover_start = hover_start;
        environment.severity = severity;
        environment.errors = errors;
        environment.speed_limit = speed_limit;
        environment.draughts = draughts;
        environment.crash = crash_factor;
        environment.finishes = finishes_gpu;
        environment.n_finishes = finishes.size();
        environment.caution = caution;
        environment.smoothest = smoothest;
    }
#ifdef __APPLE__
    std::copy(environments.begin(), environments.end(), rlt::data(batch.environments));
#else
    cudaMemcpy(rlt::data(batch.environments), environments.data(), environments.size()*sizeof(TRAINED), cudaMemcpyHostToDevice);
#endif
}
// deterministic policy, randomized vehicles and layouts, full detector-model/estimator loop
template<typename ActorBuffer>
void evaluate_policy(DEVICE_GPU& device_gpu, DEVICE& device, BATCH& environment, RUNNER& runner, RUNNER_BUFFER& runner_buffer, ACTOR_TYPE& policy, ActorBuffer& actor_buffer, RNG_GPU& rng_gpu, const std::string& trajectory_path){
    using namespace rl_tools;
#ifdef __APPLE__
    auto& states = runner.states;
#else
    HOST_STATES states;
    malloc(device, states);
#endif
    rlt::Tensor<rlt::tensor::Specification<T, TI, rlt::tensor::Shape<TI, N_ENVIRONMENTS, TRAINED::Observation::DIM>>> observations;
    malloc(device_gpu, observations);
    reset(device_gpu, runner, environment, rng_gpu);
    std::vector<int> crash_step(N_ENVIRONMENTS, 0), passed(N_ENVIRONMENTS, 0);
    std::vector<double> speed(N_ENVIRONMENTS, 0), error(N_ENVIRONMENTS, 0), top_speed(N_ENVIRONMENTS, 0);
    std::vector<int> crash_target(COURSE::PASSAGES, 0), mark_histogram(5, 0);
    std::vector<double> lap_seconds;
    std::vector<int> lap_start(N_ENVIRONMENTS, -1);
    int arena_crashes = 0, confused = 0, lost = 0;
    std::ofstream trajectory(trajectory_path);
    trajectory << "environment,step,x,y,z,qw,qx,qy,qz,vx,vy,vz,ex,ey,ez,std,target,throttle,p,q,r\n";
    for(TI step_i = 1; step_i <= EVALUATION_STEPS; step_i++){
#ifdef __APPLE__
        metal_training::evaluate_step(device_gpu, environment, runner, runner_buffer, actor_buffer, observations, rng_gpu);
#else
        observe(device_gpu, environment, runner.env_parameters, runner.states, TRAINED::Observation{}, observations, rng_gpu);
        auto inputs = reshape_row_major(device_gpu, observations, typename ACTOR_TYPE::INPUT_SHAPE{});
        auto actions = reshape_row_major(device_gpu, runner_buffer.actions, typename ACTOR_TYPE::OUTPUT_SHAPE{});
        evaluate(device_gpu, policy, inputs, actions, actor_buffer, rng_gpu, rlt::Mode<rlt::mode::Evaluation<>>{});
        step(device_gpu, environment, runner.env_parameters, runner.states, runner_buffer.actions, runner_buffer.next_states, rng_gpu);
        copy(device_gpu, device_gpu, runner_buffer.next_states, runner.states);
        copy(device_gpu, device, runner.states, states);
#endif
        for(TI i = 0; i < N_ENVIRONMENTS; i++){
            if(crash_step[i]){
                continue;
            }
            const auto& s = get_ref(device, states, i);
            const auto& b = s.vehicle.body;
            if(s.crashed){
                crash_step[i] = step_i;
                crash_target[s.target]++;
                arena_crashes += s.nearest >= VEHICLE::RADIUS;
                confused += s.target != s.estimated_target;
                const T miss[3] = {s.estimate.position[0] - b.position[0], s.estimate.position[1] - b.position[1], s.estimate.position[2] - b.position[2]};
                lost += racing::norm(device, miss) > (T)0.1;
                continue;
            }
            const T v = racing::norm(device, b.linear_velocity);
            speed[i] += v;
            top_speed[i] = std::max(top_speed[i], (double)v);
            const T e[3] = {s.estimate.position[0] - b.position[0], s.estimate.position[1] - b.position[1], s.estimate.position[2] - b.position[2]};
            error[i] += e[0]*e[0] + e[1]*e[1] + e[2]*e[2];
            mark_histogram[std::min(4, s.marks_used)]++;
            if(s.passed != passed[i]){
                passed[i] = s.passed;
                if(s.target == 1){
                    if(lap_start[i] >= 0){
                        lap_seconds.push_back((step_i - lap_start[i])*ENVIRONMENT_SPEC::DT);
                    }
                    lap_start[i] = step_i;
                }
            }
            if(i < 8){
                trajectory << i << "," << step_i;
                for(int k = 0; k < 3; k++){
                    trajectory << "," << b.position[k];
                }
                for(int k = 0; k < 4; k++){
                    trajectory << "," << b.orientation[k];
                }
                for(int k = 0; k < 3; k++){
                    trajectory << "," << b.linear_velocity[k];
                }
                for(int k = 0; k < 3; k++){
                    trajectory << "," << s.estimate.position[k];
                }
                trajectory << "," << racing::uncertainty(device, s.estimator) << "," << s.target;
                T command[4];
                racing::action_to_command<VEHICLE>(device, s.actions[0], command);
                for(int k = 0; k < 4; k++){
                    trajectory << "," << command[k];
                }
                trajectory << "\n";
            }
        }
    }
    double steps = 0, speed_sum = 0, error_sum = 0, laps = 0;
    int survivors = 0, survive_10 = 0;
    for(TI i = 0; i < N_ENVIRONMENTS; i++){
        const double n = crash_step[i] ? crash_step[i] : EVALUATION_STEPS;
        steps += n;
        speed_sum += speed[i];
        error_sum += error[i];
        laps += passed[i]/(double)COURSE::PASSAGES;
        survivors += crash_step[i] == 0;
        survive_10 += crash_step[i] == 0 || crash_step[i] > 1000;
    }
    std::sort(lap_seconds.begin(), lap_seconds.end());
    const double survival = survivors/(double)N_ENVIRONMENTS, median_lap = lap_seconds.empty() ? 0 : lap_seconds[lap_seconds.size()/2];
    std::sort(top_speed.begin(), top_speed.end());
    std::cout << "evaluation: ";
    if constexpr(EVALUATION_STEPS >= 1000){
        std::cout << "survive 10 s " << survive_10/(double)N_ENVIRONMENTS << ", ";
    }
    std::cout << "survive " << EVALUATION_STEPS*ENVIRONMENT_SPEC::DT << " s " << survival << ", laps per crash " << laps/std::max<double>(1, N_ENVIRONMENTS - survivors) << ", median lap " << median_lap << " s, mean speed " << speed_sum/steps << " m/s, median top speed " << top_speed[N_ENVIRONMENTS/2] << " m/s, position rmse " << std::sqrt(error_sum/steps) << " m\n";
    std::cout << "crashes by next passage:";
    for(int count: crash_target){
        std::cout << " " << count;
    }
    std::cout << "; arena " << arena_crashes << ", target mismatch " << confused << ", estimate off by more than 0.1 m " << lost << "; marks used per tick (0,1,2,3,4+):";
    for(int count: mark_histogram){
        std::cout << " " << std::setprecision(3) << count/steps;
    }
    std::cout << std::endl;
    metra::log("drone-racing/policy/survival", survival);
    metra::log("drone-racing/policy/median-lap-seconds", median_lap);
    metra::log("drone-racing/policy/position-rmse", std::sqrt(error_sum/steps));
    free(device_gpu, observations);
#ifndef __APPLE__
    free(device, states);
#endif
}

int main(int argc, char** argv){
    using namespace rl_tools;
    for(; argc > 4; argc -= 2){
        const std::string option = argv[argc - 2];
        if(option == "--speed"){
            speed_limit = std::stof(argv[argc - 1]);
        }
        else if(option == "--errors"){ // of the race: the hardest level of src/stress.h
            errors = std::stof(argv[argc - 1])/TRAINED_TASK::HARDEST_ERRORS;
        }
        else if(option == "--draughts"){ // share of these errors that draughts reach
            draughts = std::stof(argv[argc - 1]);
        }
        else if(option == "--crash"){ // of the race: how many times TASK::CRASH a crash costs
            crash_factor = std::stof(argv[argc - 1]);
        }
        else if(option == "--iterations"){
            iterations = std::stoul(argv[argc - 1]);
        }
        else if(option == "--finishes"){ // of the stop: written by test_race
            std::ifstream file(argv[argc - 1], std::ios::binary | std::ios::ate);
            const size_t bytes = file ? (size_t)file.tellg() : 0;
            if(bytes == 0 || bytes % sizeof(TRAINED::State) != 0){
                std::cerr << "No finishes in " << argv[argc - 1] << "\n";
                return 2;
            }
            finishes.resize(bytes/sizeof(TRAINED::State));
            file.seekg(0);
            file.read((char*)finishes.data(), bytes);
        }
        else{
            break;
        }
    }
    if(argc < 3 || argc > 4){
        std::cerr << "Usage: " << argv[0] << " output-directory seed [warm-start.tar] [--speed m/s] [--errors level] [--draughts share] [--crash factor] [--iterations n] [--finishes file]\n";
        return 2;
    }
    const std::string output = argv[1];
    const TI seed = std::stoul(argv[2]);
    std::filesystem::create_directories(output);
    const auto start = std::chrono::steady_clock::now();
    DEVICE device;
    DEVICE_GPU device_gpu;
    init(device);
    init(device_gpu);
    RNG rng;
    RNG_GPU rng_gpu;
    malloc(device, rng);
    init(device, rng, seed);
    malloc(device_gpu, rng_gpu);
    init(device_gpu, rng_gpu, seed);
    if(!finishes.empty()){
#ifdef __APPLE__
        finishes_gpu = finishes.data();
#else
        cudaMalloc(&finishes_gpu, finishes.size()*sizeof(TRAINED::State));
        cudaMemcpy(finishes_gpu, finishes.data(), finishes.size()*sizeof(TRAINED::State), cudaMemcpyHostToDevice);
#endif
    }
    BATCH environment;
    malloc(device_gpu, environment);
    init(device_gpu, environment);
    configure(environment, TRAINED_TASK::HOVER_START, TRAINED_TASK::SENSING_SEVERITY);
    PPO_TYPE ppo_cpu, ppo;
    OPTIMIZER actor_optimizer_cpu, critic_optimizer_cpu, actor_optimizer, critic_optimizer;
    malloc(device, ppo_cpu);
    malloc(device, actor_optimizer_cpu);
    malloc(device, critic_optimizer_cpu);
    init(device, ppo_cpu, actor_optimizer_cpu, critic_optimizer_cpu, rng);
    if(argc == 4){
        load_actor<TRAINED::Observation>(device, ppo_cpu.actor, argv[3]);
    }
    malloc(device_gpu, ppo);
    malloc(device_gpu, actor_optimizer);
    malloc(device_gpu, critic_optimizer);
    copy(device, device_gpu, ppo_cpu, ppo);
    init(device_gpu, actor_optimizer);
    init(device_gpu, critic_optimizer);
    reset_optimizer_state(device_gpu, actor_optimizer, ppo.actor);
    reset_optimizer_state(device_gpu, critic_optimizer, ppo.critic);
#ifdef __APPLE__
    auto ppo_buffers = metal_training::build_ppo(ppo);
    auto actor_buffers = metal_training::build_rollout(ppo);
#else
    PPO_BUFFERS ppo_buffers;
    malloc(device_gpu, ppo_buffers);
    typename ACTOR_TYPE::template Buffer<true> actor_buffers;
    typename CRITIC_TYPE::template Buffer<true> critic_buffers;
    on_policy_runner::ValueState<CRITIC_TYPE, DATASET_SPEC> value_state;
    on_policy_runner::ValueBuffer<CRITIC_TYPE, DATASET_SPEC> value_buffer;
    malloc(device_gpu, actor_buffers);
    malloc(device_gpu, critic_buffers);
    malloc(device_gpu, value_state);
    malloc(device_gpu, value_buffer);
#endif
    DATASET dataset;
    RUNNER runner;
    RUNNER_BUFFER runner_buffer;
    malloc(device_gpu, dataset);
    malloc(device_gpu, runner);
    malloc(device_gpu, runner_buffer);
    init(device_gpu, runner, environment, rng_gpu);
#ifdef __APPLE__
    auto& host_dataset = dataset;
    auto& host_states = runner.states;
#else
    DATASET host_dataset;
    HOST_STATES host_states;
    malloc(device, host_dataset);
    malloc(device, host_states);
#endif
    std::ofstream curve(output + CURVE);
    curve << "iteration,seconds,reward,crashes_per_second,passed,estimate_error\n";
    for(TI iteration = 0; iteration < iterations; iteration++){
        const T remaining = 1 - (T)iteration/iterations;
        if(argc == 3 && iteration <= SMOOTHING_END && iteration % 10 == 0){ // under full difficulty from the start, hovering is the best the policy finds
            const T difficulty = std::min((T)1, (T)iteration/CURRICULUM), smoothest = std::clamp(((T)iteration - CURRICULUM)/(T)(SMOOTHING_END - CURRICULUM), (T)0, (T)1); // costs of motion from the start teach it to stay on the floor
            configure(environment, TRAINED_TASK::HOVER_START, TRAINED_TASK::SENSING_SEVERITY*(EASIEST_SEVERITY + (1 - EASIEST_SEVERITY)*difficulty), EASIEST_CAUTION + (1 - EASIEST_CAUTION)*difficulty, smoothest);
        }
        get_ref(device, actor_optimizer_cpu.parameters, (TI)0).alpha = FINAL_LEARNING_RATE + (INITIAL_LEARNING_RATE - FINAL_LEARNING_RATE)*remaining;
        copy(device, device_gpu, actor_optimizer_cpu.parameters, critic_optimizer.parameters);
        if(argc == 4){
            get_ref(device, actor_optimizer_cpu.parameters, (TI)0).alpha = iteration < CRITIC_WARM_UP ? 0 : FINAL_LEARNING_RATE + (WARM_START_LEARNING_RATE - FINAL_LEARNING_RATE)*remaining;
        }
        copy(device, device_gpu, actor_optimizer_cpu.parameters, actor_optimizer.parameters);
#ifdef __APPLE__
        metal_training::collect(device_gpu, dataset, runner, runner_buffer, environment, ppo.actor, actor_buffers, rng_gpu);
#else
        collect(device_gpu, dataset, runner, runner_buffer, environment, ppo.actor, actor_buffers, ppo.critic, value_state, value_buffer, rng_gpu, typename PPO_SPEC::COLLECTION_MODE{});
#endif
        estimate_generalized_advantages(device_gpu, dataset, dataset.bootstrap_values, PPO_PARAMETERS{});
#ifdef __APPLE__
        metal_training::train(device_gpu, ppo, dataset, actor_optimizer, critic_optimizer, ppo_buffers);
#else
        train(device_gpu, ppo, dataset, actor_optimizer, critic_optimizer, ppo_buffers, actor_buffers, critic_buffers, rng_gpu);
#endif
        if((iteration + 1) % 50 == 0 || iteration + 1 == iterations){
#ifdef __APPLE__
            metal_training::report_thermal_pressure();
#else
            copy(device_gpu, device, dataset.scalar_data, host_dataset.scalar_data);
            copy(device_gpu, device, runner.states, host_states);
#endif
            double reward_sum = 0, crashes = 0, passed = 0, error = 0;
            for(TI i = 0; i < DATASET_SPEC::STEPS_TOTAL; i++){
                reward_sum += get(host_dataset.rewards, i, 0);
                crashes += get(host_dataset.terminated, i, 0);
            }
            for(TI i = 0; i < N_ENVIRONMENTS; i++){
                const auto& s = get_ref(device, host_states, i);
                passed += s.passed;
                for(int k = 0; k < 3; k++){
                    const double e = s.estimate.position[k] - s.vehicle.body.position[k];
                    error += e*e;
                }
            }
            const double elapsed = seconds_since(start);
            const double reward_mean = reward_sum/DATASET_SPEC::STEPS_TOTAL, crash_rate = crashes/(DATASET_SPEC::STEPS_TOTAL*ENVIRONMENT_SPEC::DT), rmse = std::sqrt(error/N_ENVIRONMENTS);
            curve << iteration + 1 << "," << elapsed << "," << reward_mean << "," << crash_rate << "," << passed/N_ENVIRONMENTS << "," << rmse << std::endl;
            if((iteration + 1) % 100 == 0){
                std::cout << "iteration " << iteration + 1 << "/" << iterations << " t " << elapsed << " s, reward " << reward_mean << ", crashes/s " << crash_rate << ", passed " << passed/N_ENVIRONMENTS << ", estimate rmse " << rmse << std::endl;
            }
        }
    }
#ifndef __APPLE__
    cudaDeviceSynchronize();
#endif
    copy(device_gpu, device, ppo.actor, ppo_cpu.actor);
#if defined(TRAIN_STOP)
    save_actor<TRAINED::Observation>(device, ppo_cpu.actor, output + NAME, preset::FULL_AUTHORITY);
#else
    save_actor<TRAINED::Observation>(device, ppo_cpu.actor, output + NAME);
#endif
    const double training_seconds = seconds_since(start);
    std::cout << "training took " << training_seconds << " s for " << iterations*DATASET_SPEC::STEPS_TOTAL << " steps" << std::endl;
    metra::log("drone-racing/policy/training-seconds", training_seconds);
    configure(environment, 1, 1);
    evaluate_policy(device_gpu, device, environment, runner, runner_buffer, ppo.actor, actor_buffers, rng_gpu, output + TRAJECTORIES);
}
