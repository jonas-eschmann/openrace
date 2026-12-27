#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/random/operations_generic_array.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_generic.h>
#include "../src/actor.h"
#include <rl_tools/rl/components/on_policy_runner/operations_cpu_mux.h>
#include <rl_tools/rl/algorithms/ppo/operations_generic.h>
#include "../src/training_config.h"
#include "../src/metal_ppo.h"

using namespace rl_tools;
using namespace config;
namespace runner = rl::components::on_policy_runner;
namespace models = nn_models;
struct Parameters: PPO_PARAMETERS{
    static constexpr TI BATCH_SIZE = 256;
};
constexpr TI N = Parameters::BATCH_SIZE;
using Batch = rl::environments::batch::Independent<rl::environments::batch::Specification<ENVIRONMENT, N>>;
using Capability = nn::capability::Gradient<nn::parameters::Adam, true>;
using Actor = models::sequential::Build<Capability, actor::MODULE, actor::INPUT_SHAPE<ENVIRONMENT::Observation, N>>;
using CriticMLP = models::mlp::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, 1, 3, CRITIC_HIDDEN_DIM, actor::RELU, actor::IDENTITY>>;
using Critic = models::sequential::Build<Capability, models::sequential::Module<CriticMLP>, actor::INPUT_SHAPE<ENVIRONMENT::ObservationPrivileged, N>>;
using Spec = rl::algorithms::ppo::Specification<TYPE_POLICY, TI, Batch, Actor, Critic, Parameters>;
using RunnerSpec = runner::Specification<TYPE_POLICY, Batch, Actor::State<true>>;
using Dataset = runner::Dataset<runner::DatasetSpecification<RunnerSpec, 2>>;
using Adam = nn::optimizers::Adam<nn::optimizers::adam::Specification<TYPE_POLICY, TI, ADAM_PARAMETERS>>;

template<typename Tensor>
void check(const Tensor& cpu, const Tensor& gpu, const char* field){
    double squared = 0, scale = 0;
    for(size_t i = 0; i < Tensor::SPEC::SIZE; i++){
        double x = data(cpu)[i], y = data(gpu)[i];
        squared += (x-y)*(x-y);
        scale += x*x;
    }
    if(!(squared <= 1e-8*scale + 1e-12)) throw std::runtime_error(std::string("PPO ") + field + " mismatch, L2 error " + std::to_string(std::sqrt(squared)) + ", CPU norm " + std::to_string(std::sqrt(scale)));
}
template<typename Parameter>
void check_parameter(const Parameter& cpu, const Parameter& gpu){
    check(cpu.gradient, gpu.gradient, "gradient");
    check(cpu.gradient_first_order_moment, gpu.gradient_first_order_moment, "first moment");
    check(cpu.gradient_second_order_moment, gpu.gradient_second_order_moment, "second moment");
    check(cpu.parameters, gpu.parameters, "parameter");
}
template<typename Network>
void check_layers(const Network& cpu, const Network& gpu){
    const auto layer = [](const auto& a, const auto& b){
        check_parameter(a.weights, b.weights);
        check_parameter(a.biases, b.biases);
    };
    layer(cpu.input_layer, gpu.input_layer);
    layer(cpu.hidden_layers[0], gpu.hidden_layers[0]);
    layer(cpu.output_layer, gpu.output_layer);
}

void check_rollout(devices::DEVICE_FACTORY<>& device, rl::algorithms::PPO<Spec>& ppo, Actor::Buffer<true>& actor_buffer){
    using DS = runner::DatasetSpecification<RunnerSpec, 4>;
    using RNG = devices::generic::random::ArrayENGINE<devices::generic::random::ArraySpecification<TI, N, true>>;
    Batch env;
    rl::components::OnPolicyRunner<RunnerSpec> state;
    runner::Buffer<RunnerSpec> buffer;
    runner::ValueState<Critic, DS> values;
    runner::ValueBuffer<Critic, DS> value_buffer;
    runner::Dataset<DS> cpu, gpu;
    RNG rng;
    malloc(device, env);
    malloc(device, state);
    malloc(device, buffer);
    malloc(device, values);
    malloc(device, value_buffer);
    malloc(device, cpu);
    malloc(device, gpu);
    malloc(device, rng);
    init(device, env);
    for(TI i = 0; i < N; i++) get_ref(device, env.environments, i) = ENVIRONMENT{};
    const auto start = [&](){
        init(device, rng, 17);
        init(device, state, env, rng);
        for(TI i = 0; i < N; i++){
            if(i < N/2) set(device, state.episode_step, RunnerSpec::STEP_LIMIT - 1 - i%4, i);
            if(i >= 3*N/4) get_ref(device, state.states, i).vehicle.body.position[2] = -1;
        }
    };
    start();
    collect(device, cpu, state, buffer, env, ppo.actor, actor_buffer, ppo.critic, values, value_buffer, rng, Spec::COLLECTION_MODE{});
    estimate_generalized_advantages(device, cpu, cpu.bootstrap_values, Parameters{});
    start();
    auto rollout = metal_training::build_rollout(ppo);
    metal_training::collect(device, gpu, state, buffer, env, ppo.actor, rollout, rng);
    estimate_generalized_advantages(device, gpu, gpu.bootstrap_values, Parameters{});
    size_t timeouts = 0, crashes = 0;
    for(TI i = 0; i < DS::STEPS_TOTAL; i++){
        const auto match = [&](const auto& a, const auto& b){
            for(TI j = 0; j < a.COLS; j++){
                float x = get(a, i, j), y = get(b, i, j);
                if(!(std::abs(x-y) <= 1e-4f*(1 + std::abs(x)))) throw std::runtime_error("Rollout mismatch at row " + std::to_string(i) + ", CPU " + std::to_string(x) + ", Metal " + std::to_string(y));
            }
        };
        match(cpu.actions, gpu.actions);
        match(cpu.action_log_probs, gpu.action_log_probs);
        match(cpu.rewards, gpu.rewards);
        match(cpu.truncated, gpu.truncated);
        match(cpu.terminated, gpu.terminated);
        match(cpu.values, gpu.values);
        match(cpu.advantages, gpu.advantages);
        match(cpu.target_values, gpu.target_values);
        if(get(cpu.terminated, i, 0)) crashes++;
        else{
            match(cpu.bootstrap_values, gpu.bootstrap_values);
            if(get(cpu.truncated, i, 0)) timeouts++;
        }
    }
    if(!crashes || !timeouts) throw std::runtime_error("Rollout did not exercise both kinds of reset");
}

int main(){
    using Device = devices::DEVICE_FACTORY<>;
    Device device;
    Device::SPEC::RANDOM::ENGINE<> rng;
    init(device);
    init(device, rng, 7);
    rl::algorithms::PPO<Spec> cpu, gpu;
    Adam actor_cpu, critic_cpu, actor_gpu, critic_gpu;
    malloc(device, cpu);
    malloc(device, gpu);
    malloc(device, actor_cpu);
    malloc(device, critic_cpu);
    malloc(device, actor_gpu);
    malloc(device, critic_gpu);
    init(device, cpu, actor_cpu, critic_cpu, rng);
    init(device, gpu, actor_gpu, critic_gpu, rng);
    copy(device, device, cpu, gpu);
    Dataset dataset;
    rl::algorithms::ppo::Buffers<rl::algorithms::ppo::BufferSpecification<Spec>> buffers;
    Actor::Buffer<true> actor_buffer;
    Critic::Buffer<true> critic_buffer;
    malloc(device, dataset);
    malloc(device, buffers);
    malloc(device, actor_buffer);
    malloc(device, critic_buffer);
    check_rollout(device, gpu, actor_buffer);
    auto batch = metal_training::build_ppo(gpu);
    const auto sample = [&](){ return random::uniform_real_distribution(device.random, -1.f, 1.f, rng); };
    set_all(device, dataset.scalar_data, 0.f);
    for(int update = 0; update < 2; update++){
        // A warm start freezes the actor while the critic learns.
        get_ref(device, actor_cpu.parameters, 0).alpha = get_ref(device, actor_gpu.parameters, 0).alpha = update == 0 ? 0.f : INITIAL_LEARNING_RATE;
        for(size_t i = 0; i < Dataset::STEPS_TOTAL*ENVIRONMENT::Observation::DIM; i++) data(dataset.all_observations)[i] = sample();
        for(size_t i = 0; i < Dataset::STEPS_TOTAL*ENVIRONMENT::ObservationPrivileged::DIM; i++) data(dataset.all_observations_privileged)[i] = sample();
        for(size_t i = 0; i < Dataset::STEPS_TOTAL; i++){
            for(size_t j = 0; j < ENVIRONMENT::ACTION_DIM; j++) set(dataset.actions, i, j, 0.4f*sample());
            // Exercise both sides of the clipping interval, positive and negative advantages.
            set(dataset.action_log_probs, i, 0, -1.f - 0.8f*sample());
            set(dataset.advantages, i, 0, sample() + 0.3f);
            set(dataset.target_values, i, 0, sample());
        }
        train(device, cpu, dataset, actor_cpu, critic_cpu, buffers, actor_buffer, critic_buffer, rng);
        metal_training::train(device, gpu, dataset, actor_gpu, critic_gpu, batch);
        check_layers(get_last_layer(cpu.actor), get_last_layer(gpu.actor));
        check_layers(get_last_layer(cpu.critic), get_last_layer(gpu.critic));
        check_parameter(get_last_layer(cpu.actor).log_std, get_last_layer(gpu.actor).log_std);
    }
}
