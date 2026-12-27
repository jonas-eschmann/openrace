#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/random/operations_generic_array.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include "../src/metal_policy.h"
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
    static constexpr TI BATCH_SIZE = 256, N_EPOCHS = 1;
};
constexpr TI N = Parameters::BATCH_SIZE;
using Batch = rl::environments::batch::Independent<rl::environments::batch::Specification<ENVIRONMENT, N>>;
using Capability = nn::capability::Gradient<nn::parameters::Adam, true>;
using Actor = models::sequential::Build<Capability, actor::MODULE, actor::INPUT_SHAPE<ENVIRONMENT::Observation, N>>;
using CriticMLP = models::mlp::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, 1, 3, CRITIC_HIDDEN_DIM, actor::RELU, actor::IDENTITY>>;
using Critic = models::sequential::Build<Capability, models::sequential::Module<CriticMLP>, actor::INPUT_SHAPE<ENVIRONMENT::ObservationPrivileged, N>>;
using Spec = rl::algorithms::ppo::Specification<TYPE_POLICY, TI, Batch, Actor, Critic, Parameters>;
using Dataset = runner::Dataset<runner::DatasetSpecification<runner::Specification<TYPE_POLICY, Batch, Actor::State<true>>, 1>>;
using Adam = nn::optimizers::Adam<nn::optimizers::adam::Specification<TYPE_POLICY, TI, ADAM_PARAMETERS>>;

template<typename Tensor>
void check(const Tensor& cpu, const Tensor& gpu){
    double squared = 0, scale = 0;
    for(size_t i = 0; i < Tensor::SPEC::SIZE; i++){
        double x = data(cpu)[i], y = data(gpu)[i];
        squared += (x-y)*(x-y);
        scale += x*x;
    }
    if(!(squared <= 1e-8*scale + 1e-12)) throw std::runtime_error("PPO gradient mismatch, relative RMS error " + std::to_string(std::sqrt(squared/scale)));
}
template<typename Network>
void check_layers(const Network& cpu, const Network& gpu){
    const auto layer = [](const auto& a, const auto& b){
        check(a.weights.gradient, b.weights.gradient);
        check(a.biases.gradient, b.biases.gradient);
        check(a.weights.parameters, b.weights.parameters);
        check(a.biases.parameters, b.biases.parameters);
    };
    layer(cpu.input_layer, gpu.input_layer);
    layer(cpu.hidden_layers[0], gpu.hidden_layers[0]);
    layer(cpu.output_layer, gpu.output_layer);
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
    auto batch = metal_training::build_ppo(gpu);
    const auto sample = [&](){ return random::uniform_real_distribution(device.random, -1.f, 1.f, rng); };
    set_all(device, dataset.scalar_data, 0.f);
    for(int update = 0; update < 2; update++){
        for(size_t i = 0; i < N*ENVIRONMENT::Observation::DIM; i++) data(dataset.all_observations)[i] = sample();
        for(size_t i = 0; i < N*ENVIRONMENT::ObservationPrivileged::DIM; i++) data(dataset.all_observations_privileged)[i] = sample();
        for(size_t i = 0; i < N; i++){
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
        check(get_last_layer(cpu.actor).log_std.gradient, get_last_layer(gpu.actor).log_std.gradient);
    }
}
