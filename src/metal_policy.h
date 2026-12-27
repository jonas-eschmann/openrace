#pragma once
#include "config.h"
#include "metal_graph.h"
#include <rl_tools/rl/components/on_policy_runner/operations_generic.h>
#include <rl_tools/rl/algorithms/ppo/ppo.h>
#include <dispatch/dispatch.h>
#include <vector>

namespace metal_training{
    template<size_t N, typename Function>
    void parallel_environments(Function function){
        constexpr size_t chunk = 32;
        dispatch_apply((N + chunk - 1)/chunk, DISPATCH_APPLY_AUTO, ^(size_t block){
            for(size_t i = block*chunk; i < (block+1)*chunk && i < N; i++){
                function(i);
            }
        });
    }

    template<typename Layer>
    Dense dense(Layer& layer){
        return {rl_tools::data(layer.weights.parameters), rl_tools::data(layer.biases.parameters), rl_tools::data(layer.weights.gradient), rl_tools::data(layer.biases.gradient), Layer::SPEC::INPUT_DIM, Layer::SPEC::OUTPUT_DIM};
    }

    template<typename Layer>
    Dense dense(const Layer& layer){
        return {rl_tools::data(layer.weights.parameters), rl_tools::data(layer.biases.parameters), nullptr, nullptr, Layer::SPEC::INPUT_DIM, Layer::SPEC::OUTPUT_DIM};
    }

    template<typename Model>
    std::shared_ptr<Graph> inference(const Model& model){
        using S = typename Model::SPEC;
        using Activation = rl_tools::nn::activation_functions::ActivationFunction;
        static_assert(S::NUM_LAYERS == 3 && S::HIDDEN_ACTIVATION_FUNCTION == Activation::RELU && S::OUTPUT_ACTIVATION_FUNCTION == Activation::IDENTITY);
        const Dense layers[] = {dense(model.input_layer), dense(model.hidden_layers[0]), dense(model.output_layer)};
        return build(S::INTERNAL_BATCH_SIZE, layers);
    }

    struct Rollout{
        std::shared_ptr<Graph> actor, critic;
        std::vector<float> means, values;
    };

    template<typename Spec>
    Rollout build_rollout(rl_tools::rl::algorithms::PPO<Spec>& ppo){
        using P = typename Spec::PARAMETERS;
        constexpr auto n = Spec::ENVIRONMENT::INSTANCES;
        static_assert(n == P::BATCH_SIZE && !P::STATEFUL_ACTOR_AND_CRITIC && !P::IGNORE_TERMINATION && P::BOOTSTRAP_TRUNCATIONS);
        return {inference(rl_tools::get_last_layer(ppo.actor)), inference(rl_tools::get_last_layer(ppo.critic)), std::vector<float>(n*Spec::ENVIRONMENT::ACTION_DIM), std::vector<float>(n)};
    }

    template<typename Device, typename Batch, typename Runner, typename Buffer, typename Observations, typename RNG>
    void evaluate_step(Device& device, Batch& batch, Runner& runner, Buffer& buffer, Rollout& rollout, Observations& observations, RNG& rng){
        using namespace rl_tools;
        constexpr auto n = Batch::INSTANCES;
        parallel_environments<n>([&](size_t i){
            observe_instance(device, get_ref(device, batch.environments, i), get_ref(device, runner.env_parameters, i), get_ref(device, runner.states, i), typename Batch::Observation{}, observations, i, instance_rng<n>(rng, i));
        });
        forward(*rollout.actor, data(observations), data(buffer.actions));
        parallel_environments<n>([&](size_t i){
            auto action = matrix_view(device, view(device, buffer.actions, i));
            step(device, get_ref(device, batch.environments, i), get_ref(device, runner.env_parameters, i), get_ref(device, runner.states, i), action, get_ref(device, buffer.next_states, i), instance_rng<n>(rng, i));
        });
        std::swap(runner.states, buffer.next_states);
    }

    template<typename Device, typename Dataset, typename Runner, typename Buffer, typename Batch, typename Actor, typename RNG>
    void collect(Device& device, Dataset& dataset, Runner& runner, Buffer& buffer, Batch& batch, Actor& actor, Rollout& rollout, RNG& rng){
        using namespace rl_tools;
        using S = typename Runner::SPEC;
        constexpr auto n = S::N_ENVIRONMENTS, steps = Dataset::STEPS_PER_ENV, actions = Batch::ACTION_DIM;
        constexpr auto obs = S::OBSERVATION::DIM, priv = S::OBSERVATION_PRIVILEGED::DIM;
        static_assert(S::COLLECT_NEXT_OBSERVATIONS && !S::TRUNCATE_ON_EACH_ITERATION && S::STEP_LIMIT >= steps);
        auto log_std = matrix_view(device, get_last_layer(actor).log_std.parameters);
        prologue(device, dataset, runner, batch, rng);
        set_all(device, buffer.next_observations_privileged, 0.f);
        const auto critic = [&](size_t t){
            forward(*rollout.critic, data(dataset.all_observations_privileged) + t*n*priv, rollout.values.data());
            for(size_t i = 0; i < n; i++) set(dataset.all_values, t*n+i, 0, rollout.values[i]);
        };
        auto group = dispatch_group_create();
        auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        for(size_t t = 0; t < steps; t++){
            forward(*rollout.actor, data(dataset.all_observations) + t*n*obs, rollout.means.data());
            // The critic reads row t while the simulator writes row t+1. Each aircraft owns its RNG.
            dispatch_group_async(group, queue, ^{ critic(t); });
            std::swap(runner.states, buffer.next_states);
            parallel_environments<n>([&](size_t i){
                auto& engine = instance_rng<n>(rng, i);
                for(size_t j = 0; j < actions; j++) set(dataset.actions_mean, t*n+i, j, rollout.means[i*actions+j]);
                sample_actions_env(device, dataset, log_std, buffer.actions, t, i, engine);
                auto& env = get_ref(device, batch.environments, i);
                auto& parameters = get_ref(device, runner.env_parameters, i);
                auto& state = get_ref(device, buffer.next_states, i);
                auto& next = get_ref(device, runner.states, i);
                auto action = matrix_view(device, view(device, buffer.actions, i));
                step(device, env, parameters, state, action, next, engine);
                const auto r = reward(device, env, parameters, state, action, next, engine);
                const bool done = terminated(device, env, parameters, next, engine);
                record_transition(device, dataset, runner, r, done, t, i);
                if(get(device, runner.reset, i)){
                    // At most one time limit per aircraft fits in a rollout. Save its observation before resetting.
                    if(!done) observe_instance(device, env, parameters, next, typename S::OBSERVATION_PRIVILEGED{}, buffer.next_observations_privileged, i, engine);
                    reset_instance(device, runner, batch.environments, i, engine);
                }
                observe_instance(device, dataset, env, parameters, next, t+1, i, engine);
            });
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        }
        dispatch_release(group);
        // A continuing transition bootstraps from the next row. Only timeouts need an extra critic pass.
        critic(steps);
        forward(*rollout.critic, data(buffer.next_observations_privileged), rollout.values.data());
        for(size_t i = 0; i < Dataset::STEPS_TOTAL; i++){
            const float v = get(dataset.truncated, i, 0) ? rollout.values[i%n] : get(dataset.all_values, i+n, 0);
            set(dataset.bootstrap_values, i, 0, get(dataset.terminated, i, 0) ? 0.f : v);
        }
    }
}
