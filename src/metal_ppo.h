#pragma once
#include "metal_policy.h"

namespace metal_training{
    template<typename Spec>
    PPOBatch build_ppo(rl_tools::rl::algorithms::PPO<Spec>& ppo){
        using P = typename Spec::PARAMETERS;
        using Activation = rl_tools::nn::activation_functions::ActivationFunction;
        static_assert(!P::STATEFUL_ACTOR_AND_CRITIC && !P::ADAPTIVE_LEARNING_RATE && !P::SHUFFLE_EPOCH && P::NORMALIZE_ADVANTAGE && P::LEARN_ACTION_STD);
        static_assert(Spec::ENVIRONMENT::N_AGENTS == 1);
        auto& a = rl_tools::get_last_layer(ppo.actor);
        auto& c = rl_tools::get_last_layer(ppo.critic);
        using A = typename std::remove_reference_t<decltype(a)>::SPEC;
        using C = typename std::remove_reference_t<decltype(c)>::SPEC;
        static_assert(A::NUM_LAYERS == 3 && A::HIDDEN_ACTIVATION_FUNCTION == Activation::RELU && A::OUTPUT_ACTIVATION_FUNCTION == Activation::IDENTITY);
        static_assert(C::NUM_LAYERS == 3 && C::HIDDEN_ACTIVATION_FUNCTION == Activation::RELU && C::OUTPUT_ACTIVATION_FUNCTION == Activation::IDENTITY);
        Dense actor[] = {dense(a.input_layer), dense(a.hidden_layers[0]), dense(a.output_layer)};
        Dense critic[] = {dense(c.input_layer), dense(c.hidden_layers[0]), dense(c.output_layer)};
        return build_ppo(P::BATCH_SIZE, actor, critic, rl_tools::data(a.log_std.parameters), rl_tools::data(a.log_std.gradient), P::EPSILON_CLIP, P::ACTION_ENTROPY_COEFFICIENT);
    }

    template<typename P, typename Dataset>
    void minibatch(PPOInputs& batch, const Dataset& dataset, size_t offset){
        using namespace rl_tools;
        constexpr auto n = P::BATCH_SIZE;
        constexpr auto obs = Dataset::SPEC::OBSERVATION::DIM, priv = Dataset::SPEC::OBSERVATION_PRIVILEGED::DIM;
        constexpr auto actions = Dataset::SPEC::BATCH_ENVIRONMENT::ACTION_DIM;
        std::copy_n(data(dataset.all_observations) + offset*obs, n*obs, batch.observations);
        std::copy_n(data(dataset.all_observations_privileged) + offset*priv, n*priv, batch.privileged);
        float mean = 0, square = 0;
        for(size_t i = 0; i < n; i++){
            const float a = get(dataset.advantages, offset + i, 0);
            mean += a;
            square += a*a;
            batch.advantages[i] = a;
            batch.log_probs[i] = get(dataset.action_log_probs, offset + i, 0);
            batch.targets[i] = get(dataset.target_values, offset + i, 0);
            for(size_t j = 0; j < actions; j++) batch.actions[i*actions+j] = get(dataset.actions, offset + i, j);
        }
        mean /= n;
        const float stddev = std::sqrt(std::max(0.f, square/n - mean*mean));
        for(size_t i = 0; i < n; i++) batch.advantages[i] = (batch.advantages[i] - mean)/(stddev + P::ADVANTAGE_EPSILON);
    }

    template<typename Device, typename Spec, typename Dataset, typename Optimizer>
    void train(Device& device, rl_tools::rl::algorithms::PPO<Spec>& ppo, const Dataset& dataset, Optimizer& actor, Optimizer& critic, PPOBatch& batch){
        using P = typename Spec::PARAMETERS;
        constexpr size_t batches = Dataset::STEPS_TOTAL/P::BATCH_SIZE, updates = P::N_EPOCHS*batches;
        static_assert(updates > 0 && Dataset::STEPS_TOTAL % P::BATCH_SIZE == 0);
        minibatch<P>(batch.inputs[0], dataset, 0);
        for(size_t i = 0; i < updates; i++){
            start_gradients(batch, i%2);
            // Prepare the next minibatch while Metal differentiates this one. Adam still runs after every minibatch.
            if(i + 1 < updates) minibatch<P>(batch.inputs[(i+1)%2], dataset, ((i+1)%batches)*P::BATCH_SIZE);
            finish_gradients(batch);
            rl_tools::step(device, actor, ppo.actor);
            rl_tools::step(device, critic, ppo.critic);
        }
    }
}
