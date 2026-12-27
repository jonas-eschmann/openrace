#pragma once
#include "config.h"
#include "metal_graph.h"
#include <rl_tools/nn_models/mlp/network.h>
#include <rl_tools/rl/environments/batch/operations_generic.h>
#include <rl_tools/rl/components/on_policy_runner/operations_generic_common.h>
#include <dispatch/dispatch.h>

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

    template<typename S>
    Graph& policy_graph(const rl_tools::nn_models::mlp::NeuralNetworkForward<S>& model){
        using Activation = rl_tools::nn::activation_functions::ActivationFunction;
        static_assert(S::NUM_LAYERS == 3 && S::HIDDEN_ACTIVATION_FUNCTION == Activation::RELU && S::OUTPUT_ACTIVATION_FUNCTION == Activation::IDENTITY);
        static thread_local std::shared_ptr<Graph> graph;
        static thread_local const void* owner = nullptr;
        if(owner != &model){
            const Dense layers[] = {dense(model.input_layer), dense(model.hidden_layers[0]), dense(model.output_layer)};
            graph = build(S::INTERNAL_BATCH_SIZE, layers);
            owner = &model;
        }
        return *graph;
    }
}

// These overloads must be visible before the generic MLP tensor and rollout operations.
namespace rl_tools{
    template<typename S, typename I, typename O, typename B, typename RNG, typename ModeType>
    void evaluate(devices::DEVICE_FACTORY<>&, const nn_models::mlp::NeuralNetworkForward<S>& model, const Matrix<I>& input, Matrix<O>& output, nn_models::mlp::NeuralNetworkBuffers<B>& buffer, RNG&, const Mode<ModeType>&){
        static_assert(I::ROW_PITCH == I::COLS && I::ROWS == S::INTERNAL_BATCH_SIZE && I::ROWS == O::ROWS);
        if constexpr(O::ROW_PITCH == O::COLS){
            metal_training::forward(metal_training::policy_graph(model), input._data, output._data);
        }
        else{
            // Actions and values are strided views into the rollout's scalar data.
            metal_training::forward(metal_training::policy_graph(model), input._data, buffer.tick._data);
            for(size_t i = 0; i < O::ROWS; i++) std::copy_n(buffer.tick._data + i*O::COLS, O::COLS, output._data + i*O::ROW_PITCH);
        }
    }

    template<typename S, typename P, typename State, typename Action, typename Next, typename R>
    void step(devices::DEVICE_FACTORY<>& device, rl::environments::batch::Independent<S>& batch, Tensor<P>& parameters, Tensor<State>& states, const Tensor<Action>& actions, Tensor<Next>& next_states, devices::generic::random::ArrayENGINE<R>& rng){
        metal_training::parallel_environments<S::INSTANCES>([&](size_t i){
            auto action = matrix_view(device, view(device, actions, i));
            step(device, get_ref(device, batch.environments, i), get_ref(device, parameters, i), get_ref(device, states, i), action, get_ref(device, next_states, i), instance_rng<S::INSTANCES>(rng, i));
        });
    }

    template<typename D, typename LogStd, typename Actions, typename R>
    void sample_actions(devices::DEVICE_FACTORY<>& device, rl::components::on_policy_runner::Dataset<D>& dataset, const Matrix<LogStd>& log_std, Tensor<Actions>& actions, typename D::TI t, devices::generic::random::ArrayENGINE<R>& rng){
        constexpr auto n = D::SPEC::N_ENVIRONMENTS;
        metal_training::parallel_environments<n>([&](size_t i){
            sample_actions_env(device, dataset, log_std, actions, t, i, instance_rng<n>(rng, i));
        });
    }

    // Keep a transition and its observations on the same worker. Each aircraft owns its RNG.
    template<typename D, typename S, typename B, typename R>
    void epilogue(devices::DEVICE_FACTORY<>& device, rl::components::on_policy_runner::Dataset<D>& dataset, rl::components::OnPolicyRunner<S>& runner, rl::components::on_policy_runner::Buffer<S>& buffer, rl::environments::batch::Independent<B>& batch, devices::generic::random::ArrayENGINE<R>& rng, typename S::TI t){
        metal_training::parallel_environments<S::N_ENVIRONMENTS>([&](size_t i){
            auto& env = get_ref(device, batch.environments, i);
            auto& parameters = get_ref(device, runner.env_parameters, i);
            auto& state = get_ref(device, runner.states, i);
            auto& next = get_ref(device, buffer.next_states, i);
            auto& engine = instance_rng<S::N_ENVIRONMENTS>(rng, i);
            auto action = matrix_view(device, view(device, buffer.actions, i));
            step(device, env, parameters, state, action, next, engine);
            const auto r = reward(device, env, parameters, state, action, next, engine);
            const bool done = terminated(device, env, parameters, next, engine);
            set(device, buffer.rewards, r, i);
            set(device, buffer.terminated, done, i);
            state = next;
            record_transition(device, dataset, runner, r, done, t, i);
            if constexpr(S::COLLECT_NEXT_OBSERVATIONS){
                observe_instance(device, env, parameters, state, typename S::OBSERVATION_PRIVILEGED{}, buffer.next_observations_privileged, i, engine);
            }
            if(get(device, runner.reset, i)){
                reset_instance(device, runner, batch.environments, i, engine);
            }
            observe_instance(device, dataset, env, parameters, state, t + 1, i, engine);
        });
    }
}
