#pragma once
#include "config.h"
#include "metal_graph.h"
#include <rl_tools/nn_models/mlp/network.h>
#include <rl_tools/rl/environments/batch/operations_generic.h>
#include <dispatch/dispatch.h>

namespace metal_training{
    template<typename Layer>
    Dense dense(Layer& layer){
        return {rl_tools::data(layer.weights.parameters), rl_tools::data(layer.biases.parameters), rl_tools::data(layer.weights.gradient), rl_tools::data(layer.biases.gradient), Layer::SPEC::INPUT_DIM, Layer::SPEC::OUTPUT_DIM};
    }

    // PPO zeroes gradients before each minibatch. Each network has its own fixed batch shape.
    template<typename S>
    Graph& policy_graph(rl_tools::nn_models::mlp::NeuralNetworkGradient<S>& model){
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
    template<typename S, typename I, typename B, typename RNG, typename ModeType>
    void forward(devices::DEVICE_FACTORY<>&, nn_models::mlp::NeuralNetworkGradient<S>& model, const Matrix<I>& input, nn_models::mlp::NeuralNetworkBuffers<B>&, RNG&, const Mode<ModeType>&){
        static_assert(I::ROW_PITCH == I::COLS && I::ROWS == S::INTERNAL_BATCH_SIZE);
        metal_training::forward(metal_training::policy_graph(model), input._data, model.output_layer.output._data);
    }
    template<typename S, typename I, typename D, typename B, typename ModeType>
    void backward(devices::DEVICE_FACTORY<>&, nn_models::mlp::NeuralNetworkGradient<S>& model, const Matrix<I>& input, Matrix<D>& derivative, nn_models::mlp::NeuralNetworkBuffers<B>&, const Mode<ModeType>&){
        static_assert(D::ROW_PITCH == D::COLS && D::ROWS == S::INTERNAL_BATCH_SIZE);
        metal_training::backward(metal_training::policy_graph(model), input._data, derivative._data);
    }

    template<typename S, typename P, typename State, typename Action, typename Next, typename R>
    void step(devices::DEVICE_FACTORY<>& device, rl::environments::batch::Independent<S>& batch, Tensor<P>& parameters, Tensor<State>& states, const Tensor<Action>& actions, Tensor<Next>& next_states, devices::generic::random::ArrayENGINE<R>& rng){
        dispatch_apply(S::INSTANCES, DISPATCH_APPLY_AUTO, ^(size_t i){
            auto action = matrix_view(device, view(device, actions, i));
            step(device, get_ref(device, batch.environments, i), get_ref(device, parameters, i), get_ref(device, states, i), action, get_ref(device, next_states, i), instance_rng<S::INSTANCES>(rng, i));
        });
    }
}
