#pragma once
#include <memory>

namespace metal_training{
    struct Graph;
    struct Dense{
        const float *weights, *biases;
        float *weight_gradient, *bias_gradient;
        size_t inputs, outputs;
    };
    std::shared_ptr<Graph> build(size_t batch, const Dense (&layers)[3]);
    void forward(Graph& graph, const float* inputs, float* predictions);
    void backward(Graph& graph, const float* output_gradient);

    struct PPOBatch{
        std::shared_ptr<Graph> graph;
        float *observations, *privileged, *actions, *log_probs, *advantages, *targets;
    };
    PPOBatch build_ppo(size_t batch, const Dense (&actor)[3], const Dense (&critic)[3], float* log_std, float* d_log_std, float clip, float entropy);
    void gradients(PPOBatch& batch);
}
