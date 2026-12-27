#pragma once
#include <memory>

namespace metal_training{
    void report_thermal_pressure();
    struct Graph;
    struct Dense{
        const float *weights, *biases;
        float *weight_gradient, *bias_gradient;
        size_t inputs, outputs;
    };
    std::shared_ptr<Graph> build(size_t batch, const Dense (&layers)[3]);
    void forward(Graph& graph, const float* inputs, float* predictions);
    void backward(Graph& graph, const float* output_gradient);

    struct PPOInputs{
        float *observations, *privileged, *actions, *log_probs, *advantages, *targets;
    };
    struct PPOBatch{
        std::shared_ptr<Graph> graph;
        PPOInputs inputs[2];
    };
    PPOBatch build_ppo(size_t batch, const Dense (&actor)[3], const Dense (&critic)[3], float* log_std, float* d_log_std, float clip, float entropy);
    void start_gradients(PPOBatch& batch, size_t slot);
    void finish_gradients(PPOBatch& batch);
}
