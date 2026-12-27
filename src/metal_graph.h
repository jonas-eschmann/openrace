#pragma once
#include <memory>

namespace metal_training{
    struct Graph;
    struct Dense{
        float *weights, *biases, *weight_gradient, *bias_gradient;
        size_t inputs, outputs;
    };
    std::shared_ptr<Graph> build(size_t batch, const Dense (&layers)[3]);
    void forward(Graph& graph, const float* inputs, float* predictions);
    void backward(Graph& graph, const float* inputs, const float* output_gradient);
}
