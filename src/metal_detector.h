#pragma once
#include "detector_includes.h"
#include "metal_graph.h"

namespace metal_training{
    // MPSGraph owns activations. Only the parameters, Adam state and gradients live in RLtools.
    using Model = rl_tools::racing::detector::MODEL<rl_tools::nn::capability::Gradient<rl_tools::nn::parameters::Adam>, 1>;
    std::shared_ptr<Graph> build_inference(Model& model);
    std::shared_ptr<Graph> build(Model& model, int batch, bool training);
    unsigned* frames(Graph& graph);
    const float* degrade(Graph& graph, const rl_tools::racing::detector::Sample* samples);
}
