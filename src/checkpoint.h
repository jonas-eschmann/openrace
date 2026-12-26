#pragma once
#include "actor.h"
#include <rl_tools/persist/backends/tar/operations_cpu.h>
#include <rl_tools/nn/layers/dense/persist.h>
#include <rl_tools/nn_models/mlp/persist.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/persist.h>
#include <rl_tools/nn_models/sequential/persist.h>
#include "model_file.h"

namespace rl_tools{
    template <typename OBSERVATION = config::ENVIRONMENT::Observation, typename DEVICE, typename ACTOR>
    void save_actor(DEVICE& device, ACTOR& policy, const std::string& path){
        actor::FORWARD<1, true, OBSERVATION> stored;
        malloc(device, stored);
        copy(device, device, policy, stored);
        save_model(device, stored, "actor", path);
        free(device, stored);
    }
    template <typename OBSERVATION = config::ENVIRONMENT::Observation, typename DEVICE, typename ACTOR>
    void load_actor(DEVICE& device, ACTOR& policy, const std::string& path){
        actor::FORWARD<1, true, OBSERVATION> stored;
        malloc(device, stored);
        load_model(device, stored, "actor", path);
        copy(device, device, stored, policy);
        free(device, stored);
    }
}
