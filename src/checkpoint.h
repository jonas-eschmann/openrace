#pragma once
#include "actor.h"
#include <rl_tools/persist/backends/tar/operations_cpu.h>
#include <rl_tools/nn/layers/dense/persist.h>
#include <rl_tools/nn_models/mlp/persist.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/persist.h>
#include <rl_tools/nn_models/sequential/persist.h>
#include "model_file.h"
#include <unistd.h>

// The preset (src/presets.h) a policy was trained with is part of its file, as the name of the group: "actor" for robust, "actor-NAME" for the others
namespace preset{
    inline std::string group(const std::string& name){
        return name == "robust" ? "actor" : "actor-" + name;
    }
    inline std::string of(const std::string& path){
        std::ifstream file(path, std::ios::binary);
        std::string entry(100, '\0'); // a tar file begins with the path of its first entry
        if(!file.read(entry.data(), entry.size()) || entry.rfind("actor", 0) != 0){
            throw std::runtime_error("Not a policy: " + path);
        }
        entry = entry.substr(0, entry.find('/'));
        return entry == "actor" ? "robust" : entry.substr(std::string("actor-").size());
    }
    // The filter uses the model of the aircraft as well, so every preset has its own build of the programs that fly: fly and fly-NAME. Continues in the one that belongs to the policy.
    inline void follow(char** argv, const std::string& path){
        const std::string wanted = of(path), own = config::VEHICLE::NAME;
        if(wanted == own){
            return;
        }
        std::string program = std::filesystem::read_symlink("/proc/self/exe").string();
        if(own != "robust"){
            program.resize(program.size() - own.size() - 1);
        }
        program += wanted == "robust" ? "" : "-" + wanted;
        ::execv(program.c_str(), argv);
        throw std::runtime_error(path + " needs " + program);
    }
}
namespace rl_tools{
    template <typename OBSERVATION = config::ENVIRONMENT::Observation, typename DEVICE, typename ACTOR>
    void save_actor(DEVICE& device, ACTOR& policy, const std::string& path){
        actor::FORWARD<1, true, OBSERVATION> stored;
        malloc(device, stored);
        copy(device, device, policy, stored);
        save_model(device, stored, preset::group(config::VEHICLE::NAME), path);
        free(device, stored);
    }
    template <typename OBSERVATION = config::ENVIRONMENT::Observation, typename DEVICE, typename ACTOR>
    void load_actor(DEVICE& device, ACTOR& policy, const std::string& path){
        actor::FORWARD<1, true, OBSERVATION> stored;
        malloc(device, stored);
        load_model(device, stored, preset::group(preset::of(path)), path);
        copy(device, device, stored, policy);
        free(device, stored);
    }
}
