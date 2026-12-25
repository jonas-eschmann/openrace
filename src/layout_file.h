#pragma once
#include "config.h"
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

// One line per real gate: x y z [m] yaw pitch roll [degrees], as in course.h. The free-air windows keep their nominal place.
namespace rl_tools::racing{
    template <typename DEVICE>
    void load_layout(DEVICE& device, Layout<config::T, config::COURSE::GATES>& layout, const std::string& path){
        nominal_layout<config::COURSE>(device, layout);
        std::ifstream file(path);
        for(int gate_i = 0; gate_i < config::COURSE::REAL_GATES; gate_i++){
            auto& gate = layout.gates[gate_i];
            const auto nominal = config::COURSE::placement(gate_i);
            config::T angle[3];
            file >> gate.position[0] >> gate.position[1] >> gate.position[2] >> angle[0] >> angle[1] >> angle[2];
            if(!file){
                throw std::runtime_error(path + " does not contain four gates");
            }
            if(std::hypot(gate.position[0] - nominal.x, gate.position[1] - nominal.y, gate.position[2] - nominal.z) > 0.1){
                throw std::runtime_error(path + ": gate " + std::to_string(gate_i) + " is more than 10 cm from where the policy was trained");
            }
            euler_to_matrix(device, radians(device, angle[0]), radians(device, angle[1]), radians(device, angle[2]), gate.rotation);
        }
    }
    inline void save_layout(const Layout<config::T, config::COURSE::GATES>& layout, const std::string& path){
        std::ofstream file(path);
        for(int gate_i = 0; gate_i < config::COURSE::REAL_GATES; gate_i++){
            const auto& gate = layout.gates[gate_i];
            const auto* R = gate.rotation;
            constexpr double DEGREES = 180/M_PI;
            file << gate.position[0] << " " << gate.position[1] << " " << gate.position[2] << " " << DEGREES*std::atan2(R[3], R[0]) << " " << -DEGREES*std::asin(R[6]) << " " << DEGREES*std::atan2(R[7], R[8]) << "\n";
        }
    }
}
