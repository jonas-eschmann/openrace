#pragma once
#include "geometry.h"
#include <rl_tools/rl/environments/operations_generic.h>

// Errors of the aircraft, link and camera model far beyond the randomisation of the race training: everything that is still plausible after the first flights by hand.
namespace rl_tools::racing::stress{
    enum Factor{ THRUST, LAG, RATE, DELAY, LATENCY, CAMERA, MOTORS, DRAG, SURVEY, WIND, VISION, FACTORS };
    constexpr const char* NAMES[] = {"thrust", "lag", "rate", "delay", "latency", "camera", "motors", "drag", "survey", "wind", "vision"};
    template <typename T>
    struct Disturbance{
        T strength, bias[3]; // m/s^2, constant
    };
    template <typename T>
    struct DisturbanceState{
        T gust[3], twist[3]; // m/s^2 and rad/s^2, changing within a quarter of a second
    };
    // Widens parameters that were sampled before. level 0: unchanged, 1: the widest errors. VISION is applied through the severity of the environment.
    template <typename SPEC, typename DEVICE, typename PARAMETERS, typename T, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void widen(DEVICE& device, PARAMETERS& p, const T level[FACTORS], RNG& rng){
        const auto uniform = [&](T width){
            return random::uniform_real_distribution(device.random, -width, width, rng);
        };
        const auto factor = [&](int i, T widest){ // between 1/widest and widest
            return math::exp(device.math, math::log(device.math, widest)*level[i]*uniform(1));
        };
        using VEHICLE = typename SPEC::VEHICLE;
        auto& d = p.vehicle.dynamics;
        const T thrust = factor(THRUST, VEHICLE::THRUST_WIDEST), rising = factor(LAG, VEHICLE::LAG_WIDEST), falling = rising*factor(LAG, VEHICLE::FALLING_WIDEST), gain = factor(RATE, VEHICLE::RATE_WIDEST), damping = factor(RATE, VEHICLE::RATE_WIDEST), drag = factor(DRAG, VEHICLE::DRAG_WIDEST);
        for(int i = 0; i < 4; i++){
            const T motor = thrust*(1 + level[MOTORS]*uniform((T)0.1));
            d.rotor_thrust_coefficients[i][1] *= motor;
            d.rotor_thrust_coefficients[i][2] *= motor;
            d.rotor_time_constants_rising[i] *= rising;
            d.rotor_time_constants_falling[i] *= falling;
        }
        for(int i = 0; i < 3; i++){
            p.vehicle.rate_p[i] *= gain/thrust;
            p.vehicle.rate_d[i] *= damping/thrust;
            p.vehicle.drag[i] *= drag;
        }
        p.vehicle.command_delay += level[DELAY]*VEHICLE::DELAY_WIDEST*(1 + uniform(1));
        p.latency += level[LATENCY]*uniform(VEHICLE::LATENCY_WIDEST);
        const T degree = math::PI<T>/180;
        T turn[9], axes[9];
        euler_to_matrix(device, level[CAMERA]*uniform(2)*degree, level[CAMERA]*uniform(3)*degree, level[CAMERA]*uniform(2)*degree, turn);
        compose(p.mount.axes, turn, axes);
        for(int i = 0; i < 9; i++){
            p.mount.axes[i] = axes[i];
        }
        p.focal_scale *= 1 + level[CAMERA]*uniform((T)0.02);
        for(int gate = 0; gate < SPEC::COURSE::REAL_GATES; gate++){
            for(int i = 0; i < 3; i++){
                p.actual.gates[gate].position[i] += level[SURVEY]*uniform((T)0.015);
            }
        }
        p.disturbance.strength = level[WIND];
        for(int i = 0; i < 3; i++){
            p.disturbance.bias[i] = level[WIND]*uniform((T)0.4);
        }
    }
    template <typename DEVICE, typename T, typename BODY, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void disturb(DEVICE& device, const Disturbance<T>& p, DisturbanceState<T>& state, BODY& body, T dt, RNG& rng){
        constexpr T SECONDS = 0.25, GUST = 0.6, TWIST = 8; // TWIST: about 0.2 rad/s that the flight controller does not track
        const T fresh = math::sqrt(device.math, 2*dt/SECONDS);
        for(int i = 0; i < 3; i++){
            state.gust[i] += -state.gust[i]*dt/SECONDS + p.strength*GUST*fresh*random::normal_distribution::sample(device.random, (T)0, (T)1, rng);
            state.twist[i] += -state.twist[i]*dt/SECONDS + p.strength*TWIST*fresh*random::normal_distribution::sample(device.random, (T)0, (T)1, rng);
            body.linear_velocity[i] += dt*(p.bias[i] + state.gust[i]);
            body.angular_velocity[i] += dt*state.twist[i];
        }
    }
}
