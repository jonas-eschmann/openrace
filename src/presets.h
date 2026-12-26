#pragma once
#include "vehicle.h"
#include <string>

// What we believe about the aircraft: the model that the filter and the simulator share, and how far the real aircraft may be from it while a policy trains.
// Each preset lists only what it changes with respect to the one it derives from, and the flights that justify it: read from top to bottom, this file is the history of the model since the first reliable laps.
// - A policy file carries the name of the preset it was trained with (src/checkpoint.h) and only flies with it. Hover and stop policies stay on Robust.
// - test_race and tests/loopback.py fly aircraft of any preset, whatever the preset of the policy: the newest tells how it does on this aircraft, robust what it costs if the measurements are wrong.
// - What depends on the day or the room (draughts, detector faults, gate positions, camera angle) is not part of a preset: src/environment.h and src/stress.h.
namespace rl_tools::racing::presets{
    // Flew everything from the first crossing to three laps at 2.3 m/s (final/7 to final/10).
    // Fitted to three flights by hand and three hovers (README, bring-up step 6) with feedforward and throttle boost of Betaflight off. The video only shows the whole chain from command to picture: how it is split between delay, lag and gain is a choice among combinations that fit about equally well.
    template <typename T>
    struct Robust: Hummingbird<T>{
        static constexpr const char* NAME = "robust";
        static constexpr T MOTOR_THRUST = 0.44;            // N per motor at full throttle and full charge without the sag; extrapolated from the range around hover
        static constexpr T THRUST_LINEAR = 0.2;            // thrust = MOTOR_THRUST*(linear*u + (1 - linear)*u^2). Sets how strongly thrust follows the throttle at hover, 35 m/s^2 per unit: with 27 in the filter the policy bounced by 5 cm at 1.8 Hz
        static constexpr T HOVER_SLOPE = 0.63;             // derivative of the thrust with respect to the mixer output at hover, as a share of MOTOR_THRUST
        static constexpr T MOTOR_LAG = 0.040;              // s, speeding up
        static constexpr T MOTOR_LAG_FALLING = 0.060;      // s, slowing down: with 26 ms and a delay instead, which looks the same at 1.8 Hz, the policy bounced at 4 Hz
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T drag(int i){
            constexpr T VALUES[] = {0.9, 0.9, 0.4};
            return VALUES[i];
        }   // 1/s, body frame, linear rotor drag
        static constexpr T DRAG_POWER = 0;                 // how much of it grows with the motor speed, see rotor_drag in src/vehicle.h; 0: the same at any thrust
        static constexpr T SAG = 0.17;                     // relative voltage loss at full load
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T rate_p(int i){
            constexpr T VALUES[] = {240, 240, 120};
            return VALUES[i];
        }       // 1/s, of the closed Betaflight loop
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T rate_d(int i){
            constexpr T VALUES[] = {1.4, 1.4, 0.9};
            return VALUES[i];
        }
        static constexpr T COMMAND_DELAY = 0.010;          // policy output to stick change in the flight controller
        static constexpr T VIDEO_DELAY = 0.020;            // middle of the exposure to the complete field in memory; only its sum with COMMAND_DELAY is measured (10 to 40 ms fit the flights by hand)
        static constexpr int THROTTLE_DELAY_TICKS = 0;     // of 10 ms by which the throttle acts later than the rate setpoints

        // Ranges. SPREAD: every sampled aircraft is off by up to this share. WIDEST: on top of that up to this factor either way at level 1 of src/stress.h; race training draws levels up to 0.7, hover training from 0.3 to 1.1.
        static constexpr T THRUST_SPREAD = 0.18, THRUST_WIDEST = 1.25;
        static constexpr T LINEAR_LESS = 0.1, LINEAR_MORE = 0.15, SAG_SPREAD = 0.4, CHARGE_LESS = 0.10;
        static constexpr T LAG_SPREAD = 0.3, LAG_WIDEST = 2.2, FALLING_WIDEST = 1.2;
        static constexpr T RATE_SPREAD = 0.25, RATE_WIDEST = 2;
        static constexpr T DRAG_SPREAD = 0.5, DRAG_WIDEST = 2.5;
        static constexpr T DELAY_LESS = 0.005, DELAY_MORE = 0.010, DELAY_WIDEST = 0.005; // s, the last one is the mean of what level 1 adds
        static constexpr T LATENCY_SPREAD = 0.5, LATENCY_WIDEST = 1.5; // ticks of 10 ms, age of the picture
    };
    // Fitted with tools/fit_aircraft.py to 18 race flights at 1.3 to 2.3 m/s (final/8 to final/10, 60 laps, several batteries). Only what these flights determine is changed; lag and rate gains can stand in for each other and for the delay, so they keep their values and only lose the most extreme combinations.
    template <typename T>
    struct Measured: Robust<T>{
        static constexpr const char* NAME = "measured";
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T drag(int i){
            constexpr T VALUES[] = {1.35, 1.35, 0.4};
            return VALUES[i];
        }   // single flights: 1.12 at 1.3 m/s to 1.41 at 2.3 m/s, after subtracting the 0.09 by which the fit overestimates simulated aircraft
        static constexpr T VIDEO_DELAY = 0.012;            // sum with COMMAND_DELAY: 22 ms, single flights within 1.5 ms, simulated aircraft recovered within 5 ms
        static constexpr T DRAG_SPREAD = 0.25, DRAG_WIDEST = 1;
        static constexpr T THRUST_SPREAD = 0.15, THRUST_WIDEST = 1.1; // single flights: 0.84 to 1.03 of the model, falling by 5 to 9 % within ten laps
        static constexpr T LAG_WIDEST = 1.3, FALLING_WIDEST = 1.2;
        static constexpr T RATE_WIDEST = 1.3;
        static constexpr T DELAY_LESS = 0.005, DELAY_MORE = 0.005, DELAY_WIDEST = 0;
        static constexpr T LATENCY_WIDEST = 0;
    };
    // Flights at 2.7 to 3 m/s (final/12 to final/14) had up to 1.8 1/s of drag. Fitted together, 9 flights from final/8 to final/14 show that it follows the motor speed and not the speed through the air.
    // One set of numbers then explains each of them within 5 to 8 %; with constant drag they are off by -25 to +16 %.
    template <typename T>
    struct Rotor: Measured<T>{
        static constexpr const char* NAME = "rotor";
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T drag(int i){
            constexpr T VALUES[] = {1.25, 1.25, 0.4};
            return VALUES[i];
        }   // at hover thrust
        static constexpr T DRAG_POWER = 0.63;
        static constexpr T DRAG_SPREAD = 0.2;
    };
    // calls f with the preset of this name; false if there is none
    template <typename T, typename F>
    bool with(const std::string& name, F&& f){
        if(name == Robust<T>::NAME){
            f(Robust<T>{});
        }
        else if(name == Measured<T>::NAME){
            f(Measured<T>{});
        }
        else if(name == Rotor<T>::NAME){
            f(Rotor<T>{});
        }
        else{
            return false;
        }
        return true;
    }
}
