#pragma once
#include "../src/pilot.h"

// The simulator has no floor: until take-off the aircraft is held where it was put down
namespace ground{
    using namespace config;
    struct Stand{
        T orientation[4];
        bool airborne = false;
    };
    inline void rest(const Stand& stand, ENVIRONMENT::State& s){
        auto& body = s.vehicle.body;
        body.position[2] = pilot::GROUND_HEIGHT;
        for(int i = 0; i < 3; i++){
            body.linear_velocity[i] = body.angular_velocity[i] = 0;
        }
        for(int i = 0; i < 4; i++){
            body.orientation[i] = stand.orientation[i];
        }
    }
    template <typename DEVICE>
    void place(DEVICE& device, Stand& stand, ENVIRONMENT::State& s, T x, T y, T yaw){
        stand.airborne = false;
        rl_tools::racing::euler_to_quaternion(device, yaw, (T)0, (T)0, stand.orientation);
        s.vehicle.body.position[0] = x;
        s.vehicle.body.position[1] = y;
        rest(stand, s);
        for(int i = 0; i < 4; i++){
            s.vehicle.body.rpm[i] = 0;
        }
        for(auto& pose: s.poses){
            for(int i = 0; i < 3; i++){
                pose[i] = s.vehicle.body.position[i];
            }
            for(int i = 0; i < 4; i++){
                pose[3 + i] = stand.orientation[i];
            }
        }
        for(auto& action: s.actions){
            action[0] = (T)-0.3/(T)0.7;
            action[1] = action[2] = action[3] = 0;
        }
    }
    template <typename DEVICE>
    void step(DEVICE& device, const ENVIRONMENT::Parameters& parameters, Stand& stand, ENVIRONMENT::State& s, const T command[4]){
        const T action[4] = {(command[0] - (T)0.3)/(T)0.7, command[1]/VEHICLE::MAX_RATE, command[2]/VEHICLE::MAX_RATE, command[3]/VEHICLE::MAX_RATE};
        rl_tools::simulate(device, parameters, s, action);
        stand.airborne = stand.airborne || s.vehicle.body.position[2] > (T)0.08;
        if(s.vehicle.body.position[2] < pilot::GROUND_HEIGHT && (!stand.airborne || rl_tools::racing::norm(device, s.vehicle.body.linear_velocity) < (T)0.8)){
            for(int i = 0; i < 4 && stand.airborne; i++){
                stand.orientation[i] = s.vehicle.body.orientation[i];
            }
            rest(stand, s);
        }
    }
    inline bool touched(const Stand& stand, const ENVIRONMENT::State& s, pilot::Phase phase){
        const T* position = s.vehicle.body.position;
        const bool near_floor = phase == pilot::Phase::LAND || phase == pilot::Phase::HOVER;
        return stand.airborne && (s.nearest < VEHICLE::RADIUS || position[0] < COURSE::arena_min(0) || position[0] > COURSE::arena_max(0) || position[1] < COURSE::arena_min(1) || position[1] > COURSE::arena_max(1) || (position[2] < COURSE::arena_min(2) && !near_floor));
    }
}
