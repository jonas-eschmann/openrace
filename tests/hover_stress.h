#pragma once
#include "ground.h"
#include <string>

// Take-off and hover of the ground-station code with the model errors of src/stress.h
namespace stress{
    using namespace config;
    namespace errors = rl_tools::racing::stress;
    constexpr int N = errors::FACTORS;
    struct Scenario{
        AIRCRAFT environment;
        AIRCRAFT::Parameters parameters;
    };
    // An aircraft of the preset SAMPLED. level 0: its randomisation, 1: everything that is still plausible; draughts, detector faults, gates and camera do not depend on the preset
    template <typename SAMPLED = rl_tools::racing::presets::Robust<T>, typename DEVICE, typename RNG>
    void sample(DEVICE& device, Scenario& s, const T level[N], RNG& rng){
        using namespace rl_tools;
        using SPEC = racing::Specification<T, TI, COURSE, SAMPLED, CAMERA, TASK, DETECTOR>;
        s = {};
        s.environment.severity = 1 + level[errors::VISION];
        racing::Environment<SPEC> environment;
        typename racing::Environment<SPEC>::Parameters p;
        sample_initial_parameters(device, environment, p, rng);
        errors::widen<SPEC>(device, p, level, rng);
        p.latency += (SAMPLED::VIDEO_DELAY - VEHICLE::VIDEO_DELAY)/ENVIRONMENT_SPEC::DT; // the filter dates the pictures by its own preset
        s.parameters = {p.vehicle, p.actual, p.surveyed, p.mount, p.focal_scale, p.latency, p.disturbance, p.smoothness};
    }
    struct Result{
        std::string end = "hovering";
        T settled_error = 0, worst_error = 0, estimate_error = 0, speed = 0, seconds = 0, shaking = 0, clearance = 1;
    };
    // from the floor through take-off and `seconds` of flight, as with `fly` and laps = 0; with crossings of the box it has to finish them
    template <typename DEVICE, typename RNG>
    Result fly(DEVICE& device, pilot::Pilot& p, Scenario& s, T seconds, RNG& rng, int crossings = 0){
        using namespace rl_tools;
        Result result;
        AIRCRAFT::State state;
        sample_initial_state(device, s.environment, s.parameters, state, rng);
        auto& body = state.vehicle.body;
        ground::Stand stand;
        const auto uniform = [&](T width){
            return random::uniform_real_distribution(device.random, -width, width, rng);
        };
        ground::place(device, stand, state, COURSE::start(0) + uniform((T)0.05), COURSE::start(1) + uniform((T)0.05), uniform((T)0.12));
        init(device, p, s.parameters.surveyed, 0);
        p.crossings = crossings;
        T command[4] = {0, 0, 0, 0};
        int airborne = 0, counted = 0;
        T last[3] = {0, 0, 0};
        bool high = false;
        const int limit = seconds/ENVIRONMENT_SPEC::DT;
        for(int tick = 0; tick < limit + 1000; tick++){
            ground::step(device, s.parameters, stand, state, command);
            if(stand.airborne){
                errors::disturb(device, s.parameters.disturbance, state.disturbance, body, ENVIRONMENT_SPEC::DT, rng);
            }
            const auto phase = p.phase;
            racing::Detection<T> detections[COURSE::MARKS + DETECTOR::MAX_OUTLIERS];
            const int n = sense(device, s.environment, s.parameters, state, detections, rng);
            const bool armed = step(device, p, detections, n, true, command, rng);
            airborne += stand.airborne;
            T error = 0, miss = 0;
            for(int i = 0; i < 3; i++){
                const T target = p.phase == pilot::Phase::HOVER && p.learned_hover ? p.tracker.reference[i] : COURSE::start(i);
                error += (body.position[i] - target)*(body.position[i] - target);
                miss += (body.position[i] - p.tracker.estimate.position[i])*(body.position[i] - p.tracker.estimate.position[i]);
            }
            T acceleration = 0;
            for(int i = 0; i < 3; i++){
                const T a = (body.linear_velocity[i] - last[i])/ENVIRONMENT_SPEC::DT;
                acceleration += a*a;
                last[i] = body.linear_velocity[i];
            }
            if(airborne > 300){
                result.shaking += acceleration;
                result.settled_error += error;
                result.estimate_error += miss;
                result.speed += racing::norm(device, body.linear_velocity)*racing::norm(device, body.linear_velocity);
                result.worst_error = std::max(result.worst_error, std::sqrt(error));
                counted++;
            }
            result.seconds = airborne*ENVIRONMENT_SPEC::DT;
            high = high || body.position[2] > (T)0.15;
            // the real obstacles, not the smaller volume the policies are trained to stay in: gates, door, desk, fridge, bed
            result.clearance = std::min(result.clearance, state.nearest);
            if(state.nearest < VEHICLE::RADIUS || body.position[0] < (T)-1.40 || body.position[0] > (T)1.70 || body.position[1] < (T)-0.95 || body.position[1] > (T)0.85){
                result.end = "crash";
                break;
            }
            if(high && body.position[2] < (T)0.05){
                result.end = "floor";
                break;
            }
            if(airborne > 0 && !armed){
                result.end = "cut";
                break;
            }
            if(airborne >= limit){
                break;
            }
        }
        if(airborne == 0){
            result.end = "never took off";
        }
        else if(airborne < limit && result.end == "hovering"){
            result.end = "timeout";
        }
        else if(crossings > 0 && result.end == "hovering" && p.tracker.path < crossings*COURSE::CROSSING_SECONDS - COURSE::REST_SECONDS){
            result.end = "stopped on the way";
        }
        result.settled_error = std::sqrt(result.settled_error/std::max(1, counted));
        result.estimate_error = std::sqrt(result.estimate_error/std::max(1, counted));
        result.shaking = std::sqrt(result.shaking/std::max(1, counted));
        result.speed = std::sqrt(result.speed/std::max(1, counted));
        return result;
    }
}
