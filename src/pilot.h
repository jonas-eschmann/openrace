#pragma once
#include "actor.h"
#include "environment.h"
#include "relocate.h"
#include <algorithm>

// Everything between detections and commands on the ground station, 100 Hz. One learned policy takes off and hovers, another one races; a model-based position controller returns and lands.
namespace pilot{
    using namespace config;
    namespace racing = rl_tools::racing;
    enum class Phase{ GROUND, SPOOL, HOVER, RACE, RETURN, LAND, OFF, MANUAL }; // MANUAL: a person flies, the filter only follows
    constexpr const char* NAMES[] = {"ground", "spool", "hover", "race", "return", "land", "off", "manual"};
    constexpr T GROUND_HEIGHT = 0.03, CLIMB = 0.4, DESCENT = 0.3, ARM_SECONDS = 0.4, SPOOL_SECONDS = 0.4;
    constexpr T CERTAIN = 0.1; // m
    constexpr T LOST_UNCERTAINTY = 0.3, ARENA_MARGIN = 0.25; // beyond these the motors are cut
    constexpr int MAX_TICKS_WITHOUT_MARKS = 60;
    constexpr int SETTLED_TICKS = 60;
    constexpr int STOP_TICKS = 50;
    constexpr T LANDING_LAG = 0.08, LANDING_SECONDS = 8; // m, s after which it no longer waits
    constexpr T STOPPED_SPEED = 0.35; // m/s
    constexpr T FLOOR_TOLERANCE = 0.08;
    constexpr int MAX_MISFITS = 30; // frames on the floor with an implausible match until the search starts again
    constexpr T LIFTING = 0.75, RESTING = 0.25; // share of the weight that the thrust carries when a manual flight begins and ends
    constexpr int RESTING_TICKS = 30;

    struct Pilot{
        ENVIRONMENT::State tracker; // only the ground-station part of the state is used
        racing::Layout<T, COURSE::GATES> layout;
        racing::Mount<T> mount;
        racing::Trace<T> trace;
        Phase phase;
        int ticks, settled, without_marks, passed, laps;
        int crossings = 0;          // of the box along COURSE::shuttle before it hovers on; an odd number ends on the other side
        int misfits;                // consecutive frames that the estimate explains badly
        int untrusted, relocations; // ticks since a frame was explained well
        T trusted[3];               // position at that frame
        racing::Doubt doubt;
        T standing[4];              // where the search for the position begins: x, y, z, heading
        T reference[3], integral[3]; // the integral removes the drift a camera tilt error causes
        actor::FORWARD<1> policy;
        actor::FORWARD<1>::Buffer<> buffer;
        using HOVER_ACTOR = actor::FORWARD<1, true, HOVER_ENVIRONMENT::Observation>;
        T pace = 1;                 // of the crossings, 1: 14 s each
        T smoothness = 0.5;         // of the hover policy, 0: agile, 1: calm
        bool learned_hover = false; // use hover_policy instead of the position controller to take off and hover
        bool manual = false;
        T sticks[4] = {0, 0, 0, 0}; // commands of the person
        bool learned_stop = false;  // use stop_policy instead of the position controller after the race
        bool stop_with_full_authority = false; // trained that way, see StopTask
        bool stopped = false;       // after the race: slow enough for hover_policy
        HOVER_ACTOR hover_policy, stop_policy;
        HOVER_ACTOR::Buffer<> hover_buffer;
        rl_tools::Tensor<rl_tools::tensor::Specification<T, TI, HOVER_ACTOR::INPUT_SHAPE>> hover_observation;
        rl_tools::Tensor<rl_tools::tensor::Specification<T, TI, actor::FORWARD<1>::INPUT_SHAPE>> observation;
        rl_tools::Tensor<rl_tools::tensor::Specification<T, TI, actor::FORWARD<1>::OUTPUT_SHAPE>> action;
    };
}
namespace rl_tools{
    template <typename DEVICE>
    void malloc(DEVICE& device, pilot::Pilot& p){
        malloc(device, p.policy);
        malloc(device, p.buffer);
        malloc(device, p.hover_policy);
        malloc(device, p.stop_policy);
        malloc(device, p.hover_buffer);
        malloc(device, p.hover_observation);
        malloc(device, p.observation);
        malloc(device, p.action);
    }
    template <typename DEVICE>
    void free(DEVICE& device, pilot::Pilot& p){
        free(device, p.policy);
        free(device, p.buffer);
        free(device, p.hover_policy);
        free(device, p.stop_policy);
        free(device, p.hover_buffer);
        free(device, p.hover_observation);
        free(device, p.observation);
        free(device, p.action);
    }
    template <typename DEVICE>
    void search_from_start(DEVICE& device, pilot::Pilot& p){
        auto& e = p.tracker.estimator;
        racing::reset_covariance(e, (config::T)3);
        for(int i = 0; i < 3; i++){
            e.mean.position[i] = p.standing[i];
        }
        racing::euler_to_quaternion(device, p.standing[3], (config::T)0, (config::T)0, e.mean.orientation);
        p.misfits = 0;
    }
    // the aircraft stands on the floor and looks at the box, by default below the hover point; start: x, y [m], heading [degrees]
    template <typename DEVICE>
    void init(DEVICE& device, pilot::Pilot& p, const racing::Layout<config::T, config::COURSE::GATES>& layout, int laps, const config::T* start = nullptr){
        using namespace config;
        p.layout = layout;
        nominal_mount<ENVIRONMENT_SPEC>(device, p.mount);
        p.tracker = {};
        p.phase = pilot::Phase::GROUND;
        p.ticks = p.settled = p.without_marks = p.passed = p.misfits = p.untrusted = p.relocations = 0;
        p.doubt = {};
        p.laps = laps;
        auto& e = p.tracker.estimator;
        for(int i = 0; i < 3; i++){
            p.reference[i] = p.standing[i] = i == 2 ? pilot::GROUND_HEIGHT : start ? start[i] : COURSE::start(i);
        }
        p.standing[3] = racing::radians(device, start ? start[2] : COURSE::start(3));
        search_from_start(device, p);
        e.mean.thrust_scale = 1;
        for(auto& past: p.tracker.actions){
            past[0] = (0 - (T)0.3)/(T)0.7;
        }
        p.tracker.estimate = e.mean;
    }
    template <typename DEVICE>
    config::T throttle_for(DEVICE& device, config::T acceleration){
        config::T low = 0, high = 1;
        for(int i = 0; i < 16; i++){
            const config::T middle = (low + high)/2;
            (racing::nominal_acceleration<config::VEHICLE>(device, middle) < acceleration ? low : high) = middle;
        }
        return (low + high)/2;
    }
    template <typename DEVICE>
    void hold_position(DEVICE& device, const racing::Motion<config::T>& m, const config::T reference[3], config::T integral[3], config::T yaw, config::T climb, config::T limit, config::T tilt_rate, config::T yaw_rate, config::T command[4]){
        using namespace config;
        constexpr T GAIN_P = 5, GAIN_D = 4, GAIN_I = 3, YAW_GAIN = 5;
        T thrust[3], R[9];
        racing::quaternion_to_matrix(m.orientation, R);
        for(int i = 0; i < 3; i++){
            const T wish = GAIN_P*(reference[i] - m.position[i]) + GAIN_D*((i == 2 ? climb : 0) - m.velocity[i]);
            integral[i] = math::clamp(device.math, integral[i] + GAIN_I*ENVIRONMENT_SPEC::DT*(reference[i] - m.position[i]), (T)-1, (T)1);
            thrust[i] = math::clamp(device.math, wish + integral[i], -limit, limit) + (i == 2 ? VEHICLE::GRAVITY : 0);
        }
        const T length = racing::norm(device, thrust);
        // attitude error: tilt from the current to the wanted thrust axis, expressed in the body frame, plus heading
        T axis[3];
        racing::rotate_inverse(R, thrust, axis);
        const T heading = math::atan2(device.math, R[3], R[0]);
        T turn = yaw - heading;
        turn = math::atan2(device.math, math::sin(device.math, turn), math::cos(device.math, turn));
        command[0] = throttle_for(device, thrust[2]/math::max(device.math, R[8], (T)0.45)/m.thrust_scale); // holds the height while still tilted
        command[1] = math::clamp(device.math, -12*axis[1]/length, -tilt_rate, tilt_rate);
        command[2] = math::clamp(device.math, 12*axis[0]/length, -tilt_rate, tilt_rate);
        command[3] = math::clamp(device.math, YAW_GAIN*turn, -yaw_rate, yaw_rate);
    }
    template <typename DEVICE, typename RNG>
    void hover(DEVICE& device, pilot::Pilot& p, config::T uncertainty, config::T command[4], RNG& rng){
        using namespace config;
        auto& s = p.tracker;
        racing::follow_path<ENVIRONMENT_SPEC>(device, s, s.path < 0 ? (T)-1 : p.crossings*COURSE::CROSSING_SECONDS - COURSE::REST_SECONDS, p.pace);
        const bool stopping = p.phase == pilot::Phase::RETURN && !p.stopped;
        racing::write_hover_observation<HOVER_SPEC>(device, s.estimate, s.reference, s.reference_velocity, s.integral, uncertainty, s.actions, stopping ? (T)0 : p.smoothness, s.heading, s.heading_rate, [&](int i, T value){
            set(device, p.hover_observation, value, 0, 0, i);
        });
        evaluate(device, stopping ? p.stop_policy : p.hover_policy, p.hover_observation, p.action, p.hover_buffer, rng, Mode<mode::Evaluation<>>{});
        T output[4], action[4];
        for(TI i = 0; i < 4; i++){
            output[i] = get(device, p.action, 0, 0, i);
        }
        racing::hover_action<HOVER_SPEC::TASK, VEHICLE>(device, output, s.heading_rate, action, stopping && p.stop_with_full_authority);
        racing::action_to_command<VEHICLE>(device, action, command);
    }
    // One 100 Hz tick. n_detections < 0: no frame was due. Returns whether the aircraft shall stay armed.
    template <typename DEVICE, typename RNG>
    bool step(DEVICE& device, pilot::Pilot& p, const racing::Detection<config::T>* detections, int n_detections, bool go, config::T command[4], RNG& rng){
        using namespace config;
        using pilot::Phase;
        auto& s = p.tracker;
        auto& e = s.estimator;
        const auto enter = [&](Phase phase){
            p.phase = phase;
            p.ticks = 0;
            p.settled = 0;
        };
        const int target_before = s.estimated_target;
        if(p.phase == Phase::GROUND || p.phase == Phase::SPOOL){
            // standing still is a better motion model than the flight dynamics
            if(n_detections >= 0){
                s.marks_used = racing::update<CAMERA, COURSE>(device, e, p.layout, p.mount, detections, n_detections, &p.trace);
                // a wrong match can look certain, but it explains few marks or floats above the floor
                const bool plausible = s.marks_used*2 > n_detections && math::abs(device.math, e.mean.position[2] - pilot::GROUND_HEIGHT) < pilot::FLOOR_TOLERANCE;
                p.misfits = plausible ? 0 : p.misfits + 1;
                if(p.phase == Phase::GROUND && p.misfits > pilot::MAX_MISFITS){
                    search_from_start(device, p);
                    p.settled = 0;
                }
            }
            for(int i = 0; i < 3; i++){
                e.mean.velocity[i] = e.mean.rate[i] = e.mean.rate_acceleration[i] = 0;
            }
            e.mean.thrust_scale = 1;
            const T throttle = math::max(device.math, (T)0, s.actions[0][0]*(T)0.7 + (T)0.3);
            e.mean.acceleration = racing::nominal_acceleration<VEHICLE>(device, throttle);
            s.estimate = e.mean;
        }
        else{
            track<ENVIRONMENT_SPEC>(device, s, p.layout, p.mount, detections, n_detections, &p.trace);
            p.untrusted++;
            if(n_detections >= 0){
                p.misfits = s.marks_used*2 < n_detections ? p.misfits + 1 : 0;
            }
            if((p.phase == Phase::HOVER || p.phase == Phase::MANUAL) && n_detections >= 0 && p.misfits >= 2 && racing::relocate<CAMERA, COURSE>(device, e, p.layout, p.mount, detections, n_detections, s.marks_used, p.trusted, p.untrusted*ENVIRONMENT_SPEC::DT)){
                racing::replay<ENVIRONMENT_SPEC>(device, e, s.actions, s.estimate);
                s.marks_used = n_detections/2;
                p.misfits = 0;
                p.relocations++;
            }
            if((p.phase == Phase::RACE || p.phase == Phase::RETURN) && n_detections >= 0 && racing::reconsider<CAMERA, COURSE>(device, e, p.doubt, p.layout, p.mount, detections, n_detections)){
                const racing::Motion<T> before = s.estimate;
                racing::replay<ENVIRONMENT_SPEC>(device, e, s.actions, s.estimate);
                s.estimated_target = racing::advance_target<ENVIRONMENT_SPEC>(device, p.layout, s.estimated_target, before.position, s.estimate.position, (T)0.08);
                p.relocations++;
            }
        }
        if(n_detections >= 0 && s.marks_used >= 6 && s.marks_used*10 >= n_detections*6){
            p.untrusted = 0;
            for(int i = 0; i < 3; i++){
                p.trusted[i] = e.mean.position[i];
            }
        }
        const auto& m = s.estimate;
        const T uncertainty = racing::uncertainty(device, e);
        p.without_marks = n_detections >= 0 && (s.marks_used >= 3 || (s.marks_used > 0 && uncertainty < pilot::CERTAIN)) ? 0 : p.without_marks + 1; // inside the box there are often only one or two, which keep a good estimate good
        p.ticks++;
        const T box_yaw = math::atan2(device.math, -m.position[1], -m.position[0]); // looking at the box keeps the marks in view
        command[0] = command[1] = command[2] = command[3] = 0;
        if(p.phase != Phase::GROUND && p.phase != Phase::SPOOL && p.phase != Phase::OFF && p.phase != Phase::MANUAL){
            bool lost = uncertainty > pilot::LOST_UNCERTAINTY || p.without_marks > pilot::MAX_TICKS_WITHOUT_MARKS;
            for(int i = 0; i < 2; i++){
                lost = lost || m.position[i] < COURSE::arena_min(i) - pilot::ARENA_MARGIN || m.position[i] > COURSE::arena_max(i) + pilot::ARENA_MARGIN;
            }
            if(lost){
                enter(Phase::OFF);
            }
        }
        switch(p.phase){
            case Phase::GROUND:
                p.settled = uncertainty < (T)0.06 && p.without_marks < 20 && p.misfits < 10 ? p.settled + 1 : 0;
                if(go && p.settled > pilot::SETTLED_TICKS){
                    for(int i = 0; i < 3; i++){
                        p.integral[i] = s.integral[i] = 0;
                        p.reference[i] = s.reference[i] = m.position[i];
                    }
                    s.path = -1;
                    s.heading = COURSE::start(3);
                    enter(Phase::SPOOL);
                }
                break;
            case Phase::SPOOL:
                if(p.manual){ // stands on the floor with running motors
                    std::copy(p.sticks, p.sticks + 4, command);
                    if(racing::nominal_acceleration<VEHICLE>(device, command[0]) > pilot::LIFTING*VEHICLE::GRAVITY){
                        racing::reset_covariance(e, (T)1);
                        enter(Phase::MANUAL);
                    }
                    break;
                }
                command[0] = throttle_for(device, VEHICLE::GRAVITY*(T)0.75)*math::max(device.math, p.ticks*ENVIRONMENT_SPEC::DT - pilot::ARM_SECONDS, (T)0)/pilot::SPOOL_SECONDS; // Betaflight only arms at zero throttle
                if(p.ticks*ENVIRONMENT_SPEC::DT >= pilot::ARM_SECONDS + pilot::SPOOL_SECONDS){
                    racing::reset_covariance(e, (T)1);
                    enter(Phase::HOVER);
                }
                break;
            case Phase::HOVER:
            case Phase::RETURN:{
                constexpr T RECOVERY_RATE = 5, TURN_RATE = 6; // rad/s; faster turns blur the marks away
                T climb = 0, distance = 0;
                const bool learned = p.phase == Phase::HOVER ? p.learned_hover : p.learned_stop;
                p.stopped = p.stopped || (p.ticks > pilot::STOP_TICKS && racing::norm(device, m.velocity) < pilot::STOPPED_SPEED && uncertainty < pilot::CERTAIN);
                if(learned){
                    hover(device, p, uncertainty, command, rng);
                }
                for(int i = 0; i < 3; i++){
                    const T gap = COURSE::start(i) - p.reference[i], limit = pilot::CLIMB*ENVIRONMENT_SPEC::DT;
                    p.reference[i] += learned ? (T)0 : math::clamp(device.math, gap, -limit, limit);
                    climb = i == 2 && math::abs(device.math, gap) > limit ? (gap > 0 ? pilot::CLIMB : -pilot::CLIMB) : climb;
                    distance = math::max(device.math, distance, math::abs(device.math, m.position[i] - COURSE::start(i)));
                }
                const bool stopping = p.phase == Phase::RETURN;
                if(!learned){
                    hold_position(device, m, p.reference, p.integral, box_yaw, climb, stopping ? (T)8 : (T)3, stopping ? RECOVERY_RATE : (T)4, stopping ? TURN_RATE : (T)2, command);
                }
                p.settled = distance < (T)0.12 && racing::norm(device, m.velocity) < (T)0.4 && uncertainty < (T)0.08 ? p.settled + 1 : 0;
                if(p.settled > pilot::SETTLED_TICKS){
                    if(p.phase == Phase::RETURN){
                        for(int i = 0; i < 3; i++){
                            p.reference[i] = learned ? s.reference[i] : p.reference[i];
                        }
                        enter(Phase::LAND);
                    }
                    else if(p.crossings > 0){
                        s.path = math::max(device.math, s.path, (T)0);
                    }
                    else if(p.laps > 0){
                        s.estimated_target = 0;
                        p.passed = 0;
                        enter(Phase::RACE);
                    }
                }
                break;
            }
            case Phase::RACE:{
                p.passed += (s.estimated_target - target_before + COURSE::PASSAGES) % COURSE::PASSAGES;
                racing::write_observation<ENVIRONMENT_SPEC>(device, m, p.layout, s.estimated_target, uncertainty, s.actions, [&](int i, T value){
                    set(device, p.observation, value, 0, 0, i);
                });
                evaluate(device, p.policy, p.observation, p.action, p.buffer, rng, Mode<mode::Evaluation<>>{});
                T a[4];
                for(TI i = 0; i < 4; i++){
                    a[i] = get(device, p.action, 0, 0, i);
                }
                racing::action_to_command<VEHICLE>(device, a, command);
                constexpr T BRAKING = 0.15; // s of flight to a first stop beside the box
                if(p.passed >= p.laps*COURSE::PASSAGES){ // the last window of the lap lies next to the hover point
                    for(int i = 0; i < 3; i++){
                        p.reference[i] = i == 2 ? COURSE::start(2) + (T)0.15 : m.position[i] + BRAKING*m.velocity[i];
                        p.integral[i] = 0;
                    }
                    p.reference[0] = math::min(device.math, p.reference[0], (T)-0.75);
                    s.path = -1;
                    s.heading = COURSE::start(3);
                    racing::stop_reference<ENVIRONMENT_SPEC>(device, s);
                    p.stopped = false;
                    enter(Phase::RETURN);
                }
                break;
            }
            case Phase::LAND:
                if(m.position[2] - p.reference[2] < pilot::LANDING_LAG || p.ticks*ENVIRONMENT_SPEC::DT > pilot::LANDING_SECONDS){ // waits for an aircraft that lags behind: the motors stop when the reference is on the floor
                    p.reference[2] -= pilot::DESCENT*ENVIRONMENT_SPEC::DT;
                }
                hold_position(device, m, p.reference, p.integral, box_yaw, -pilot::DESCENT, (T)3, (T)4, (T)2, command);
                if(p.reference[2] < pilot::GROUND_HEIGHT - (T)0.03 || m.position[2] < pilot::GROUND_HEIGHT + (T)0.02){
                    command[0] = command[1] = command[2] = command[3] = 0;
                    enter(Phase::OFF);
                }
                break;
            case Phase::MANUAL:
                std::copy(p.sticks, p.sticks + 4, command);
                p.settled = racing::nominal_acceleration<VEHICLE>(device, command[0]) < pilot::RESTING*VEHICLE::GRAVITY && m.position[2] < pilot::GROUND_HEIGHT + (T)0.08 ? p.settled + 1 : 0;
                if(p.settled > pilot::RESTING_TICKS){ // landed: without this the filter would let it fall through the floor
                    racing::reset_covariance(e, (T)1);
                    enter(Phase::SPOOL);
                }
                break;
            case Phase::OFF:
                break;
        }
        for(int age = ENVIRONMENT_SPEC::HISTORY - 1; age > 0; age--){
            for(int i = 0; i < 4; i++){
                s.actions[age][i] = s.actions[age - 1][i];
            }
        }
        s.actions[0][0] = (command[0] - (T)0.3)/(T)0.7;
        for(int i = 1; i < 4; i++){
            s.actions[0][i] = command[i]/VEHICLE::MAX_RATE;
        }
        return p.phase != Phase::GROUND && p.phase != Phase::OFF;
    }
}
