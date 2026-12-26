#pragma once
#include "estimator.h"
#include "stress.h"
#include <rl_tools/rl/environments/operations_generic.h>

namespace rl_tools::racing{
    // everything that decides how fast and how cautious the resulting policy is
    template <typename T>
    struct Task{
        static constexpr T SPEED_LIMIT = 2.5;              // m/s, soft: 1.0 gives 1.3 on average, 1.5 gives 1.8, 2.5 gives 2.3; raise it and warm-start for faster laps
        static constexpr T PROGRESS = 3.0;                 // per metre towards the next passage
        static constexpr T OVERSPEED = 4.0;                // per (m/s above the limit)^2 and second
        static constexpr T CRASH = 20.0;
        static constexpr T COMMAND_CHANGE = 0.02;
        static constexpr T BODY_RATE = 0.006;
        static constexpr T UNCERTAINTY = 30.0;              // per metre of estimated standard deviation and second: keep marks in view
        static constexpr T CLEARANCE = 4.0, CLEARANCE_MARGIN = 0.05;
        static constexpr T RANDOMIZATION = 1.0;
        static constexpr T LAYOUT_CHANGE_POSITION = 0.03, LAYOUT_CHANGE_ANGLE = 4;   // re-assembled course, known to the policy through a new survey
        static constexpr T SURVEY_ERROR_POSITION = 0.012, SURVEY_ERROR_ANGLE = 1.5;  // unknown to policy and estimator
        static constexpr T SENSING_SEVERITY = 2.4;        // training exaggerates the measured detector faults by this factor: the policy flies wider and keeps more gates in view (1.6: 17 of 128 rendered flights crashed, 2.4: 4)
        static constexpr T HOVER_START = 0.15;
        static constexpr T HOVER_ERROR = 0.4;              // the estimator has settled during the hover: share of the initial uncertainty that is left
        static constexpr T EASIEST_ERRORS = 0, HARDEST_ERRORS = 0.7; // range of the level of every factor in src/stress.h; from scratch only 0.5 at 1.0 m/s works, then warm-start
        static constexpr int EPISODE_STEP_LIMIT = 1500;
        static constexpr bool ESTIMATOR_IN_LOOP = true;
        static constexpr bool HOVER = false;
    };
    // Take-off and hover: follow a slowly moving reference with an aircraft, link and camera that differ as much from the model as is still plausible
    template <typename T>
    struct HoverTask: Task<T>{
        static constexpr bool HOVER = true;
        static constexpr T SENSING_SEVERITY = 2;
        static constexpr T EASIEST_ERRORS = 0.3, HARDEST_ERRORS = 1.1; // range of the level of every factor in src/stress.h
        static constexpr T CRASH = 10;
        static constexpr T POSITION = 20, POSITION_SCALE = 0.2;  // per second: distance to the reference beyond the scale costs linearly, below it quadratically
        static constexpr T VELOCITY = 0.2, HEADING = 2.0, CHANGE = 0.1, UNCERTAINTY = 4;
        static constexpr T AGILE_SHAKING = 0.02, CALM_SHAKING = 2; // per second and (m/s^2)^2 of acceleration at smoothness 0 and 1, geometric in between
        static constexpr T RATE_SHAKING = 4;                            // (m/s^2)^2 that 1 (rad/s)^2 counts as
        static constexpr T THROTTLE_AUTHORITY = 0.5, RATE_AUTHORITY = 0.4; // share of the action range of the race policy that an output of 1 commands
        static constexpr T SMOOTHEST = 1; // upper end of the smoothness in training
        static constexpr bool FULL_AUTHORITY = false;      // whether outputs beyond 1 count, up to the whole range
        static constexpr T REFERENCE_SPEED = 0.4, INTEGRAL_LIMIT = 0.5;
        static constexpr T LOST_UNCERTAINTY = 0.3;              // the pilot cuts the motors
        static constexpr T CLEARANCE = 4.0, CLEARANCE_MARGIN = 0.08;
        static constexpr T PATIENCE_NEAR = 0.1, PATIENCE_FAR = 0.25; // m behind the reference at which the way through the box slows down and stops
        static constexpr T PATH_START = 0.5; // share of the episodes that begin on the way through the box
        static constexpr T FLOOR_START = 0.25, GROUND_HEIGHT = 0.03, AIRBORNE = 0.08;
        static constexpr int EPISODE_STEP_LIMIT = 1000;
        static constexpr T STOP_START = 0; // share of the episodes that begin at the finish of the race
    };
    // Brings the aircraft from the finish of the race to the hover point, without turning the camera away from the box: the hover task, begun the way the race policy crosses the last window
    template <typename T>
    struct StopTask: HoverTask<T>{
        static constexpr T STOP_START = 0.8, PATH_START = 0, FLOOR_START = 0;
        static constexpr bool FULL_AUTHORITY = true;       // with the limits of the hover it sinks to the floor while it brakes from the bank of the last turn at 3.5 m/s and more
        static constexpr T UNCERTAINTY = 20;
        static constexpr T CRASH = 60;                    // a stop from 4 m/s costs about 25: with 10 the policy preferred to end on the floor
        static constexpr T SMOOTHEST = 0;                 // the pilot stops with 0, and braking at 2 g is not calm
        static constexpr int EPISODE_STEP_LIMIT = 400;
    };
    // what the trained detector does to the ideal marks; the numbers are what evaluate_rendered prints for flights in unseen rooms
    template <typename T>
    struct DetectorModel{
        static constexpr T MISS = 0.09, OUTLIER = 0.03, // of the marks; the detector trained with real pictures reports 0.4 false marks per frame on pictures it has not seen, this is 1
            PIXEL_STD = 2.2, FRAME_LOSS = 0.02;
        static constexpr T MISS_MOTION = 0.0018;            // per squared pixel of image motion in 10 ms: a mark sweeping at 15 pixels is lost every second time
        static constexpr T CLOSE = 0.3, MISS_CLOSE = 0.3;  // m; the mark outgrows the detector's field of view: 0 to 29 % are missed there
        static constexpr T BLACKOUT_RATE = 0.05;            // analog breakups per second and their duration: assumed for a 3 m link, to be measured
        static constexpr int BLACKOUT_TICKS = 10;
        static constexpr int MAX_OUTLIERS = 16;
    };
    template <typename T_T, typename T_TI, typename T_COURSE, typename T_VEHICLE, typename T_CAMERA, typename T_TASK, typename T_DETECTOR>
    struct Specification{
        using T = T_T;
        using TI = T_TI;
        using COURSE = T_COURSE;
        using VEHICLE = T_VEHICLE;
        using CAMERA = T_CAMERA;
        using TASK = T_TASK;
        using DETECTOR = T_DETECTOR;
        static constexpr T DT = 0.01;
        static constexpr int SUBSTEPS = 5;
        static constexpr T FRAMES_PER_TICK = 0.5994;        // one NTSC field per frame
        static constexpr int LATENCY_TICKS = 4;             // light on the sensor to policy input
        static constexpr int HISTORY = 8;                   // commands seen by the policy
        static constexpr int LOOKAHEAD = 3;                 // passages seen by the policy
        static_assert(HISTORY >= LATENCY_TICKS + 2 + T_VEHICLE::THROTTLE_DELAY_TICKS);
    };
    template <typename SPEC>
    struct EnvironmentParameters{
        using T = typename SPEC::T;
        VehicleParameters<T, typename SPEC::TI> vehicle;
        Layout<T, SPEC::COURSE::GATES> actual, surveyed;
        Mount<T> mount;
        T focal_scale;
        T latency; // ticks
        stress::Disturbance<T> disturbance;
        T smoothness; // 0: agile, 1: calm; chosen by the pilot, known to the policy
    };
    template <typename SPEC>
    struct EnvironmentState{
        using T = typename SPEC::T;
        using TI = typename SPEC::TI;
        static constexpr int POSES = SPEC::LATENCY_TICKS + 5;
        VehicleState<T, TI> vehicle;
        T actions[SPEC::HISTORY][4];            // newest first
        T poses[POSES][7];                      // newest first
        Estimator<T> estimator;                 // at the time of the newest frame that can have arrived
        Motion<T> estimate;                     // replayed to now
        T frame_phase;
        int blackout;
        int target, estimated_target;           // passage of the lap that comes next, by truth and by estimate
        int passed;                             // passages since the reset
        int marks_used;
        T nearest;                              // smallest gate clearance during the last step
        stress::DisturbanceState<T> disturbance;
        T reference[3], reference_velocity[3], integral[3]; // only used by the hover task: metres, m/s, metres times seconds
        T path, heading, heading_rate;          // of the reference: seconds along COURSE::shuttle, rad, rad/s
        bool airborne;
        bool crashed;
    };
    template <typename T_SPEC>
    struct Observation{
        using TI = typename T_SPEC::TI;
        static constexpr TI DIM = 3 + 3 + 9 + 3 + 3 + 1 + 1 + (T_SPEC::TASK::HOVER ? 6 : 12*T_SPEC::LOOKAHEAD) + 4*T_SPEC::HISTORY + (T_SPEC::TASK::HOVER ? 1 : 0);
        using SHAPE = tensor::Shape<TI, DIM>;
    };
    template <typename T_SPEC>
    struct ObservationPrivileged{
        using TI = typename T_SPEC::TI;
        static constexpr TI DIM = Observation<T_SPEC>::DIM + 3 + 3 + 3 + 10 + (T_SPEC::TASK::HOVER ? 11 : 0);
        using SHAPE = tensor::Shape<TI, DIM>;
    };
    template <typename T_SPEC>
    struct Environment{
        using SPEC = T_SPEC;
        using T = typename SPEC::T;
        using TI = typename SPEC::TI;
        using Parameters = EnvironmentParameters<SPEC>;
        using State = EnvironmentState<SPEC>;
        using Observation = racing::Observation<SPEC>;
        using ObservationPrivileged = racing::ObservationPrivileged<SPEC>;
        T hover_start = SPEC::TASK::HOVER_START; // share of episodes that start hovering in front of the box, the rest start mid-lap
        T severity = SPEC::TASK::SENSING_SEVERITY;
        T errors = 0; // scales the model errors of src/stress.h; the tests widen them themselves
        T draughts = 1; // scales the part of these errors that is moving air
        T speed_limit = SPEC::TASK::SPEED_LIMIT;
        T smoothest = 1; // upper end of the smoothness that is sampled
        T crash = 1; // scales what a crash costs in the race
        T caution = 1; // scales what crashing and losing the position cost
        const State* finishes = nullptr; // recorded by test_race: complete states at the end of a race, where most episodes of the stop task begin
        int n_finishes = 0;
        static constexpr TI N_AGENTS = 1;
        static constexpr TI ACTION_DIM = 4;
        static constexpr TI EPISODE_STEP_LIMIT = SPEC::TASK::EPISODE_STEP_LIMIT;
    };

    // policy output [-1, 1] -> throttle [0, 1] and body-rate setpoints [rad/s]
    template <typename VEHICLE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void action_to_command(DEVICE& device, const T action[4], T command[4]){
        command[0] = math::clamp(device.math, (T)0.3 + (T)0.7*action[0], (T)0, (T)1);
        for(int i = 1; i < 4; i++){
            command[i] = VEHICLE::MAX_RATE*math::clamp(device.math, action[i], (T)-1, (T)1);
        }
    }
    // what acts on the aircraft `age` ticks after it was decided, in the model of the estimator: the throttle takes longer
    template <typename VEHICLE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void acting_command(DEVICE& device, const T actions[][4], int age, T command[4]){
        const T action[4] = {actions[age + VEHICLE::THROTTLE_DELAY_TICKS][0], actions[age][1], actions[age][2], actions[age][3]};
        action_to_command<VEHICLE>(device, action, command);
    }
    template <typename SPEC, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void replay(DEVICE& device, const Estimator<T>& estimator, const T actions[][4], Motion<T>& estimate){
        estimate = estimator.mean;
        for(int age = SPEC::LATENCY_TICKS; age > 0; age--){
            T command[4];
            acting_command<typename SPEC::VEHICLE>(device, actions, age, command);
            propagate_mean<typename SPEC::VEHICLE>(device, estimate, command, SPEC::DT);
        }
    }
    template <typename SPEC, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT int advance_target(DEVICE& device, const Layout<T, SPEC::COURSE::GATES>& layout, int target, const T before[3], const T after[3], T margin){
        T a[3], b[3];
        passage_local<typename SPEC::COURSE>(device, layout, target, before, a);
        passage_local<typename SPEC::COURSE>(device, layout, target, after, b);
        if(a[0] < 0 && b[0] >= 0){
            const T s = a[0]/(a[0] - b[0]), shrink = 1/(1 + margin/SPEC::COURSE::OPENING_HALF);
            if(inside_opening<typename SPEC::COURSE>(device, target, (a[1] + s*(b[1] - a[1]))*shrink, (a[2] + s*(b[2] - a[2]))*shrink)){
                return (target + 1) % SPEC::COURSE::PASSAGES;
            }
        }
        return target;
    }
    template <typename DEVICE, typename SPEC, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void see(DEVICE&, const EnvironmentParameters<SPEC>& p, const Pose<T>& body, const T mark[3], T optical[3]){
        T in_body[3];
        to_local(body, mark, in_body);
        for(int i = 0; i < 3; i++){
            in_body[i] -= p.mount.offset[i];
        }
        rotate(p.mount.axes, in_body, optical);
        optical[0] *= p.focal_scale;
        optical[1] *= p.focal_scale;
    }
    // ideal marks -> corrupted detections, from the poses the camera had when the light arrived and one tick earlier
    template <typename SPEC, typename DEVICE, typename T, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT int simulate_detector(DEVICE& device, const EnvironmentParameters<SPEC>& p, const Pose<T>& now, const Pose<T>& before, Detection<T>* detections, T severity, RNG& rng){
        using COURSE = typename SPEC::COURSE;
        using CAMERA = typename SPEC::CAMERA;
        using MODEL = typename SPEC::DETECTOR;
        T eye[3];
        to_parent(now, p.mount.offset, eye);
        int n = 0;
        for(int mark_i = 0; mark_i < COURSE::MARKS; mark_i++){
            T mark[3], optical[3], pixel[2];
            mark_position<COURSE>(device, p.actual, mark_i, mark);
            see(device, p, now, mark, optical);
            if(!project<CAMERA>(optical, pixel) || !mark_visible<CAMERA, COURSE>(device, p.actual, eye, mark_i, mark)){
                continue;
            }
            T earlier[3];
            see(device, p, before, mark, earlier);
            const T depth = math::max(device.math, earlier[2], (T)CAMERA::NEAR);
            const T sweep[2] = {CAMERA::FOCAL*(optical[0]/optical[2] - earlier[0]/depth), CAMERA::FOCAL*(optical[1]/optical[2] - earlier[1]/depth)};
            const T miss = MODEL::MISS + MODEL::MISS_MOTION*(sweep[0]*sweep[0] + sweep[1]*sweep[1]) + (norm(device, optical) < MODEL::CLOSE ? MODEL::MISS_CLOSE : (T)0);
            if(random::uniform_real_distribution(device.random, (T)0, (T)1, rng) < math::min(device.math, severity*miss, (T)0.95)){
                continue;
            }
            detections[n].std = severity*MODEL::PIXEL_STD;
            for(int k = 0; k < 2; k++){
                detections[n].pixel[k] = pixel[k] + random::normal_distribution::sample(device.random, (T)0, severity*MODEL::PIXEL_STD, rng);
            }
            detections[n].mark_class = mark_class(mark_i);
            n++;
        }
        for(int outlier_i = 0; outlier_i < MODEL::MAX_OUTLIERS && n < MAX_DETECTIONS; outlier_i++){
            if(random::uniform_real_distribution(device.random, (T)0, (T)1, rng) < severity*MODEL::OUTLIER*COURSE::MARKS/MODEL::MAX_OUTLIERS){
                detections[n].pixel[0] = random::uniform_real_distribution(device.random, (T)0, (T)CAMERA::WIDTH, rng);
                detections[n].pixel[1] = random::uniform_real_distribution(device.random, (T)0, (T)CAMERA::HEIGHT, rng);
                detections[n].std = severity*MODEL::PIXEL_STD;
                detections[n].mark_class = random::uniform_real_distribution(device.random, (T)0, (T)1, rng) < (T)0.5;
                n++;
            }
        }
        return n;
    }
    // shared by training, evaluation and the flight program: the policy input from an estimate
    template <typename SPEC, typename DEVICE, typename T, typename SET>
    RL_TOOLS_FUNCTION_PLACEMENT int write_observation(DEVICE& device, const Motion<T>& m, const Layout<T, SPEC::COURSE::GATES>& layout, int target, T uncertainty, const T actions[][4], SET&& write){
        using COURSE = typename SPEC::COURSE;
        T R[9], v_body[3];
        quaternion_to_matrix(m.orientation, R);
        rotate_inverse(R, m.velocity, v_body);
        int n = 0;
        for(int i = 0; i < 3; i++){
            write(n++, m.position[i]);
        }
        for(int i = 0; i < 3; i++){
            write(n++, v_body[i]/3);
        }
        for(int i = 0; i < 9; i++){
            write(n++, R[i]);
        }
        for(int i = 0; i < 3; i++){
            write(n++, m.rate[i]/6);
        }
        for(int i = 0; i < 3; i++){
            write(n++, m.rate_acceleration[i]/200);
        }
        write(n++, m.thrust_scale*m.acceleration/20 - (T)0.5);
        write(n++, uncertainty*10);
        for(int ahead = 0; ahead < SPEC::LOOKAHEAD; ahead++){
            for(int corner = 0; corner < 4; corner++){
                T point[3], in_body[3];
                passage_point<COURSE>(device, layout, (target + ahead) % COURSE::PASSAGES, (T)0, (corner & 1) ? COURSE::OPENING_HALF : -COURSE::OPENING_HALF, (corner & 2) ? COURSE::OPENING_HALF : -COURSE::OPENING_HALF, point);
                for(int i = 0; i < 3; i++){
                    point[i] -= m.position[i];
                }
                rotate_inverse(R, point, in_body);
                for(int i = 0; i < 3; i++){
                    write(n++, in_body[i]);
                }
            }
        }
        for(int age = 0; age < SPEC::HISTORY; age++){
            for(int i = 0; i < 4; i++){
                write(n++, actions[age][i]);
            }
        }
        return n;
    }
    // the same for the hover policy; everything horizontal is expressed in the heading of the reference, velocities and yaw rates relative to it: following a slow reference is then the same as hovering
    template <typename SPEC, typename DEVICE, typename T, typename SET>
    RL_TOOLS_FUNCTION_PLACEMENT int write_hover_observation(DEVICE& device, const Motion<T>& m, const T reference[3], const T reference_velocity[3], const T integral[3], T uncertainty, const T actions[][4], T smoothness, T heading, T heading_rate, SET&& write){
        T world[9], R[9], turn[9];
        quaternion_to_matrix(m.orientation, world);
        euler_to_matrix(device, -heading, (T)0, (T)0, turn);
        compose(turn, world, R);
        T offset[3], speed[3], reference_speed[3], drift[3];
        const T from_reference[3] = {m.position[0] - reference[0], m.position[1] - reference[1], m.position[2] - reference[2]};
        rotate(turn, from_reference, offset);
        const T relative[3] = {m.velocity[0] - reference_velocity[0], m.velocity[1] - reference_velocity[1], m.velocity[2] - reference_velocity[2]};
        rotate(turn, relative, speed);
        rotate(turn, reference_velocity, reference_speed);
        rotate(turn, integral, drift);
        int n = 0;
        for(int i = 0; i < 3; i++){
            write(n++, 4*math::clamp(device.math, offset[i], (T)-0.5, (T)0.5));
        }
        for(int i = 0; i < 3; i++){
            write(n++, 2*speed[i]);
        }
        for(int i = 0; i < 9; i++){
            write(n++, R[i]);
        }
        for(int i = 0; i < 3; i++){
            write(n++, (m.rate[i] - (i == 2 ? heading_rate : (T)0))/3);
        }
        for(int i = 0; i < 3; i++){
            write(n++, m.rate_acceleration[i]/100);
        }
        write(n++, (m.thrust_scale*m.acceleration - SPEC::VEHICLE::GRAVITY)/5);
        write(n++, uncertainty*10);
        for(int i = 0; i < 3; i++){
            write(n++, 2*reference_speed[i]);
        }
        for(int i = 0; i < 3; i++){
            write(n++, 4*drift[i]);
        }
        for(int age = 0; age < SPEC::HISTORY; age++){
            for(int i = 0; i < 4; i++){
                write(n++, actions[age][i]*2);
            }
        }
        write(n++, 2*smoothness - 1);
        return n;
    }
    // policy output -> the action the simulator and the filter use
    template <typename TASK, typename VEHICLE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void hover_action(DEVICE& device, const T output[4], T heading_rate, T action[4], bool full_authority = TASK::FULL_AUTHORITY){
        for(int i = 0; i < 4; i++){
            const T authority = i == 0 ? TASK::THROTTLE_AUTHORITY : TASK::RATE_AUTHORITY, limit = full_authority ? 1/authority : (T)1;
            action[i] = authority*math::clamp(device.math, output[i], -limit, limit);
        }
        action[3] += heading_rate/VEHICLE::MAX_RATE;
    }
    // moves the reference towards the goal and integrates the remaining error
    template <typename SPEC, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void advance_reference(DEVICE& device, const T goal[3], const T position[3], T reference[3], T velocity[3], T integral[3], T pace = 1){
        using TASK = HoverTask<T>;
        const T limit = TASK::REFERENCE_SPEED*math::max(device.math, pace, (T)1)*SPEC::DT;
        for(int i = 0; i < 3; i++){
            const T move = math::clamp(device.math, goal[i] - reference[i], -limit, limit);
            reference[i] += move;
            velocity[i] = move/SPEC::DT;
            integral[i] = math::clamp(device.math, integral[i] + SPEC::DT*math::clamp(device.math, reference[i] - position[i], (T)-0.3, (T)0.3), -TASK::INTEGRAL_LIMIT, TASK::INTEGRAL_LIMIT);
        }
    }
    // where the way back to the start begins when the race is over
    template <typename SPEC, typename DEVICE>
    RL_TOOLS_FUNCTION_PLACEMENT void stop_reference(DEVICE& device, EnvironmentState<SPEC>& state){
        using T = typename SPEC::T;
        constexpr T BRAKING = 0.15; // s
        for(int i = 0; i < 3; i++){
            state.reference[i] = i == 2 ? SPEC::COURSE::start(2) : state.estimate.position[i] + BRAKING*state.estimate.velocity[i];
            state.reference_velocity[i] = state.integral[i] = 0;
        }
        state.reference[0] = math::min(device.math, state.reference[0], (T)-0.75);
    }
    // moves the reference along the shuttle until `end`; it waits for an aircraft that lags behind or does not know its position
    template <typename SPEC, typename DEVICE>
    RL_TOOLS_FUNCTION_PLACEMENT void follow_path(DEVICE& device, EnvironmentState<SPEC>& state, typename SPEC::T end, typename SPEC::T pace = 1){
        using T = typename SPEC::T;
        using TASK = HoverTask<T>;
        T gap[3], goal[3];
        for(int i = 0; i < 3; i++){
            gap[i] = state.reference[i] - state.estimate.position[i];
        }
        const T following = math::clamp(device.math, (TASK::PATIENCE_FAR - norm(device, gap))/(TASK::PATIENCE_FAR - TASK::PATIENCE_NEAR), (T)0, (T)1);
        const T certain = math::clamp(device.math, 2 - uncertainty(device, state.estimator)/(T)0.1, (T)0, (T)1);
        state.path = math::min(device.math, state.path + SPEC::DT*(state.path < 0 ? (T)1 : pace)*(state.path < 0 || SPEC::COURSE::turning(state.path) ? (T)1 : following*certain), end);
        const T before = state.heading;
        SPEC::COURSE::shuttle(device, state.path, goal, state.heading);
        const T turned = state.heading - before;
        state.heading_rate = math::atan2(device.math, math::sin(device.math, turned), math::cos(device.math, turned))/SPEC::DT;
        // what the integral removes is mostly fixed to the aircraft (camera tilt, trim), so it turns with it
        const T cosine = math::cos(device.math, turned), sine = math::sin(device.math, turned), x = state.integral[0], y = state.integral[1];
        state.integral[0] = cosine*x - sine*y;
        state.integral[1] = sine*x + cosine*y;
        advance_reference<SPEC>(device, goal, state.estimate.position, state.reference, state.reference_velocity, state.integral, pace);
    }
    template <typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void true_motion(const EnvironmentState<SPEC>& state, Motion<typename SPEC::T>& m){
        const auto& body = state.vehicle.body;
        for(int i = 0; i < 3; i++){
            m.position[i] = body.position[i];
            m.velocity[i] = body.linear_velocity[i];
            m.rate[i] = body.angular_velocity[i];
            m.rate_acceleration[i] = state.estimate.rate_acceleration[i];
        }
        for(int i = 0; i < 4; i++){
            m.orientation[i] = body.orientation[i];
        }
        m.acceleration = state.estimate.acceleration;
        m.thrust_scale = 1;
    }
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T uncertainty(DEVICE& device, const Estimator<T>& e){
        T variance = 0;
        for(int i = 0; i < 3; i++){
            constexpr T LEVER = 0.5; // metres to the next opening, turns attitude into position uncertainty
            variance += e.covariance[packed(error_state::POSITION + i, error_state::POSITION + i)] + LEVER*LEVER*e.covariance[packed(error_state::ORIENTATION + i, error_state::ORIENTATION + i)];
        }
        return math::sqrt(device.math, variance);
    }
}
namespace rl_tools{
    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void malloc(DEVICE&, racing::Environment<SPEC>&){ }
    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void free(DEVICE&, racing::Environment<SPEC>&){ }
    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT void init(DEVICE&, racing::Environment<SPEC>&){ }

    template <typename DEVICE, typename SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void sample_initial_parameters(DEVICE& device, racing::Environment<SPEC>& env, racing::EnvironmentParameters<SPEC>& p, RNG& rng){
        using namespace racing;
        using T = typename SPEC::T;
        using TASK = typename SPEC::TASK;
        using CAMERA = typename SPEC::CAMERA;
        using COURSE = typename SPEC::COURSE;
        const T randomization = TASK::RANDOMIZATION;
        auto uniform = [&](T width){
            return randomization*random::uniform_real_distribution(device.random, -width, width, rng);
        };
        sample_vehicle<typename SPEC::VEHICLE>(device, p.vehicle, randomization, rng);
        nominal_layout<COURSE>(device, p.surveyed);
        p.actual = p.surveyed;
        for(int gate_i = 0; gate_i < COURSE::REAL_GATES; gate_i++){
            const T degree = radians(device, (T)1);
            T change[9], error[9], base[9];
            euler_to_matrix(device, uniform(TASK::LAYOUT_CHANGE_ANGLE)*degree, uniform((T)2)*degree, uniform((T)2)*degree, change);
            euler_to_matrix(device, uniform(TASK::SURVEY_ERROR_ANGLE)*degree, uniform(TASK::SURVEY_ERROR_ANGLE)*degree, uniform(TASK::SURVEY_ERROR_ANGLE)*degree, error);
            for(int i = 0; i < 9; i++){
                base[i] = p.surveyed.gates[gate_i].rotation[i];
            }
            compose(base, change, p.surveyed.gates[gate_i].rotation);
            compose(p.surveyed.gates[gate_i].rotation, error, p.actual.gates[gate_i].rotation);
            for(int i = 0; i < 3; i++){
                p.surveyed.gates[gate_i].position[i] += uniform(i == 2 ? (T)0.01 : TASK::LAYOUT_CHANGE_POSITION);
                p.actual.gates[gate_i].position[i] = p.surveyed.gates[gate_i].position[i] + uniform(TASK::SURVEY_ERROR_POSITION);
            }
        }
        camera_axes<CAMERA>(device, radians(device, CAMERA::TILT + uniform((T)1)), radians(device, uniform((T)1)), p.mount.axes);
        for(int i = 0; i < 3; i++){
            p.mount.offset[i] = CAMERA::offset(i) + uniform((T)0.003);
        }
        p.focal_scale = 1 + uniform((T)0.015);
        p.latency = SPEC::LATENCY_TICKS + uniform(SPEC::VEHICLE::LATENCY_SPREAD);
        p.disturbance = {};
        T smoothest_of_task = 1;
        if constexpr(TASK::HOVER){
            smoothest_of_task = TASK::SMOOTHEST;
        }
        p.smoothness = random::uniform_real_distribution(device.random, (T)0, env.smoothest*smoothest_of_task, rng);
        {
            T level[stress::FACTORS];
            for(int i = 0; i < stress::FACTORS; i++){
                level[i] = env.errors*env.caution*random::uniform_real_distribution(device.random, TASK::EASIEST_ERRORS, TASK::HARDEST_ERRORS, rng);
            }
            level[stress::WIND] *= env.draughts;
            stress::widen<SPEC>(device, p, level, rng);
        }
    }
    template <typename SPEC, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void nominal_mount(DEVICE& device, racing::Mount<T>& mount){
        using CAMERA = typename SPEC::CAMERA;
        racing::camera_axes<CAMERA>(device, racing::radians(device, CAMERA::TILT), (T)0, mount.axes);
        for(int i = 0; i < 3; i++){
            mount.offset[i] = CAMERA::offset(i);
        }
    }
    // fills everything that follows from pose, velocity and target
    template <typename DEVICE, typename SPEC, typename T, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void start_from(DEVICE& device, racing::Environment<SPEC>&, racing::EnvironmentParameters<SPEC>& p, racing::EnvironmentState<SPEC>& state, const T position[3], const T velocity[3], T yaw, T pitch, T roll, int target, T initial_error, RNG& rng){
        using namespace racing;
        using VEHICLE = typename SPEC::VEHICLE;
        using STATE = EnvironmentState<SPEC>;
        using NOISE = EstimatorParameters<T>;
        state = {};
        auto& body = state.vehicle.body;
        euler_to_quaternion(device, yaw, pitch, roll, body.orientation);
        T hover, speed;
        hover_trim<VEHICLE>(device, p.vehicle, hover, speed);
        for(int i = 0; i < 3; i++){
            body.position[i] = position[i];
            body.linear_velocity[i] = velocity[i];
        }
        for(int i = 0; i < 4; i++){
            body.rpm[i] = speed;
        }
        for(int age = 0; age < SPEC::HISTORY; age++){
            state.actions[age][0] = (hover - (T)0.3)/(T)0.7;
        }
        for(int age = 0; age < STATE::POSES; age++){
            for(int i = 0; i < 3; i++){
                state.poses[age][i] = position[i] - velocity[i]*age*SPEC::DT;
            }
            for(int i = 0; i < 4; i++){
                state.poses[age][3 + i] = body.orientation[i];
            }
        }
        auto normal = [&](T std){
            return random::normal_distribution::sample(device.random, (T)0, initial_error*std, rng);
        };
        Motion<T>& mean = state.estimator.mean;
        for(int i = 0; i < 3; i++){
            mean.position[i] = state.poses[SPEC::LATENCY_TICKS][i] + normal(NOISE::POSITION_STD);
            mean.velocity[i] = velocity[i] + normal(NOISE::VELOCITY_STD);
        }
        for(int i = 0; i < 4; i++){
            mean.orientation[i] = body.orientation[i];
        }
        const T error[3] = {normal(NOISE::TILT_STD), normal(NOISE::TILT_STD), normal(NOISE::YAW_STD)};
        integrate_rotation(device, mean.orientation, error);
        mean.acceleration = VEHICLE::GRAVITY;
        mean.thrust_scale = VEHICLE::GRAVITY/nominal_acceleration<VEHICLE>(device, hover) + normal(NOISE::THRUST_STD); // known from the hover before the race
        reset_covariance(state.estimator, initial_error);
        state.target = state.estimated_target = target;
        state.frame_phase = random::uniform_real_distribution(device.random, (T)0, (T)1, rng);
        state.nearest = clearance<typename SPEC::COURSE>(device, p.actual, position);
        replay<SPEC>(device, state.estimator, state.actions, state.estimate);
    }
    template <typename DEVICE, typename SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void sample_initial_state(DEVICE& device, racing::Environment<SPEC>& env, racing::EnvironmentParameters<SPEC>& p, racing::EnvironmentState<SPEC>& state, RNG& rng){
        using namespace racing;
        using T = typename SPEC::T;
        using COURSE = typename SPEC::COURSE;
        auto uniform = [&](T low, T high){
            return random::uniform_real_distribution(device.random, low, high, rng);
        };
        T position[3], velocity[3] = {0, 0, 0};
        if constexpr(SPEC::TASK::HOVER){
            using TASK = typename SPEC::TASK;
            const T kind = uniform(0, 1);
            if(env.n_finishes > 0 && uniform(0, 1) < TASK::STOP_START){
                const int finish = uniform(0, env.n_finishes);
                state = env.finishes[finish < env.n_finishes ? finish : env.n_finishes - 1];
                state.nearest = clearance<COURSE>(device, p.actual, state.vehicle.body.position);
                state.airborne = true;
                state.crashed = false;
                state.path = -1000; // stays at the start
                state.heading = COURSE::start(3);
                stop_reference<SPEC>(device, state);
                return;
            }
            if(uniform(0, 1) < TASK::STOP_START){ // what test_race shows at 1.0 to 1.5 m/s, and some more on all sides
                position[0] = uniform(-0.68, -0.34);
                position[1] = uniform(0.32, 0.64);
                position[2] = uniform(0.16, 0.42);
                velocity[0] = uniform(-1.9, -0.4);
                velocity[1] = uniform(-1.5, 0);
                velocity[2] = uniform(-0.4, 0.7);
                start_from(device, env, p, state, position, velocity, uniform(-0.7, 0.2), uniform(0.3, 0.9), uniform(0, 0.7), 0, TASK::HOVER_ERROR, rng);
                const T rate[3] = {uniform(-4.5, 0), uniform(-1.5, 4.5), uniform(0, 2.5)};
                for(int i = 0; i < 3; i++){
                    state.vehicle.body.angular_velocity[i] = state.estimator.mean.rate[i] = state.estimate.rate[i] = rate[i];
                }
                state.airborne = true;
                state.path = -1000; // stays at the start
                state.heading = COURSE::start(3);
                stop_reference<SPEC>(device, state);
                return;
            }
            if(kind > 1 - TASK::PATH_START){
                const T path = uniform(0, 2*COURSE::CROSSING_SECONDS);
                T goal[3], ahead[3], heading, later;
                COURSE::shuttle(device, path, goal, heading);
                COURSE::shuttle(device, path + (T)0.1, ahead, later);
                for(int i = 0; i < 3; i++){
                    position[i] = goal[i] + uniform(-0.08, 0.08);
                    velocity[i] = (ahead[i] - goal[i])*10 + uniform(-0.2, 0.2);
                }
                if(clearance<COURSE>(device, p.actual, position) < SPEC::VEHICLE::RADIUS + (T)0.03){
                    for(int i = 0; i < 3; i++){
                        position[i] = goal[i];
                    }
                }
                start_from(device, env, p, state, position, velocity, heading + uniform(-0.2, 0.2), uniform(-0.1, 0.1), uniform(-0.1, 0.1), 0, (T)1, rng);
                state.airborne = true;
                state.path = path;
                state.heading = heading;
                for(int i = 0; i < 3; i++){
                    state.reference[i] = goal[i];
                }
                return;
            }
            const bool floor = kind < TASK::FLOOR_START;
            for(int i = 0; i < 3; i++){
                position[i] = COURSE::start(i) + (floor ? uniform(-0.06, 0.06) : uniform(-0.15, 0.15));
                velocity[i] = floor ? (T)0 : uniform(-0.5, 0.5);
            }
            position[2] = floor ? TASK::GROUND_HEIGHT : position[2];
            const T tilt = floor ? (T)0 : (T)0.25;
            start_from(device, env, p, state, position, velocity, uniform(-0.2, 0.2), uniform(-tilt, tilt), uniform(-tilt, tilt), 0, (T)1, rng);
            state.airborne = !floor;
            state.path = uniform(-15, floor ? -3 : 0); // waits before it sets off
            state.heading = COURSE::start(3);
            for(int i = 0; i < 3; i++){
                state.reference[i] = floor ? state.estimate.position[i] : COURSE::start(i) + uniform(-0.1, 0.1);
            }
            if(floor){ // as at the end of the spool-up: the model knows neither the weight nor the thrust
                state.estimator.mean.thrust_scale = 1;
                for(int i = 0; i < 3; i++){
                    state.estimator.mean.velocity[i] = 0;
                }
                for(int i = 0; i < 4; i++){
                    state.vehicle.body.rpm[i] *= (T)0.8;
                }
                const T throttle = random::uniform_real_distribution(device.random, (T)0.18, (T)0.31, rng);
                for(int age = 0; age < SPEC::HISTORY; age++){
                    state.actions[age][0] = (throttle - (T)0.3)/(T)0.7;
                }
                state.estimator.mean.acceleration = nominal_acceleration<typename SPEC::VEHICLE>(device, throttle);
                replay<SPEC>(device, state.estimator, state.actions, state.estimate);
            }
            return;
        }
        T yaw = 0, pitch = 0, roll = 0;
        int target = 0;
        bool found = false;
        if(uniform(0, 1) >= env.hover_start){
            for(int attempt = 0; attempt < 8 && !found; attempt++){
                target = random::uniform_int_distribution(device.random, 0, COURSE::PASSAGES - 1, rng);
                const T back = uniform(0.05, 0.4), speed = uniform(0.3, env.speed_limit);
                T ahead[3];
                const T y = uniform(-0.08, 0.08), z = uniform(-0.08, 0.08);
                passage_point<COURSE>(device, p.actual, target, -back, y, z, position);
                passage_point<COURSE>(device, p.actual, target, 1 - back, y + uniform(-0.2, 0.2), z + uniform(-0.2, 0.2), ahead);
                for(int i = 0; i < 3; i++){
                    velocity[i] = (ahead[i] - position[i])*speed;
                }
                yaw = math::atan2(device.math, velocity[1], velocity[0]) + uniform(-0.4, 0.4);
                pitch = uniform(-0.2, 0.4);
                roll = uniform(-0.3, 0.3);
                found = clearance<COURSE>(device, p.actual, position) > SPEC::VEHICLE::RADIUS + (T)0.02;
            }
        }
        if(!found){
            for(int i = 0; i < 3; i++){
                position[i] = COURSE::start(i) + uniform(-0.08, 0.08);
                velocity[i] = uniform(-0.15, 0.15);
            }
            target = 0;
            yaw = radians(device, COURSE::start(3)) + uniform(-0.15, 0.15);
            pitch = uniform(-0.05, 0.05);
            roll = uniform(-0.05, 0.05);
        }
        start_from(device, env, p, state, position, velocity, yaw, pitch, roll, target, found ? (T)1 : SPEC::TASK::HOVER_ERROR, rng);
    }
    // Everything the host does in one 100 Hz tick once the frame of that tick has been turned into detections. n_detections < 0: no frame.
    template <typename SPEC, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void track(DEVICE& device, racing::EnvironmentState<SPEC>& state, const racing::Layout<T, SPEC::COURSE::GATES>& surveyed, const racing::Mount<T>& mount, const racing::Detection<T>* detections, int n_detections, racing::Trace<T>* trace = nullptr){
        using namespace racing;
        T command[4];
        acting_command<typename SPEC::VEHICLE>(device, state.actions, SPEC::LATENCY_TICKS + 1, command);
        propagate<typename SPEC::VEHICLE>(device, state.estimator, command, SPEC::DT);
        state.marks_used = n_detections < 0 ? 0 : update<typename SPEC::CAMERA, typename SPEC::COURSE>(device, state.estimator, surveyed, mount, detections, n_detections, trace);
        const Motion<T> before = state.estimate;
        replay<SPEC>(device, state.estimator, state.actions, state.estimate);
        state.estimated_target = advance_target<SPEC>(device, surveyed, state.estimated_target, before.position, state.estimate.position, (T)0.08);
    }
    // physics only; the caller supplies the estimate
    template <typename DEVICE, typename SPEC, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void simulate(DEVICE& device, const racing::EnvironmentParameters<SPEC>& p, racing::EnvironmentState<SPEC>& state, const T action[4]){
        using namespace racing;
        using VEHICLE = typename SPEC::VEHICLE;
        using COURSE = typename SPEC::COURSE;
        for(int age = SPEC::HISTORY - 1; age > 0; age--){
            for(int i = 0; i < 4; i++){
                state.actions[age][i] = state.actions[age - 1][i];
            }
        }
        for(int i = 0; i < 4; i++){
            state.actions[0][i] = math::clamp(device.math, action[i], (T)-1, (T)1);
        }
        constexpr T dt = SPEC::DT/SPEC::SUBSTEPS;
        auto& body = state.vehicle.body;
        const T before[3] = {body.position[0], body.position[1], body.position[2]};
        state.nearest = 1e3;
        for(int substep = 0; substep < SPEC::SUBSTEPS; substep++){
            const auto age = [&](T delay){
                int ticks = 0;
                while(ticks < SPEC::HISTORY - 1 && substep*dt + ticks*SPEC::DT < delay){
                    ticks++;
                }
                return ticks;
            };
            const int turn = age(p.vehicle.command_delay), lift = age(p.vehicle.command_delay + p.vehicle.throttle_delay);
            const T action[4] = {state.actions[lift][0], state.actions[turn][1], state.actions[turn][2], state.actions[turn][3]};
            T command[4];
            action_to_command<VEHICLE>(device, action, command);
            step_vehicle<VEHICLE>(device, p.vehicle, state.vehicle, command, dt);
            state.nearest = math::min(device.math, state.nearest, clearance<COURSE>(device, p.actual, body.position));
        }
        bool crashed = state.nearest < VEHICLE::RADIUS;
        for(int i = 0; i < 3; i++){
            crashed = crashed || body.position[i] < COURSE::arena_min(i) || body.position[i] > COURSE::arena_max(i) || math::abs(device.math, body.angular_velocity[i]) > 40 || math::abs(device.math, body.linear_velocity[i]) > 20;
        }
        state.crashed = crashed;
        const int target = advance_target<SPEC>(device, p.actual, state.target, before, body.position, (T)0);
        state.passed += target != state.target;
        state.target = target;
        for(int age = EnvironmentState<SPEC>::POSES - 1; age > 0; age--){
            for(int i = 0; i < 7; i++){
                state.poses[age][i] = state.poses[age - 1][i];
            }
        }
        for(int i = 0; i < 3; i++){
            state.poses[0][i] = body.position[i];
        }
        for(int i = 0; i < 4; i++){
            state.poses[0][3 + i] = body.orientation[i];
        }
    }
    template <typename DEVICE, typename SPEC>
    RL_TOOLS_FUNCTION_PLACEMENT bool frame_due(DEVICE&, racing::EnvironmentState<SPEC>& state){
        state.frame_phase += SPEC::FRAMES_PER_TICK;
        const bool due = state.frame_phase >= 1;
        state.frame_phase -= due;
        return due;
    }
    // pose at the moment the newest available frame was exposed
    template <typename DEVICE, typename SPEC, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void exposure_pose(DEVICE& device, const racing::EnvironmentState<SPEC>& state, T latency, T position[3], T orientation[4]){
        const int k = (int)latency;
        const T s = latency - k;
        for(int i = 0; i < 3; i++){
            position[i] = state.poses[k][i]*(1 - s) + state.poses[k + 1][i]*s;
        }
        T dot = 0, n = 0;
        for(int i = 3; i < 7; i++){
            dot += state.poses[k][i]*state.poses[k + 1][i];
        }
        for(int i = 0; i < 4; i++){
            orientation[i] = state.poses[k][3 + i]*(1 - s) + state.poses[k + 1][3 + i]*(dot < 0 ? -s : s);
            n += orientation[i]*orientation[i];
        }
        n = 1/math::sqrt(device.math, n);
        for(int i = 0; i < 4; i++){
            orientation[i] *= n;
        }
    }
    // detections that arrive in this tick, -1 without a frame
    template <typename DEVICE, typename SPEC, typename T, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT int sense(DEVICE& device, const racing::Environment<SPEC>& env, const racing::EnvironmentParameters<SPEC>& p, racing::EnvironmentState<SPEC>& state, racing::Detection<T>* detections, RNG& rng){
        using MODEL = typename SPEC::DETECTOR;
        const bool due = frame_due(device, state);
        const T lottery = random::uniform_real_distribution(device.random, (T)0, (T)1, rng);
        if(state.blackout > 0){
            state.blackout--;
        }
        else if(lottery < env.severity*MODEL::BLACKOUT_RATE*SPEC::DT){
            state.blackout = env.severity*MODEL::BLACKOUT_TICKS;
        }
        else if(due && lottery > env.severity*MODEL::FRAME_LOSS){
            racing::Pose<T> poses[2];
            for(int age = 0; age < 2; age++){
                T orientation[4];
                exposure_pose(device, state, p.latency + age, poses[age].position, orientation);
                racing::quaternion_to_matrix(orientation, poses[age].rotation);
            }
            return racing::simulate_detector(device, p, poses[0], poses[1], detections, env.severity, rng);
        }
        return -1;
    }
    template <typename DEVICE, typename SPEC, typename ACTION_SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT typename SPEC::T step(DEVICE& device, racing::Environment<SPEC>& env, racing::EnvironmentParameters<SPEC>& p, const racing::EnvironmentState<SPEC>& state, const Matrix<ACTION_SPEC>& action, racing::EnvironmentState<SPEC>& next, RNG& rng){
        using namespace racing;
        using T = typename SPEC::T;
        using MODEL = typename SPEC::DETECTOR;
        next = state;
        T a[4];
        for(int i = 0; i < 4; i++){
            a[i] = get(action, 0, i);
        }
        if constexpr(SPEC::TASK::HOVER){
            const T output[4] = {a[0], a[1], a[2], a[3]};
            hover_action<typename SPEC::TASK, typename SPEC::VEHICLE>(device, output, state.heading_rate, a);
        }
        simulate(device, p, next, a);
        if constexpr(SPEC::TASK::HOVER){
            using TASK = typename SPEC::TASK;
            auto& body = next.vehicle.body;
            next.airborne = next.airborne || body.position[2] > TASK::AIRBORNE;
            if(!next.airborne){ // still in contact with the floor
                next.crashed = false;
                if(body.position[2] < TASK::GROUND_HEIGHT){
                    body.position[2] = TASK::GROUND_HEIGHT;
                    for(int i = 0; i < 3; i++){
                        body.linear_velocity[i] = body.angular_velocity[i] = 0;
                    }
                    for(int i = 0; i < 4; i++){
                        body.orientation[i] = state.vehicle.body.orientation[i];
                    }
                }
            }
            else{
                stress::disturb(device, p.disturbance, next.disturbance, body, SPEC::DT, rng);
            }
        }
        else{
            stress::disturb(device, p.disturbance, next.disturbance, next.vehicle.body, SPEC::DT, rng);
        }
        if constexpr(SPEC::TASK::ESTIMATOR_IN_LOOP){
            Detection<T> detections[SPEC::COURSE::MARKS + MODEL::MAX_OUTLIERS];
            const int n_detections = sense(device, env, p, next, detections, rng);
            Mount<T> mount;
            nominal_mount<SPEC>(device, mount);
            track<SPEC>(device, next, p.surveyed, mount, detections, n_detections);
        }
        else{
            true_motion(next, next.estimate);
            next.estimated_target = next.target;
        }
        if constexpr(SPEC::TASK::HOVER){
            follow_path<SPEC>(device, next, (T)1e6);
            next.crashed = next.crashed || uncertainty(device, next.estimator) > SPEC::TASK::LOST_UNCERTAINTY;
        }
        return SPEC::DT;
    }
    template <typename DEVICE, typename SPEC, typename ACTION_SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT typename SPEC::T reward(DEVICE& device, racing::Environment<SPEC>& env, racing::EnvironmentParameters<SPEC>& p, const racing::EnvironmentState<SPEC>& state, const Matrix<ACTION_SPEC>& action, const racing::EnvironmentState<SPEC>& next, RNG& rng){
        using namespace racing;
        using T = typename SPEC::T;
        using TASK = typename SPEC::TASK;
        if constexpr(TASK::HOVER){
            const auto& body = next.vehicle.body;
            T distance = 0, speed = 0, rate = 0, change = 0, R[9];
            T world[9], turn[9];
            quaternion_to_matrix(body.orientation, world);
            euler_to_matrix(device, -next.heading, (T)0, (T)0, turn);
            compose(turn, world, R);
            for(int i = 0; i < 3; i++){
                const T e = body.position[i] - next.reference[i], v = body.linear_velocity[i] - next.reference_velocity[i], w = body.angular_velocity[i] - (i == 2 ? next.heading_rate : (T)0);
                distance += e*e;
                speed += v*v;
                rate += w*w;
            }
            for(int i = 0; i < 4; i++){
                const T difference = next.actions[0][i] - next.actions[1][i];
                const T limit = TASK::FULL_AUTHORITY ? 1/(i == 0 ? TASK::THROTTLE_AUTHORITY : TASK::RATE_AUTHORITY) : (T)1;
                const T excess = math::max(device.math, math::abs(device.math, get(action, 0, i)) - limit, (T)0);
                change += difference*difference + (T)0.1*excess*excess;
            }
            T acceleration = 0;
            for(int i = 0; i < 3; i++){
                const T a = (body.linear_velocity[i] - state.vehicle.body.linear_velocity[i])/SPEC::DT;
                acceleration += a*a;
            }
            // position error against shaking: the dial sets the price of the second. Take-off is always brisk
            const T smoothness = next.airborne ? p.smoothness : (T)0;
            const T price = next.airborne ? TASK::AGILE_SHAKING*math::exp(device.math, smoothness*math::log(device.math, TASK::CALM_SHAKING/TASK::AGILE_SHAKING)) : (T)0;
            const T shaking = acceleration + TASK::RATE_SHAKING*rate;
            const T scale = TASK::POSITION_SCALE, position_cost = math::sqrt(device.math, distance + scale*scale) - scale, heading = R[0] < 0 ? (T)1 : R[3];
            const T close = math::max(device.math, SPEC::VEHICLE::RADIUS + TASK::CLEARANCE_MARGIN - next.nearest, (T)0)/TASK::CLEARANCE_MARGIN;
            return SPEC::DT*(1 - TASK::POSITION*position_cost - TASK::CLEARANCE*close*close - price*shaking - TASK::VELOCITY*speed - TASK::HEADING*heading*heading - TASK::UNCERTAINTY*uncertainty(device, next.estimator)) - TASK::CHANGE*change - (next.crashed ? TASK::CRASH : (T)0);
        }
        T center[3], before[3], after[3];
        passage_point<typename SPEC::COURSE>(device, p.actual, state.target, (T)0, (T)0, (T)0, center);
        T rate = 0, change = 0;
        for(int i = 0; i < 3; i++){
            before[i] = state.vehicle.body.position[i] - center[i];
            after[i] = next.vehicle.body.position[i] - center[i];
            rate += next.vehicle.body.angular_velocity[i]*next.vehicle.body.angular_velocity[i];
        }
        for(int i = 0; i < 4; i++){
            const T difference = next.actions[0][i] - next.actions[1][i];
            const T excess = math::max(device.math, math::abs(device.math, get(action, 0, i)) - 1, (T)0);
            change += difference*difference + excess*excess;
        }
        const T over = math::max(device.math, norm(device, next.vehicle.body.linear_velocity) - env.speed_limit, (T)0);
        const T close = math::max(device.math, SPEC::VEHICLE::RADIUS + TASK::CLEARANCE_MARGIN - next.nearest, (T)0)/TASK::CLEARANCE_MARGIN;
        const T progress = norm(device, before) - (next.target != state.target ? (T)0 : norm(device, after));
        return TASK::PROGRESS*progress - TASK::COMMAND_CHANGE*change - SPEC::DT*(TASK::BODY_RATE*rate + TASK::OVERSPEED*over*over + TASK::CLEARANCE*close*close + env.caution*TASK::UNCERTAINTY*math::min(device.math, uncertainty(device, next.estimator), (T)1)) - (next.crashed ? env.caution*env.crash*TASK::CRASH : (T)0);
    }
    template <typename DEVICE, typename SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT bool terminated(DEVICE&, racing::Environment<SPEC>&, racing::EnvironmentParameters<SPEC>&, const racing::EnvironmentState<SPEC>& state, RNG&){
        return state.crashed;
    }
    template <typename DEVICE, typename SPEC, typename OBS_SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void observe(DEVICE& device, const racing::Environment<SPEC>&, const racing::EnvironmentParameters<SPEC>& p, const racing::EnvironmentState<SPEC>& state, const racing::Observation<SPEC>&, Matrix<OBS_SPEC>& observation, RNG&){
        using T = typename SPEC::T;
        static_assert(OBS_SPEC::COLS == racing::Observation<SPEC>::DIM);
        const auto write = [&](int i, T value){
            set(observation, 0, i, value);
        };
        if constexpr(SPEC::TASK::HOVER){
            racing::write_hover_observation<SPEC>(device, state.estimate, state.reference, state.reference_velocity, state.integral, racing::uncertainty(device, state.estimator), state.actions, p.smoothness, state.heading, state.heading_rate, write);
        }
        else{
            racing::write_observation<SPEC>(device, state.estimate, p.surveyed, state.estimated_target, racing::uncertainty(device, state.estimator), state.actions, write);
        }
    }
    template <typename DEVICE, typename SPEC, typename OBS_SPEC, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void observe(DEVICE& device, const racing::Environment<SPEC>&, const racing::EnvironmentParameters<SPEC>& p, const racing::EnvironmentState<SPEC>& state, const racing::ObservationPrivileged<SPEC>&, Matrix<OBS_SPEC>& observation, RNG&){
        using namespace racing;
        using T = typename SPEC::T;
        using VEHICLE = typename SPEC::VEHICLE;
        static_assert(OBS_SPEC::COLS == racing::ObservationPrivileged<SPEC>::DIM);
        auto write = [&](int i, T value){
            set(observation, 0, i, value);
        };
        Motion<T> truth;
        true_motion(state, truth);
        int n;
        if constexpr(SPEC::TASK::HOVER){
            n = write_hover_observation<SPEC>(device, truth, state.reference, state.reference_velocity, state.integral, uncertainty(device, state.estimator), state.actions, p.smoothness, state.heading, state.heading_rate, write);
            for(int i = 0; i < 3; i++){
                write(n++, 2*p.disturbance.bias[i]);
                write(n++, state.disturbance.gust[i]);
                write(n++, state.disturbance.twist[i]/10);
            }
            write(n++, p.vehicle.rate_p[0]/VEHICLE::rate_p(0) - 1);
            write(n++, state.airborne);
        }
        else{
            n = write_observation<SPEC>(device, truth, p.actual, state.target, uncertainty(device, state.estimator), state.actions, write);
        }
        for(int i = 0; i < 3; i++){
            write(n++, (state.estimate.position[i] - truth.position[i])*10);
        }
        for(int i = 0; i < 3; i++){
            write(n++, state.estimate.velocity[i] - truth.velocity[i]);
        }
        T R[9], E[9];
        quaternion_to_matrix(truth.orientation, R);
        quaternion_to_matrix(state.estimate.orientation, E);
        for(int i = 0; i < 3; i++){
            const int a = (i + 1) % 3, b = (i + 2) % 3;
            write(n++, 5*(R[a]*E[b] + R[3 + a]*E[3 + b] + R[6 + a]*E[6 + b]));
        }
        const auto& v = p.vehicle;
        T load = 0;
        for(int i = 0; i < 4; i++){
            load += state.vehicle.body.rpm[i]/4;
        }
        const T full = v.dynamics.rotor_thrust_coefficients[0][1] + v.dynamics.rotor_thrust_coefficients[0][2];
        write(n++, load);
        write(n++, (full/v.dynamics.mass*VEHICLE::MASS/VEHICLE::MOTOR_THRUST - 1)*4);
        write(n++, (v.charge - 1)*10);
        write(n++, (v.drag[0]/(VEHICLE::drag(0)*VEHICLE::MASS) - 1)*2);
        write(n++, v.command_delay*50);
        write(n++, (v.dynamics.rotor_time_constants_rising[0]/VEHICLE::MOTOR_LAG - 1)*3);
        write(n++, p.latency - SPEC::LATENCY_TICKS);
        write(n++, state.estimated_target != state.target);
        write(n++, state.nearest*3 < 2 ? state.nearest*3 : (T)2);
        write(n++, state.blackout/(T)SPEC::DETECTOR::BLACKOUT_TICKS);
        static_assert(ObservationPrivileged<SPEC>::DIM == Observation<SPEC>::DIM + 19 + (SPEC::TASK::HOVER ? 11 : 0));
    }
}
