#pragma once
#include "geometry.h"
#include <rl_tools/rl/environments/l2f/operations_generic.h>

namespace rl_tools::racing{
    // NewBeeDrone Hummingbird V4: 65 mm Cockroach frame, 0702 30000KV, 31 mm tri-blades, 19.4 g dry (measured by two reviewers) plus a 1S 300 mAh pack.
    // Thrust, drag, lag and rate-loop gains were fitted to three flights by hand and three hovers of the policy (README, bring-up step 6) with feedforward and throttle boost of Betaflight off. The video only shows the whole chain from command to picture: how it is split between delay, lag and gain is a choice among combinations that fit about equally well. The inertia comes from the similar Air65 in external/docs and does not matter while the motors are not saturated.
    template <typename T>
    struct Hummingbird{
        static constexpr T MASS = 0.0272;
        static constexpr T ARM = 0.023;
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T inertia(int i){
            constexpr T VALUES[] = {1.0e-5, 1.0e-5, 1.7e-5};
            return VALUES[i];
        }
        static constexpr T MOTOR_THRUST = 0.44;            // N per motor at full throttle and full charge without the sag; extrapolated from the range around hover
        static constexpr T THRUST_LINEAR = 0.2;            // thrust = MOTOR_THRUST*(linear*u + (1 - linear)*u^2). Sets how strongly thrust follows the throttle at hover, 35 m/s^2 per unit: with 27 in the filter the policy bounced by 5 cm at 1.8 Hz
        static constexpr T HOVER_SLOPE = 0.63;             // derivative of the thrust with respect to the mixer output at hover, as a share of MOTOR_THRUST
        static constexpr T YAW_TORQUE = 0.006;             // Nm per N
        static constexpr T MOTOR_LAG = 0.040;              // s, speeding up
        static constexpr T MOTOR_LAG_FALLING = 0.060;      // s, slowing down: with 26 ms and a delay instead, which looks the same at 1.8 Hz, the policy bounced at 4 Hz
        static constexpr T IDLE = 0.055;                   // Betaflight dshot_idle_value
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T drag(int i){
            constexpr T VALUES[] = {0.9, 0.9, 0.4};
            return VALUES[i];
        }   // 1/s, body frame, linear rotor drag
        static constexpr T SAG = 0.17;                     // relative voltage loss at full load
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T rate_p(int i){
            constexpr T VALUES[] = {240, 240, 120};
            return VALUES[i];
        }       // 1/s, of the closed Betaflight loop
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T rate_d(int i){
            constexpr T VALUES[] = {1.4, 1.4, 0.9};
            return VALUES[i];
        }
        static constexpr T RADIUS = 0.048;                 // half extent over the ducts
        static constexpr T GRAVITY = 9.81;
        static constexpr T MAX_RATE = 12;                  // rad/s at full stick deflection of the policy (690 deg/s)
        static constexpr T COMMAND_DELAY = 0.010;          // policy output to stick change in the flight controller
        static constexpr int THROTTLE_DELAY_TICKS = 0;     // of 10 ms by which the throttle acts later than the rate setpoints
        static constexpr T MAX_ACCELERATION = 4*MOTOR_THRUST/MASS;
    };
    template <typename VEHICLE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T thrust_fraction(T u){
        return VEHICLE::THRUST_LINEAR*u + (1 - VEHICLE::THRUST_LINEAR)*u*u;
    }
    // angular acceleration per unit of mixer deflection of the nominal vehicle
    template <typename VEHICLE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T mixer_authority(int axis){
        constexpr T roll_pitch = 4*VEHICLE::MOTOR_THRUST*VEHICLE::HOVER_SLOPE*VEHICLE::ARM;
        constexpr T yaw = 4*VEHICLE::MOTOR_THRUST*VEHICLE::HOVER_SLOPE*VEHICLE::YAW_TORQUE;
        return axis == 0 ? roll_pitch/VEHICLE::inertia(0) : axis == 1 ? roll_pitch/VEHICLE::inertia(1) : yaw/VEHICLE::inertia(2);
    }

    template <typename T_T, typename T_TI>
    struct VehicleParameters{
        using T = T_T;
        using TI = T_TI;
        static constexpr TI N = 4;
        rl::environments::l2f::parameters::Dynamics<T, TI, 4> dynamics;
        T rate_p[3], rate_d[3];
        T drag[3];
        T charge;
        T sag;
        T command_delay;
        T throttle_delay; // on top of command_delay
    };
    template <typename T, typename TI>
    using RigidBodyState = rl::environments::l2f::StateRotors<rl::environments::l2f::StateRotorsSpecification<T, TI, false, rl::environments::l2f::StateRandomForce<rl::environments::l2f::StateSpecification<T, TI, rl::environments::l2f::StateBase<rl::environments::l2f::StateSpecification<T, TI>>>>>>;
    template <typename T_T, typename T_TI>
    struct VehicleState{
        using T = T_T;
        using TI = T_TI;
        RigidBodyState<T, TI> body;
        T previous_rate[3];
    };

    // randomization scales every uncertain quantity; 0 yields the nominal vehicle
    template <typename VEHICLE, typename DEVICE, typename T, typename TI, typename RNG>
    RL_TOOLS_FUNCTION_PLACEMENT void sample_vehicle(DEVICE& device, VehicleParameters<T, TI>& p, T randomization, RNG& rng){
        auto spread = [&](T width){
            return 1 + randomization*random::uniform_real_distribution(device.random, -width, width, rng);
        };
        auto& d = p.dynamics;
        d = {};
        d.mass = VEHICLE::MASS*spread(0.05);
        d.gravity[2] = -VEHICLE::GRAVITY;
        const T thrust = VEHICLE::MOTOR_THRUST*spread(0.18);
        const T rising = VEHICLE::MOTOR_LAG*spread(0.3), falling = VEHICLE::MOTOR_LAG_FALLING*spread(0.3);
        const T linear = VEHICLE::THRUST_LINEAR + randomization*random::uniform_real_distribution(device.random, (T)-0.1, (T)0.15, rng);
        for(int i = 0; i < 4; i++){ // front-right, rear-right, rear-left, front-left
            const T motor = thrust*spread(0.04);
            d.rotor_positions[i][0] = (i == 0 || i == 3 ? 1 : -1)*VEHICLE::ARM;
            d.rotor_positions[i][1] = (i < 2 ? -1 : 1)*VEHICLE::ARM;
            d.rotor_thrust_directions[i][2] = 1;
            d.rotor_torque_directions[i][2] = i % 2 == 0 ? -1 : 1;
            d.rotor_thrust_coefficients[i][1] = motor*linear;
            d.rotor_thrust_coefficients[i][2] = motor*(1 - linear);
            d.rotor_torque_constants[i] = VEHICLE::YAW_TORQUE;
            d.rotor_time_constants_rising[i] = rising;
            d.rotor_time_constants_falling[i] = falling;
        }
        const T inertia = spread(0.25);
        for(int axis = 0; axis < 3; axis++){
            d.J[axis][axis] = VEHICLE::inertia(axis)*inertia;
            d.J_inv[axis][axis] = 1/d.J[axis][axis];
            p.rate_p[axis] = VEHICLE::rate_p(axis)*spread(0.25);
            p.rate_d[axis] = VEHICLE::rate_d(axis)*spread(0.25);
        }
        d.action_limit.min = 0;
        d.action_limit.max = 1;
        const T drag = spread(0.5);
        for(int axis = 0; axis < 3; axis++){
            p.drag[axis] = VEHICLE::drag(axis)*drag*d.mass;
        }
        p.charge = 1 - randomization*random::uniform_real_distribution(device.random, (T)0, (T)0.10, rng);
        p.sag = VEHICLE::SAG*spread(0.4);
        p.command_delay = VEHICLE::COMMAND_DELAY + randomization*random::uniform_real_distribution(device.random, (T)-0.005, (T)0.010, rng);
        p.throttle_delay = VEHICLE::THROTTLE_DELAY_TICKS*(T)0.01 + randomization*random::uniform_real_distribution(device.random, (T)0, (T)0.010, rng);
    }

    // collective acceleration of the nominal vehicle with settled motors for a throttle command in [0, 1]
    template <typename VEHICLE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T nominal_acceleration(DEVICE& device, T throttle){
        const T motor = VEHICLE::IDLE + (1 - VEHICLE::IDLE)*throttle;
        const T voltage = 1 - VEHICLE::SAG*motor;
        return VEHICLE::MAX_ACCELERATION*thrust_fraction<VEHICLE>(motor*voltage*math::sqrt(device.math, voltage));
    }
    // throttle command and motor speed at which a sampled vehicle hovers
    template <typename VEHICLE, typename DEVICE, typename T, typename TI>
    RL_TOOLS_FUNCTION_PLACEMENT void hover_trim(DEVICE& device, const VehicleParameters<T, TI>& p, T& throttle, T& speed){
        T low = 0, high = 1;
        for(int iteration = 0; iteration < 20; iteration++){
            throttle = (low + high)/2;
            const T motor = VEHICLE::IDLE + (1 - VEHICLE::IDLE)*throttle;
            speed = motor;
            for(int i = 0; i < 6; i++){
                const T voltage = p.charge*(1 - p.sag*speed);
                speed = motor*voltage*math::sqrt(device.math, voltage);
            }
            T thrust = 0;
            for(int i = 0; i < 4; i++){
                thrust += speed*(p.dynamics.rotor_thrust_coefficients[i][1] + speed*p.dynamics.rotor_thrust_coefficients[i][2]);
            }
            (thrust < VEHICLE::GRAVITY*p.dynamics.mass ? low : high) = throttle;
        }
    }
    // Betaflight airmode mixer: scales the axis demands to the available range, then moves the throttle to make room for them. Returns the applied share of the demands.
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T mixer(DEVICE& device, const T u[3], T& throttle, T mix[4]){
        const T demand[4] = {-u[0] - u[1] - u[2], -u[0] + u[1] + u[2], u[0] + u[1] - u[2], u[0] - u[1] + u[2]};
        T low = demand[0], high = demand[0];
        for(int i = 1; i < 4; i++){
            low = math::min(device.math, low, demand[i]);
            high = math::max(device.math, high, demand[i]);
        }
        const T scale = high - low > 1 ? 1/(high - low) : (T)1;
        throttle = math::clamp(device.math, throttle, -low*scale, 1 - high*scale);
        for(int i = 0; i < 4; i++){
            mix[i] = demand[i]*scale;
        }
        return scale;
    }
    // command = throttle [0, 1] and body-rate setpoints [rad/s]
    template <typename VEHICLE, typename DEVICE, typename T, typename TI>
    RL_TOOLS_FUNCTION_PLACEMENT void rate_loop(DEVICE& device, const VehicleParameters<T, TI>& p, const VehicleState<T, TI>& state, const T command[4], T dt, T motors[4]){
        T u[3], mix[4], throttle = command[0];
        for(int axis = 0; axis < 3; axis++){
            const T rate = state.body.angular_velocity[axis];
            const T acceleration = p.rate_p[axis]*(command[1 + axis] - rate) - p.rate_d[axis]*(rate - state.previous_rate[axis])/dt;
            u[axis] = acceleration/mixer_authority<VEHICLE, T>(axis);
        }
        mixer(device, u, throttle, mix);
        for(int i = 0; i < 4; i++){
            motors[i] = VEHICLE::IDLE + (1 - VEHICLE::IDLE)*(throttle + mix[i]);
        }
    }
    template <typename VEHICLE, typename DEVICE, typename T, typename TI>
    RL_TOOLS_FUNCTION_PLACEMENT void step_vehicle(DEVICE& device, const VehicleParameters<T, TI>& p, VehicleState<T, TI>& state, const T command[4], T dt){
        namespace l2f = rl::environments::l2f;
        using BODY = RigidBodyState<T, TI>;
        T motors[4];
        rate_loop<VEHICLE>(device, p, state, command, dt, motors);
        T load = 0;
        for(int i = 0; i < 4; i++){
            load += state.body.rpm[i]/4;
        }
        const T voltage = p.charge*(1 - p.sag*load);
        const T speed_factor = voltage*math::sqrt(device.math, voltage);
        for(int i = 0; i < 4; i++){
            motors[i] *= speed_factor;
        }
        T R[9], v_body[3];
        quaternion_to_matrix(state.body.orientation, R);
        rotate_inverse(R, state.body.linear_velocity, v_body);
        for(int axis = 0; axis < 3; axis++){
            v_body[axis] *= -p.drag[axis];
            state.previous_rate[axis] = state.body.angular_velocity[axis];
        }
        rotate(R, v_body, state.body.force);
        BODY next;
        utils::integrators::rk4<DEVICE, T, VehicleParameters<T, TI>, BODY, 4, l2f::multirotor_dynamics_dispatch<DEVICE, T, VehicleParameters<T, TI>, BODY, l2f::actuation::Rotors>>(device, p, state.body, motors, dt, next);
        T n = 0;
        for(int i = 0; i < 4; i++){
            n += next.orientation[i]*next.orientation[i];
        }
        n = 1/math::sqrt(device.math, n);
        for(int i = 0; i < 4; i++){
            next.orientation[i] *= n;
        }
        state.body = next;
    }
}
