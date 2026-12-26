#pragma once
#include "geometry.h"
#include <rl_tools/rl/environments/l2f/operations_generic.h>

namespace rl_tools::racing{
    // NewBeeDrone Hummingbird V4: 65 mm Cockroach frame, 0702 30000KV, 31 mm tri-blades, 19.4 g dry (measured by two reviewers) plus a 1S 300 mAh pack.
    // What is known without flying; what is fitted to flights and how uncertain it is stands in src/presets.h. The inertia comes from the similar Air65 in external/docs and does not matter while the motors are not saturated.
    template <typename T>
    struct Hummingbird{
        static constexpr T MASS = 0.0272;
        static constexpr T ARM = 0.023;
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T inertia(int i){
            constexpr T VALUES[] = {1.0e-5, 1.0e-5, 1.7e-5};
            return VALUES[i];
        }
        static constexpr T YAW_TORQUE = 0.006;             // Nm per N
        static constexpr T IDLE = 0.055;                   // Betaflight dshot_idle_value
        static constexpr T RADIUS = 0.048;                 // half extent over the ducts
        static constexpr T GRAVITY = 9.81;
        static constexpr T MAX_RATE = 12;                  // rad/s at full stick deflection of the policy (690 deg/s)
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
        T drag_power; // see rotor_drag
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
        const T thrust = VEHICLE::MOTOR_THRUST*spread(VEHICLE::THRUST_SPREAD);
        const T rising = VEHICLE::MOTOR_LAG*spread(VEHICLE::LAG_SPREAD), falling = VEHICLE::MOTOR_LAG_FALLING*spread(VEHICLE::LAG_SPREAD);
        const T linear = VEHICLE::THRUST_LINEAR + randomization*random::uniform_real_distribution(device.random, -VEHICLE::LINEAR_LESS, VEHICLE::LINEAR_MORE, rng);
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
            p.rate_p[axis] = VEHICLE::rate_p(axis)*spread(VEHICLE::RATE_SPREAD);
            p.rate_d[axis] = VEHICLE::rate_d(axis)*spread(VEHICLE::RATE_SPREAD);
        }
        d.action_limit.min = 0;
        d.action_limit.max = 1;
        const T drag = spread(VEHICLE::DRAG_SPREAD);
        for(int axis = 0; axis < 3; axis++){
            p.drag[axis] = VEHICLE::drag(axis)*drag*d.mass;
        }
        p.drag_power = VEHICLE::DRAG_POWER;
        p.charge = 1 - randomization*random::uniform_real_distribution(device.random, (T)0, VEHICLE::CHARGE_LESS, rng);
        p.sag = VEHICLE::SAG*spread(VEHICLE::SAG_SPREAD);
        p.command_delay = VEHICLE::COMMAND_DELAY + randomization*random::uniform_real_distribution(device.random, -VEHICLE::DELAY_LESS, VEHICLE::DELAY_MORE, rng);
        p.throttle_delay = VEHICLE::THROTTLE_DELAY_TICKS*(T)0.01 + randomization*random::uniform_real_distribution(device.random, (T)0, (T)0.010, rng);
    }

    // The ducts and propellers brake the air that they take in, so drag grows with the motor speed. Factor on the drag at hover for a thrust acceleration; power 0: the same at any thrust, 1: proportional to the motor speed
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T rotor_drag(DEVICE& device, T power, T thrust_acceleration){
        constexpr T HOVER = 9.81;
        return 1 + power*(math::sqrt(device.math, math::max(device.math, thrust_acceleration, (T)0)/HOVER) - 1);
    }
    // collective acceleration of the nominal vehicle with settled motors for a throttle command in [0, 1]
    template <typename VEHICLE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T nominal_acceleration(DEVICE& device, T throttle){
        const T motor = VEHICLE::IDLE + (1 - VEHICLE::IDLE)*throttle;
        const T voltage = 1 - VEHICLE::SAG*motor;
        constexpr T MAX_ACCELERATION = 4*VEHICLE::MOTOR_THRUST/VEHICLE::MASS;
        return MAX_ACCELERATION*thrust_fraction<VEHICLE>(motor*voltage*math::sqrt(device.math, voltage));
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
        T R[9], v_body[3], drag = 1;
        if(p.drag_power != 0){
            T thrust = 0;
            for(int i = 0; i < 4; i++){
                thrust += state.body.rpm[i]*(p.dynamics.rotor_thrust_coefficients[i][1] + state.body.rpm[i]*p.dynamics.rotor_thrust_coefficients[i][2]);
            }
            drag = rotor_drag(device, p.drag_power, thrust/p.dynamics.mass);
        }
        quaternion_to_matrix(state.body.orientation, R);
        rotate_inverse(R, state.body.linear_velocity, v_body);
        for(int axis = 0; axis < 3; axis++){
            v_body[axis] *= -p.drag[axis]*drag;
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
