#include <rl_tools/operations/cpu.h>
#include "../src/config.h"
#include <cmath>
#include <cstdio>
#include <vector>

namespace rlt = rl_tools;
using DEVICE = rlt::devices::DefaultCPU;
using namespace config;
namespace r = rl_tools::racing;
int failures = 0;
void check(bool ok, const char* name, double value){
    std::printf("%s %s: %g\n", ok ? "ok  " : "FAIL", name, value);
    failures += !ok;
}

int main(){
    using namespace rl_tools;
    DEVICE device;
    devices::generic::random::PortableState rng; // same trial stream on libc++ and libstdc++
    init(device);
    init(device, rng, 3);
    ENVIRONMENT environment;
    environment.severity = 1;

    r::Layout<T, COURSE::GATES> layout;
    r::nominal_layout<COURSE>(device, layout);
    { // every passage is approached from its negative side when leaving the previous one, so the lap can be flown
        T smallest = -10;
        for(int k = 0; k < COURSE::PASSAGES; k++){
            T from[3], local[3];
            r::passage_point<COURSE>(device, layout, k, (T)0, (T)0, (T)0, from);
            r::passage_local<COURSE>(device, layout, (k + 1) % COURSE::PASSAGES, from, local);
            smallest = std::fmax(smallest, local[0]);
        }
        check(smallest < -0.15, "largest start offset of the next passage", smallest);
        T center[3];
        r::passage_point<COURSE>(device, layout, 0, (T)0, (T)0, (T)0, center);
        check(std::fabs(r::clearance<COURSE>(device, layout, center) - COURSE::OPENING_HALF) < 0.03, "clearance at the gate centre", r::clearance<COURSE>(device, layout, center));
    }
    { // steady state and signs of the closed rate loop
        r::VehicleParameters<T, TI> p;
        r::sample_vehicle<VEHICLE>(device, p, (T)0, rng);
        for(int axis = 0; axis < 3; axis++){
            r::VehicleState<T, TI> s{};
            s.body.orientation[0] = 1;
            for(int i = 0; i < 4; i++){ s.body.rpm[i] = 0.3; }
            T command[4] = {0.3, 0, 0, 0};
            command[1 + axis] = 3;
            for(int i = 0; i < 100; i++){
                r::step_vehicle<VEHICLE>(device, p, s, command, (T)0.002);
            }
            check(std::fabs(s.body.angular_velocity[axis] - 3) < 0.35, "rate tracking after 0.2 s", s.body.angular_velocity[axis]);
        }
        T low = 0, high = 1;
        for(int k = 0; k < 20; k++){ // hover throttle
            const T throttle = (low + high)/2;
            r::VehicleState<T, TI> s{};
            s.body.orientation[0] = 1;
            const T command[4] = {throttle, 0, 0, 0};
            for(int i = 0; i < 500; i++){ r::step_vehicle<VEHICLE>(device, p, s, command, (T)0.002); }
            const T v0 = s.body.linear_velocity[2];
            for(int i = 0; i < 5; i++){ r::step_vehicle<VEHICLE>(device, p, s, command, (T)0.002); }
            (s.body.linear_velocity[2] - v0 > 0 || v0 > 0 ? high : low) = throttle;
        }
        check(low > 0.15 && low < 0.35, "hover throttle", low);
    }
    { // estimator motion model against the simulator over one second of random sticks
        double worst = 0, worst_angle = 0;
        for(int trial = 0; trial < 50; trial++){
            r::VehicleParameters<T, TI> p;
            r::sample_vehicle<VEHICLE>(device, p, (T)0, rng);
            r::VehicleState<T, TI> s{};
            s.body.orientation[0] = 1;
            for(int i = 0; i < 4; i++){ s.body.rpm[i] = 0.33; }
            r::Motion<T> m{};
            m.orientation[0] = 1;
            m.thrust_scale = 1;
            m.acceleration = 9.81;
            T command[4] = {0.22, 0, 0, 0};
            for(int tick = 0; tick < 50; tick++){
                if(tick % 10 == 0){
                    command[0] = random::uniform_real_distribution(device.random, (T)0.15, (T)0.5, rng);
                    for(int i = 1; i < 4; i++){ command[i] = random::uniform_real_distribution(device.random, (T)-2, (T)2, rng); } // as in a hover. At 4 rad/s the error is well above 0.3 m: turns that violent add lift through the curved thrust characteristic and the slowly falling motors, which the filter does not know
                }
                for(int i = 0; i < 5; i++){ r::step_vehicle<VEHICLE>(device, p, s, command, (T)0.002); }
                r::propagate_mean<VEHICLE>(device, m, command, (T)0.01);
            }
            T e[3], dot = 0;
            for(int i = 0; i < 3; i++){ e[i] = m.position[i] - s.body.position[i]; }
            for(int i = 0; i < 4; i++){ dot += m.orientation[i]*s.body.orientation[i]; }
            worst = std::fmax(worst, r::norm(device, e));
            worst_angle = std::fmax(worst_angle, 2*std::acos(std::fmin(1.f, std::fabs(dot))));
        }
        check(worst < 0.22, "largest dead-reckoning error after 0.5 s [m]", worst);
        check(worst_angle < 0.12, "largest dead-reckoning error after 0.5 s [rad]", worst_angle);
    }
    { // consistency of the full filter around the start pose with a hover feedback on the truth
        double nees = 0, error = 0, orientation_error = 0;
        int n = 0, used = 0, frames = 0;
        int diverged = 0;
        for(int trial = 0; trial < 200; trial++){
            T last_error[3] = {0, 0, 0};
            ENVIRONMENT::Parameters p;
            ENVIRONMENT::State s, next;
            sample_initial_parameters(device, environment, p, rng);
            const T position[3] = {-0.95, 0, 0.35}, velocity[3] = {0, 0, 0};
            start_from(device, environment, p, s, position, velocity, (T)0, (T)0, (T)0, 0, (T)1, rng);
            for(int tick = 0; tick < 200 && !s.crashed; tick++){
                const auto& b = s.vehicle.body;
                T R[9];
                r::quaternion_to_matrix(b.orientation, R);
                Matrix<matrix::Specification<T, TI, 1, 4, false>> action;
                const T wobble = 0.12*std::sin(tick*0.05);
                const T pitch_target = 0.5*(position[0] - b.position[0]) - 0.3*b.linear_velocity[0] + wobble, roll_target = -0.5*(position[1] - b.position[1]) + 0.3*b.linear_velocity[1];
                set(action, 0, 0, (0.23 + 1.0*(position[2] - b.position[2]) - 0.3*b.linear_velocity[2] - 0.3)/0.7);
                set(action, 0, 1, 6*(roll_target - R[7])/VEHICLE::MAX_RATE);
                set(action, 0, 2, 6*(pitch_target + R[6])/VEHICLE::MAX_RATE);
                set(action, 0, 3, -3*R[3]/VEHICLE::MAX_RATE);
                step(device, environment, p, s, action, next, rng);
                s = next;
                if(std::getenv("TRACE") && trial == std::atoi(std::getenv("TRACE"))){
                    const T* q = s.poses[4];
                    std::printf("%d truth %.3f %.3f %.3f est %.3f %.3f %.3f std %.3f used %d v %.2f %.2f %.2f est %.2f %.2f %.2f scale %.2f\n", tick, q[0], q[1], q[2], s.estimator.mean.position[0], s.estimator.mean.position[1], s.estimator.mean.position[2], r::uncertainty(device, s.estimator), s.marks_used, b.linear_velocity[0], b.linear_velocity[1], b.linear_velocity[2], s.estimate.velocity[0], s.estimate.velocity[1], s.estimate.velocity[2], s.estimator.mean.thrust_scale);
                }
                if(tick > 50){
                    // compare at filter time
                    const T* pose = s.poses[ENVIRONMENT_SPEC::LATENCY_TICKS];
                    double e2 = 0;
                    for(int i = 0; i < 3; i++){
                        const double e = s.estimator.mean.position[i] - pose[i];
                        e2 += e*e;
                        nees += e*e/s.estimator.covariance[r::packed(i, i)]/3;
                    }
                    T dot = 0;
                    for(int i = 0; i < 4; i++){ dot += s.estimator.mean.orientation[i]*pose[3 + i]; }
                    const double angle = 2*std::acos(std::fmin(1.f, std::fabs(dot)));
                    orientation_error += angle*angle;
                    error += e2;
                    used += s.marks_used;
                    frames += s.marks_used > 0;
                    n++;
                    for(int i = 0; i < 3; i++){ last_error[i] = s.estimator.mean.position[i] - pose[i]; }
                }
            }
            if(r::norm(device, last_error) > 0.15){
                std::printf("trial %d ends with an error of %.2f m\n", trial, r::norm(device, last_error));
                diverged++;
            }
        }
        check(diverged < 4, "diverged trials of 200", diverged);
        check(n > 25000, "ticks flown", n);
        check(std::sqrt(error/n) < 0.04, "position rmse at frame time [m]", std::sqrt(error/n));
        check(std::sqrt(orientation_error/n) < 0.04, "orientation rmse at frame time [rad]", std::sqrt(orientation_error/n));
        check(nees/n > 0.2 && nees/n < 6, "normalized squared position error (survey and calibration bias included)", nees/n);
        check(used/(double)frames > 5, "marks per used frame", used/(double)frames);
    }
    { // Jacobians: without noise the filter must remove a small known offset
        T worst = 0;
        for(int axis = 0; axis < 6; axis++){
            r::Estimator<T> e{};
            e.mean.position[0] = -0.95; e.mean.position[2] = 0.35;
            e.mean.orientation[0] = 1;
            e.mean.thrust_scale = 1;
            r::reset_covariance(e);
            r::Mount<T> mount;
            nominal_mount<ENVIRONMENT_SPEC>(device, mount);
            ENVIRONMENT::Parameters p;
            r::nominal_layout<COURSE>(device, p.actual);
            p.mount = mount;
            p.focal_scale = 1;
            r::Detection<T> detections[64];
            T angle[3] = {0, 0, 0}, q[4] = {1, 0, 0, 0}, position[3] = {-0.95, 0, 0.35};
            (axis < 3 ? position[axis] : angle[axis - 3]) += 0.03;
            r::integrate_rotation(device, q, angle);
            T R[9], eye[3], offset[3];
            r::quaternion_to_matrix(q, R);
            r::rotate(R, mount.offset, offset);
            for(int repeat = 0; repeat < 6; repeat++){
                int n = 0;
                for(int i = 0; i < 3; i++){ eye[i] = position[i] + offset[i]; }
                for(int mark_i = 0; mark_i < COURSE::MARKS; mark_i++){
                    T mark[3], body[3], optical[3];
                    r::mark_position<COURSE>(device, layout, mark_i, mark);
                    const T ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
                    r::rotate_inverse(R, ray, body);
                    r::rotate(mount.axes, body, optical);
                    if(r::project<CAMERA>(optical, detections[n].pixel) && r::mark_visible<CAMERA, COURSE>(device, layout, eye, mark_i, mark)){
                        detections[n].std = 0;
                        detections[n++].mark_class = r::mark_class(mark_i);
                    }
                }
                r::update<CAMERA, COURSE>(device, e, layout, mount, detections, n);
            }
            T residual[3];
            for(int i = 0; i < 3; i++){ residual[i] = e.mean.position[i] - position[i]; }
            worst = std::fmax(worst, r::norm(device, residual));
        }
        check(worst < 0.006, "residual after noiseless updates [m]", worst);
    }
    return failures;
}
