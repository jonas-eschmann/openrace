#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn/layers/dense/operations_generic.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include "../src/checkpoint.h"
#include "../src/pilot.h"
#include "../src/radio.h"
#include "ground.h"
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>

// Whole flights of the ground-station code against the simulated aircraft, coupled through encoded radio frames
using namespace config;
namespace r = rl_tools::racing;
int failures = 0;
void check(bool ok, const char* name, double value){
    std::printf("%s %s: %g\n", ok ? "ok  " : "FAIL", name, value);
    failures += !ok;
}
int main(int argc, char** argv){
    using namespace rl_tools;
    devices::DefaultCPU device;
    devices::DefaultCPU::SPEC::RANDOM::ENGINE<> rng;
    init(device);
    init(device, rng, 5);
    double worst = 0;
    for(T rate = -12; rate <= 12; rate += 0.37){
        const T command[4] = {(T)0.4, rate, -rate, rate/2};
        int channels[radio::CHANNELS], received[radio::CHANNELS];
        uint8_t frame[radio::FRAME_SIZE];
        radio::command_to_channels(command, true, channels);
        radio::encode(channels, frame);
        check(radio::decode(frame, received), "frame decodes", rate);
        T back[4];
        radio::channels_to_command(received, back);
        for(int i = 0; i < 4; i++){
            worst = std::max(worst, (double)std::abs(back[i] - command[i]));
        }
    }
    check(worst < 0.04, "largest command error after the radio round trip [rad/s]", worst);
    const uint8_t numbers[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check(radio::crc8(numbers, 9) == 0xBC, "CRC-8/DVB-S2 check value", radio::crc8(numbers, 9));
    if(argc < 2){
        return failures;
    }
    preset::follow(argv, argv[1]);
    const int flights = argc > 2 ? std::atoi(argv[2]) : 40, laps = 5;
    pilot::Pilot p;
    malloc(device, p);
    load_actor(device, p.policy, argv[1]);
    load_actor<HOVER_ENVIRONMENT::Observation>(device, p.hover_policy, (std::filesystem::path(argv[1]).parent_path()/"hover.tar").string());
    p.learned_hover = true;
    const auto stop = std::filesystem::path(argv[1]).parent_path()/"stop.tar";
    p.learned_stop = std::filesystem::exists(stop);
    if(p.learned_stop){
        load_actor<HOVER_ENVIRONMENT::Observation>(device, p.stop_policy, stop.string());
    }
    AIRCRAFT environment;
    environment.hover_start = 1;
    environment.severity = 1;
    int landed = 0;
    double hover_error = 0, touchdown_speed = 0, race_seconds = 0;
    std::map<std::string, int> ends;
    for(int flight = 0; flight < flights; flight++){
        AIRCRAFT::Parameters parameters;
        AIRCRAFT::State s;
        sample_initial_parameters(device, environment, parameters, rng);
        sample_initial_state(device, environment, parameters, s, rng);
        auto& body = s.vehicle.body;
        ground::Stand stand;
        ground::place(device, stand, s, COURSE::start(0) + (T)0.04*(flight % 3 - 1), (T)0.02*(flight % 5 - 2), (T)0.06*(flight % 4 - (T)1.5));
        init(device, p, parameters.surveyed, laps);
        T command[4] = {0, 0, 0, 0};
        bool over = false;
        std::string end = "timeout";
        int race_start = 0;
        for(int tick = 0; tick < 6000 && !over; tick++){
            int channels[radio::CHANNELS], received[radio::CHANNELS];
            uint8_t frame[radio::FRAME_SIZE];
            radio::command_to_channels(command, true, channels);
            radio::encode(channels, frame);
            radio::decode(frame, received);
            T arrived[4];
            radio::channels_to_command(received, arrived);
            ground::step(device, parameters, stand, s, arrived);
            const auto phase = p.phase;
            r::Detection<T> detections[COURSE::MARKS + DETECTOR::MAX_OUTLIERS];
            const int n = sense(device, environment, parameters, s, detections, rng);
            const bool armed = step(device, p, detections, n, true, command, rng);
            if(p.phase == pilot::Phase::RACE && phase != pilot::Phase::RACE){
                race_start = tick;
                T e = 0;
                for(int i = 0; i < 3; i++){
                    e += (body.position[i] - COURSE::start(i))*(body.position[i] - COURSE::start(i));
                }
                hover_error += std::sqrt(e)/flights;
            }
            if(p.phase == pilot::Phase::RETURN && phase == pilot::Phase::RACE){
                race_seconds += (tick - race_start)*ENVIRONMENT_SPEC::DT;
            }
            if(ground::touched(stand, s, phase)){
                end = std::string("crash in ") + pilot::NAMES[(int)phase];
                std::printf("     flight %d %s after %d ticks at %.2f %.2f %.2f, velocity %.2f %.2f %.2f, estimate %.2f %.2f %.2f\n", flight, end.c_str(), p.ticks, body.position[0], body.position[1], body.position[2], body.linear_velocity[0], body.linear_velocity[1], body.linear_velocity[2], p.tracker.estimate.position[0], p.tracker.estimate.position[1], p.tracker.estimate.position[2]);
                over = true;
            }
            else if(stand.airborne && !armed){
                over = true;
                if(phase == pilot::Phase::LAND){
                    landed++;
                    touchdown_speed = std::max(touchdown_speed, (double)r::norm(device, body.linear_velocity));
                    end = "landed";
                }
                else{
                    end = std::string("cut in ") + pilot::NAMES[(int)phase];
                }
            }
        }
        if(end == "timeout"){
            end += std::string(" in ") + pilot::NAMES[(int)p.phase];
        }
        ends[end]++;
    }
    for(const auto& [name, count]: ends){
        std::printf("     %d flights: %s\n", count, name.c_str());
    }
    check(landed >= 0.85*flights, "complete flights (take-off, 5 laps, landing)", landed);
    check(hover_error < 0.10, "mean distance from the hover point at the race start [m]", hover_error);
    check(touchdown_speed < 0.8, "largest speed at motor cut-off [m/s]", touchdown_speed);
    std::printf("     mean time for 5 laps from hover: %.1f s\n", race_seconds/std::max(1, landed));
    return failures;
}
