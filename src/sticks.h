#pragma once
#include "radio.h"
#include <algorithm>
#ifdef __APPLE__
#include "mac_controls.h"
#else
#include <fcntl.h>
#include <filesystem>
#include <linux/input.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

// An EdgeTX radio in USB joystick mode: its channels 1 to 8 arrive as axes 0 to 7, in the same order as on the radio link (airframe.h). A radio that is unplugged counts as disarmed.
struct Sticks{
    // Feel of the sticks: the default "Actual" rates of Betaflight and its throttle limit. The rates set on the aircraft (airframe.h) are for the policies and nearly 3 times as sensitive around the centre.
    static constexpr float RATE_CENTER = 70, RATE_MAX = 670, THROTTLE_LIMIT = 0.6; // deg/s, deg/s, 1
#ifdef __APPLE__
    MacRadio radio;
    int arm_axis;
    explicit Sticks(const std::string& path, int arm_axis): radio(path), arm_axis(arm_axis){
#else
    int device = -1, arm_axis;
    explicit Sticks(const std::string& path, int arm_axis): arm_axis(arm_axis){ // "auto": the only connected radio
        if(path != "auto"){
            device = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        }
        else{
            for(const auto& entry: std::filesystem::directory_iterator("/dev/input")){
                const int candidate = entry.path().filename().string().rfind("event", 0) == 0 ? ::open(entry.path().c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC) : -1;
                char name[256] = {};
                if(candidate >= 0 && ioctl(candidate, EVIOCGNAME(sizeof(name) - 1), name) >= 0 && (std::string(name).find("OpenTX") != std::string::npos || std::string(name).find("EdgeTX") != std::string::npos)){
                    if(device >= 0){
                        throw std::runtime_error("more than one radio: name one, for example --manual " + entry.path().string());
                    }
                    device = candidate;
                }
                else if(candidate >= 0){
                    ::close(candidate);
                }
            }
        }
#endif
        float command[4];
        bool armed;
        if(!read(command, armed)){
            throw std::runtime_error("no readable radio in USB joystick mode (" + path + ")");
        }
    }
    Sticks(const Sticks&) = delete;
#ifdef __APPLE__
    bool axis(int number, float& value) const{
        return radio.axis(number, value);
    }
#else
    ~Sticks(){
        ::close(device);
    }
    bool axis(int number, float& value) const{ // -1 to 1
        input_absinfo info = {};
        if(device < 0 || ioctl(device, EVIOCGABS(number), &info) < 0 || info.maximum <= info.minimum){
            return false;
        }
        value = 2*(float)(info.value - info.minimum)/(info.maximum - info.minimum) - 1;
        return true;
    }
#endif
    // the present state, as throttle and body rates like the commands of the policies
    bool read(float command[4], bool& armed) const{
        float roll, pitch, throttle, yaw, arm;
        command[0] = command[1] = command[2] = command[3] = 0;
        armed = false;
        if(!axis(airframe::ROLL, roll) || !axis(airframe::PITCH, pitch) || !axis(airframe::THROTTLE, throttle) || !axis(airframe::YAW, yaw) || !axis(arm_axis, arm)){
            return false;
        }
        const auto rate = [](float stick){
            const float rate = stick*(RATE_CENTER + (RATE_MAX - RATE_CENTER)*std::abs(stick))*(float)M_PI/180;
            return std::abs(stick) < 0.01f ? 0 : std::clamp(rate, -config::VEHICLE::MAX_RATE, config::VEHICLE::MAX_RATE); // the filter knows no faster commands
        };
        throttle = (throttle + 1)/2;
        command[0] = throttle < 0.02f ? 0 : THROTTLE_LIMIT*throttle;
        command[1] = rate(roll);
        command[2] = rate(pitch);
        command[3] = -rate(yaw);
        armed = arm > 0.5f; // a switch in the middle position does not arm
        return true;
    }
};

// Small, quick inputs on top of the sticks, one axis at a time, to measure how the aircraft answers. Every push is taken back in the pattern + - - +, which leaves attitude, velocity and height about where they were.
struct TestInputs{
    static constexpr int PAUSE = 20, LENGTHS[] = {3, 5, 8, 4, 6}, AXES[] = {1, 2, 0, 1, 2, 3}; // ticks; roll, pitch, throttle, roll, pitch, yaw
    static constexpr float SIZES[] = {2.5, 1.5}, THROTTLE = 0.03, YAW = 1.5; // rad/s; share of the throttle per rad/s; yaw is slower and gets more
    int tick = 0, block = 0;
    void add(float command[4]){
        const int length = LENGTHS[block % 5], quarter = tick/length, axis = AXES[block % 6];
        if(quarter < 4){
            const float size = SIZES[block/6 % 2]*(block/12 % 2 ? -1 : 1)*(quarter == 0 || quarter == 3 ? 1 : -1);
            command[axis] += size*(axis == 0 ? THROTTLE : axis == 3 ? YAW : 1);
            command[axis] = axis == 0 ? std::clamp(command[0], 0.f, 1.f) : std::clamp(command[axis], -config::VEHICLE::MAX_RATE, config::VEHICLE::MAX_RATE);
        }
        if(++tick >= 4*length + PAUSE){
            tick = 0;
            block++;
        }
    }
};
