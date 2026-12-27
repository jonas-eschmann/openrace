#pragma once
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

// The right shoulder button of a game controller. A controller that is unplugged or cannot be read counts as released.
struct Deadman{
    static constexpr int BUTTON = BTN_TR;
    int device = -1;
    static bool has(const unsigned char* keys, int key){
        return keys[key/8] >> (key % 8) & 1;
    }
    explicit Deadman(const std::string& path){ // "auto": the only connected controller
        if(path != "auto"){
            device = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        }
        else{
            for(const auto& entry: std::filesystem::directory_iterator("/dev/input")){
                const int candidate = entry.path().filename().string().rfind("event", 0) == 0 ? ::open(entry.path().c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC) : -1;
                unsigned char keys[KEY_CNT/8 + 1] = {};
                if(candidate >= 0 && ioctl(candidate, EVIOCGBIT(EV_KEY, sizeof(keys)), keys) >= 0 && has(keys, BUTTON) && has(keys, BTN_GAMEPAD)){
                    if(device >= 0){
                        throw std::runtime_error("more than one game controller: name one, for example --deadman " + entry.path().string());
                    }
                    device = candidate;
                }
                else if(candidate >= 0){
                    ::close(candidate);
                }
            }
        }
        unsigned char keys[KEY_CNT/8 + 1] = {};
        if(device < 0 || ioctl(device, EVIOCGKEY(sizeof(keys)), keys) < 0){
            throw std::runtime_error("no readable game controller (" + path + ")");
        }
    }
    Deadman(const Deadman&) = delete;
    ~Deadman(){
        ::close(device);
    }
    bool held() const{ // asks for the present state, so no missed event can leave the button pressed
        unsigned char keys[KEY_CNT/8 + 1] = {};
        return ioctl(device, EVIOCGKEY(sizeof(keys)), keys) >= 0 && has(keys, BUTTON);
    }
};
#endif
