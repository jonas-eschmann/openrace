#pragma once
#include "airframe.h"
#include <cmath>
#include <cstdint>

// Commands [throttle 0..1, body rates rad/s in forward-left-up axes] <-> sticks <-> CRSF frames
namespace radio{
    using T = config::T;
    constexpr int CHANNELS = 16, FRAME_SIZE = 26;
    constexpr int CRSF_MIN = 172, CRSF_MID = 992, CRSF_MAX = 1811;
    // Betaflight sees 881 us + 0.6248 us per count. A stick is fully deflected 500 us from the centre, throttle runs from min_check = 1050 us to 2000 us
    constexpr T CRSF_DEFLECTION = 500/0.6248, CRSF_IDLE = (1050 - 881)/0.6248, CRSF_FULL = (2000 - 881)/0.6248;

    inline T stick_to_rate(T stick){
        using namespace airframe;
        const T s = std::abs(stick);
        const T curve = s*(RATE_EXPO*std::pow(s, (T)5) + (1 - RATE_EXPO)*s);
        return std::copysign(RATE_CENTER*s + (RATE_MAX - RATE_CENTER)*curve, stick)*(T)M_PI/180;
    }
    inline T rate_to_stick(T rate){
        T low = 0, high = 1;
        for(int i = 0; i < 24; i++){
            const T middle = (low + high)/2;
            (stick_to_rate(middle) < std::abs(rate) ? low : high) = middle;
        }
        return std::copysign((low + high)/2, rate);
    }
    inline int stick_to_channel(T stick){
        return std::lround(CRSF_MID + std::fmin(std::fmax(stick, (T)-1), (T)1)*CRSF_DEFLECTION);
    }
    // Betaflight: roll right, pitch forward and yaw right are positive
    inline void command_to_channels(const T command[4], bool armed, int channels[CHANNELS]){
        for(int i = 0; i < CHANNELS; i++){
            channels[i] = CRSF_MIN;
        }
        channels[airframe::ROLL] = stick_to_channel(rate_to_stick(command[1]));
        channels[airframe::PITCH] = stick_to_channel(rate_to_stick(command[2]));
        channels[airframe::YAW] = stick_to_channel(-rate_to_stick(command[3]));
        channels[airframe::THROTTLE] = command[0] > 0 ? std::lround(CRSF_IDLE + std::fmin(command[0], (T)1)*(CRSF_FULL - CRSF_IDLE)) : CRSF_MIN; // it only arms below min_check
        channels[airframe::ARM] = armed ? CRSF_MAX : CRSF_MIN;
    }
    inline void channels_to_command(const int channels[CHANNELS], T command[4]){
        const auto stick = [&](int channel){
            return (channels[channel] - CRSF_MID)/CRSF_DEFLECTION;
        };
        command[0] = std::fmax((channels[airframe::THROTTLE] - CRSF_IDLE)/(CRSF_FULL - CRSF_IDLE), (T)0);
        command[1] = stick_to_rate(stick(airframe::ROLL));
        command[2] = stick_to_rate(stick(airframe::PITCH));
        command[3] = -stick_to_rate(stick(airframe::YAW));
    }
    inline uint8_t crc8(const uint8_t* data, int n){ // DVB-S2 polynomial 0xD5
        uint8_t crc = 0;
        for(int i = 0; i < n; i++){
            crc ^= data[i];
            for(int bit = 0; bit < 8; bit++){
                crc = crc & 0x80 ? (crc << 1) ^ 0xD5 : crc << 1;
            }
        }
        return crc;
    }
    inline void encode(const int channels[CHANNELS], uint8_t frame[FRAME_SIZE]){
        frame[0] = 0xEE; // address of a transmitter module
        frame[1] = FRAME_SIZE - 2;
        frame[2] = 0x16; // RC channels, 11 bits each, least significant bit first
        uint32_t bits = 0;
        int n_bits = 0, n = 3;
        for(int i = 0; i < CHANNELS; i++){
            bits |= (uint32_t)channels[i] << n_bits;
            n_bits += 11;
            while(n_bits >= 8){
                frame[n++] = bits & 0xFF;
                bits >>= 8;
                n_bits -= 8;
            }
        }
        frame[n] = crc8(frame + 2, FRAME_SIZE - 3);
    }
    inline bool decode(const uint8_t frame[FRAME_SIZE], int channels[CHANNELS]){
        if(frame[1] != FRAME_SIZE - 2 || frame[2] != 0x16 || frame[FRAME_SIZE - 1] != crc8(frame + 2, FRAME_SIZE - 3)){
            return false;
        }
        for(int i = 0; i < CHANNELS; i++){
            channels[i] = 0;
            for(int bit = 0; bit < 11; bit++){
                const int position = i*11 + bit;
                channels[i] |= ((frame[3 + position/8] >> (position % 8)) & 1) << bit;
            }
        }
        return true;
    }
}
