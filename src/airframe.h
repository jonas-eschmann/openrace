#pragma once
#include "config.h"

// Everything that has to be measured on the real aircraft and link before the first flight (README, "Bring-up"). Values marked ASSUMED are not measured yet.
namespace airframe{
    using T = config::T;
    // Betaflight "Actual" rates, identical on roll, pitch and yaw: the CLI commands are in the README
    constexpr T RATE_CENTER = 200, RATE_MAX = 1000, RATE_EXPO = 0.54; // deg/s, deg/s, 1
    // kp_live --frames: every field drawn as a full frame, 4 bytes per pixel
    constexpr int FRAME_WIDTH = 720, FRAME_HEIGHT = 484;
    // fisheye, measured with survey/calibrate_lens.py (0.3 pixels rms, 120 x 96 degrees): pixel = center + focal*angle*(1 + distortion*angle^2 + distortion_2*angle^4)
    constexpr T CENTER_X = 350.4, CENTER_Y = 252.9, FOCAL_X = 236.6, FOCAL_Y = 212.9, DISTORTION = 0.689, DISTORTION_2 = -0.255;
    constexpr T VIDEO_DELAY = 0.020;   // s from the middle of the exposure to the complete field in memory; only its sum with VEHICLE::COMMAND_DELAY is measured (10 to 40 ms fit the flights by hand)
    constexpr int CRSF_BAUD = 921600;  // of the USB transmitter module
    // CRSF channel numbers, AETR
    constexpr int ROLL = 0, PITCH = 1, THROTTLE = 2, YAW = 3, ARM = 4;
}
