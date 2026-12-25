#pragma once
#include "config.h"

// Everything that has to be measured on the real aircraft and link before the first flight (README, "Bring-up"). Values marked ASSUMED are not measured yet.
namespace airframe{
    using T = config::T;
    // Betaflight "Actual" rates, identical on roll, pitch and yaw: the CLI commands are in the README
    constexpr T RATE_CENTER = 200, RATE_MAX = 1000, RATE_EXPO = 0.54; // deg/s, deg/s, 1
    // kp_live --frames: every field drawn as a full frame, 4 bytes per pixel
    constexpr int FRAME_WIDTH = 720, FRAME_HEIGHT = 484;
    // equidistant fisheye, ASSUMED from the 120 degree specification: pixel = center + focal*angle*(1 + distortion*angle^2)
    constexpr T CENTER_X = 360, CENTER_Y = 242, FOCAL_X = 344, FOCAL_Y = 308, DISTORTION = 0;
    constexpr T VIDEO_DELAY = 0.027;   // s from the middle of the exposure to the complete field in memory, ASSUMED from the 27 ms in external/docs
    constexpr int CRSF_BAUD = 921600;  // of the USB transmitter module
    // CRSF channel numbers, AETR
    constexpr int ROLL = 0, PITCH = 1, THROTTLE = 2, YAW = 3, ARM = 4;
}
