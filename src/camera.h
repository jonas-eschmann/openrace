#pragma once
#include "course.h"

namespace rl_tools::racing{
    // Ideal pinhole image every frame is resampled into before the detector sees it, chosen to fit inside the 120 degree lens of the BeeEye.
    // Pixel coordinates are continuous with the origin at the top-left image corner.
    template <typename T>
    struct Camera{
        static constexpr int WIDTH = 320, HEIGHT = 240;
        static constexpr T FOCAL = 130;                       // 101.8 x 85.4 degrees
        static constexpr T TILT = 27;                         // degrees up; mean of 25.4 and 28.5 measured on carpet from the door and the desk side, the networks in final/1 were trained with 25
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T offset(int i){
            constexpr T VALUES[] = {0.022, 0, 0.012};
            return VALUES[i];
        }     // lens in the body frame
        static constexpr T NEAR = 0.10, FAR = 2.6;
        static constexpr T MIN_INCIDENCE = 0.17;              // |cos| between view ray and gate normal below which marks are not separable
        static constexpr T BORDER = 3;
    };
    // body-to-optical rotation rows: right, down, forward expressed in the body frame
    template <typename CAMERA, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void camera_axes(DEVICE& device, T tilt, T roll, T axes[9]){
        const T cp = math::cos(device.math, tilt), sp = math::sin(device.math, tilt), cr = math::cos(device.math, roll), sr = math::sin(device.math, roll);
        const T right[3] = {0, -1, 0}, down[3] = {sp, 0, -cp};
        for(int i = 0; i < 3; i++){
            axes[i] = cr*right[i] + sr*down[i];
            axes[3 + i] = cr*down[i] - sr*right[i];
        }
        axes[6] = cp; axes[7] = 0; axes[8] = sp;
    }
    template <typename CAMERA, typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT bool mark_visible(DEVICE& device, const Layout<T, COURSE::GATES>& layout, const T eye[3], int mark_i, const T mark[3]){
        const int own = mark_i/COURSE::GATE_MARKS;
        T ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
        const T range = norm(device, ray);
        const T* R = layout.gates[own].rotation;
        if(math::abs(device.math, R[0]*ray[0] + R[3]*ray[1] + R[6]*ray[2]) < CAMERA::MIN_INCIDENCE*range){
            return false;
        }
        for(int gate_i = 0; gate_i < COURSE::REAL_GATES; gate_i++){
            if(gate_i == own){
                continue;
            }
            T a[3], b[3];
            to_local(layout.gates[gate_i], eye, a);
            to_local(layout.gates[gate_i], mark, b);
            if(a[0]*b[0] < 0){
                const T s = a[0]/(a[0] - b[0]);
                const T y = a[1] + s*(b[1] - a[1]), z = a[2] + s*(b[2] - a[2]);
                if(rounded_square(device, y, z, COURSE::OUTER_HALF, COURSE::OUTER_RADIUS) < 0 && rounded_square(device, y, z, COURSE::OPENING_HALF, COURSE::OPENING_RADIUS) > 0){
                    return false;
                }
            }
        }
        return true;
    }
    template <typename CAMERA, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT bool project(const T optical[3], T pixel[2], T border = CAMERA::BORDER){
        if(optical[2] < CAMERA::NEAR || optical[2] > CAMERA::FAR){
            return false;
        }
        pixel[0] = CAMERA::WIDTH/(T)2 + CAMERA::FOCAL*optical[0]/optical[2];
        pixel[1] = CAMERA::HEIGHT/(T)2 + CAMERA::FOCAL*optical[1]/optical[2];
        return pixel[0] > border && pixel[0] < CAMERA::WIDTH - border && pixel[1] > border && pixel[1] < CAMERA::HEIGHT - border;
    }
}
