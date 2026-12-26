#pragma once
#include "airframe.h"
#include <cmath>
#include <vector>

// Receiver frame <-> canonical pinhole image
namespace lens{
    using T = config::T;
    using CAMERA = config::CAMERA;
    inline void to_receiver(T u, T v, T& x, T& y){
        const T a = (u - CAMERA::WIDTH/(T)2)/CAMERA::FOCAL, b = (v - CAMERA::HEIGHT/(T)2)/CAMERA::FOCAL;
        const T radius = std::sqrt(a*a + b*b) + (T)1e-9, angle = std::atan(radius);
        const T scale = angle*(1 + angle*angle*(airframe::DISTORTION + airframe::DISTORTION_2*angle*angle))/radius;
        x = airframe::CENTER_X + airframe::FOCAL_X*scale*a;
        y = airframe::CENTER_Y + airframe::FOCAL_Y*scale*b;
    }
    struct Rectifier{
        struct Tap{
            int offset; // of the upper left neighbour, -1 outside the frame
            T right, down;
        };
        std::vector<Tap> taps;
        Rectifier(){
            for(int v = 0; v < CAMERA::HEIGHT; v++){
                for(int u = 0; u < CAMERA::WIDTH; u++){
                    T x, y;
                    to_receiver(u + (T)0.5, v + (T)0.5, x, y);
                    x -= (T)0.5;
                    y -= (T)0.5;
                    const int column = std::floor(x), row = std::floor(y);
                    const bool inside = column >= 0 && row >= 0 && column + 1 < airframe::FRAME_WIDTH && row + 1 < airframe::FRAME_HEIGHT;
                    taps.push_back({inside ? 4*(row*airframe::FRAME_WIDTH + column) : -1, x - column, y - row});
                }
            }
        }
        void operator()(const unsigned char* frame, unsigned char* rgb) const{
            constexpr int ROW = 4*airframe::FRAME_WIDTH;
            for(const Tap& tap: taps){
                for(int c = 0; c < 3; c++){
                    const unsigned char* p = frame + tap.offset + c;
                    *rgb++ = tap.offset < 0 ? 0 : (1 - tap.down)*((1 - tap.right)*p[0] + tap.right*p[4]) + tap.down*((1 - tap.right)*p[ROW] + tap.right*p[ROW + 4]) + (T)0.5;
                }
            }
        }
    };
}
