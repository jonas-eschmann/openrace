#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define RL_TOOLS_FUNCTION_PLACEMENT
inline float sqrtf(float x){ return metal::sqrt(x); }
inline float logf(float x){ return metal::log(x); }
inline float cosf(float x){ return metal::cos(x); }
inline float expf(float x){ return metal::exp(x); }
inline float powf(float x, float y){ return metal::pow(x, y); }
#endif

namespace rl_tools::racing::detector{
    // counter-based generator: every (seed, image, pixel) draws the same number on every run
    struct Noise{
        unsigned state;
        RL_TOOLS_FUNCTION_PLACEMENT Noise(unsigned a, unsigned b, unsigned c = 0){
            state = mix(a*0x9E3779B9u ^ mix(b*0x85EBCA6Bu ^ mix(c + 0xC2B2AE35u)));
        }
        RL_TOOLS_FUNCTION_PLACEMENT static unsigned mix(unsigned h){
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            h *= 0x846ca68bu;
            h ^= h >> 16;
            return h;
        }
        RL_TOOLS_FUNCTION_PLACEMENT float uniform(){
            state += 0x9E3779B9u;
            return mix(state)*2.3283064365386963e-10f;
        }
        RL_TOOLS_FUNCTION_PLACEMENT float uniform(float low, float high){
            return low + (high - low)*uniform();
        }
        RL_TOOLS_FUNCTION_PLACEMENT float normal(){
            const float u = uniform() + 1e-9f, v = uniform();
            return ::sqrtf(-2*::logf(u))*::cosf(6.2831853f*v);
        }
    };
    // what the analog link and the camera's automatic exposure do to a frame
    struct Degradation{
        float gain[3], black, contrast, gamma, saturation;
        float luma_blur, chroma_blur, ringing, noise, row_noise, vignette;
        float burst_row, burst_height, burst_strength;
        float dashes; // per pixel: samples that the receiver blanked
        unsigned seed;
    };
    template <typename OUTPUT>
    RL_TOOLS_FUNCTION_PLACEMENT OUTPUT normalize_pixel(float value){
        return (OUTPUT)((value - 0.45f)*4);
    }

    // NTSC transmits luma with ~4.2 MHz and chroma with ~1 MHz bandwidth. Blur only horizontally.
    template <typename OUTPUT, typename FramePointer, typename OutputPointer>
    RL_TOOLS_FUNCTION_PLACEMENT void degrade_pixel(FramePointer frame, Degradation d, OutputPointer out, int width, int height, int x, int y){
        float luma = 0, wide = 0, chroma[2] = {0, 0}, luma_weight = 0, wide_weight = 0, chroma_weight = 0;
        constexpr int R = 8;
        for(int k = -R; k <= R; k++){
            const int column = x + k < 0 ? 0 : x + k >= width ? width - 1 : x + k;
            const unsigned pixel = frame[y*width + column];
            const float rgb[3] = {(pixel & 255u)/255.f, ((pixel >> 8) & 255u)/255.f, ((pixel >> 16) & 255u)/255.f};
            const float Y = 0.299f*rgb[0] + 0.587f*rgb[1] + 0.114f*rgb[2];
            const float a = ::expf(-k*k/(2*d.luma_blur*d.luma_blur + 1e-3f)), b = ::expf(-k*k/(2*4*d.luma_blur*d.luma_blur + 1e-3f)), c = ::expf(-k*k/(2*d.chroma_blur*d.chroma_blur + 1e-3f));
            luma += a*Y;
            luma_weight += a;
            wide += b*Y;
            wide_weight += b;
            chroma[0] += c*(rgb[0] - Y);
            chroma[1] += c*(rgb[2] - Y);
            chroma_weight += c;
        }
        luma /= luma_weight;
        luma += d.ringing*(luma - wide/wide_weight);
        const float u = d.saturation*chroma[0]/chroma_weight, v = d.saturation*chroma[1]/chroma_weight;
        Noise noise(d.seed, y*width + x), row(d.seed ^ 0x5bd1e995u, y);
        const float rx = (x - width/2)/(width/2.f), ry = (y - height/2)/(height/2.f);
        const float shade = 1 - d.vignette*(rx*rx + ry*ry)/2;
        const float luma_noise = d.noise*noise.normal() + d.row_noise*row.normal();
        const float rgb[3] = {luma + u, luma - (0.299f*u + 0.114f*v)/0.587f, luma + v};
        bool dash = false; // 48 samples of 40 MHz are about 7 pixels
        if(d.dashes > 0){
            for(int k = 0; k < 7 && !dash; k++){
                Noise start(d.seed ^ 0x2f6b1c3du, y*(width + 8) + x + k);
                dash = start.uniform() < d.dashes;
            }
        }
        const bool burst = y > d.burst_row && y < d.burst_row + d.burst_height;
        for(int c = 0; c < 3; c++){
            float value = rgb[c] > 0 ? rgb[c] : 0;
            value = ::powf(value*d.gain[c]*shade, d.gamma);
            value = (value - 0.5f)*d.contrast + 0.5f + d.black + luma_noise + 0.5f*d.noise*noise.normal();
            if(burst){
                value = value*(1 - d.burst_strength) + d.burst_strength*noise.uniform();
            }
            value = dash || value < 0 ? 0 : value > 1 ? 1 : value;
            out[(y*width + x)*3 + c] = normalize_pixel<OUTPUT>(value);
        }
    }
}

#ifdef __METAL_VERSION__
kernel void degrade(device const unsigned* frames [[buffer(0)]], constant rl_tools::racing::detector::Degradation* settings [[buffer(1)]], device float* pixels [[buffer(2)]], uint3 pos [[thread_position_in_grid]], uint3 size [[threads_per_grid]]){
    const unsigned start = pos.z*size.x*size.y;
    rl_tools::racing::detector::degrade_pixel<float>(frames + start, settings[pos.z], pixels + 3*start, size.x, size.y, pos.x, pos.y);
}
#endif
