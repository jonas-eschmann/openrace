#pragma once
#include "detector.h"
#include <rl_tools/hyperlux/camera.h>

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
    struct Marks{
        float pixel[config::COURSE::MARKS][2];
        bool in_image[config::COURSE::MARKS]; // projects into the image
        bool visible[config::COURSE::MARKS];  // and is not hidden or seen edge-on
    };
    // what the analog link and the camera's automatic exposure do to a frame
    struct Degradation{
        float gain[3], black, contrast, gamma, saturation;
        float luma_blur, chroma_blur, ringing, noise, row_noise, vignette;
        float burst_row, burst_height, burst_strength;
        float dashes; // per pixel: samples that the receiver blanked
        unsigned seed;
    };
    struct Sample{
        Pose<float> pose; // body pose at the middle of the exposure, course frame
        Marks marks;
        Degradation degradation;
    };
    RL_TOOLS_FUNCTION_PLACEMENT inline Degradation sample_degradation(Noise& noise, float strength){
        Degradation d;
        const float exposure = ::expf(strength*noise.uniform(-0.9f, 0.6f));
        for(int c = 0; c < 3; c++){
            d.gain[c] = exposure*::expf(strength*noise.uniform(-0.16f, 0.16f));
        }
        d.black = strength*noise.uniform(-0.05f, 0.12f);
        d.contrast = 1 + strength*noise.uniform(-0.35f, 0.35f);
        d.gamma = ::expf(strength*noise.uniform(-0.35f, 0.35f));
        d.saturation = 1 + strength*noise.uniform(-0.6f, 0.5f);
        d.luma_blur = strength*noise.uniform(0.3f, 1.5f);
        d.chroma_blur = strength*noise.uniform(1.0f, 4.0f);
        d.ringing = strength*noise.uniform(0.f, 0.6f);
        d.noise = strength*noise.uniform(0.005f, 0.09f);
        d.row_noise = strength*noise.uniform(0.f, 0.03f);
        d.vignette = strength*noise.uniform(0.f, 0.5f);
        d.burst_strength = noise.uniform() < 0.12f*strength ? noise.uniform(0.2f, 0.8f) : 0;
        d.burst_row = noise.uniform(0.f, (float)CAMERA::HEIGHT);
        d.burst_height = noise.uniform(4.f, 50.f);
        if(noise.uniform() < 0.35f){ // a dim room, as strong on real pictures as on rendered ones: dark, tinted, pale and noisy
            const float dim = noise.uniform();
            for(int c = 0; c < 3; c++){
                d.gain[c] *= ::expf(-1.8f*dim + dim*noise.uniform(-0.45f, 0.45f));
            }
            d.black = ::fminf(d.black, 0.02f);
            d.saturation *= 1 - dim*noise.uniform(0.f, 0.6f);
            d.noise += dim*noise.uniform(0.f, 0.05f);
        }
        d.dashes = noise.uniform() < 0.15f ? noise.uniform(0.f, 0.0012f) : 0;
        d.seed = Noise::mix(noise.state);
        return d;
    }
    // pinhole of the canonical camera; the renderer interpolates between shutter open and close
    template <typename DEVICE>
    RL_TOOLS_FUNCTION_PLACEMENT hyperlux::Camera<float> view(DEVICE&, const Pose<float>& body, const Mount<float>& mount, float focal_scale, const Pose<float>& site){
        float eye_body[3], axes[3][3];
        to_parent(body, mount.offset, eye_body);
        hyperlux::Camera<float> camera;
        to_parent(site, eye_body, camera.pos);
        for(int k = 0; k < 3; k++){
            float in_course[3];
            rotate(body.rotation, mount.axes + 3*k, in_course);
            rotate(site.rotation, in_course, axes[k]);
        }
        const float width = CAMERA::WIDTH/(CAMERA::FOCAL*focal_scale), height = CAMERA::HEIGHT/(CAMERA::FOCAL*focal_scale);
        for(int i = 0; i < 3; i++){
            camera.dir_du[i] = width*axes[0][i];
            camera.dir_dv[i] = height*axes[1][i];
            camera.dir_00[i] = axes[2][i] - camera.dir_du[i]/2 - camera.dir_dv[i]/2;
        }
        return camera;
    }
    template <typename DEVICE>
    RL_TOOLS_FUNCTION_PLACEMENT void project_marks(DEVICE& device, const Layout<float, config::COURSE::GATES>& layout, const Pose<float>& body, const Mount<float>& mount, float focal_scale, Marks& marks){
        float eye[3];
        to_parent(body, mount.offset, eye);
        for(int mark_i = 0; mark_i < config::COURSE::MARKS; mark_i++){
            float mark[3], in_body[3], optical[3];
            mark_position<config::COURSE>(device, layout, mark_i, mark);
            const float ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
            rotate_inverse(body.rotation, ray, in_body);
            rotate(mount.axes, in_body, optical);
            optical[0] *= focal_scale;
            optical[1] *= focal_scale;
            marks.pixel[mark_i][0] = marks.pixel[mark_i][1] = -1e3f;
            const bool usable = project<CAMERA>(optical, marks.pixel[mark_i]);
            marks.in_image[mark_i] = optical[2] > 0.02f && marks.pixel[mark_i][0] > -CELL && marks.pixel[mark_i][0] < CAMERA::WIDTH + CELL && marks.pixel[mark_i][1] > -CELL && marks.pixel[mark_i][1] < CAMERA::HEIGHT + CELL;
            marks.visible[mark_i] = usable && mark_visible<CAMERA, config::COURSE>(device, layout, eye, mark_i, mark);
        }
    }
    // training poses: anywhere in the flight volume, mostly looking at the box, moving as fast as the race does
    template <typename DEVICE>
    RL_TOOLS_FUNCTION_PLACEMENT void sample_views_at(DEVICE& device, Sample* samples, hyperlux::Camera<float>* open, hyperlux::Camera<float>* close, const Layout<float, config::COURSE::GATES>* layouts, Pose<float> site, int layout_i, int n, int offset, unsigned seed, float strength, int i){
        if(i >= n){
            return;
        }
        using COURSE = config::COURSE;
        const auto& layout = layouts[layout_i];
        Sample& s = samples[offset + i];
        Noise noise(seed, offset + i);
        for(int attempt = 0; attempt < 32; attempt++){
            s.pose.position[0] = noise.uniform(-1.15f, 1.15f);
            s.pose.position[1] = noise.uniform(-1.0f, 1.0f);
            s.pose.position[2] = noise.uniform(0.08f, 1.0f);
            if(clearance<COURSE>(device, layout, s.pose.position) > 0.05f){
                break;
            }
        }
        const float target[2] = {noise.uniform(-0.35f, 0.35f), noise.uniform(-0.35f, 0.35f)};
        float yaw = ::atan2f(target[1] - s.pose.position[1], target[0] - s.pose.position[0]) + 0.35f*noise.normal();
        if(noise.uniform() < 0.15f){
            yaw = noise.uniform(-3.1415927f, 3.1415927f);
        }
        euler_to_matrix(device, yaw, 0.15f + 0.25f*noise.normal(), 0.35f*noise.normal(), s.pose.rotation);
        Mount<float> mount;
        camera_axes<CAMERA>(device, radians(device, CAMERA::TILT), 0.f, mount.axes);
        for(int k = 0; k < 3; k++){
            mount.offset[k] = CAMERA::offset(k);
        }
        const float half_shutter = noise.uniform(0.001f, 0.0085f);
        Pose<float> ends[2];
        float velocity[3], rate[3];
        for(int k = 0; k < 3; k++){
            velocity[k] = 1.3f*noise.normal();
            rate[k] = 2.5f*noise.normal();
        }
        for(int e = 0; e < 2; e++){
            const float t = e == 0 ? -half_shutter : half_shutter;
            float turn[9];
            euler_to_matrix(device, rate[2]*t, rate[1]*t, rate[0]*t, turn);
            compose(s.pose.rotation, turn, ends[e].rotation);
            for(int k = 0; k < 3; k++){
                ends[e].position[k] = s.pose.position[k] + velocity[k]*t;
            }
        }
        const float focal_scale = noise.uniform(0.95f, 1.05f);
        open[i] = view(device, ends[0], mount, focal_scale, site);
        close[i] = view(device, ends[1], mount, focal_scale, site);
        project_marks(device, layout, s.pose, mount, focal_scale, s.marks);
        s.degradation = sample_degradation(noise, strength);
    }
    // RGBA8 frame -> network input. NTSC transmits luma with ~4.2 MHz and chroma with ~1 MHz bandwidth, so the blur is horizontal only.
    template <typename DEVICE, typename OUTPUT>
    RL_TOOLS_FUNCTION_PLACEMENT void degrade_at(DEVICE& device, const unsigned* frames, const Sample* samples, OUTPUT* out, int n, int x, int y, int i){
        if(x >= CAMERA::WIDTH || y >= CAMERA::HEIGHT || i >= n){
            return;
        }
        const Degradation& d = samples[i].degradation;
        const unsigned* frame = frames + (size_t)i*CAMERA::WIDTH*CAMERA::HEIGHT;
        float luma = 0, wide = 0, chroma[2] = {0, 0}, luma_weight = 0, wide_weight = 0, chroma_weight = 0;
        constexpr int R = 8;
        for(int k = -R; k <= R; k++){
            const int column = x + k < 0 ? 0 : x + k >= CAMERA::WIDTH ? CAMERA::WIDTH - 1 : x + k;
            const unsigned pixel = frame[y*CAMERA::WIDTH + column];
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
        Noise noise(d.seed, y*CAMERA::WIDTH + x), row(d.seed ^ 0x5bd1e995u, y);
        const float rx = (x - CAMERA::WIDTH/2)/(CAMERA::WIDTH/2.f), ry = (y - CAMERA::HEIGHT/2)/(CAMERA::HEIGHT/2.f);
        const float shade = 1 - d.vignette*(rx*rx + ry*ry)/2;
        const float luma_noise = d.noise*noise.normal() + d.row_noise*row.normal();
        const float rgb[3] = {luma + u, luma - (0.299f*u + 0.114f*v)/0.587f, luma + v};
        bool dash = false; // 48 samples of 40 MHz are about 7 pixels
        if(d.dashes > 0){
            for(int k = 0; k < 7 && !dash; k++){
                Noise start(d.seed ^ 0x2f6b1c3du, y*(CAMERA::WIDTH + 8) + x + k);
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
            out[((size_t)(i*CAMERA::HEIGHT + y)*CAMERA::WIDTH + x)*3 + c] = normalize_pixel<OUTPUT>(value);
        }
    }
    // a picture of the real camera with the marks where a reconstruction of the recording puts them
    struct RealFrame{
        unsigned pixels[CAMERA::WIDTH*CAMERA::HEIGHT]; // RGBA8
        Marks marks;
    };
    // zoomed and shifted, so that the network cannot learn where in the picture things are in this room
    struct Crop{
        int source;
        float zoom, shift[2];
    };
    RL_TOOLS_FUNCTION_PLACEMENT inline Crop sample_crop(unsigned seed, int i, int n_real){
        Noise noise(seed ^ 0x51ed270bu, i);
        Crop c;
        c.source = (int)(noise.uniform()*n_real) % n_real;
        c.zoom = ::expf(noise.uniform(-0.2f, 0.3f));
        c.shift[0] = noise.uniform(-30.f, 30.f);
        c.shift[1] = noise.uniform(-20.f, 20.f);
        return c;
    }
    template <typename DEVICE>
    RL_TOOLS_FUNCTION_PLACEMENT void real_frames_at(DEVICE& device, const RealFrame* real, int n_real, unsigned* frames, Sample* samples, int first, int n, unsigned seed, float strength, int x, int y, int k){
        if(x >= CAMERA::WIDTH || y >= CAMERA::HEIGHT || k >= n){
            return;
        }
        const Crop crop = sample_crop(seed, k, n_real);
        const RealFrame& source = real[crop.source];
        constexpr float CENTER[2] = {CAMERA::WIDTH/2.f, CAMERA::HEIGHT/2.f};
        const float u = (x + 0.5f - CENTER[0] - crop.shift[0])/crop.zoom + CENTER[0] - 0.5f, v = (y + 0.5f - CENTER[1] - crop.shift[1])/crop.zoom + CENTER[1] - 0.5f;
        unsigned pixel = 0xff000000u;
        if(u >= 0 && v >= 0 && u < CAMERA::WIDTH - 1 && v < CAMERA::HEIGHT - 1){
            const int column = (int)u, row = (int)v;
            const float a = u - column, b = v - row;
            const unsigned* p = source.pixels + row*CAMERA::WIDTH + column;
            for(int c = 0; c < 24; c += 8){
                const float value = (1 - b)*((1 - a)*((p[0] >> c) & 255u) + a*((p[1] >> c) & 255u)) + b*((1 - a)*((p[CAMERA::WIDTH] >> c) & 255u) + a*((p[CAMERA::WIDTH + 1] >> c) & 255u));
                pixel |= (unsigned)(value + 0.5f) << c;
            }
        }
        frames[((size_t)(first + k)*CAMERA::HEIGHT + y)*CAMERA::WIDTH + x] = pixel;
        if(x == 0 && y == 0){
            Sample& s = samples[first + k];
            for(int mark_i = 0; mark_i < config::COURSE::MARKS; mark_i++){
                bool inside = true, usable = true;
                for(int j = 0; j < 2; j++){
                    const float p = (source.marks.pixel[mark_i][j] - CENTER[j])*crop.zoom + CENTER[j] + crop.shift[j];
                    s.marks.pixel[mark_i][j] = p;
                    inside = inside && p > -CELL && p < 2*CENTER[j] + CELL;
                    usable = usable && p > CAMERA::BORDER && p < 2*CENTER[j] - CAMERA::BORDER;
                }
                s.marks.in_image[mark_i] = source.marks.in_image[mark_i] && inside;
                s.marks.visible[mark_i] = source.marks.visible[mark_i] && usable;
            }
            Noise noise(seed, first + k, 7);
            s.degradation = sample_degradation(noise, 0.4f*strength); // the pictures already went through the real link
        }
    }
    struct Metrics{
        float presence_loss, offset_loss;
        float positives, hits, false_alarms, squared_error;
    };
    // gradient of balanced cross entropy on presence and Gaussian negative log-likelihood on the offsets
    template <typename DEVICE, typename OUTPUT>
    RL_TOOLS_FUNCTION_PLACEMENT void loss_at(DEVICE& device, const OUTPUT* output, const Sample* samples, OUTPUT* d_output, Metrics* metrics, int n, int cell_i, int i){
        if(cell_i >= ROWS*COLUMNS || i >= n){
            return;
        }
        const Marks& marks = samples[i].marks;
        const int row = cell_i/COLUMNS, column = cell_i % COLUMNS;
        const float x = (column + 0.5f)*CELL, y = (row + 0.5f)*CELL;
        Metrics m = {0, 0, 0, 0, 0, 0};
        for(int c = 0; c < CLASSES; c++){
            const Cell cell = read_cell(output + (size_t)i*ROWS*COLUMNS*CLASSES*FIELDS, row, column, c);
            int best = -1;
            float best_distance = 1e9f;
            bool ignored = false;
            for(int mark_i = 0; mark_i < config::COURSE::MARKS; mark_i++){
                if(mark_class(mark_i) != c || !marks.in_image[mark_i]){
                    continue;
                }
                const float dx = marks.pixel[mark_i][0] - x, dy = marks.pixel[mark_i][1] - y;
                const float distance = ::fmaxf(::fabsf(dx), ::fabsf(dy));
                if(!marks.visible[mark_i]){
                    ignored = ignored || distance < 1.5f*CELL;
                }
                else if(distance < best_distance){
                    best_distance = distance;
                    best = mark_i;
                }
            }
            const bool positive = best >= 0 && best_distance < 0.75f*CELL;
            ignored = !positive && (ignored || best_distance < 1.25f*CELL);
            const float scale = 1.f/(n*8);
            float d_logit = 0, d_offset[2] = {0, 0}, d_log_std = 0;
            if(!ignored){
                const float probability = 1/(1 + ::expf(-cell.logit));
                const float focus = positive ? 1 : probability*probability*2 + 0.02f; // hard negatives dominate the many trivial ones
                d_logit = scale*focus*(probability - positive);
                m.presence_loss += -focus*::logf((positive ? probability : 1 - probability) + 1e-7f);
                m.false_alarms += !positive && cell.logit > THRESHOLD;
            }
            if(positive){
                const float s = ::fminf(::fmaxf(cell.log_std, MIN_LOG_STD), MAX_LOG_STD), inverse_variance = ::expf(-2*s);
                float squared = 0;
                for(int k = 0; k < 2; k++){
                    const float target = (marks.pixel[best][k] - (k == 0 ? x : y))/CELL;
                    const float error = cell.offset[k] - target;
                    squared += error*error;
                    // clipped so that early overconfident cells cannot dominate a batch
                    d_offset[k] = scale*0.3f*::fminf(::fmaxf(error*inverse_variance, -8.f), 8.f);
                }
                d_log_std = scale*0.3f*::fmaxf(2 - squared*inverse_variance, -8.f);
                m.offset_loss += squared*inverse_variance/2 + 2*s;
                m.positives++;
                m.hits += cell.logit > THRESHOLD;
                m.squared_error += squared*CELL*CELL;
            }
            OUTPUT* d = d_output + ((size_t)(i*ROWS + row)*COLUMNS + column)*CLASSES*FIELDS + c*FIELDS;
            d[0] = (OUTPUT)d_logit;
            d[1] = (OUTPUT)d_offset[0];
            d[2] = (OUTPUT)d_offset[1];
            d[3] = (OUTPUT)d_log_std;
        }
        metrics[(size_t)i*ROWS*COLUMNS + cell_i] = m;
    }
#ifdef __CUDACC__
    template <typename DEVICE>
    __global__ void sample_views_kernel(DEVICE device, Sample* samples, hyperlux::Camera<float>* open, hyperlux::Camera<float>* close, const Layout<float, config::COURSE::GATES>* layouts, Pose<float> site, int layout_i, int n, int offset, unsigned seed, float strength){
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        sample_views_at(device, samples, open, close, layouts, site, layout_i, n, offset, seed, strength, i);
    }
    template <typename DEVICE, typename OUTPUT>
    __global__ void degrade_kernel(DEVICE device, const unsigned* frames, const Sample* samples, OUTPUT* out, int n){
        const int x = blockIdx.x*blockDim.x + threadIdx.x, y = blockIdx.y*blockDim.y + threadIdx.y, i = blockIdx.z;
        degrade_at(device, frames, samples, out, n, x, y, i);
    }
    template <typename DEVICE>
    __global__ void real_frames_kernel(DEVICE device, const RealFrame* real, int n_real, unsigned* frames, Sample* samples, int first, int n, unsigned seed, float strength){
        const int x = blockIdx.x*blockDim.x + threadIdx.x, y = blockIdx.y*blockDim.y + threadIdx.y, k = blockIdx.z;
        real_frames_at(device, real, n_real, frames, samples, first, n, seed, strength, x, y, k);
    }
    template <typename DEVICE, typename OUTPUT>
    __global__ void loss_kernel(DEVICE device, const OUTPUT* output, const Sample* samples, OUTPUT* d_output, Metrics* metrics, int n){
        const int cell_i = threadIdx.x + blockDim.x*blockIdx.x, i = blockIdx.y;
        loss_at(device, output, samples, d_output, metrics, n, cell_i, i);
    }
#endif
}
