#pragma once
#include "config.h"
#include <rl_tools/nn/layers/conv2d/layer.h>
#include <rl_tools/nn/layers/resnet_block/layer.h>
#include <rl_tools/nn_models/sequential/model.h>
#ifndef __APPLE__
#include <cuda_bf16.h>
#endif

// Fully convolutional mark detector: per 8x8 cell and class a presence logit, a sub-cell offset and its log standard deviation
namespace rl_tools::racing::detector{
    using TI = config::TI;
#ifdef __APPLE__
    using T = __bf16;
    using Gradient = float;
#else
    using T = __nv_bfloat16;
    using Gradient = T;
#endif
    namespace types = numeric_types;
    using TYPE_POLICY = types::Policy<float, types::UseCase<types::categories::Parameter, T>, types::UseCase<types::categories::Activation, T>, types::UseCase<types::categories::Gradient, Gradient>, types::UseCase<types::categories::MasterParameter, float>>;
    using CAMERA = config::CAMERA;
    constexpr int CLASSES = 2, FIELDS = 4; // logit, dx, dy, log std
    constexpr int CELL = 8, COLUMNS = CAMERA::WIDTH/CELL, ROWS = CAMERA::HEIGHT/CELL;
    constexpr float MIN_LOG_STD = -3.5f, MAX_LOG_STD = 0.5f; // of the offset in cells
    constexpr float THRESHOLD = 0.5f;

    template <TI CHANNELS, TI KERNEL, TI STRIDE>
    using CONVOLUTION = nn::layers::conv2d::BindConfiguration<nn::layers::conv2d::Configuration<TYPE_POLICY, TI, CHANNELS, KERNEL, KERNEL, STRIDE, STRIDE, KERNEL/2, KERNEL/2, nn::activation_functions::ActivationFunction::RELU, nn::layers::conv2d::Normalization::BATCH_NORM>>;
    template <TI CHANNELS>
    using RESIDUAL = nn::layers::resnet_block::BindConfiguration<nn::layers::resnet_block::Configuration<TYPE_POLICY, TI, CHANNELS, 1>>;
    using HEAD = nn::layers::conv2d::BindConfiguration<nn::layers::conv2d::Configuration<TYPE_POLICY, TI, CLASSES*FIELDS, 1>>;
    using MODULE = nn_models::sequential::Module<CONVOLUTION<24, 5, 2>, CONVOLUTION<48, 3, 2>, CONVOLUTION<48, 3, 1>, CONVOLUTION<96, 3, 2>, RESIDUAL<96>, RESIDUAL<96>, RESIDUAL<96>, HEAD>;
    template <TI BATCH>
    using INPUT_SHAPE = tensor::Shape<TI, BATCH, CAMERA::HEIGHT, CAMERA::WIDTH, 3>;
    template <typename CAPABILITY, TI BATCH>
    using MODEL = nn_models::sequential::Build<CAPABILITY, MODULE, INPUT_SHAPE<BATCH>>;

    template <typename OUTPUT>
    RL_TOOLS_FUNCTION_PLACEMENT OUTPUT normalize_pixel(float value){
        return (OUTPUT)((value - 0.45f)*4);
    }
    template <typename INPUT>
    RL_TOOLS_FUNCTION_PLACEMENT float restore_pixel(INPUT value){
        return (float)value/4 + 0.45f;
    }
    struct Detections{
        int n;
        Detection<float> marks[MAX_DETECTIONS];
    };
    struct Cell{
        float logit, offset[2], log_std;
    };
    template <typename OUTPUT>
    RL_TOOLS_FUNCTION_PLACEMENT Cell read_cell(const OUTPUT* image, int row, int column, int c){
        const OUTPUT* p = image + (row*COLUMNS + column)*CLASSES*FIELDS + c*FIELDS;
        return {(float)p[0], {(float)p[1], (float)p[2]}, (float)p[3]};
    }
    // local maxima of the presence map; the position is the presence-weighted mean of the 3x3 neighbourhood's votes
    template <typename DEVICE, typename OUTPUT>
    RL_TOOLS_FUNCTION_PLACEMENT void decode(DEVICE& device, const OUTPUT* image, Detections& out){
        out.n = 0;
        for(int c = 0; c < CLASSES; c++){
            for(int row = 0; row < ROWS; row++){
                for(int column = 0; column < COLUMNS; column++){
                    const Cell center = read_cell(image, row, column, c);
                    if(center.logit < THRESHOLD || out.n == MAX_DETECTIONS){
                        continue;
                    }
                    const float x = (column + 0.5f + center.offset[0])*CELL, y = (row + 0.5f + center.offset[1])*CELL;
                    float sum = 0, px = 0, py = 0;
                    int votes = 0;
                    bool maximum = true;
                    for(int dr = -1; dr <= 1 && maximum; dr++){
                        for(int dc = -1; dc <= 1; dc++){
                            const int r = row + dr, k = column + dc;
                            if(r < 0 || r >= ROWS || k < 0 || k >= COLUMNS){
                                continue;
                            }
                            const Cell other = read_cell(image, r, k, c);
                            const float ox = (k + 0.5f + other.offset[0])*CELL, oy = (r + 0.5f + other.offset[1])*CELL;
                            const bool same = (ox - x)*(ox - x) + (oy - y)*(oy - y) < CELL*CELL*0.5f;
                            if(other.logit < 0 || !same){
                                continue;
                            }
                            if(other.logit > center.logit || (other.logit == center.logit && (dr < 0 || (dr == 0 && dc < 0)))){
                                maximum = false;
                                break;
                            }
                            const float std = math::exp(device.math, math::clamp(device.math, other.log_std, MIN_LOG_STD, MAX_LOG_STD))*CELL;
                            const float weight = 1/(std*std);
                            sum += weight;
                            px += weight*ox;
                            py += weight*oy;
                            votes++;
                        }
                    }
                    if(maximum){
                        Detection<float>& d = out.marks[out.n];
                        d.pixel[0] = px/sum;
                        d.pixel[1] = py/sum;
                        d.std = math::sqrt(device.math, votes/sum) ; // the votes are correlated, so averaging does not shrink it
                        d.mark_class = c;
                        out.n++;
                    }
                }
            }
        }
    }
}
