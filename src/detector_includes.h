#pragma once
#ifndef __APPLE__
#define RL_TOOLS_OPERATIONS_CPU_MUX_INCLUDE_CUDA
#endif
#include <rl_tools/operations/cpu_mux.h>
#include <metra/metra.h>
#include <rl_tools/random/operations_generic_array.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#ifndef __APPLE__
#include <rl_tools/nn/optimizers/adam/instance/operations_cuda.h>
#endif
#include <rl_tools/nn/layers/dense/operations_generic.h>
#include <rl_tools/nn/layers/conv2d/operations_generic.h>
#include <rl_tools/nn/layers/resnet_block/operations_generic.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#ifndef __APPLE__
#include <rl_tools/nn/operations_cuda.h>
#endif
#include <rl_tools/nn/optimizers/adam/operations_generic.h>
#ifndef __APPLE__
#include <rl_tools/nn/optimizers/adam/operations_cuda.h>
#endif
#include <rl_tools/persist/backends/tar/operations_cpu.h>
#include <rl_tools/nn/layers/conv2d/persist.h>
#include <rl_tools/nn/layers/resnet_block/persist.h>
#include "checkpoint.h"
#include "detector_kernels.h"
