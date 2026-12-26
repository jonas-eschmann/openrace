#pragma once
#include "environment.h"

namespace config{
    using T = float;
    using TI = typename rl_tools::devices::DefaultCPU::index_t;
    using TYPE_POLICY = rl_tools::numeric_types::Policy<T>;
    using COURSE = rl_tools::racing::Box<T>;
    using VEHICLE = rl_tools::racing::Hummingbird<T>;
    using CAMERA = rl_tools::racing::Camera<T>;
    using TASK = rl_tools::racing::Task<T>;
    using DETECTOR = rl_tools::racing::DetectorModel<T>;
    using ENVIRONMENT_SPEC = rl_tools::racing::Specification<T, TI, COURSE, VEHICLE, CAMERA, TASK, DETECTOR>;
    using ENVIRONMENT = rl_tools::racing::Environment<ENVIRONMENT_SPEC>;
    using HOVER_SPEC = rl_tools::racing::Specification<T, TI, COURSE, VEHICLE, CAMERA, rl_tools::racing::HoverTask<T>, DETECTOR>;
    using HOVER_ENVIRONMENT = rl_tools::racing::Environment<HOVER_SPEC>;
    using STOP_SPEC = rl_tools::racing::Specification<T, TI, COURSE, VEHICLE, CAMERA, rl_tools::racing::StopTask<T>, DETECTOR>;
    using STOP_ENVIRONMENT = rl_tools::racing::Environment<STOP_SPEC>;
    static constexpr TI ACTOR_HIDDEN_DIM = 128, CRITIC_HIDDEN_DIM = 128;
}
