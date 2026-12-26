#pragma once
#include "environment.h"
#include "presets.h"
#ifndef PRESET
#define PRESET Robust
#endif

namespace config{
    using T = float;
    using TI = typename rl_tools::devices::DefaultCPU::index_t;
    using TYPE_POLICY = rl_tools::numeric_types::Policy<T>;
    using COURSE = rl_tools::racing::Box<T>;
    using VEHICLE = rl_tools::racing::presets::PRESET<T>; // the filter of this program and the training of its policy
    using CAMERA = rl_tools::racing::Camera<T>;
    using TASK = rl_tools::racing::Task<T>;
    using DETECTOR = rl_tools::racing::DetectorModel<T>;
    using ENVIRONMENT_SPEC = rl_tools::racing::Specification<T, TI, COURSE, VEHICLE, CAMERA, TASK, DETECTOR>;
    using ENVIRONMENT = rl_tools::racing::Environment<ENVIRONMENT_SPEC>;
    using HOVER_SPEC = rl_tools::racing::Specification<T, TI, COURSE, VEHICLE, CAMERA, rl_tools::racing::HoverTask<T>, DETECTOR>;
    using HOVER_ENVIRONMENT = rl_tools::racing::Environment<HOVER_SPEC>;
    using STOP_SPEC = rl_tools::racing::Specification<T, TI, COURSE, VEHICLE, CAMERA, rl_tools::racing::StopTask<T>, DETECTOR>;
    using STOP_ENVIRONMENT = rl_tools::racing::Environment<STOP_SPEC>;
    // the simulated aircraft of the tests; which preset its parameters are drawn from is up to the test
    using AIRCRAFT_SPEC = rl_tools::racing::Specification<T, TI, COURSE, rl_tools::racing::presets::Robust<T>, CAMERA, TASK, DETECTOR>;
    using AIRCRAFT = rl_tools::racing::Environment<AIRCRAFT_SPEC>;
    static constexpr TI ACTOR_HIDDEN_DIM = 128, CRITIC_HIDDEN_DIM = 128;
}
