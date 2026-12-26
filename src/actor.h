#pragma once
#include "config.h"

namespace actor{
    using namespace config;
    namespace models = rl_tools::nn_models;
    constexpr auto RELU = rl_tools::nn::activation_functions::ActivationFunction::RELU;
    constexpr auto IDENTITY = rl_tools::nn::activation_functions::ActivationFunction::IDENTITY;
    template <TI HIDDEN>
    using HEAD = models::mlp_unconditional_stddev::BindConfiguration<models::mlp::Configuration<TYPE_POLICY, TI, ENVIRONMENT::ACTION_DIM, 3, HIDDEN, RELU, IDENTITY>>;
    using MODULE = models::sequential::Module<HEAD<ACTOR_HIDDEN_DIM>>;
    template <typename OBSERVATION, TI BATCH>
    using INPUT_SHAPE = rl_tools::tensor::Shape<TI, 1, BATCH, OBSERVATION::DIM>;
    template <TI BATCH, bool DYNAMIC = true, typename OBSERVATION = ENVIRONMENT::Observation>
    using FORWARD = models::sequential::Build<rl_tools::nn::capability::Forward<DYNAMIC>, MODULE, INPUT_SHAPE<OBSERVATION, BATCH>>;
}
