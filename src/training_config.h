#pragma once
#include "config.h"

namespace config{
    constexpr TI N_ENVIRONMENTS = 8192, ROLLOUT_STEPS = 32, BATCH_SIZE = N_ENVIRONMENTS;
#ifdef OPENRACE_SMOKE
    constexpr TI ITERATIONS = 3, EVALUATION_STEPS = 32;
#else
    constexpr TI EVALUATION_STEPS = 3000;
#ifdef TRAIN_HOVER
    constexpr TI ITERATIONS = 2500;
#else
    constexpr TI ITERATIONS = 1000;
#endif
#endif
    constexpr TI CURRICULUM = 400; // iterations until sensing faults and penalties reach full strength
    constexpr TI SMOOTHING_END = 1000; // iterations until the hover policy sees every smoothness
    constexpr T EASIEST_SEVERITY = 0.4, EASIEST_CAUTION = 0.25;
    constexpr TI CRITIC_WARM_UP = 40; // iterations after a warm start in which only the untrained critic learns
    constexpr T INITIAL_LEARNING_RATE = 5e-4, FINAL_LEARNING_RATE = 5e-5;
    constexpr T WARM_START_LEARNING_RATE = 1e-4; // of the actor: 5e-4 destroys a converged policy
    struct ADAM_PARAMETERS: rl_tools::nn::optimizers::adam::DEFAULT_PARAMETERS_TENSORFLOW<TYPE_POLICY>{
        static constexpr T ALPHA = INITIAL_LEARNING_RATE;
        static constexpr bool ENABLE_GRADIENT_CLIPPING = true;
        static constexpr T GRADIENT_CLIP_VALUE = 1;
    };
    struct PPO_PARAMETERS: rl_tools::rl::algorithms::ppo::DefaultParameters<TYPE_POLICY, TI, BATCH_SIZE>{
        static constexpr TI N_EPOCHS = 2;
        static constexpr T GAMMA = 0.99;
        static constexpr T LAMBDA = 0.95;
        static constexpr T INITIAL_ACTION_STD = 0.4;
        static constexpr T ACTION_ENTROPY_COEFFICIENT = 0.002;
        static constexpr bool SHUFFLE_EPOCH = false;
    };
}
