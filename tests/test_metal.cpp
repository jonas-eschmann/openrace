#include "../src/metal_detector.h"
#include <iostream>

void check(float value, float expected, float tolerance){
    if(!(std::fabs(value - expected) <= tolerance)){
        throw std::runtime_error("Metal returned " + std::to_string(value) + ", expected " + std::to_string(expected));
    }
}

int main(){
    using namespace rl_tools;
    // Two samples exercise both branches of ReLU and accumulation over the batch.
    float w1[] = {1, 2, -1, 1}, w2[] = {2, 1, 1, 2}, w3[] = {2, -1};
    float b1[2]{}, b2[2]{}, b3[] = {1}, dw1[4], dw2[4], dw3[2], db1[2], db2[2], db3[1];
    metal_training::Dense layers[] = {{w1, b1, dw1, db1, 2, 2}, {w2, b2, dw2, db2, 2, 2}, {w3, b3, dw3, db3, 2, 1}};
    auto policy = metal_training::build(2, layers);
    float x[] = {1, 1, -3, 1}, y[2], dy[] = {2, -1};
    metal_training::forward(*policy, x, y);
    check(y[0], 10, 1e-5);
    check(y[1], 1, 1e-5);
    metal_training::backward(*policy, dy);
    check(dw1[0], 6, 1e-5);
    check(dw1[1], 6, 1e-5);
    check(dw2[1], -8, 1e-5);
    check(dw3[0], 8, 1e-5);
    check(dw3[1], -2, 1e-5);
    check(db3[0], 1, 1e-5);

    namespace d = racing::detector;
    devices::DefaultCPU device;
    devices::DefaultCPU::SPEC::RANDOM::ENGINE<> rng;
    init(device);
    init(device, rng, 1);
    metal_training::Model model;
    malloc(device, model);
    init_weights(device, model, rng);
    auto train = metal_training::build(model, 1, true);
    auto eval = metal_training::build(model, 1, false);
    std::vector<float> image(d::CAMERA::HEIGHT*d::CAMERA::WIDTH*3), prediction(d::ROWS*d::COLUMNS*d::CLASSES*d::FIELDS), gradient(prediction.size());
    auto* frame = metal_training::frames(*train);
    for(size_t i = 0; i < image.size()/3; i++) frame[i] = d::Noise::mix(i);
    d::Sample sample{};
    d::Noise noise(1, 2);
    sample.degradation = d::sample_degradation(noise, 1);
    sample.degradation.dashes = 0.001f;
    sample.degradation.burst_row = 5;
    sample.degradation.burst_strength = 0.5f;
    const auto* pixels = metal_training::degrade(*train, &sample);
    for(int y = 0; y < d::CAMERA::HEIGHT; y++){
        for(int x = 0; x < d::CAMERA::WIDTH; x++) d::degrade_at(device, frame, &sample, image.data(), 1, x, y, 0);
    }
    for(size_t i = 0; i < image.size(); i++) check(pixels[i], image[i], 1e-4f);
    for(size_t i = 0; i < image.size(); i++) image[i] = random::uniform_real_distribution(device.random, -1.f, 1.f, rng);
    metal_training::forward(*train, image.data(), prediction.data());
    gradient[0] = 1;
    gradient[8] = 2;
    metal_training::backward(*train, gradient.data());
    auto& head = nn_models::sequential::layer<7>(model);
    check(data(head.biases.gradient)[0], 3, 1e-5);
    check(data(head.biases.gradient)[1], 0, 1e-5);
    auto& first = nn_models::sequential::layer<0>(model);
    if(!(data(first.norm.running_var)[0] < 1 && std::fabs(data(first.weights.gradient)[0]) > 1e-6)) throw std::runtime_error("No gradient or batch statistics in the first convolution");

    // Compare the post-update inference path against the RLtools CPU implementation.
    metal_training::forward(*eval, image.data(), prediction.data());
    auto flight = metal_training::build_inference(model);
    std::vector<float> frozen(prediction.size());
    metal_training::forward(*flight, image.data(), frozen.data());
    for(size_t i = 0; i < prediction.size(); i++) check(frozen[i], prediction[i], 1e-5);
    metal_training::Model::Buffer<true> buffer;
    Tensor<tensor::Specification<d::T, d::TI, metal_training::Model::INPUT_SHAPE>> input;
    Tensor<tensor::Specification<d::T, d::TI, metal_training::Model::OUTPUT_SHAPE>> output;
    malloc(device, buffer);
    malloc(device, input);
    malloc(device, output);
    std::copy(image.begin(), image.end(), data(input));
    evaluate(device, model, input, output, buffer, rng, Mode<mode::Evaluation<>>{});
    double error = 0, energy = 0;
    for(size_t i = 0; i < prediction.size(); i++){
        double reference = data(output)[i];
        error += std::pow(prediction[i] - reference, 2);
        energy += reference*reference;
    }
    std::cout << "Detector relative RMS error " << std::sqrt(error/energy) << std::endl;
    check(std::sqrt(error/energy), 0, 0.02);
}
