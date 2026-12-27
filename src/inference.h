#pragma once
#include "detector_kernels.h"
#include "model_file.h"
#ifdef __APPLE__
#include "metal_detector.h"
#endif

// Detector forward pass for one frame on the GPU
namespace rl_tools::racing::detector{
    template <typename DEVICE_GPU>
    struct Inference{
        using MODEL_CPU = MODEL<nn::capability::Forward<>, 1>;
#ifdef __APPLE__
        std::shared_ptr<metal_training::Graph> graph;
        using Pixel = float;
#else
        using MODEL_GPU = MODEL<nn::capability::Forward<>, 1>;
        MODEL_GPU model;
        typename MODEL_GPU::template Buffer<true> buffer;
        Tensor<tensor::Specification<T, TI, typename MODEL_GPU::INPUT_SHAPE>> input;
        Tensor<tensor::Specification<T, TI, typename MODEL_GPU::OUTPUT_SHAPE>> output;
        typename DEVICE_GPU::SPEC::RANDOM::template ENGINE<> rng;
        using Pixel = T;
#endif
        Pixel host_input[CAMERA::HEIGHT*CAMERA::WIDTH*3];
        Pixel host_output[ROWS*COLUMNS*CLASSES*FIELDS];
    };
    template <typename DEVICE, typename DEVICE_GPU>
    void malloc(DEVICE& device, DEVICE_GPU& device_gpu, Inference<DEVICE_GPU>& inference, const std::string& checkpoint){
        typename Inference<DEVICE_GPU>::MODEL_CPU model;
        rl_tools::malloc(device, model);
        load_model(device, model, "detector", checkpoint);
#ifdef __APPLE__
        metal_training::Model weights;
        rl_tools::malloc(device, weights);
        copy(device, device, model, weights);
        inference.graph = metal_training::build_inference(weights);
        rl_tools::free(device, weights);
#else
        rl_tools::malloc(device_gpu, inference.model);
        rl_tools::malloc(device_gpu, inference.buffer);
        rl_tools::malloc(device_gpu, inference.input);
        rl_tools::malloc(device_gpu, inference.output);
        rl_tools::malloc(device_gpu, inference.rng);
        init(device_gpu, inference.rng, 0);
        copy(device, device_gpu, model, inference.model);
#endif
        rl_tools::free(device, model);
    }
    // frame: 320x240 RGB of the canonical camera
    template <typename DEVICE, typename DEVICE_GPU>
    void detect(DEVICE& device, DEVICE_GPU& device_gpu, Inference<DEVICE_GPU>& inference, const unsigned char* frame, Detections& detections){
        for(int i = 0; i < CAMERA::HEIGHT*CAMERA::WIDTH*3; i++){
            inference.host_input[i] = normalize_pixel<typename Inference<DEVICE_GPU>::Pixel>(frame[i]/255.f);
        }
#ifdef __APPLE__
        metal_training::forward(*inference.graph, inference.host_input, inference.host_output);
#else
        cudaMemcpyAsync(data(inference.input), inference.host_input, sizeof(inference.host_input), cudaMemcpyHostToDevice, device_gpu.stream);
        evaluate(device_gpu, inference.model, inference.input, inference.output, inference.buffer, inference.rng, Mode<mode::Evaluation<>>{});
        cudaMemcpyAsync(inference.host_output, data(inference.output), sizeof(inference.host_output), cudaMemcpyDeviceToHost, device_gpu.stream);
        cudaStreamSynchronize(device_gpu.stream);
#endif
        decode(device, inference.host_output, detections);
    }
}
