#include "metal_detector.h"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <cstdio>
#include <functional>

extern "C" const char openrace_degradation[];

namespace metal_training{
    using namespace rl_tools::racing::detector;
    using Node = MPSGraphTensor*;
    using Feeds = NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>*;

    void report_thermal_pressure(){
        @autoreleasepool{
            static auto previous = NSProcessInfoThermalStateNominal;
            const auto state = NSProcessInfo.processInfo.thermalState;
            if(state != previous && state >= NSProcessInfoThermalStateSerious){
                std::fprintf(stderr, "macOS reports %s thermal pressure. CPU and GPU throughput may drop.\n", state == NSProcessInfoThermalStateCritical ? "critical" : "serious");
            }
            previous = state;
        }
    }

    static size_t elements(Node tensor){
        size_t count = 1;
        for(NSNumber* n in tensor.shape) count *= n.unsignedIntegerValue;
        return count;
    }
    struct Graph{
        MPSGraph* graph = [MPSGraph new];
        id<MTLCommandQueue> queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
        Feeds feeds = [NSMutableDictionary dictionary], backward_feeds, next_batch_feeds;
        MPSCommandBuffer* pending = nil;
        Feeds predictions = [NSMutableDictionary dictionary], gradients = [NSMutableDictionary dictionary];
        NSMutableArray<MPSGraphTensor*>* parameters = [NSMutableArray array];
        NSMutableArray<MPSGraphTensor*>* targets = [NSMutableArray array];
        std::vector<std::function<void()>> inputs;
        std::vector<std::function<void(const float*)>> outputs;
        std::vector<const float*> gradient_data;
        Node image = nil, prediction = nil, derivative = nil;
        float *image_data = nullptr, *prediction_data = nullptr, *derivative_data = nullptr;
        id<MTLBuffer> image_buffer, frame_buffer, settings;
        id<MTLComputePipelineState> augmentation;
        const bool training;

        explicit Graph(bool train): training(train){
            if(!queue) throw std::runtime_error("Metal device unavailable");
        }

        Node placeholder(MPSShape* shape){
            return [graph placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
        }
        // Tensor data retains its shared buffer. Reuse the bindings for every minibatch.
        float* bind(Feeds tensors, Node node){
            id<MTLBuffer> buffer = [queue.device newBufferWithLength:elements(node)*sizeof(float) options:MTLResourceStorageModeShared];
            if(!buffer) throw std::runtime_error("Metal buffer allocation failed");
            if(node == image) image_buffer = buffer;
            tensors[node] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:node.shape dataType:MPSDataTypeFloat32];
            return static_cast<float*>(buffer.contents);
        }
        template<typename Tensor>
        Node input(Tensor& tensor, MPSShape* shape){
            Node node = placeholder(shape);
            float* dst = bind(feeds, node);
            inputs.emplace_back([dst, &tensor](){
                std::copy_n(rl_tools::data(tensor), Tensor::SPEC::SIZE, dst);
            });
            return node;
        }
        template<typename Parameter>
        Node parameter(Parameter& p, MPSShape* shape){
            Node node = input(p.parameters, shape);
            [parameters addObject:node];
            outputs.emplace_back([&p](const float* values){
                std::copy_n(values, decltype(p.gradient)::SPEC::SIZE, rl_tools::data(p.gradient));
            });
            return node;
        }
        template<typename Tensor>
        Node statistic(Tensor& running, Node batch, float momentum){
            if(!training){
                return input(running, @[@(Tensor::SPEC::SIZE)]);
            }
            [targets addObject:batch];
            statistics.emplace_back([&running, momentum](const float* values){
                auto* dst = rl_tools::data(running);
                for(size_t i = 0; i < Tensor::SPEC::SIZE; i++){
                    dst[i] += momentum*(values[i] - dst[i]);
                }
            });
            return batch;
        }
        std::vector<std::function<void(const float*)>> statistics;

        template<typename Layer>
        Node convolution(Node x, Layer& layer){
            using S = typename Layer::SPEC;
            auto desc = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:S::STRIDE_W strideInY:S::STRIDE_H dilationRateInX:1 dilationRateInY:1 groups:1 paddingLeft:S::PADDING_W paddingRight:S::PADDING_W paddingTop:S::PADDING_H paddingBottom:S::PADDING_H paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
            Node w = parameter(layer.weights, @[@(S::OUTPUT_CHANNELS), @(S::KERNEL_HEIGHT), @(S::KERNEL_WIDTH), @(S::INPUT_CHANNELS)]);
            w = [graph transposeTensor:w permutation:@[@1,@2,@3,@0] name:nil];
            // Match the detector's bfloat16 weights and activations. Keep reductions and normalization in float32.
            if(@available(macOS 14.0, *)){
                if([queue.device supportsFamily:MTLGPUFamilyApple9]){
                    x = [graph castTensor:x toType:MPSDataTypeBFloat16 name:nil];
                    w = [graph castTensor:w toType:MPSDataTypeBFloat16 name:nil];
                }
            }
            x = [graph convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
            if(x.dataType != MPSDataTypeFloat32) x = [graph castTensor:x toType:MPSDataTypeFloat32 name:nil];
            MPSShape* channels = @[@(S::OUTPUT_CHANNELS)];
            x = [graph additionWithPrimaryTensor:x secondaryTensor:parameter(layer.biases, channels) name:nil];
            if constexpr(S::NORMALIZATION == rl_tools::nn::layers::conv2d::Normalization::BATCH_NORM){
                auto axes = @[@0,@1,@2];
                Node mean = statistic(layer.norm.running_mean, training ? [graph meanOfTensor:x axes:axes name:nil] : nil, S::BN_MOMENTUM);
                Node variance = statistic(layer.norm.running_var, training ? [graph varianceOfTensor:x meanTensor:mean axes:axes name:nil] : nil, S::BN_MOMENTUM);
                // Compute the scale once per channel. This avoids the expensive elementwise parameter gradients of MPSGraph's normalization op.
                Node gamma = parameter(layer.norm.gamma, channels);
                Node beta = parameter(layer.norm.beta, channels);
                Node epsilon = [graph constantWithScalar:S::NORM_EPSILON dataType:MPSDataTypeFloat32];
                Node inv_std = [graph reciprocalSquareRootWithTensor:[graph additionWithPrimaryTensor:variance secondaryTensor:epsilon name:nil] name:nil];
                Node scale = [graph multiplicationWithPrimaryTensor:gamma secondaryTensor:inv_std name:nil];
                Node centered = [graph subtractionWithPrimaryTensor:x secondaryTensor:mean name:nil];
                x = [graph multiplicationWithPrimaryTensor:centered secondaryTensor:scale name:nil];
                x = [graph additionWithPrimaryTensor:x secondaryTensor:beta name:nil];
            }
            if constexpr(S::ACTIVATION_FUNCTION == rl_tools::nn::activation_functions::ActivationFunction::RELU){
                x = [graph reLUWithTensor:x name:nil];
            }
            return x;
        }
        template<typename S>
        Node convolution(Node x, rl_tools::nn::layers::resnet_block::LayerGradient<S>& layer){
            Node residual = convolution(convolution(x, layer.conv1), layer.conv2);
            return [graph reLUWithTensor:[graph additionWithPrimaryTensor:x secondaryTensor:residual name:nil] name:nil];
        }
        template<size_t... I>
        Node network(Model& model, std::index_sequence<I...>){
            Node x = image;
            ((x = convolution(x, rl_tools::nn_models::sequential::layer<I>(model))), ...);
            return x;
        }
        Graph(Model& model, int batch, bool train): Graph(train){
            image = placeholder(@[@(batch), @(CAMERA::HEIGHT), @(CAMERA::WIDTH), @3]);
            prediction = network(model, std::make_index_sequence<Model::SPEC::NUM_LAYERS>{});
            prepare(@[@0,@1,@2,@3]);
        }
        Graph(size_t batch, const Dense (&layers)[3]): Graph(layers[0].weight_gradient != nullptr){
            image = placeholder(@[@(batch), @(layers[0].inputs)]);
            prediction = mlp(image, layers);
            prepare(@[@0,@1]);
        }
        Node mlp(Node x, const Dense (&layers)[3]){
            for(const auto& layer: layers){
                Node weights = dense_parameter(layer.weights, layer.weight_gradient, @[@(layer.outputs), @(layer.inputs)]);
                Node bias = dense_parameter(layer.biases, layer.bias_gradient, @[@(layer.outputs)]);
                Node transpose = [graph transposeTensor:weights dimension:0 withDimension:1 name:nil];
                x = [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:transpose name:nil];
                x = [graph additionWithPrimaryTensor:x secondaryTensor:bias name:nil];
                if(&layer != &layers[2]) x = [graph reLUWithTensor:x name:nil];
            }
            return x;
        }
        Node dense_parameter(const float* values, float* gradient, MPSShape* shape){
            Node node = placeholder(shape);
            size_t count = elements(node);
            float* dst = bind(feeds, node);
            inputs.emplace_back([dst, values, count](){ std::copy_n(values, count, dst); });
            if(gradient){
                [parameters addObject:node];
                outputs.emplace_back([gradient, count](const float* data){ std::copy_n(data, count, gradient); });
            }
            return node;
        }
        // Differentiate the dot product with the upstream gradient supplied by RLtools.
        void prepare(MPSShape* axes){
            image_data = bind(feeds, image);
            prediction_data = bind(predictions, prediction);
            if(!training) return;
            backward_feeds = [feeds mutableCopy];
            derivative = placeholder(prediction.shape);
            derivative_data = bind(backward_feeds, derivative);
            Node product = [graph multiplicationWithPrimaryTensor:prediction secondaryTensor:derivative name:nil];
            Node loss = [graph reductionSumWithTensor:product axes:axes name:nil];
            differentiate(loss);
        }
        void differentiate(Node loss){
            auto derivatives = [graph gradientForPrimaryTensor:loss withTensors:parameters name:nil];
            for(Node p in parameters) [targets addObject:derivatives[p]];
            for(Node target in targets) gradient_data.push_back(bind(gradients, target));
            outputs.insert(outputs.begin(), statistics.begin(), statistics.end());
        }
    };
    PPOBatch build_ppo(size_t batch, const Dense (&actor)[3], const Dense (&critic)[3], float* log_std, float* d_log_std, float clip, float entropy){
        @autoreleasepool{
            PPOBatch data;
            data.graph = std::make_shared<Graph>(true);
            auto& g = *data.graph;
            auto graph = g.graph;
            g.next_batch_feeds = [NSMutableDictionary dictionary];
            const auto input = [&](float* PPOInputs::*field, size_t cols){
                Node x = g.placeholder(@[@(batch), @(cols)]);
                data.inputs[0].*field = g.bind(g.feeds, x);
                data.inputs[1].*field = g.bind(g.next_batch_feeds, x);
                return x;
            };
            const auto scalar = [&](float v){ return [graph constantWithScalar:v dataType:MPSDataTypeFloat32]; };
            const auto add = [&](Node a, Node b){ return [graph additionWithPrimaryTensor:a secondaryTensor:b name:nil]; };
            const auto sub = [&](Node a, Node b){ return [graph subtractionWithPrimaryTensor:a secondaryTensor:b name:nil]; };
            const auto mul = [&](Node a, Node b){ return [graph multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; };
            const auto sq = [&](Node x){ return [graph squareWithTensor:x name:nil]; };
            const auto sum = [&](Node x){ return [graph reductionSumWithTensor:x axes:@[@0, @1] name:nil]; };
            const size_t actions = actor[2].outputs;
            Node mean = g.mlp(input(&PPOInputs::observations, actor[0].inputs), actor);
            Node value = g.mlp(input(&PPOInputs::privileged, critic[0].inputs), critic);
            Node log_sigma = g.dense_parameter(log_std, d_log_std, @[@1, @(actions)]);
            Node sigma = [graph exponentWithTensor:log_sigma name:nil];
            Node z = [graph divisionWithPrimaryTensor:sub(input(&PPOInputs::actions, actions), mean) secondaryTensor:sigma name:nil];
            Node log_prob = sub(sub(scalar(-0.5f*std::log(2.f*M_PI)), log_sigma), mul(scalar(0.5f), sq(z)));
            Node joint = [graph reductionSumWithTensor:log_prob axes:@[@1] name:nil];
            Node ratio = [graph exponentWithTensor:sub(joint, input(&PPOInputs::log_probs, 1)) name:nil];
            Node a = input(&PPOInputs::advantages, 1);
            // min(ratio * A, clamp(ratio, 1-e, 1+e) * A) for either sign of A.
            Node bound = add(a, mul(scalar(clip), [graph absoluteWithTensor:a name:nil]));
            Node surrogate = [graph minimumWithPrimaryTensor:mul(ratio, a) secondaryTensor:bound name:nil];
            Node error = sub(value, input(&PPOInputs::targets, 1));
            Node objective = sub(mul(scalar(0.5f), sq(error)), surrogate);
            Node loss = sub(mul(scalar(1.f/batch), sum(objective)), mul(scalar(entropy), sum(log_sigma)));
            g.differentiate(loss);
            // Only the rollout inputs alternate. Both slots use the latest parameters and the same gradient buffers.
            for(Node p in g.parameters) g.next_batch_feeds[p] = g.feeds[p];
            return data;
        }
    }
    void start_gradients(PPOBatch& batch, size_t slot){
        @autoreleasepool{
            auto& g = *batch.graph;
            for(auto& input: g.inputs) input();
            auto feeds = slot == 0 ? g.feeds : g.next_batch_feeds;
            g.pending = [MPSCommandBuffer commandBufferFromCommandQueue:g.queue];
            [g.graph encodeToCommandBuffer:g.pending feeds:feeds targetOperations:nil resultsDictionary:g.gradients executionDescriptor:nil];
            [g.pending commit];
        }
    }
    void finish_gradients(PPOBatch& batch){
        @autoreleasepool{
            auto& g = *batch.graph;
            [g.pending waitUntilCompleted];
            if(g.pending.error) throw std::runtime_error(g.pending.error.localizedDescription.UTF8String);
            g.pending = nil;
            for(size_t i = 0; i < g.outputs.size(); i++) g.outputs[i](g.gradient_data[i]);
        }
    }
    std::shared_ptr<Graph> build(size_t batch, const Dense (&layers)[3]){
        @autoreleasepool{
            return std::make_shared<Graph>(batch, layers);
        }
    }
    std::shared_ptr<Graph> build(Model& model, int batch, bool training){
        @autoreleasepool{
            return std::make_shared<Graph>(model, batch, training);
        }
    }
    // Flight weights and running statistics never change. Upload them once outside the control loop.
    std::shared_ptr<Graph> build_inference(Model& model){
        @autoreleasepool{
            auto graph = build(model, 1, false);
            for(auto& input: graph->inputs) input();
            graph->inputs.clear();
            graph->outputs.clear();
            return graph;
        }
    }
    unsigned* frames(Graph& g){
        @autoreleasepool{
            if(!g.frame_buffer){
                const size_t batch = g.image.shape[0].unsignedIntegerValue;
                g.frame_buffer = [g.queue.device newBufferWithLength:batch*CAMERA::WIDTH*CAMERA::HEIGHT*sizeof(unsigned) options:MTLResourceStorageModeShared];
                g.settings = [g.queue.device newBufferWithLength:batch*sizeof(Degradation) options:MTLResourceStorageModeShared];
                if(!g.frame_buffer || !g.settings) throw std::runtime_error("Metal frame allocation failed");
                NSError* error = nil;
                auto library = [g.queue.device newLibraryWithSource:[NSString stringWithUTF8String:openrace_degradation] options:nil error:&error];
                if(!library) throw std::runtime_error(error.localizedDescription.UTF8String);
                g.augmentation = [g.queue.device newComputePipelineStateWithFunction:[library newFunctionWithName:@"degrade"] error:&error];
                if(!g.augmentation) throw std::runtime_error(error.localizedDescription.UTF8String);
            }
            return static_cast<unsigned*>(g.frame_buffer.contents);
        }
    }
    const float* degrade(Graph& g, const Sample* samples){
        @autoreleasepool{
            const size_t batch = g.image.shape[0].unsignedIntegerValue;
            auto* parameters = static_cast<Degradation*>(g.settings.contents);
            for(size_t i = 0; i < batch; i++) parameters[i] = samples[i].degradation;
            auto command = [g.queue commandBuffer];
            auto encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:g.augmentation];
            [encoder setBuffer:g.frame_buffer offset:0 atIndex:0];
            [encoder setBuffer:g.settings offset:0 atIndex:1];
            [encoder setBuffer:g.image_buffer offset:0 atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(CAMERA::WIDTH, CAMERA::HEIGHT, batch) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if(command.error) throw std::runtime_error(command.error.localizedDescription.UTF8String);
            return g.image_data;
        }
    }
    void forward(Graph& g, const float* inputs, float* predictions){
        @autoreleasepool{
            if(inputs != g.image_data) std::copy_n(inputs, elements(g.image), g.image_data);
            for(auto& input: g.inputs) input();
            [g.graph runWithMTLCommandQueue:g.queue feeds:g.feeds targetOperations:nil resultsDictionary:g.predictions];
            std::copy_n(g.prediction_data, elements(g.prediction), predictions);
        }
    }
    // Backpropagation reuses the inputs and weights of the preceding forward pass.
    void backward(Graph& g, const float* output_gradient){
        @autoreleasepool{
            std::copy_n(output_gradient, elements(g.derivative), g.derivative_data);
            [g.graph runWithMTLCommandQueue:g.queue feeds:g.backward_feeds targetOperations:nil resultsDictionary:g.gradients];
            for(size_t i = 0; i < g.outputs.size(); i++) g.outputs[i](g.gradient_data[i]);
        }
    }
}
