#include "metal_detector.h"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <functional>

namespace metal_training{
    using namespace rl_tools::racing::detector;
    using Node = MPSGraphTensor*;
    using Feeds = NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>*;

    static size_t elements(Node tensor){
        size_t count = 1;
        for(NSNumber* n in tensor.shape) count *= n.unsignedIntegerValue;
        return count;
    }
    struct Graph{
        MPSGraph* graph = [MPSGraph new];
        id<MTLCommandQueue> queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
        MPSGraphDevice* device;
        NSMutableArray<MPSGraphTensor*>* parameters = [NSMutableArray array];
        NSMutableArray<MPSGraphTensor*>* targets = [NSMutableArray array];
        std::vector<std::function<void(Feeds)>> inputs;
        std::vector<std::function<void(const float*)>> outputs;
        Node image, prediction, derivative;
        const bool training;

        explicit Graph(bool train): training(train){
            if(!queue) throw std::runtime_error("Metal device unavailable");
            device = [MPSGraphDevice deviceWithMTLDevice:queue.device];
        }

        Node placeholder(MPSShape* shape){
            return [graph placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
        }
        void feed(Feeds feeds, Node node, const float* values, size_t count){
            NSData* bytes = [NSData dataWithBytes:values length:count*sizeof(float)];
            feeds[node] = [[MPSGraphTensorData alloc] initWithDevice:device data:bytes shape:node.shape dataType:MPSDataTypeFloat32];
        }
        template<typename Tensor>
        Node input(Tensor& tensor, MPSShape* shape){
            Node node = placeholder(shape);
            inputs.emplace_back([this, node, &tensor](Feeds feeds){
                const auto* values = rl_tools::data(tensor);
                constexpr size_t count = Tensor::SPEC::SIZE;
                if constexpr(std::is_same_v<typename Tensor::T, float>){
                    feed(feeds, node, values, count);
                }
                else{
                    std::vector<float> copy(values, values + count);
                    feed(feeds, node, copy.data(), count);
                }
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
            x = [graph convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
            MPSShape* channels = @[@(S::OUTPUT_CHANNELS)];
            x = [graph additionWithPrimaryTensor:x secondaryTensor:parameter(layer.biases, channels) name:nil];
            if constexpr(S::NORMALIZATION == rl_tools::nn::layers::conv2d::Normalization::BATCH_NORM){
                auto axes = @[@0,@1,@2];
                Node mean = statistic(layer.norm.running_mean, training ? [graph meanOfTensor:x axes:axes name:nil] : nil, S::BN_MOMENTUM);
                Node variance = statistic(layer.norm.running_var, training ? [graph varianceOfTensor:x meanTensor:mean axes:axes name:nil] : nil, S::BN_MOMENTUM);
                x = [graph normalizationWithTensor:x meanTensor:mean varianceTensor:variance gammaTensor:parameter(layer.norm.gamma, channels) betaTensor:parameter(layer.norm.beta, channels) epsilon:S::NORM_EPSILON name:nil];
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
            if(training) differentiate(@[@0,@1,@2,@3]);
        }
        Graph(size_t batch, const Dense (&layers)[3]): Graph(true){
            image = placeholder(@[@(batch), @(layers[0].inputs)]);
            Node x = image;
            for(const auto& layer: layers){
                Node weights = dense_parameter(layer.weights, layer.weight_gradient, @[@(layer.outputs), @(layer.inputs)]);
                Node bias = dense_parameter(layer.biases, layer.bias_gradient, @[@(layer.outputs)]);
                Node transpose = [graph transposeTensor:weights dimension:0 withDimension:1 name:nil];
                x = [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:transpose name:nil];
                x = [graph additionWithPrimaryTensor:x secondaryTensor:bias name:nil];
                if(&layer != &layers[2]) x = [graph reLUWithTensor:x name:nil];
            }
            prediction = x;
            differentiate(@[@0,@1]);
        }
        Node dense_parameter(float* values, float* gradient, MPSShape* shape){
            Node node = placeholder(shape);
            [parameters addObject:node];
            size_t count = elements(node);
            inputs.emplace_back([this, node, values, count](Feeds feeds){ feed(feeds, node, values, count); });
            outputs.emplace_back([gradient, count](const float* data){ std::copy_n(data, count, gradient); });
            return node;
        }
        // Differentiate the dot product with the upstream gradient supplied by RLtools.
        void differentiate(MPSShape* axes){
            derivative = placeholder(prediction.shape);
            Node product = [graph multiplicationWithPrimaryTensor:prediction secondaryTensor:derivative name:nil];
            Node loss = [graph reductionSumWithTensor:product axes:axes name:nil];
            auto gradients = [graph gradientForPrimaryTensor:loss withTensors:parameters name:nil];
            for(Node p in parameters) [targets addObject:gradients[p]];
            outputs.insert(outputs.begin(), statistics.begin(), statistics.end());
        }
    };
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
            Feeds fixed = [NSMutableDictionary dictionary];
            for(auto& input: graph->inputs) input(fixed);
            graph->inputs.clear();
            graph->inputs.emplace_back([fixed](Feeds feeds){ [feeds addEntriesFromDictionary:fixed]; });
            graph->outputs.clear();
            return graph;
        }
    }
    // Backpropagation recomputes the forward pass. Only this second pass updates running statistics.
    static void execute(Graph& g, const float* values, float* predictions, const float* output_gradient){
        @autoreleasepool{
            Feeds feeds = [NSMutableDictionary dictionary];
            g.feed(feeds, g.image, values, elements(g.image));
            for(auto& input: g.inputs) input(feeds);
            if(output_gradient) g.feed(feeds, g.derivative, output_gradient, elements(g.derivative));
            auto targets = output_gradient ? g.targets : @[g.prediction];
            auto results = [g.graph runWithMTLCommandQueue:g.queue feeds:feeds targetTensors:targets targetOperations:nil];
            if(!results) throw std::runtime_error("MPSGraph execution failed");
            if(!output_gradient){
                [results[g.prediction].mpsndarray readBytes:predictions strideBytes:nil];
                return;
            }
            std::vector<float> buffer;
            for(size_t i = 0; i < targets.count; i++){
                Node target = targets[i];
                buffer.resize(elements(target));
                [results[target].mpsndarray readBytes:buffer.data() strideBytes:nil];
                g.outputs[i](buffer.data());
            }
        }
    }
    void forward(Graph& graph, const float* inputs, float* predictions){
        execute(graph, inputs, predictions, nullptr);
    }
    void backward(Graph& graph, const float* inputs, const float* output_gradient){
        execute(graph, inputs, nullptr, output_gradient);
    }
}
