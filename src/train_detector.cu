#include "detector_includes.h"
#include "rooms.h"
#include <stb_image_write.h>
#include <chrono>

namespace rlt = rl_tools;
namespace detector = rlt::racing::detector;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<rlt::hyperlux::device::Specification<rlt::devices::DefaultCUDASpecification, DEVICE>>;
using TI = config::TI;
using config::CAMERA;

namespace training{
    constexpr TI ROOMS = 40, ROOMS_PER_BATCH = 4, CAMERAS = 8, BATCH = ROOMS_PER_BATCH*CAMERAS;
    constexpr TI VALIDATION_ROOMS = 8, FIRST_VALIDATION_ROOM = 150;
    constexpr TI REAL = 12; // of the batch are pictures of the real camera, if there are any
    constexpr int STEPS = 2700;
    constexpr float LEARNING_RATE = 2e-3;
    constexpr int WARMUP = 50, RAMP = 500; // the image degradation grows over the first RAMP steps
    struct ADAM: rlt::nn::optimizers::adam::DEFAULT_PARAMETERS_TENSORFLOW<detector::TYPE_POLICY>{
        static constexpr float ALPHA = LEARNING_RATE;
    };
}
using namespace training;
using MODEL = detector::MODEL<rlt::nn::capability::Gradient<rlt::nn::parameters::Adam>, BATCH>;
using OPTIMIZER = rlt::nn::optimizers::Adam<rlt::nn::optimizers::adam::Specification<detector::TYPE_POLICY, TI, ADAM, true>>;
using INFERENCE_CPU = detector::MODEL<rlt::nn::capability::Forward<>, 1>;
using LAYOUT = rlt::racing::Layout<float, config::COURSE::GATES>;

template <typename ROOMS_TYPE>
void render_batch(DEVICE_GPU& device, ROOMS_TYPE& rooms, const LAYOUT* layouts, detector::Sample* samples, unsigned* frames, const TI* selection, unsigned seed, float strength){
    for(TI k = 0; k < ROOMS_PER_BATCH; k++){
        auto& renderer = *rooms.renderers[selection[k]];
        detector::sample_views_kernel<<<1, CAMERAS, 0, device.stream>>>(rlt::devices::cuda::TAG<DEVICE_GPU, true>{}, samples, rlt::data(rlt::cameras_open(device, renderer)), rlt::data(rlt::cameras_close(device, renderer)), layouts, rooms.sites[selection[k]], (int)selection[k], (int)CAMERAS, (int)(k*CAMERAS), seed, strength);
        rlt::render_launch(device, renderer);
        cudaMemcpyAsync(frames + k*CAMERAS*CAMERA::WIDTH*CAMERA::HEIGHT, rlt::data(rlt::output(device, renderer, rlt::hyperlux::outputs::RGB<>{})), CAMERAS*CAMERA::WIDTH*CAMERA::HEIGHT*sizeof(unsigned), cudaMemcpyDeviceToDevice, device.stream);
    }
}
detector::Metrics summarize(const detector::Metrics* device_metrics, std::vector<detector::Metrics>& host){
    cudaMemcpy(host.data(), device_metrics, host.size()*sizeof(detector::Metrics), cudaMemcpyDeviceToHost);
    detector::Metrics sum = {0, 0, 0, 0, 0, 0};
    for(const auto& m: host){
        sum.presence_loss += m.presence_loss;
        sum.offset_loss += m.offset_loss;
        sum.positives += m.positives;
        sum.hits += m.hits;
        sum.false_alarms += m.false_alarms;
        sum.squared_error += m.squared_error;
    }
    return sum;
}

int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc != 3 && argc != 5){
        std::cerr << "Usage: " << argv[0] << " output-directory seed [detector.tar to start from and a file of labelled real pictures (detector::RealFrame)]\n";
        return 2;
    }
    const std::string output_path = argv[1];
    const unsigned seed = std::stoul(argv[2]);
    std::filesystem::create_directories(output_path);
    const auto start = std::chrono::steady_clock::now();
    const auto seconds = [&](){ return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    DEVICE_GPU device_gpu;
    auto& device = device_gpu.rendering;
    init(device);
    init(device_gpu);
    device.logger.verbosity = devices::logging::Verbosity::warning;

    auto rooms = std::make_unique<racing::scene::Rooms<TI, CAMERAS, ROOMS>>();
    racing::scene::malloc(device, *rooms, (TI)0, seed);
    auto validation_rooms = std::make_unique<racing::scene::Rooms<TI, CAMERAS, VALIDATION_ROOMS>>();
    racing::scene::malloc(device, *validation_rooms, FIRST_VALIDATION_ROOM, seed + 1);
    std::cout << "rooms ready after " << seconds() << " s" << std::endl;

    LAYOUT *layouts, *validation_layouts;
    detector::Sample* samples;
    unsigned* frames;
    detector::Metrics* metrics;
    cudaMalloc(&layouts, ROOMS*sizeof(LAYOUT));
    cudaMalloc(&validation_layouts, VALIDATION_ROOMS*sizeof(LAYOUT));
    cudaMalloc(&samples, BATCH*sizeof(detector::Sample));
    cudaMalloc(&frames, BATCH*CAMERA::WIDTH*CAMERA::HEIGHT*sizeof(unsigned));
    cudaMalloc(&metrics, BATCH*detector::ROWS*detector::COLUMNS*sizeof(detector::Metrics));
    cudaMemcpy(layouts, rooms->layouts.data(), ROOMS*sizeof(LAYOUT), cudaMemcpyHostToDevice);
    cudaMemcpy(validation_layouts, validation_rooms->layouts.data(), VALIDATION_ROOMS*sizeof(LAYOUT), cudaMemcpyHostToDevice);
    std::vector<detector::Metrics> host_metrics(BATCH*detector::ROWS*detector::COLUMNS);

    typename DEVICE::SPEC::RANDOM::ENGINE<> rng;
    init(device, rng, seed);
    typename DEVICE_GPU::SPEC::RANDOM::ENGINE<> rng_gpu;
    malloc(device_gpu, rng_gpu);
    init(device_gpu, rng_gpu, seed);
    INFERENCE_CPU model_cpu;
    malloc(device, model_cpu);
    init_weights(device, model_cpu, rng);
    MODEL model;
    typename MODEL::template Buffer<true> buffer;
    malloc(device_gpu, model);
    malloc(device_gpu, buffer);
    detector::RealFrame* real = nullptr;
    int n_real = 0;
    if(argc == 5){
        load_model(device, model_cpu, "detector", argv[3]);
        std::ifstream file(argv[4], std::ios::binary);
        const std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        n_real = bytes.size()/sizeof(detector::RealFrame);
        if(n_real == 0 || bytes.size() % sizeof(detector::RealFrame) != 0){
            throw std::runtime_error(std::string("No labelled pictures in ") + argv[4]);
        }
        cudaMalloc(&real, bytes.size());
        cudaMemcpy(real, bytes.data(), bytes.size(), cudaMemcpyHostToDevice);
        std::cout << n_real << " real pictures" << std::endl;
    }
    copy(device, device_gpu, model_cpu, model);
    OPTIMIZER optimizer, optimizer_cpu;
    malloc(device_gpu, optimizer);
    malloc(device, optimizer_cpu);
    init(device_gpu, optimizer);
    init(device, optimizer_cpu);
    reset_optimizer_state(device_gpu, optimizer, model);
    Tensor<tensor::Specification<detector::T, TI, typename MODEL::INPUT_SHAPE>> input;
    Tensor<tensor::Specification<detector::T, TI, typename MODEL::OUTPUT_SHAPE>> output, d_output;
    malloc(device_gpu, input);
    malloc(device_gpu, output);
    malloc(device_gpu, d_output);
    const dim3 image_grid(CAMERA::WIDTH/16, CAMERA::HEIGHT/16, BATCH), image_block(16, 16);
    const dim3 cell_grid((detector::ROWS*detector::COLUMNS + 63)/64, BATCH);
    const devices::cuda::TAG<DEVICE_GPU, true> tag{};
    const auto validate = [&](float strength, const char* name){
        int marks = 0, missed = 0, detected = 0, outliers = 0;
        std::vector<float> errors;
        double reported_variance = 0;
        constexpr int BATCHES = 16;
        for(int batch_i = 0; batch_i < BATCHES; batch_i++){
            TI selection[ROOMS_PER_BATCH];
            for(TI k = 0; k < ROOMS_PER_BATCH; k++){
                selection[k] = (batch_i*ROOMS_PER_BATCH + k) % VALIDATION_ROOMS;
            }
            render_batch(device_gpu, *validation_rooms, validation_layouts, samples, frames, selection, 0x40000000u + batch_i, strength);
            detector::degrade_kernel<<<image_grid, image_block, 0, device_gpu.stream>>>(tag, frames, samples, data(input), (int)BATCH);
            evaluate(device_gpu, model, input, output, buffer, rng_gpu, Mode<mode::Evaluation<>>{});
            cudaStreamSynchronize(device_gpu.stream);
            std::vector<detector::T> host_output(BATCH*detector::ROWS*detector::COLUMNS*detector::CLASSES*detector::FIELDS);
            std::vector<detector::Sample> host_samples(BATCH);
            cudaMemcpy(host_output.data(), data(output), host_output.size()*sizeof(detector::T), cudaMemcpyDeviceToHost);
            cudaMemcpy(host_samples.data(), samples, BATCH*sizeof(detector::Sample), cudaMemcpyDeviceToHost);
            std::vector<detector::Detections> all_detections(BATCH);
            for(TI image_i = 0; image_i < BATCH; image_i++){
                auto& detections = all_detections[image_i];
                detector::decode(device, host_output.data() + image_i*detector::ROWS*detector::COLUMNS*detector::CLASSES*detector::FIELDS, detections);
                const auto& truth = host_samples[image_i].marks;
                std::vector<bool> found(config::COURSE::MARKS, false);
                for(int k = 0; k < detections.n; k++){
                    const auto& d = detections.marks[k];
                    int best = -1;
                    float best_squared = 8*8;
                    for(int mark_i = 0; mark_i < config::COURSE::MARKS; mark_i++){
                        const float dx = d.pixel[0] - truth.pixel[mark_i][0], dy = d.pixel[1] - truth.pixel[mark_i][1];
                        if(truth.in_image[mark_i] && racing::mark_class(mark_i) == d.mark_class && dx*dx + dy*dy < best_squared){
                            best_squared = dx*dx + dy*dy;
                            best = mark_i;
                        }
                    }
                    detected++;
                    if(best >= 0){
                        found[best] = true;
                        errors.push_back(best_squared);
                        reported_variance += d.std*d.std;
                    }
                    else{
                        outliers++;
                    }
                }
                for(int mark_i = 0; mark_i < config::COURSE::MARKS; mark_i++){
                    if(truth.visible[mark_i]){
                        marks++;
                        missed += !found[mark_i];
                    }
                }
            }
            if(batch_i == 0){
                std::vector<detector::T> host_input(BATCH*CAMERA::WIDTH*CAMERA::HEIGHT*3);
                cudaMemcpy(host_input.data(), data(input), host_input.size()*sizeof(detector::T), cudaMemcpyDeviceToHost);
                constexpr int TILES = 4;
                std::vector<unsigned char> sheet(TILES*TILES*CAMERA::WIDTH*CAMERA::HEIGHT*3);
                for(int tile = 0; tile < TILES*TILES; tile++){
                    const int image_i = tile*BATCH/(TILES*TILES);
                    const auto plot = [&](int x, int y, int r, int g, int b){
                        if(x >= 0 && x < CAMERA::WIDTH && y >= 0 && y < CAMERA::HEIGHT){
                            unsigned char* p = sheet.data() + (((tile/TILES)*CAMERA::HEIGHT + y)*TILES*CAMERA::WIDTH + (tile % TILES)*CAMERA::WIDTH + x)*3;
                            p[0] = r;
                            p[1] = g;
                            p[2] = b;
                        }
                    };
                    for(int y = 0; y < CAMERA::HEIGHT; y++){
                        for(int x = 0; x < CAMERA::WIDTH; x++){
                            const auto* p = host_input.data() + (((size_t)image_i*CAMERA::HEIGHT + y)*CAMERA::WIDTH + x)*3;
                            plot(x, y, 255*((float)p[0]/4 + 0.45f), 255*((float)p[1]/4 + 0.45f), 255*((float)p[2]/4 + 0.45f));
                        }
                    }
                    const auto& marks = host_samples[image_i].marks;
                    for(int mark_i = 0; mark_i < config::COURSE::MARKS; mark_i++){
                        if(marks.visible[mark_i]){
                            for(int k = -4; k <= 4; k++){
                                plot(marks.pixel[mark_i][0] + k, marks.pixel[mark_i][1], 0, 255, 0);
                                plot(marks.pixel[mark_i][0], marks.pixel[mark_i][1] + k, 0, 255, 0);
                            }
                        }
                    }
                    const auto& detections = all_detections[image_i];
                    for(int k = 0; k < detections.n; k++){
                        for(int j = -4; j <= 4; j++){
                            plot(detections.marks[k].pixel[0] + j, detections.marks[k].pixel[1] + j, 255, detections.marks[k].mark_class*255, 255);
                            plot(detections.marks[k].pixel[0] + j, detections.marks[k].pixel[1] - j, 255, detections.marks[k].mark_class*255, 255);
                        }
                    }
                }
                stbi_write_png((output_path + "/validation-" + name + ".png").c_str(), TILES*CAMERA::WIDTH, TILES*CAMERA::HEIGHT, 3, sheet.data(), 0);
            }
        }
        std::sort(errors.begin(), errors.end());
        double squared = 0;
        for(float e: errors){
            squared += e;
        }
        const double miss_rate = (double)missed/marks, outliers_per_frame = (double)outliers/(BATCHES*BATCH), pixel_std = std::sqrt(squared/errors.size()/2);
        std::cout << "validation " << name << ": missed marks " << miss_rate << ", outliers per frame " << outliers_per_frame << " of " << (double)detected/(BATCHES*BATCH) << " detections, pixel std per axis " << pixel_std << " (reported " << std::sqrt(reported_variance/errors.size()) << "), median error " << std::sqrt(errors[errors.size()/2]) << " px" << std::endl;
        metra::log(std::string("drone-racing/detector/") + name + "/miss-rate", miss_rate);
        metra::log(std::string("drone-racing/detector/") + name + "/outliers-per-frame", outliers_per_frame);
        metra::log(std::string("drone-racing/detector/") + name + "/pixel-std", pixel_std);
    };
    std::mt19937 order(seed);
    Mode<mode::Default<>> mode;
    for(int step_i = 0; step_i < STEPS; step_i++){
        TI selection[ROOMS_PER_BATCH];
        for(auto& room: selection){
            room = order() % ROOMS;
        }
        const float strength = std::min(1.f, 0.3f + 0.7f*step_i/RAMP);
        render_batch(device_gpu, *rooms, layouts, samples, frames, selection, seed*1000003u + step_i, strength);
        if(n_real > 0){
            detector::real_frames_kernel<<<dim3(CAMERA::WIDTH/16, CAMERA::HEIGHT/16, REAL), image_block, 0, device_gpu.stream>>>(tag, real, n_real, frames, samples, (int)(BATCH - REAL), (int)REAL, seed*1000003u + step_i, strength);
        }
        detector::degrade_kernel<<<image_grid, image_block, 0, device_gpu.stream>>>(tag, frames, samples, data(input), (int)BATCH);
        const float progress = (float)step_i/STEPS;
        get_ref(device, optimizer_cpu.parameters, (TI)0).alpha = LEARNING_RATE*std::min(1.f, (step_i + 1.f)/WARMUP)*(0.02f + 0.98f*(1 + std::cos(math::PI<float>*progress))/2);
        copy(device, device_gpu, optimizer_cpu.parameters, optimizer.parameters);
        zero_gradient(device_gpu, model);
        forward(device_gpu, model, input, buffer, rng_gpu, mode);
        auto prediction = rl_tools::output(device_gpu, model);
        detector::loss_kernel<<<cell_grid, 64, 0, device_gpu.stream>>>(tag, data(prediction), samples, data(d_output), metrics, (int)BATCH);
        backward(device_gpu, model, input, d_output, buffer);
        step(device_gpu, optimizer, model);
        if((step_i + 1) % 200 == 0){
            cudaStreamSynchronize(device_gpu.stream);
            const auto m = summarize(metrics, host_metrics);
            std::cout << "step " << step_i + 1 << " t " << seconds() << " s, presence loss " << m.presence_loss/BATCH << ", offset loss " << m.offset_loss/m.positives << ", recall " << m.hits/m.positives << ", false cells per frame " << m.false_alarms/BATCH << ", pixel rmse " << std::sqrt(m.squared_error/m.positives/2) << std::endl;
        }
    }
    cudaStreamSynchronize(device_gpu.stream);
    copy(device_gpu, device, model, model_cpu);
    save_model(device, model_cpu, "detector", output_path + "/detector.tar");
    const double training_seconds = seconds();
    std::cout << "training took " << training_seconds << " s for " << STEPS*BATCH << " frames" << std::endl;
    metra::log("drone-racing/detector/training-seconds", training_seconds);
    validate(0.f, "clean");
    validate(1.f, "degraded");
}
