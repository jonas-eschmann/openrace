#include "detector_includes.h"
#include "rooms.h"
#include <chrono>
#include <iostream>

// Closed loop in rooms the detector never saw: simulated vehicle -> ray-traced frame -> analog degradation -> detector -> estimator -> policy
namespace rlt = rl_tools;
namespace racing = rlt::racing;
namespace detector = rlt::racing::detector;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<rlt::hyperlux::device::Specification<rlt::devices::DefaultCUDASpecification, DEVICE>>;
using namespace config;
constexpr TI ROOMS = 8, CAMERAS = 8, DRONES = ROOMS*CAMERAS, FIRST_ROOM = 170;
constexpr int TICKS = 2000;
constexpr T HALF_SHUTTER = 0.7; // ticks

racing::Pose<T> pose_at(DEVICE& device, const ENVIRONMENT::Parameters& p, const ENVIRONMENT::State& s, T shift){
    racing::Pose<T> pose;
    T orientation[4];
    rlt::exposure_pose(device, s, p.latency + shift, pose.position, orientation);
    racing::quaternion_to_matrix(orientation, pose.rotation);
    return pose;
}
// how often marks are missed, by what makes them hard to see: the source of DetectorModel in environment.h
struct MissTable{
    const char* name;
    float width;
    int seen[10] = {}, missed[10] = {};
    void add(float value, bool found){
        const int bin = std::clamp((int)(value/width), 0, 9);
        seen[bin]++;
        missed[bin] += !found;
    }
    void print() const{
        std::printf("%s:", name);
        for(int bin = 0; bin < 10; bin++){
            if(seen[bin] > 100){
                std::printf(" %.2f:%.2f(%d)", bin*width, missed[bin]/(float)seen[bin], seen[bin]);
            }
        }
        std::printf("\n");
    }
};
int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc != 5){
        std::cerr << "Usage: " << argv[0] << " policy.tar detector.tar output-directory seed\n";
        return 2;
    }
    const std::string output_path = argv[3];
    const unsigned seed = std::stoul(argv[4]);
    std::filesystem::create_directories(output_path);
    DEVICE_GPU device_gpu;
    auto& device = device_gpu.rendering;
    init(device);
    init(device_gpu);
    device.logger.verbosity = devices::logging::Verbosity::warning;
    auto rooms = std::make_unique<racing::scene::Rooms<TI, CAMERAS, ROOMS>>();
    racing::scene::malloc(device, *rooms, FIRST_ROOM, seed + 77);

    typename DEVICE::SPEC::RANDOM::ENGINE<> rng;
    init(device, rng, seed);
    typename DEVICE_GPU::SPEC::RANDOM::ENGINE<> rng_gpu;
    malloc(device_gpu, rng_gpu);
    init(device_gpu, rng_gpu, seed);
    using DETECTOR_CPU = detector::MODEL<nn::capability::Forward<>, 1>;
    using DETECTOR_GPU = detector::MODEL<nn::capability::Forward<>, DRONES>;
    DETECTOR_CPU detector_cpu;
    DETECTOR_GPU detector_gpu;
    typename DETECTOR_GPU::template Buffer<true> detector_buffer;
    malloc(device, detector_cpu);
    load_model(device, detector_cpu, "detector", argv[2]);
    malloc(device_gpu, detector_gpu);
    malloc(device_gpu, detector_buffer);
    copy(device, device_gpu, detector_cpu, detector_gpu);
    Tensor<tensor::Specification<detector::T, TI, typename DETECTOR_GPU::INPUT_SHAPE>> input;
    Tensor<tensor::Specification<detector::T, TI, typename DETECTOR_GPU::OUTPUT_SHAPE>> output;
    malloc(device_gpu, input);
    malloc(device_gpu, output);
    using ACTOR = actor::FORWARD<1>;
    ACTOR policy;
    typename ACTOR::template Buffer<> policy_buffer;
    malloc(device, policy);
    malloc(device, policy_buffer);
    load_actor(device, policy, argv[1]);
    Tensor<tensor::Specification<T, TI, ACTOR::INPUT_SHAPE>> observation;
    Tensor<tensor::Specification<T, TI, ACTOR::OUTPUT_SHAPE>> action;
    malloc(device, observation);
    malloc(device, action);

    ENVIRONMENT environment;
    environment.hover_start = 1;
    environment.severity = 1;
    std::vector<ENVIRONMENT::Parameters> parameters(DRONES);
    std::vector<ENVIRONMENT::State> states(DRONES);
    std::vector<detector::Sample> samples(DRONES);
    std::vector<int> ended(DRONES, 0);
    detector::Noise lighting(seed, 12345);
    for(TI drone = 0; drone < DRONES; drone++){
        auto& p = parameters[drone];
        sample_initial_parameters(device, environment, p, rng);
        p.actual = rooms->layouts[drone/CAMERAS];
        p.surveyed = rooms->surveys[drone/CAMERAS];
        sample_initial_state(device, environment, p, states[drone], rng);
        states[drone].frame_phase = 0;
        samples[drone].degradation = detector::sample_degradation(lighting, 1);
    }
    racing::Mount<T> mount;
    nominal_mount<ENVIRONMENT_SPEC>(device, mount);
    detector::Sample* device_samples;
    unsigned* frames;
    cudaMalloc(&device_samples, DRONES*sizeof(detector::Sample));
    cudaMalloc(&frames, DRONES*CAMERA::WIDTH*CAMERA::HEIGHT*sizeof(unsigned));
    std::vector<detector::T> host_output(DRONES*detector::ROWS*detector::COLUMNS*detector::CLASSES*detector::FIELDS), first_image(CAMERA::WIDTH*CAMERA::HEIGHT*3);
    std::vector<hyperlux::Camera<float>> open(CAMERAS), close(CAMERAS);
    std::ofstream video(output_path + "/onboard.rgb", std::ios::binary), log(output_path + "/flight.csv");
    log << "tick,drone,x,y,z,ex,ey,ez,vx,vy,vz,passed,marks,crashed\n";
    MissTable by_range{"missed by range [m]", 0.25}, by_incidence{"missed by cosine of the viewing angle", 0.1}, by_motion{"missed by image motion [pixels per tick]", 2}, by_frame{"frames by share of missed marks", 0.1};
    long outliers = 0;
    std::vector<double> pixel_errors;
    const dim3 grid(CAMERA::WIDTH/16, CAMERA::HEIGHT/16, DRONES), block(16, 16);
    double squared_error = 0, speed = 0;
    long ticks = 0, detections_total = 0, used_total = 0, frames_total = 0;
    for(int tick = 0; tick < TICKS; tick++){
        std::vector<char> due(DRONES, 0);
        for(TI drone = 0; drone < DRONES; drone++){
            if(ended[drone]){
                continue;
            }
            auto& p = parameters[drone];
            auto& s = states[drone];
            racing::write_observation<ENVIRONMENT_SPEC>(device, s.estimate, p.surveyed, s.estimated_target, racing::uncertainty(device, s.estimator), s.actions, [&](int i, T value){
                set(device, observation, value, 0, 0, i);
            });
            evaluate(device, policy, observation, action, policy_buffer, rng, Mode<mode::Evaluation<>>{});
            T a[4];
            for(TI i = 0; i < 4; i++){
                a[i] = get(device, action, 0, 0, i);
            }
            simulate(device, p, s, a);
            due[drone] = frame_due(device, s);
        }
        const bool any = std::find(due.begin(), due.end(), 1) != due.end();
        if(any){
            for(TI drone = 0; drone < DRONES; drone++){
                samples[drone].degradation.seed = detector::Noise::mix(samples[drone].degradation.seed + tick + 1);
            }
            cudaMemcpy(device_samples, samples.data(), DRONES*sizeof(detector::Sample), cudaMemcpyHostToDevice);
            for(TI room = 0; room < ROOMS; room++){
                for(TI k = 0; k < CAMERAS; k++){
                    const auto& p = parameters[room*CAMERAS + k];
                    const auto& s = states[room*CAMERAS + k];
                    open[k] = detector::view(device, pose_at(device, p, s, HALF_SHUTTER), p.mount, p.focal_scale, rooms->sites[room]);
                    close[k] = detector::view(device, pose_at(device, p, s, -HALF_SHUTTER), p.mount, p.focal_scale, rooms->sites[room]);
                }
                auto& renderer = *rooms->renderers[room];
                cudaMemcpy(data(cameras_open(device_gpu, renderer)), open.data(), CAMERAS*sizeof(open[0]), cudaMemcpyHostToDevice);
                cudaMemcpy(data(cameras_close(device_gpu, renderer)), close.data(), CAMERAS*sizeof(close[0]), cudaMemcpyHostToDevice);
                render_launch(device_gpu, renderer);
                cudaMemcpyAsync(frames + room*CAMERAS*CAMERA::WIDTH*CAMERA::HEIGHT, data(rl_tools::output(device_gpu, renderer, hyperlux::outputs::RGB<>{})), CAMERAS*CAMERA::WIDTH*CAMERA::HEIGHT*sizeof(unsigned), cudaMemcpyDeviceToDevice, device_gpu.stream);
            }
            detector::degrade_kernel<<<grid, block, 0, device_gpu.stream>>>(devices::cuda::TAG<DEVICE_GPU, true>{}, frames, device_samples, data(input), (int)DRONES);
            evaluate(device_gpu, detector_gpu, input, output, detector_buffer, rng_gpu, Mode<mode::Evaluation<>>{});
            cudaStreamSynchronize(device_gpu.stream);
            cudaMemcpy(host_output.data(), data(output), host_output.size()*sizeof(detector::T), cudaMemcpyDeviceToHost);
        }
        for(TI drone = 0; drone < DRONES; drone++){
            if(ended[drone]){
                continue;
            }
            auto& s = states[drone];
            detector::Detections detections;
            detections.n = -1;
            if(due[drone]){
                detector::decode(device, host_output.data() + drone*detector::ROWS*detector::COLUMNS*detector::CLASSES*detector::FIELDS, detections);
                const auto& p = parameters[drone];
                detector::Marks marks, later;
                const auto pose = pose_at(device, p, s, 0);
                detector::project_marks(device, p.actual, pose, p.mount, p.focal_scale, marks);
                detector::project_marks(device, p.actual, pose_at(device, p, s, 1), p.mount, p.focal_scale, later);
                T eye[3];
                racing::to_parent(pose, p.mount.offset, eye);
                std::vector<char> explained(detections.n, 0);
                int visible = 0, found_marks = 0;
                for(int mark_i = 0; mark_i < COURSE::MARKS; mark_i++){
                    T best = 8;
                    for(int i = 0; i < detections.n; i++){
                        const T distance = std::hypot(detections.marks[i].pixel[0] - marks.pixel[mark_i][0], detections.marks[i].pixel[1] - marks.pixel[mark_i][1]);
                        if(detections.marks[i].mark_class == racing::mark_class(mark_i) && distance < 8){
                            explained[i] = 1;
                            best = std::min(best, distance);
                        }
                    }
                    if(!marks.visible[mark_i]){
                        continue;
                    }
                    const bool found = best < 8;
                    visible++;
                    found_marks += found;
                    if(found){
                        pixel_errors.push_back(best);
                    }
                    T mark[3];
                    racing::mark_position<COURSE>(device, p.actual, mark_i, mark);
                    const T ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
                    const T range = racing::norm(device, ray);
                    const T* R = p.actual.gates[mark_i/COURSE::GATE_MARKS].rotation;
                    by_range.add(range, found);
                    by_incidence.add(std::abs(R[0]*ray[0] + R[3]*ray[1] + R[6]*ray[2])/range, found);
                    if(later.in_image[mark_i]){
                        by_motion.add(std::hypot(later.pixel[mark_i][0] - marks.pixel[mark_i][0], later.pixel[mark_i][1] - marks.pixel[mark_i][1]), found);
                    }
                }
                outliers += std::count(explained.begin(), explained.end(), 0);
                if(visible >= 4){
                    by_frame.add(1 - found_marks/(float)visible, true);
                }
            }
            track<ENVIRONMENT_SPEC>(device, s, parameters[drone].surveyed, mount, detections.marks, detections.n);
            if(due[drone]){
                frames_total++;
                detections_total += detections.n;
                used_total += s.marks_used;
            }
            const auto& body = s.vehicle.body;
            const T error[3] = {s.estimate.position[0] - body.position[0], s.estimate.position[1] - body.position[1], s.estimate.position[2] - body.position[2]};
            squared_error += error[0]*error[0] + error[1]*error[1] + error[2]*error[2];
            speed += racing::norm(device, body.linear_velocity);
            ticks++;
            log << tick << "," << drone;
            for(T v: {body.position[0], body.position[1], body.position[2], s.estimate.position[0], s.estimate.position[1], s.estimate.position[2], body.linear_velocity[0], body.linear_velocity[1], body.linear_velocity[2]}){
                log << "," << v;
            }
            log << "," << s.passed << "," << s.marks_used << "," << s.crashed << "\n";
            if(s.crashed){
                ended[drone] = tick + 1;
            }
            if(drone == 0 && due[drone]){
                cudaMemcpy(first_image.data(), data(input), first_image.size()*sizeof(detector::T), cudaMemcpyDeviceToHost);
                std::vector<unsigned char> image(first_image.size());
                for(size_t i = 0; i < image.size(); i++){
                    image[i] = std::clamp(255*detector::restore_pixel(first_image[i]), 0.f, 255.f);
                }
                for(int k = 0; k < detections.n; k++){
                    for(int j = -3; j <= 3; j++){
                        for(int sign: {-1, 1}){
                            const int x = detections.marks[k].pixel[0] + j, y = detections.marks[k].pixel[1] + sign*j;
                            if(x >= 0 && x < CAMERA::WIDTH && y >= 0 && y < CAMERA::HEIGHT){
                                unsigned char* pixel = image.data() + (y*CAMERA::WIDTH + x)*3;
                                pixel[0] = 0;
                                pixel[1] = 255;
                                pixel[2] = detections.marks[k].mark_class ? 0 : 255;
                            }
                        }
                    }
                }
                video.write((const char*)image.data(), image.size());
            }
        }
    }
    int crashes = 0, passed = 0;
    std::cout << "flights ended at [s] (room by room, - = still flying after " << TICKS*ENVIRONMENT_SPEC::DT << " s):";
    for(TI drone = 0; drone < DRONES; drone++){
        std::cout << (drone % CAMERAS == 0 ? "\n  " : " ") << (ended[drone] ? std::to_string(ended[drone]/100) : "-") << "/" << states[drone].passed;
        crashes += ended[drone] > 0;
        passed += states[drone].passed;
    }
    const double laps = passed/(double)COURSE::PASSAGES, seconds = ticks*ENVIRONMENT_SPEC::DT;
    std::cout << "\nrendered closed loop: " << crashes << " of " << DRONES << " crashed, " << laps << " laps in " << seconds << " s (" << laps/std::max(1, crashes) << " laps per crash), mean speed " << speed/ticks << " m/s, position rmse " << std::sqrt(squared_error/ticks) << " m, " << detections_total/(double)frames_total << " detections and " << used_total/(double)frames_total << " used per frame" << std::endl;
    std::sort(pixel_errors.begin(), pixel_errors.end());
    std::printf("outliers per frame %.2f, median pixel error %.2f, 90 %% below %.2f\n", outliers/(double)frames_total, pixel_errors[pixel_errors.size()/2], pixel_errors[pixel_errors.size()*9/10]);
    by_range.print();
    by_incidence.print();
    by_motion.print();
    by_frame.print();
    metra::log("drone-racing/rendered/laps-per-crash", laps/std::max(1, crashes));
    metra::log("drone-racing/rendered/position-rmse", std::sqrt(squared_error/ticks));
}
