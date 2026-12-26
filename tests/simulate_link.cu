#include "../src/detector_includes.h"
#include "../src/rooms.h"
#include "../src/layout_file.h"
#include "../src/lens.h"
#include "../src/radio.h"
#include "../src/serial.h"
#include "ground.h"
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>

// Stands in for kp_live, the radio and the aircraft in real time: ray-traced receiver frames on stdout, radio packets from a pseudo terminal
namespace rlt = rl_tools;
namespace racing = rlt::racing;
namespace detector = rlt::racing::detector;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<rlt::hyperlux::device::Specification<rlt::devices::DefaultCUDASpecification, DEVICE>>;
using namespace config;
using Clock = std::chrono::steady_clock;
constexpr T HALF_SHUTTER = 0.7; // ticks

int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc < 5 || argc > 7){
        std::cerr << "Usage: " << argv[0] << " radio-link-path room seed seconds [errors] [robust|measured] | fly ...\n";
        return 2;
    }
    const std::string link = argv[1];
    const TI room = std::stoul(argv[2]);
    const unsigned seed = std::stoul(argv[3]);
    const int limit = 100*std::stoi(argv[4]);
    std::signal(SIGPIPE, SIG_IGN);
    const int console = ::dup(STDOUT_FILENO); // the video; everything the libraries print goes to stderr
    ::dup2(STDERR_FILENO, STDOUT_FILENO);
    ::fcntl(console, F_SETPIPE_SZ, 1 << 20);
    const int radio_port = ::posix_openpt(O_RDWR | O_NOCTTY | O_NONBLOCK);
    if(radio_port < 0 || ::grantpt(radio_port) != 0 || ::unlockpt(radio_port) != 0){
        throw std::runtime_error("no pseudo terminal");
    }
    ::unlink(link.c_str());
    if(::symlink(::ptsname(radio_port), link.c_str()) != 0){
        throw std::runtime_error("cannot create " + link);
    }
    const int keep_open = ::open(link.c_str(), O_RDWR | O_NOCTTY);

    DEVICE_GPU device_gpu;
    auto& device = device_gpu.rendering;
    init(device);
    init(device_gpu);
    device.logger.verbosity = devices::logging::Verbosity::warning;
    auto rooms = std::make_unique<racing::scene::Rooms<TI, 1, 1>>();
    racing::scene::malloc(device, *rooms, room, seed + 77);
    typename DEVICE::SPEC::RANDOM::ENGINE<> rng;
    init(device, rng, seed);
    AIRCRAFT environment;
    environment.hover_start = 1;
    environment.severity = 1;
    AIRCRAFT::Parameters parameters;
    AIRCRAFT::State s;
    T video_delay = 0;
    const auto sample_aircraft = [&](auto sampled){
        using SAMPLED = decltype(sampled);
        using SPEC = racing::Specification<T, TI, COURSE, SAMPLED, CAMERA, TASK, DETECTOR>;
        racing::Environment<SPEC> sampling;
        typename racing::Environment<SPEC>::Parameters p;
        sample_initial_parameters(device, sampling, p, rng);
        p.actual = rooms->layouts[0];
        p.surveyed = rooms->surveys[0];
        if(argc >= 6 && std::stof(argv[5]) > 0){ // src/stress.h, except what the rendered gates and the real video delay already decide
            T level[racing::stress::FACTORS];
            for(int i = 0; i < racing::stress::FACTORS; i++){
                level[i] = i == racing::stress::SURVEY || i == racing::stress::LATENCY ? 0 : std::stof(argv[5]);
            }
            racing::stress::widen<SPEC>(device, p, level, rng);
        }
        parameters = {p.vehicle, p.actual, p.surveyed, p.mount, p.focal_scale, p.latency, p.disturbance, p.smoothness};
        video_delay = SAMPLED::VIDEO_DELAY;
    };
    if(argc == 7 && std::string(argv[6]) == "measured"){
        sample_aircraft(racing::presets::Measured<T>{});
    }
    else{
        sample_aircraft(racing::presets::Robust<T>{});
    }
    racing::save_layout(parameters.surveyed, link + "-layout.txt");
    sample_initial_state(device, environment, parameters, s, rng);
    std::fprintf(stderr, "simulated aircraft: thrust x%.2f, motor lag %.0f/%.0f ms, rate gains P %.1f D %.2f, commands %.0f ms and pictures %.0f ms late, drag %.2f\n", (parameters.vehicle.dynamics.rotor_thrust_coefficients[0][1] + parameters.vehicle.dynamics.rotor_thrust_coefficients[0][2])/VEHICLE::MOTOR_THRUST*VEHICLE::MASS/parameters.vehicle.dynamics.mass, 1e3*parameters.vehicle.dynamics.rotor_time_constants_rising[0], 1e3*parameters.vehicle.dynamics.rotor_time_constants_falling[0], parameters.vehicle.rate_p[0], parameters.vehicle.rate_d[0], 1e3*parameters.vehicle.command_delay, 1e3*video_delay, parameters.vehicle.drag[0]/parameters.vehicle.dynamics.mass);
    ground::Stand stand;
    ground::place(device, stand, s, COURSE::start(0) + (T)0.03, (T)-0.02, (T)0.05);
    detector::Noise lighting(seed, 12345);
    detector::Sample sample;
    sample.degradation = detector::sample_degradation(lighting, 1);
    detector::Sample* device_sample;
    cudaMalloc(&device_sample, sizeof(sample));
    Tensor<tensor::Specification<detector::T, TI, tensor::Shape<TI, 1, 1, CAMERA::HEIGHT, CAMERA::WIDTH, 3>>> image;
    malloc(device_gpu, image);
    std::vector<detector::T> pinhole(CAMERA::HEIGHT*CAMERA::WIDTH*3);
    std::vector<unsigned char> frame(airframe::FRAME_WIDTH*airframe::FRAME_HEIGHT*4, 0);
    std::vector<int> source(airframe::FRAME_WIDTH*airframe::FRAME_HEIGHT, -1);
    for(int y = 0; y < airframe::FRAME_HEIGHT; y++){
        for(int x = 0; x < airframe::FRAME_WIDTH; x++){
            const T a = (x + (T)0.5 - airframe::CENTER_X)/airframe::FOCAL_X, b = (y + (T)0.5 - airframe::CENTER_Y)/airframe::FOCAL_Y;
            const T distorted = std::sqrt(a*a + b*b) + (T)1e-9;
            T angle = 0;
            for(T step = (T)0.7; step > (T)1e-6; step /= 2){ // bisection up to 1.4 rad, where the measured lens still grows
                const T t = angle + step;
                angle = t*(1 + t*t*(airframe::DISTORTION + airframe::DISTORTION_2*t*t)) < distorted ? t : angle;
            }
            const int u = std::floor(CAMERA::WIDTH/(T)2 + CAMERA::FOCAL*std::tan(angle)*a/distorted), v = std::floor(CAMERA::HEIGHT/(T)2 + CAMERA::FOCAL*std::tan(angle)*b/distorted);
            if(angle < (T)1.39 && u >= 0 && u < CAMERA::WIDTH && v >= 0 && v < CAMERA::HEIGHT){
                source[y*airframe::FRAME_WIDTH + x] = 3*(v*CAMERA::WIDTH + u);
            }
        }
    }
    const dim3 grid(CAMERA::WIDTH/16, CAMERA::HEIGHT/16, 1), block(16, 16);
    auto& renderer = *rooms->renderers[0];
    std::vector<uint8_t> bytes;
    T command[4] = {0, 0, 0, 0};
    bool armed = false, was_armed = false;
    long late = 0, packets = 0;
    int silent = 0, tick = 0;
    double render_seconds = 0.004;
    std::ostringstream truth; // written at the end: the disk must not hold up the simulation
    truth << std::setprecision(10) << "t,x,y,z,qw,qx,qy,qz,vx,vy,vz\n";
    const char* end = "time is up";
    auto next = Clock::now();
    for(; tick < limit; tick++){
        next += std::chrono::milliseconds(10);
        late += Clock::now() > next;
        std::this_thread::sleep_until(next);
        uint8_t buffer[512];
        ssize_t got;
        while((got = ::read(radio_port, buffer, sizeof(buffer))) > 0){
            bytes.insert(bytes.end(), buffer, buffer + got);
        }
        silent++;
        if(tick % 20 == 0 && tick > 400){ // the link of the real module comes up after about 4 s
            uint8_t report[14];
            radio::encode_link(100, report);
            (void)!::write(radio_port, report, sizeof(report));
        }
        while(bytes.size() >= radio::FRAME_SIZE){
            int channels[radio::CHANNELS];
            if(bytes[0] == 0xEE && radio::decode(bytes.data(), channels)){
                const bool wanted = channels[airframe::ARM] > 1500;
                if(wanted && !was_armed && channels[airframe::THROTTLE] > radio::CRSF_MIN + 60){
                    std::cerr << "arming refused: throttle not low\n";
                }
                else{
                    armed = wanted;
                    was_armed = wanted;
                }
                radio::channels_to_command(channels, command);
                bytes.erase(bytes.begin(), bytes.begin() + radio::FRAME_SIZE);
                silent = 0;
                packets++;
            }
            else{
                bytes.erase(bytes.begin());
            }
        }
        const T still[4] = {0, 0, 0, 0};
        armed = armed && silent < 50;
        if(stand.airborne && !armed){
            end = s.vehicle.body.position[2] < (T)0.15 ? "landed" : "motors cut in the air";
            break;
        }
        ground::step(device, parameters, stand, s, armed ? command : still);
        if(stand.airborne){
            racing::stress::disturb(device, parameters.disturbance, s.disturbance, s.vehicle.body, ENVIRONMENT_SPEC::DT, rng);
        }
        const auto& body = s.vehicle.body;
        truth << std::chrono::duration<double>(next.time_since_epoch()).count();
        for(T v: {body.position[0], body.position[1], body.position[2], body.orientation[0], body.orientation[1], body.orientation[2], body.orientation[3], body.linear_velocity[0], body.linear_velocity[1], body.linear_velocity[2]}){
            truth << "," << v;
        }
        truth << "\n";
        if(ground::touched(stand, s, s.vehicle.body.position[2] < (T)0.12 && racing::norm(device, s.vehicle.body.linear_velocity) < (T)0.6 ? pilot::Phase::LAND : pilot::Phase::RACE)){
            end = "crashed";
            break;
        }
        if(!frame_due(device, s)){
            continue;
        }
        const auto begin = Clock::now();
        const auto pose_at = [&](T shift){
            racing::Pose<T> pose;
            T orientation[4];
            exposure_pose(device, s, 100*(video_delay - (T)render_seconds) + shift, pose.position, orientation);
            racing::quaternion_to_matrix(orientation, pose.rotation);
            return pose;
        };
        const auto open = detector::view(device, pose_at(HALF_SHUTTER), parameters.mount, parameters.focal_scale, rooms->sites[0]);
        const auto close = detector::view(device, pose_at(-HALF_SHUTTER), parameters.mount, parameters.focal_scale, rooms->sites[0]);
        cudaMemcpy(data(cameras_open(device_gpu, renderer)), &open, sizeof(open), cudaMemcpyHostToDevice);
        cudaMemcpy(data(cameras_close(device_gpu, renderer)), &close, sizeof(close), cudaMemcpyHostToDevice);
        sample.degradation.seed = detector::Noise::mix(sample.degradation.seed + tick + 1);
        cudaMemcpy(device_sample, &sample, sizeof(sample), cudaMemcpyHostToDevice);
        render_launch(device_gpu, renderer);
        detector::degrade_kernel<<<grid, block, 0, device_gpu.stream>>>(devices::cuda::TAG<DEVICE_GPU, true>{}, data(rl_tools::output(device_gpu, renderer, hyperlux::outputs::RGB<>{})), device_sample, data(image), 1);
        cudaStreamSynchronize(device_gpu.stream);
        cudaMemcpy(pinhole.data(), data(image), pinhole.size()*sizeof(detector::T), cudaMemcpyDeviceToHost);
        std::vector<unsigned char> small(pinhole.size());
        for(size_t i = 0; i < small.size(); i++){
            small[i] = std::clamp(255*detector::restore_pixel(pinhole[i]), 0.f, 255.f);
        }
        for(size_t i = 0; i < source.size(); i++){
            if(source[i] >= 0){
                std::copy_n(small.data() + source[i], 3, frame.data() + 4*i);
            }
        }
        for(size_t n = 0; n < frame.size();){
            const ssize_t sent = ::write(console, frame.data() + n, frame.size() - n);
            if(sent <= 0){
                end = "video reader closed";
                tick = limit;
                break;
            }
            n += sent;
        }
        render_seconds += 0.05*(std::min(std::chrono::duration<double>(Clock::now() - begin).count(), 0.02) - render_seconds);
    }
    std::fprintf(stderr, "simulated aircraft: %s, %d windows passed (%.1f laps) at %.2f %.2f %.2f; %ld packets, %ld late ticks, %.1f ms per rendered frame\n", end, s.passed, s.passed/(double)COURSE::PASSAGES, s.vehicle.body.position[0], s.vehicle.body.position[1], s.vehicle.body.position[2], packets, late, 1e3*render_seconds);
    std::ofstream(link + "-truth.csv") << truth.str();
    ::close(keep_open);
    ::unlink(link.c_str());
}
