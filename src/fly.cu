#include "detector_includes.h"
#include "inference.h"
#include "checkpoint.h"
#include "layout_file.h"
#include "lens.h"
#include "pilot.h"
#include "radio.h"
#include "recorder.h"
#include "serial.h"
#include "deadman.h"
#include "sticks.h"
#include "video.h"
#include <chrono>
#include <csignal>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

// fly policy.tar detector.tar layout.txt /dev/ttyUSB0 laps log-directory --video 5800
// kp_live --scan --frames | fly policy.tar detector.tar layout.txt /dev/ttyUSB0 laps log-directory
namespace rlt = rl_tools;
namespace racing = rlt::racing;
namespace detector = rlt::racing::detector;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<>;
using namespace config;
using Clock = std::chrono::steady_clock;

volatile std::sig_atomic_t interrupted = 0;

struct Receiver{
    static constexpr size_t SIZE = airframe::FRAME_WIDTH*airframe::FRAME_HEIGHT*4;
    std::mutex mutex;
    std::vector<unsigned char> latest = std::vector<unsigned char>(SIZE);
    Clock::time_point arrival;
    long frames = 0;
    bool ended = false;
    std::string error;
    void end(const std::string& reason){
        std::lock_guard<std::mutex> lock(mutex);
        error = reason;
        ended = true;
    }
    void run(analog::Receiver& video){ // from the WiFi adapter; without a signal no frames arrive, as if no gate was in view
        try{
            video.run();
            end("");
        }
        catch(const std::exception& e){
            end(e.what());
        }
    }
    void put(const analog::Picture& picture){
        if(picture.width != airframe::FRAME_WIDTH || picture.height != airframe::FRAME_HEIGHT){
            end("the camera sends " + std::to_string(picture.width) + "x" + std::to_string(picture.height) + " pictures");
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        std::copy(picture.rgbx, picture.rgbx + SIZE, latest.begin());
        arrival = Clock::now();
        frames++;
    }
    void run(){ // from stdin
        std::vector<unsigned char> frame(SIZE);
        while(true){
            for(size_t n = 0; n < SIZE;){
                const ssize_t got = ::read(STDIN_FILENO, frame.data() + n, SIZE - n);
                if(got <= 0){
                    std::lock_guard<std::mutex> lock(mutex);
                    ended = true;
                    return;
                }
                n += got;
            }
            std::lock_guard<std::mutex> lock(mutex);
            arrival = Clock::now();
            std::swap(frame, latest);
            frames++;
        }
    }
};
double seconds(Clock::duration d){
    return std::chrono::duration<double>(d).count();
}
int main(int argc, char** argv){
    using namespace rl_tools;
    analog::Options video_options;
    bool live = false;
    std::string controller = "auto", manual;
    int arm_axis = airframe::ARM;
    int test_axis = -1;
    T smoothness = 0.5;
    int crossings = 0;
    T pace = 1;
    std::vector<T> from;
    for(; argc > 2; argc -= 2){
        const std::string option = argv[argc - 2];
        if(option == "--video"){
            live = true;
            video_options.mhz = std::stod(argv[argc - 1]);
        }
        else if(option == "--deadman"){
            controller = argv[argc - 1];
        }
        else if(option == "--manual"){
            manual = argv[argc - 1];
        }
        else if(option == "--start"){
            std::istringstream values(argv[argc - 1]);
            for(std::string value; std::getline(values, value, ','); ){
                from.push_back(std::stof(value));
            }
        }
        else if(option == "--smoothness"){
            smoothness = std::stof(argv[argc - 1]);
        }
        else if(option == "--pace"){
            pace = std::stof(argv[argc - 1]);
        }
        else if(option == "--crossings"){
            crossings = std::stoi(argv[argc - 1]);
        }
        else if(option == "--test-inputs"){
            test_axis = std::stoi(argv[argc - 1]);
        }
        else if(option == "--arm-axis"){
            arm_axis = std::stoi(argv[argc - 1]);
        }
        else{
            break;
        }
    }
    if(argc != 7 || crossings < 0 || !(pace >= (T)0.5 && pace <= (T)2.5) || (crossings > 0 && std::string(argv[5]) != "0") || !(smoothness >= 0 && smoothness <= 1) || (!from.empty() && (from.size() != 3 || manual.empty()))){ // the policies only know the usual side
        std::cerr << "Usage: " << argv[0] << " policy.tar detector.tar layout.txt radio laps log-directory [--video MHz] [--smoothness 0..1] [--crossings N] [--pace 0.5..2.5] [--deadman auto|/dev/input/eventN] [--manual auto|/dev/input/eventN [--arm-axis N] [--start X,Y,HEADING] [--test-inputs AXIS]]\n  --video: receive with the WiFi adapter instead of reading frames from stdin\n  --smoothness: of the hover, 0: holds the position tightly, 1: calmest but drifts in a draught, default 0.5\n  --crossings: with laps 0, fly slowly through the box this many times after the hover has settled: in forwards, half a turn in the middle, out backwards; an odd number ends hovering on the desk side\n  --pace: of the crossings, 1 takes 14 s for each, 2 half of that\n  policy.tar: hover.tar, which takes off and hovers, has to lie next to it\n  --deadman: game controller whose right shoulder button must be held to fly, by default the only one connected\n  --manual: an EdgeTX radio in USB joystick mode flies, the policies and the game controller are not used; the motors run while the switch on axis N (default 4, channel 5) is up\n  --test-inputs: while the switch on this axis is up, small quick inputs are added in flight to measure the response\n  --start: where the aircraft stands in metres and degrees, for example 0.95,0,180 on the other side of the box; only with --manual\n  radio: serial port of the transmitter module, or - to only look\n  laps: 0 hovers until the button is released\n";
        return 2;
    }
    preset::follow(argv, argv[1]);
    const std::string radio_path = argv[4];
    std::string log_path = argv[6];
    for(int i = 2; std::filesystem::exists(log_path + "/flight.csv"); i++){ // never overwrites a flight
        log_path = std::string(argv[6]) + "-" + std::to_string(i);
    }
    const int laps = std::stoi(argv[5]);
    std::filesystem::create_directories(log_path);
    DEVICE device;
    DEVICE_GPU device_gpu;
    init(device);
    init(device_gpu);
    typename DEVICE::SPEC::RANDOM::ENGINE<> rng;
    init(device, rng, 0);
    auto inference = std::make_unique<detector::Inference<DEVICE_GPU>>();
    detector::malloc(device, device_gpu, *inference, argv[2]);
    auto p = std::make_unique<pilot::Pilot>();
    malloc(device, *p);
    load_actor(device, p->policy, argv[1]);
    load_actor<HOVER_ENVIRONMENT::Observation>(device, p->hover_policy, (std::filesystem::path(argv[1]).parent_path()/"hover.tar").string());
    p->learned_hover = true;
    const auto stop = std::filesystem::path(argv[1]).parent_path()/"stop.tar";
    p->learned_stop = std::filesystem::exists(stop);
    if(p->learned_stop){
        load_actor<HOVER_ENVIRONMENT::Observation>(device, p->stop_policy, stop.string());
    }
    p->smoothness = smoothness;
    racing::Layout<T, COURSE::GATES> layout;
    racing::load_layout(device, layout, argv[3]);
    init(device, *p, layout, laps, from.empty() ? nullptr : from.data());
    p->crossings = crossings;
    p->pace = pace;
    const lens::Rectifier rectify;
    std::vector<unsigned char> frame(Receiver::SIZE), image(CAMERA::WIDTH*CAMERA::HEIGHT*3);
    struct Waiting{ // detections of a frame until it has the age the estimator assumes; the next frame can arrive before that
        detector::Detections detections;
        Clock::time_point exposure;
        long recorded; // index in onboard.rgb, -1 if it was dropped
    };
    std::deque<Waiting> waiting;
    detector::Detections pending;
    detector::detect(device, device_gpu, *inference, image.data(), pending); // the first call compiles and allocates

    const bool transmit = radio_path != "-";
    std::unique_ptr<Deadman> deadman;
    std::unique_ptr<Sticks> sticks;
    if(!manual.empty()){
        sticks = std::make_unique<Sticks>(manual, arm_axis);
        p->manual = true;
    }
    else if(transmit){
        deadman = std::make_unique<Deadman>(controller);
    }
    const int port = transmit ? open_raw(radio_path, airframe::CRSF_BAUD) : -1;
    std::signal(SIGINT, [](int){ interrupted = 1; });
    std::signal(SIGTERM, [](int){ interrupted = 1; });
    std::signal(SIGHUP, [](int){ interrupted = 1; }); // the terminal was closed
    enum{ FLIGHT, UPDATES, MARKS, VIDEO };
    Recorder recorder({log_path + "/flight.csv", log_path + "/updates.csv", log_path + "/marks.csv", log_path + "/onboard.rgb"});
    recorder.write(FLIGHT, "t,phase,x,y,z,qw,qx,qy,qz,vx,vy,vz,uncertainty,thrust_scale,marks_used,passed,throttle,roll_rate,pitch_rate,yaw_rate,video_age,late,path,reference_x,reference_y,reference_z,reference_heading\n");
    recorder.write(UPDATES, "t,frame,prior_x,prior_y,prior_z,prior_qw,prior_qx,prior_qy,prior_qz,x,y,z,qw,qx,qy,qz,xx,yx,yy,zx,zy,zz\n"); // pose at the exposure of the frame before and after its marks were used, position covariance after
    recorder.write(MARKS, "t,u,v,class,std,mark\n");
    static Receiver receiver; // outlives main while its thread blocks in read
    std::unique_ptr<analog::Receiver> video;
    std::thread video_thread;
    if(live){
        video = std::make_unique<analog::Receiver>(video_options, [](const analog::Picture& picture){ receiver.put(picture); });
        video_thread = std::thread([&video]{ receiver.run(*video); });
    }
    else{
        std::thread([]{ receiver.run(); }).detach();
    }

    constexpr auto TICK = std::chrono::milliseconds(10);
    static_assert(ENVIRONMENT_SPEC::DT == (T)0.01);
    constexpr double LATENCY = ENVIRONMENT_SPEC::LATENCY_TICKS*0.01;
    const auto start = Clock::now();
    auto next = start;
    long seen = 0, late_ticks = 0, ticks = 0, recorded = 0;
    double worst_detection = 0;
    bool go = false, kill = false, released = false, on = false;
    Clock::time_point exposure = start;
    T command[4] = {0, 0, 0, 0};
    radio::Link link;
    TestInputs test_inputs;
    bool testing = false;
    std::cout << (sticks && transmit ? "The switch of the radio starts the motors once the position is known, the radio link is up and the throttle is low, and stops them" : deadman ? "Holding the right shoulder button takes off once the position is known and the radio link is up, releasing it cuts the motors" : "Only looking") << ", Ctrl+C ends\nRecording to " << log_path << std::endl;
    while(true){
        next += TICK;
        std::this_thread::sleep_until(next);
        const auto begin_of_tick = Clock::now();
        bool got = false, ended;
        {
            std::lock_guard<std::mutex> lock(receiver.mutex);
            ended = receiver.ended;
            if(receiver.frames != seen){
                got = true;
                seen = receiver.frames;
                exposure = receiver.arrival - std::chrono::microseconds((int)(VEHICLE::VIDEO_DELAY*1e6));
                std::swap(frame, receiver.latest);
            }
        }
        if(got){
            const auto begin = Clock::now();
            rectify(frame.data(), image.data());
            detector::detect(device, device_gpu, *inference, image.data(), pending);
            worst_detection = std::max(worst_detection, seconds(Clock::now() - begin));
            waiting.push_back({pending, exposure, recorder.write(VIDEO, std::string(image.begin(), image.end()), true) ? recorded++ : -1});
        }
        if(deadman){
            const bool held = deadman->held();
            released = released || !held; // a button that is stuck or already pressed at the start does not count
            go = held && released;
            kill = !held && p->phase != pilot::Phase::GROUND;
        }
        if(sticks){
            const bool connected = sticks->read(p->sticks, on), standing = p->phase == pilot::Phase::GROUND;
            released = on ? released && !(standing && (go || p->sticks[0] > 0)) : connected; // off before, throttle low, and it starts at once or not at all: motors that start later are a surprise
            go = on && released;
            kill = !on && p->phase != pilot::Phase::GROUND;
            float test_switch;
            testing = on && test_axis >= 0 && p->phase == pilot::Phase::MANUAL && p->sticks[0] > (T)0.15 && p->tracker.estimate.position[2] > (T)0.15 && sticks->axis(test_axis, test_switch) && test_switch > 0.5f;
            if(testing){
                test_inputs.add(p->sticks);
            }
            ended = ended && p->phase == pilot::Phase::GROUND; // the person can fly without the video link
        }
        // The estimator is told that every frame is exactly LATENCY old, so a frame waits for the tick closest to that age
        const auto now = Clock::now();
        while(waiting.size() > 1 && seconds(now - waiting[1].exposure) >= LATENCY - 0.005){ // only after a hiccup
            waiting.pop_front();
        }
        const double age = seconds(now - (waiting.empty() ? exposure : waiting.front().exposure));
        const bool use = !waiting.empty() && age >= LATENCY - 0.005;
        long frame_recorded = -1;
        if(use){
            pending = waiting.front().detections;
            frame_recorded = waiting.front().recorded;
            waiting.pop_front();
        }
        const bool armed = step(device, *p, pending.marks, use ? pending.n : -1, go && link.ready(seconds(now.time_since_epoch())), command, rng) && !kill && !interrupted && !ended;
        if(transmit){
            int channels[radio::CHANNELS];
            uint8_t packet[radio::FRAME_SIZE], telemetry[256];
            radio::command_to_channels(command, armed, channels);
            if(!armed){
                channels[airframe::THROTTLE] = radio::CRSF_MIN;
            }
            radio::encode(channels, packet);
            if(::write(port, packet, sizeof(packet)) != sizeof(packet)){
                std::cerr << "radio did not accept a packet\n";
            }
            ssize_t received;
            while((received = ::read(port, telemetry, sizeof(telemetry))) > 0){
                link.receive(telemetry, received, seconds(now.time_since_epoch()));
            }
            link.receive(telemetry, 0, seconds(now.time_since_epoch()));
        }
        const double t = seconds(now.time_since_epoch()); // the monotonic clock, shared with simulate_link
        const bool late = begin_of_tick > next + TICK/2;
        late_ticks += late;
        ticks++;
        const auto& m = p->tracker.estimate;
        const T uncertainty = racing::uncertainty(device, p->tracker.estimator);
        std::ostringstream flight, updates, marks;
        for(auto* line: {&flight, &updates, &marks}){
            *line << std::setprecision(10);
        }
        flight << t << "," << pilot::NAMES[(int)p->phase];
        for(T v: {m.position[0], m.position[1], m.position[2], m.orientation[0], m.orientation[1], m.orientation[2], m.orientation[3], m.velocity[0], m.velocity[1], m.velocity[2], uncertainty, m.thrust_scale}){
            flight << "," << v;
        }
        flight << "," << p->tracker.marks_used << "," << p->passed << "," << command[0] << "," << command[1] << "," << command[2] << "," << command[3] << "," << age << "," << late;
        const auto& s = p->tracker;
        for(T v: {s.path, s.reference[0], s.reference[1], s.reference[2], s.heading}){
            flight << "," << v;
        }
        flight << "\n";
        recorder.write(FLIGHT, flight.str());
        if(use){
            auto& e = p->tracker.estimator;
            updates << t << "," << frame_recorded;
            for(const auto* motion: {&p->trace.prior, &e.mean}){
                for(T v: {motion->position[0], motion->position[1], motion->position[2], motion->orientation[0], motion->orientation[1], motion->orientation[2], motion->orientation[3]}){
                    updates << "," << v;
                }
            }
            for(int i = 0; i < 6; i++){
                updates << "," << e.covariance[i];
            }
            updates << "\n";
            for(int i = 0; i < pending.n; i++){
                marks << t << "," << pending.marks[i].pixel[0] << "," << pending.marks[i].pixel[1] << "," << pending.marks[i].mark_class << "," << pending.marks[i].std << "," << p->trace.marks[i] << "\n";
            }
            recorder.write(UPDATES, updates.str());
            recorder.write(MARKS, marks.str());
        }
        if(ticks % 50 == 0){
            std::printf("\r%6.1f s %-6s position %5.2f %5.2f %5.2f uncertainty %.3f m, %2d marks, %ld frames, lap %d, %d position searches  ", seconds(now - start), pilot::NAMES[(int)p->phase], m.position[0], m.position[1], m.position[2], uncertainty, pending.n, seen, p->passed/COURSE::PASSAGES, p->relocations);
            if(transmit){
                std::printf(link.ready(seconds(now.time_since_epoch())) ? "| radio link %d %%  " : link.up ? "| radio link %d %%, wait  " : "| NO RADIO LINK  ", link.quality);
            }
            if(sticks){
                std::printf("| throttle %3.0f %%, rates %5.1f %5.1f %5.1f rad/s, switch %s  ", 100*p->sticks[0], p->sticks[1], p->sticks[2], p->sticks[3], !on ? "off" : p->phase == pilot::Phase::GROUND ? "on, but not started: switch off, throttle low, wait for the position and the radio link" : testing ? "on, TEST INPUTS" : "on");
            }
            std::fflush(stdout);
        }
        if(kill || interrupted || ended || p->phase == pilot::Phase::OFF){
            break;
        }
    }
    if(transmit){
        const T still[4] = {0, 0, 0, 0};
        int channels[radio::CHANNELS];
        uint8_t packet[radio::FRAME_SIZE];
        radio::command_to_channels(still, false, channels);
        radio::encode(channels, packet);
        for(int i = 0; i < 100; i++){ // a lost packet must not leave the motors running
            (void)!::write(port, packet, sizeof(packet));
            std::this_thread::sleep_for(TICK);
        }
    }
    if(live){ // only after the motors are off: stopping the adapter takes a moment
        video->stop();
        video_thread.join();
        const auto s = video->status();
        std::printf("\nvideo: %ld pictures, %ld rejected, %ld gaps", s.pictures, s.withheld, s.gaps);
        if(!receiver.error.empty()){
            std::printf(", %s", receiver.error.c_str());
        }
    }
    std::printf("\nended in phase %s after %d laps; %ld of %ld ticks late, slowest detection %.1f ms, %ld video frames not recorded\n", pilot::NAMES[(int)p->phase], p->passed/COURSE::PASSAGES, late_ticks, ticks, 1e3*worst_detection, recorder.dropped);
}
