#include "video.h"
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>
#include <unistd.h>

// Bring-up tool for the video link: prints how good the reception is, records raw samples, writes pictures to stdout
volatile std::sig_atomic_t interrupted = 0;

struct Writer{ // only ever writes the newest picture, a slow reader must not delay the receiver
    std::mutex mutex;
    std::condition_variable wake;
    std::vector<uint8_t> next;
    bool fresh = false, done = false, failed = false;
    std::thread thread{[this]{ run(); }};
    void put(const analog::Picture& picture){
        std::lock_guard<std::mutex> lock(mutex);
        next.assign(picture.rgbx, picture.rgbx + (size_t)picture.width*picture.height*4);
        fresh = true;
        wake.notify_one();
    }
    void run(){
        std::vector<uint8_t> picture;
        std::unique_lock<std::mutex> lock(mutex);
        while(true){
            wake.wait(lock, [this]{ return fresh || done; });
            if(!fresh){
                return;
            }
            std::swap(picture, next);
            fresh = false;
            lock.unlock();
            for(size_t n = 0; n < picture.size();){
                const ssize_t sent = ::write(STDOUT_FILENO, picture.data() + n, picture.size() - n);
                if(sent <= 0){
                    lock.lock();
                    failed = true;
                    return;
                }
                n += sent;
            }
            lock.lock();
        }
    }
    ~Writer(){
        {
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
        }
        wake.notify_one();
        thread.join();
    }
};
double now(){
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int argc, char** argv){
    analog::Options options;
    bool frames = false;
    double seconds = 0;
    std::string output;
    const auto usage = [&]{
        std::cerr << "Usage: " << argv[0] << " scan|MHz [--gain LNA LPF] [--seconds S] [--record S file.cs16] [--file recording.cs16] [--frames]\n"
                     "  --frames: 4 bytes per pixel to stdout, 720x484, NTSC only\n";
        return 2;
    };
    if(argc < 2){
        return usage();
    }
    try{
        const bool scan = std::string(argv[1]) == "scan";
        if(!scan){
            options.mhz = std::stod(argv[1]);
        }
        for(int i = 2; i < argc; i++){
            const std::string key = argv[i];
            const int values = argc - i - 1;
            if(key == "--gain" && values >= 2){
                options.lna = std::stoi(argv[++i]);
                options.lpf = std::stoi(argv[++i]);
            }
            else if(key == "--seconds" && values >= 1){
                seconds = std::stod(argv[++i]);
            }
            else if(key == "--record" && values >= 2){
                options.record = std::stod(argv[++i]);
                output = argv[++i];
            }
            else if(key == "--file" && values >= 1){
                options.file = argv[++i];
            }
            else if(key == "--frames"){
                frames = true;
            }
            else{
                return usage();
            }
        }
        if(options.lna < 0 || options.lna > 5 || options.lpf < 0 || options.lpf > 8 || options.record < 0 || options.record > 30){
            std::cerr << "gain: LNA 0..5, LPF 0..8; at most 30 s can be recorded (160 MB/s, kept in memory)\n";
            return 2;
        }
        std::signal(SIGPIPE, SIG_IGN);
        std::signal(SIGINT, [](int){ interrupted = 1; });
        std::signal(SIGTERM, [](int){ interrupted = 1; });
        if(scan){
            for(const auto& c: analog::scan(options)){
                std::printf("%7.1f MHz %-4s %5.1f MHz wide %5.1f dB  %s\n", c.mhz, c.channel.c_str(), c.width_mhz, c.snr_db, c.video ? ("VIDEO " + c.standard).c_str() : "no video");
            }
            return 0;
        }
        std::unique_ptr<Writer> writer;
        if(frames){
            writer = std::make_unique<Writer>();
        }
        std::mutex mutex;
        double worst = 0, sum = 0;
        long n = 0;
        bool pal = false, done = false;
        std::string error;
        analog::Receiver receiver(options, [&](const analog::Picture& picture){
            const double age = now() - picture.last;
            std::lock_guard<std::mutex> lock(mutex);
            if(picture.last > 0){
                worst = std::max(worst, age);
                sum += age;
                n++;
            }
            pal = pal || picture.height != 484;
            if(writer && picture.height == 484){
                writer->put(picture);
            }
        });
        const double start = now();
        std::thread thread([&]{
            try{
                receiver.run();
            }
            catch(const std::exception& e){
                std::lock_guard<std::mutex> lock(mutex);
                error = e.what();
            }
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
        });
        double report = start;
        long before = 0;
        while(true){
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const double t = now();
            bool finished;
            {
                std::lock_guard<std::mutex> lock(mutex);
                finished = done;
                if((seconds > 0 && t - start > seconds) || interrupted || (frames && pal)){
                    receiver.stop();
                }
            }
            if(writer){
                std::lock_guard<std::mutex> lock(writer->mutex);
                if(writer->failed){
                    receiver.stop();
                }
            }
            if(t - report >= 1 || finished){
                const auto s = receiver.status();
                std::lock_guard<std::mutex> lock(mutex);
                std::fprintf(stderr, "%6.1f s %-6s %-4s %-6s lines %3.0f%% sync/noise %5.1f | %5.1f pictures/s, %ld withheld | level %4.1f%% clipped %.3f%% blanked %.3f%% | %ld gaps, backlog %.2f ms, decoded after %.2f ms (worst %.2f)\n",
                    t - start, s.locked ? "LOCKED" : "-", s.standard.c_str(), s.colour ? "colour" : "grey", 100*s.lines_locked, s.sync_snr, (s.pictures - before)/(t - report), s.withheld, 100*s.level, 100*s.clipped, 100*s.blanked, s.gaps, 1e3*s.backlog, n ? 1e3*sum/n : 0, 1e3*worst);
                before = s.pictures;
                report = t;
                worst = sum = n = 0;
            }
            if(finished){
                break;
            }
        }
        thread.join();
        const auto s = receiver.status();
        const double elapsed = now() - start;
        std::fprintf(stderr, "%ld pictures, %ld gaps, %.2f s of samples in %.2f s\n", s.pictures, s.gaps, s.samples/40e6, elapsed);
        if(!output.empty()){
            FILE* file = std::fopen(output.c_str(), "wbx");
            const bool written = file && std::fwrite(receiver.recording.data(), 2, receiver.recording.size(), file) == receiver.recording.size();
            if(!file || std::fclose(file) != 0 || !written){
                std::cerr << "cannot write " << output << " (it must not exist yet)\n";
                return 1;
            }
            std::fprintf(stderr, "%.2f s recorded\n", receiver.recording.size()/80e6);
        }
        if(frames && pal){
            error = "the camera sends PAL, the detector expects NTSC pictures";
        }
        if(!error.empty()){
            std::cerr << error << "\n";
            return 1;
        }
    }
    catch(const std::exception& e){
        std::cerr << e.what() << "\n";
        return 1;
    }
}
