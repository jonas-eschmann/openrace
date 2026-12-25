// Colour bars -> FM -> noisy 40 MS/s recording -> analog::Receiver. Needs no adapter.
#include "../external/kepyur/native/tests/decoder_tests.h"
#include "../src/video.h"
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

constexpr double RATE = 40e6, OFFSET = 5e6; // the receiver expects the carrier 5 MHz above the center

// signal: deviation in MHz at 20 MS/s. After `silent` seconds only noise is left.
void write_recording(const std::string& path, const Signal& signal, double amplitude, double noise_std, double silent){
    std::ofstream file(path, std::ios::binary);
    std::vector<int16_t> iq;
    Noise noise{88172645463325252ull};
    double phase = 0;
    for(size_t i = 0; i + 1 < signal.d.size(); i++){
        for(int half = 0; half < 2; half++){
            const double deviation = half ? (signal.d[i] + signal.d[i + 1])/2 : signal.d[i];
            phase = std::remainder(phase + 2*M_PI*(OFFSET + deviation*1e6)/RATE, 2*M_PI);
            const double a = (i + half/2.0)/20e6 < silent ? amplitude : 0;
            const auto [n_i, n_q] = noise.normal2(noise_std);
            for(double v: {a*std::cos(phase) + n_i + 40, a*std::sin(phase) + n_q - 25}){ // with a DC spike
                iq.push_back((int16_t)std::lround(std::clamp(v, -8192.0, 8191.0)));
            }
        }
        if(iq.size() >= 1 << 20){
            file.write((const char*)iq.data(), iq.size()*2);
            iq.clear();
        }
    }
    file.write((const char*)iq.data(), iq.size()*2);
}
struct Result{
    std::vector<Picture> pictures;
    analog::Status status;
    int height = 0;
};
Result receive(const std::string& path){
    analog::Options options;
    options.file = path;
    Result result;
    analog::Receiver receiver(options, [&](const analog::Picture& p){
        result.pictures.push_back({std::vector<uint8_t>(p.rgbx, p.rgbx + (size_t)p.width*p.height*4), {p.first, p.last}});
        result.height = p.height;
        CHECK(p.width == 720 && p.first > 0 && p.first <= p.last);
    });
    receiver.run();
    result.status = receiver.status();
    std::filesystem::remove(path);
    return result;
}
int main(){
    const std::string path = (std::filesystem::temp_directory_path()/("test_video_" + std::to_string(getpid()) + ".cs16")).string();
    constexpr double SECONDS = 0.8;
    const Signal ntsc = bar_video(kNtscTv, SECONDS);
    for(double noise: {20.0, 400.0}){ // carrier to noise in 40 MHz: 37 and 11 dB
        write_recording(path, ntsc, 2000, noise, SECONDS);
        const Result r = receive(path);
        std::printf("NTSC, noise %3.0f: %zu pictures, %ld withheld, lines %.0f%%, sync/noise %.1f\n", noise, r.pictures.size(), r.status.withheld, 100*r.status.lines_locked, r.status.sync_snr);
        CHECK(r.status.locked && r.status.colour && r.status.standard == "NTSC" && r.height == 484);
        CHECK(r.pictures.size() > (SECONDS - 0.2)*59 && r.pictures.size() < SECONDS*60 + 1);
        for(int bar = 0; bar < 5 && !r.pictures.empty(); bar++){
            const auto drawn = bar_drawn(r.pictures.back(), kNtscTv, bar);
            std::printf("  bar %d: %3.0f %3.0f %3.0f, sent %3.0f %3.0f %3.0f\n", bar, drawn.m.r, drawn.m.g, drawn.m.b, drawn.r, drawn.g, drawn.b);
            CHECK(drawn.off < 12);
        }
    }
    {
        write_recording(path, ntsc, 2000, 100, 0.4);
        const Result r = receive(path);
        const size_t expected = 0.4*60;
        std::printf("signal lost after 0.4 s: %zu pictures, %ld withheld\n", r.pictures.size(), r.status.withheld);
        CHECK(r.pictures.size() > expected/2 && r.pictures.size() <= expected + 6); // at most 0.1 s of noise passes as video
    }
    {
        write_recording(path, bar_video(kPalTv, 0.5), 2000, 100, 1);
        const Result r = receive(path);
        std::printf("PAL: %zu pictures of %d lines\n", r.pictures.size(), r.height);
        CHECK(r.status.standard == "PAL" && r.height == 576);
    }
    {
        write_recording(path, ntsc, 0, 400, 0);
        const Result r = receive(path);
        std::printf("noise only: %zu pictures\n", r.pictures.size());
        CHECK(r.pictures.empty());
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed != 0;
}
