#include "video.h"
#include "birriasdr.h"
#include "spectrum.h"
#include "video_std.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>

extern "C" int suppress_packet_detector(birriasdr_dev_t* dev); // packet_detector.c

namespace analog{
    namespace{
        constexpr double RATE = 40e6;
        constexpr double OFFSET = 5e6;         // the adapter is tuned this far below the carrier: its DC spike stays out of the picture
        constexpr uint32_t BLOCK = 8192;       // 0.2 ms, the size the adapter's USB transfers have anyway
        constexpr int FULL_SCALE = 8192;
        constexpr double COAST = 0.2;          // s the decoder invents line timing without a signal (default: 5)

        double now(){
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }
        void check(int result, const char* what){
            if(result < 0){
                throw std::runtime_error(std::string("video adapter, ") + what + ": " + birriasdr_strerror(result));
            }
        }
        struct Adapter{
            birriasdr_dev_t* device = nullptr;
            Adapter(const Options& options, double center_hz){
                check(birriasdr_open(&device, 0), "open");
                try{
                    const birriasdr_gain gain = {(uint8_t)options.lna, (uint8_t)options.lpf, 0};
                    check(birriasdr_set_sample_rate(device, (uint32_t)RATE), "sample rate");
                    check(birriasdr_set_center_freq(device, (uint64_t)std::llround(center_hz)), "frequency");
                    check(birriasdr_set_tuner_gain_mode(device, 1), "gain mode");
                    check(birriasdr_set_gain_codes(device, &gain), "gain");
                }
                catch(...){
                    birriasdr_close(device);
                    throw;
                }
            }
            Adapter(const Adapter&) = delete;
            Adapter& operator=(const Adapter&) = delete;
            ~Adapter(){
                birriasdr_close(device);
            }
        };
        void convert(const int16_t* iq, uint32_t n, std::vector<kp::cf>& out){ // the scale kepyur's own tools use
            out.resize(n);
            for(uint32_t i = 0; i < n; i++){
                out[i] = {iq[2*i]/16.f, iq[2*i + 1]/16.f};
            }
        }
    }
    struct Receiver::Implementation{
        Options options;
        Sink sink;
        std::vector<int16_t>& recording;
        std::unique_ptr<Adapter> adapter;
        std::unique_ptr<kp::FrontEnd> decoder;
        std::vector<kp::cf> samples;
        std::vector<float> frequency;
        std::atomic<bool> stopping{false};
        std::mutex mutex; // guards status and the sums below
        Status current;
        double square = 0, clipped = 0, blanked = 0, counted = 0;
        bool suppressed = false;
        bool gap = false;
        int failure = 0;
        double previous = 0;                  // when the block before arrived
        double epoch = 0, since_epoch = 0;    // backlog: arrival times against the number of samples

        Implementation(const Options& options, Sink sink, std::vector<int16_t>& recording): options(options), sink(std::move(sink)), recording(recording){
            kp::DecoderOpts decoding;
            decoding.coast_s = COAST;
            decoder = std::make_unique<kp::FrontEnd>(RATE, OFFSET, [this](const kp::Frame& frame){ picture(frame); }, decoding);
            recording.reserve((size_t)(options.record*RATE)*2);
        }
        void picture(const kp::Frame& frame){
            const auto stats = decoder->stats();
            const bool good = !stats.acquiring && stats.lock_recent > 0.5f; // otherwise it is noise drawn as a picture
            {
                std::lock_guard<std::mutex> lock(mutex);
                (good ? current.pictures : current.withheld)++;
            }
            if(good){
                sink({frame.data, frame.width, frame.height, frame.times.t_first, frame.times.t_last});
            }
        }
        void block(const int16_t* iq, uint32_t n){
            const double arrival = now(), duration = n/RATE;
            double sum = 0;
            long limit = 0, zeros = 0;
            for(uint32_t i = 0; i < 2*n; i += 16){ // every eighth sample is enough for the level
                zeros += iq[i] == 0 && iq[i + 1] == 0;
                for(uint32_t j = i; j < i + 2; j++){
                    sum += (double)iq[j]*iq[j];
                    limit += std::abs(iq[j]) >= FULL_SCALE - 2;
                }
            }
            const size_t room = recording.capacity() - recording.size();
            recording.insert(recording.end(), iq, iq + std::min<size_t>(room, 2*n));
            if(gap && previous > 0){
                decoder->lost(std::max(0.0, arrival - previous - duration));
            }
            if(gap || epoch == 0){
                epoch = arrival;
                since_epoch = 0;
            }
            gap = false;
            previous = arrival;
            since_epoch += duration;
            epoch = std::min(epoch, arrival - since_epoch); // the least delayed block so far defines "not behind"
            const double backlog = arrival - since_epoch - epoch;
            convert(iq, n, samples);
            decoder->demod(samples.data(), n, frequency);
            decoder->decode(frequency, arrival);
            const auto stats = decoder->stats();
            std::lock_guard<std::mutex> lock(mutex);
            square += sum;
            clipped += limit;
            blanked += zeros;
            counted += n/8;
            current.samples += n;
            current.backlog = std::max(current.backlog, backlog);
            current.locked = !stats.acquiring;
            current.colour = stats.colour;
            current.standard = stats.std_name;
            current.sync_snr = stats.sync_snr;
            current.lines_locked = stats.lock_recent;
        }
        static void on_samples(const int16_t* iq, uint32_t n, uint64_t, void* context){
            auto& self = *(Implementation*)context;
            if(self.stopping){
                birriasdr_cancel_async(self.adapter->device);
                return;
            }
            if(!self.suppressed){
                const int result = suppress_packet_detector(self.adapter->device);
                if(result < 0 && result != BIRRIASDR_ERROR_BUSY){
                    self.failure = result;
                    self.stopping = true;
                }
                self.suppressed = result == 0;
            }
            self.block(iq, n);
        }
        static void on_gap(const birriasdr_recovery_event*, void* context){
            auto& self = *(Implementation*)context;
            self.gap = true;
            self.suppressed = false; // the adapter may have been restarted
            std::lock_guard<std::mutex> lock(self.mutex);
            self.current.gaps++;
        }
        void play(){
            std::unique_ptr<FILE, int(*)(FILE*)> file(std::fopen(options.file.c_str(), "rb"), std::fclose);
            if(!file){
                throw std::runtime_error("cannot open " + options.file);
            }
            std::vector<int16_t> iq(2*BLOCK);
            while(!stopping && std::fread(iq.data(), 4, BLOCK, file.get()) == BLOCK){
                block(iq.data(), BLOCK);
            }
        }
    };
    Receiver::Receiver(const Options& options, Sink sink): implementation(std::make_unique<Implementation>(options, std::move(sink), recording)){
    }
    Receiver::~Receiver() = default;
    void Receiver::run(){
        auto& self = *implementation;
        if(!self.options.file.empty()){
            self.play();
            return;
        }
        self.adapter = std::make_unique<Adapter>(self.options, self.options.mhz*1e6 - OFFSET);
        check(birriasdr_set_recovery(self.adapter->device, 3, Implementation::on_gap, &self), "recovery");
        const int result = birriasdr_read_async(self.adapter->device, Implementation::on_samples, &self, 0, BLOCK);
        birriasdr_stream_stats stats{};
        birriasdr_get_stream_stats(self.adapter->device, &stats);
        self.adapter.reset();
        check(self.failure, "packet detector");
        if(result < 0){
            throw std::runtime_error(std::string("video adapter, stream: ") + birriasdr_strerror(result) + " (stage " + std::to_string(stats.stage) + ", firmware state " + std::to_string(stats.firmware_state) + ")");
        }
    }
    void Receiver::stop(){
        implementation->stopping = true;
    }
    Status Receiver::status(){
        auto& self = *implementation;
        std::lock_guard<std::mutex> lock(self.mutex);
        Status result = self.current;
        if(self.counted > 0){
            result.level = std::sqrt(self.square/(2*self.counted))/FULL_SCALE;
            result.clipped = self.clipped/(2*self.counted);
            result.blanked = self.blanked/self.counted;
        }
        self.square = self.clipped = self.blanked = self.counted = self.current.backlog = 0;
        return result;
    }
    std::vector<Carrier> scan(const Options& options){
        constexpr double FIRST = 5660e6, LAST = 5930e6, STEP = 30e6, EDGE = 16.5e6;
        constexpr size_t SETTLE = 6000000, KEEP = 6000000; // samples: 150 ms for buffered old samples and gain, 150 ms because the check for video fails on 60 ms and needs up to 100
        struct Capture{
            birriasdr_dev_t* device;
            std::mutex mutex;
            std::condition_variable full;
            std::vector<kp::cf> samples, block;
            size_t skip = SETTLE;
            bool done = false, stop = false;
        } capture;
        Adapter adapter(options, FIRST);
        capture.device = adapter.device;
        check(birriasdr_set_recovery(adapter.device, 3, [](const birriasdr_recovery_event*, void* context){
            auto& c = *(Capture*)context;
            std::lock_guard<std::mutex> lock(c.mutex);
            c.samples.clear(); // never analyse across a gap
        }, &capture), "recovery");
        int result = 0;
        std::thread reader([&]{
            result = birriasdr_read_async(adapter.device, [](const int16_t* iq, uint32_t n, uint64_t, void* context){
                auto& c = *(Capture*)context;
                std::lock_guard<std::mutex> lock(c.mutex);
                if(c.stop){
                    birriasdr_cancel_async(c.device);
                }
                else if(c.skip > 0){
                    c.skip -= std::min<size_t>(c.skip, n);
                }
                else if(c.samples.size() < KEEP){
                    convert(iq, n, c.block);
                    c.samples.insert(c.samples.end(), c.block.begin(), c.block.end());
                    if(c.samples.size() >= KEEP){
                        c.full.notify_one();
                    }
                }
            }, &capture, 0, BLOCK);
            std::lock_guard<std::mutex> lock(capture.mutex);
            capture.done = true;
            capture.full.notify_one();
        });
        std::vector<Carrier> carriers;
        std::string error;
        for(double center = FIRST; center <= LAST + 1 && error.empty(); center += STEP){
            std::vector<kp::cf> samples;
            {
                std::unique_lock<std::mutex> lock(capture.mutex);
                if(!capture.full.wait_for(lock, std::chrono::seconds(10), [&]{ return capture.done || capture.samples.size() >= KEEP; }) || capture.done){
                    error = "no samples";
                    break;
                }
                samples.swap(capture.samples);
                capture.skip = SIZE_MAX; // until the next frequency is set
            }
            if(center + STEP <= LAST + 1){
                const int tuned = birriasdr_set_center_freq(adapter.device, (uint64_t)(center + STEP));
                if(tuned < 0){
                    error = birriasdr_strerror(tuned);
                }
                std::lock_guard<std::mutex> lock(capture.mutex);
                capture.samples.clear();
                capture.skip = SETTLE;
            }
            kp::Psd spectrum(1024);
            spectrum.add(samples.data(), 1000000);
            for(const auto& hump: kp::find_humps(spectrum.db(), RATE, EDGE)){
                const auto found = kp::check_video(samples.data(), samples.size(), RATE, hump.offset_hz);
                const double mhz = (center + hump.offset_hz)/1e6;
                const auto* channel = kp::nearest_channel(mhz);
                carriers.push_back({mhz, hump.width_hz/1e6, hump.snr_db, found.video, found.std_name, channel ? channel->name : "-"});
            }
        }
        {
            std::lock_guard<std::mutex> lock(capture.mutex);
            capture.stop = true;
        }
        reader.join();
        if(result < 0 || !error.empty()){
            throw std::runtime_error("scan: " + (result < 0 ? std::string(birriasdr_strerror(result)) : error));
        }
        return carriers;
    }
}
