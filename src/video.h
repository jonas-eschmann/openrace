#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Analog 5.8 GHz video through an MT7921AU WiFi adapter: BirriaSDR delivers raw samples, kepyur turns them into pictures.
// Plain C++ on purpose: kepyur needs C++20, the CUDA programs are C++17.
namespace analog{
    struct Options{
        double mhz = 5880;      // carrier
        int lna = 5, lpf = 7;   // gain codes 0..5 and 0..8 (not dB); reduce them if samples clip
        std::string file;       // recording to decode instead of the adapter
        double record = 0;      // s of raw samples to keep in memory (160 MB/s), see Receiver::recording
    };
    struct Picture{
        const uint8_t* rgbx;    // valid during the callback only
        int width, height;      // 720 x 484 NTSC, 720 x 576 PAL
        double first, last;     // steady clock, s: when the samples of the first and the last line reached the host; 0 if unknown
    };
    struct Status{
        bool locked = false, colour = false;
        std::string standard;
        double sync_snr = 0;    // sync depth over its noise
        double lines_locked = 0;// recent fraction
        double clipped = 0;     // fraction of samples at the limit since the last call
        double blanked = 0;     // fraction of samples the adapter replaced by zeros since the last call
        double level = 0;       // rms, fraction of full scale, since the last call
        double backlog = 0;     // s the decoder is behind the adapter, worst since the last call
        long pictures = 0, withheld = 0, gaps = 0;
        double samples = 0;
    };
    struct Receiver{
        using Sink = std::function<void(const Picture&)>; // called on the receiving thread and must not block
        Receiver(const Options& options, Sink sink);
        ~Receiver();
        void run();             // blocks until stop() or the end of the recording, throws if the adapter fails
        void stop();            // any thread
        Status status();        // any thread
        std::vector<int16_t> recording; // interleaved I, Q; read it after run() has returned
    private:
        struct Implementation;
        std::unique_ptr<Implementation> implementation;
    };
    struct Carrier{
        double mhz, width_mhz, snr_db;
        bool video;
        std::string standard, channel;
    };
    std::vector<Carrier> scan(const Options& options); // 5645 to 5945 MHz, about 5 s
}
