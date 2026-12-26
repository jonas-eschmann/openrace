#include "detector_includes.h"
#include "inference.h"
#include <iostream>
#include <memory>

// Runs a detector over onboard.rgb of a flight log: frame, u, v, class, std of every mark, as in marks.csv
namespace rlt = rl_tools;
namespace detector = rlt::racing::detector;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<>;
using namespace config;

int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc != 4){
        std::cerr << "Usage: " << argv[0] << " detector.tar onboard.rgb marks.csv\n";
        return 2;
    }
    DEVICE device;
    DEVICE_GPU device_gpu;
    init(device);
    init(device_gpu);
    auto inference = std::make_unique<detector::Inference<DEVICE_GPU>>();
    detector::malloc(device, device_gpu, *inference, argv[1]);
    std::ifstream video(argv[2], std::ios::binary);
    std::ofstream out(argv[3]);
    out << "frame,u,v,class,std\n";
    std::vector<unsigned char> frame(CAMERA::WIDTH*CAMERA::HEIGHT*3);
    int n = 0;
    for(; video.read((char*)frame.data(), frame.size()); n++){
        detector::Detections detections;
        detector::detect(device, device_gpu, *inference, frame.data(), detections);
        for(int i = 0; i < detections.n; i++){
            const auto& d = detections.marks[i];
            out << n << "," << d.pixel[0] << "," << d.pixel[1] << "," << d.mark_class << "," << d.std << "\n";
        }
    }
    std::cout << n << " frames\n";
    return n == 0;
}
