#include "detector_includes.h"
#include "inference.h"
#include <stb_image_write.h>
#include <iostream>
#include <map>
#include <memory>
#include <random>

// Real photos of the course -> detector -> estimator, compared with the camera poses of the photo survey
namespace rlt = rl_tools;
namespace racing = rlt::racing;
namespace detector = rlt::racing::detector;
using DEVICE = rlt::devices::DEVICE_FACTORY<>;
using DEVICE_GPU = rlt::devices::DEVICE_FACTORY_CUDA<>;
using namespace config;

struct Counts{
    int marks = 0, found = 0, detections = 0, wrong = 0, fixes = 0, trials = 0;
    std::vector<float> errors, position, angle;
};
float median(std::vector<float> values){
    if(values.empty()){
        return NAN;
    }
    std::sort(values.begin(), values.end());
    return values[values.size()/2];
}
int main(int argc, char** argv){
    using namespace rl_tools;
    if(argc != 3){
        std::cerr << "Usage: " << argv[0] << " detector.tar directory-of-photo_frames.py\n";
        return 2;
    }
    DEVICE device;
    DEVICE_GPU device_gpu;
    init(device);
    init(device_gpu);
    auto inference = std::make_unique<detector::Inference<DEVICE_GPU>>();
    detector::malloc(device, device_gpu, *inference, argv[1]);
    const std::string directory = argv[2];
    std::ifstream frames(directory + "/frames.rgb", std::ios::binary), poses(directory + "/frames.txt");
    racing::Layout<T, COURSE::GATES> layout;
    racing::nominal_layout<COURSE>(device, layout);
    racing::Mount<T> mount;
    racing::camera_axes<CAMERA>(device, racing::radians(device, CAMERA::TILT), (T)0, mount.axes);
    for(int k = 0; k < 3; k++){
        mount.offset[k] = CAMERA::offset(k);
    }
    std::vector<unsigned char> frame(CAMERA::WIDTH*CAMERA::HEIGHT*3), sheet;
    std::map<std::string, Counts> summary;
    std::mt19937 rng(0);
    std::normal_distribution<T> normal;
    std::string photo, variant;
    T zoom, eye[3], optical_from_world[9];
    int n = 0;
    while(poses >> photo >> variant >> zoom){
        for(T& v: eye){
            poses >> v;
        }
        for(T& v: optical_from_world){
            poses >> v;
        }
        frames.read((char*)frame.data(), frame.size());
        detector::Detections detections;
        detector::detect(device, device_gpu, *inference, frame.data(), detections);
        Counts& counts = summary[variant + " zoom " + std::to_string(zoom).substr(0, 3)];
        const auto plot = [&](int x, int y, int r, int g, int b){
            if(x >= 0 && x < CAMERA::WIDTH && y >= 0 && y < CAMERA::HEIGHT){
                unsigned char* p = frame.data() + (y*CAMERA::WIDTH + x)*3;
                p[0] = r;
                p[1] = g;
                p[2] = b;
            }
        };
        std::vector<bool> explained(detections.n, false);
        for(int mark_i = 0; mark_i < COURSE::MARKS; mark_i++){
            T mark[3], optical[3], pixel[2];
            racing::mark_position<COURSE>(device, layout, mark_i, mark);
            const T ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
            racing::rotate(optical_from_world, ray, optical);
            optical[0] *= zoom;
            optical[1] *= zoom;
            if(!racing::project<CAMERA>(optical, pixel) || !racing::mark_visible<CAMERA, COURSE>(device, layout, eye, mark_i, mark)){
                continue;
            }
            counts.marks++;
            T best = 8*8;
            for(int i = 0; i < detections.n; i++){
                const T dx = detections.marks[i].pixel[0] - pixel[0], dy = detections.marks[i].pixel[1] - pixel[1];
                if(detections.marks[i].mark_class == racing::mark_class(mark_i) && dx*dx + dy*dy < 8*8){
                    explained[i] = true;
                    best = std::min(best, dx*dx + dy*dy);
                }
            }
            if(best < 8*8){
                counts.found++;
                counts.errors.push_back(std::sqrt(best));
            }
            for(int k = -4; k <= 4; k++){
                plot(pixel[0] + k, pixel[1], 0, 255, 0);
                plot(pixel[0], pixel[1] + k, 0, 255, 0);
            }
        }
        counts.detections += detections.n;
        for(int i = 0; i < detections.n; i++){
            counts.wrong += !explained[i];
            for(int k = -4; k <= 4; k++){
                plot(detections.marks[i].pixel[0] + k, detections.marks[i].pixel[1] + k, 255, detections.marks[i].mark_class*255, 255);
                plot(detections.marks[i].pixel[0] + k, detections.marks[i].pixel[1] - k, 255, detections.marks[i].mark_class*255, 255);
            }
        }
        sheet.insert(sheet.end(), frame.begin(), frame.end());
        if(zoom == 1){ // the pose fit needs the true scale
            T R[9], q_true[4], offset[3], position[3];
            for(int i = 0; i < 3; i++){
                for(int j = 0; j < 3; j++){ // body to world = world_from_optical * optical_from_body
                    R[3*i + j] = 0;
                    for(int k = 0; k < 3; k++){
                        R[3*i + j] += optical_from_world[3*k + i]*mount.axes[3*k + j];
                    }
                }
            }
            racing::rotate(R, mount.offset, offset);
            for(int i = 0; i < 3; i++){
                position[i] = eye[i] - offset[i];
            }
            racing::matrix_to_quaternion(device, R, q_true);
            for(int trial = 0; trial < 20; trial++){
                racing::Estimator<T> e{};
                T turn[3];
                for(int i = 0; i < 3; i++){
                    e.mean.position[i] = position[i] + (T)0.08*normal(rng);
                    turn[i] = (T)0.12*normal(rng);
                }
                for(int i = 0; i < 4; i++){
                    e.mean.orientation[i] = q_true[i];
                }
                racing::integrate_rotation(device, e.mean.orientation, turn);
                e.mean.thrust_scale = 1;
                racing::reset_covariance(e);
                for(int i = 0; i < 3; i++){
                    e.covariance[racing::packed(i, i)] = 0.08*0.08;
                    e.covariance[racing::packed(6 + i, 6 + i)] = 0.12*0.12;
                }
                racing::update<CAMERA, COURSE>(device, e, layout, mount, detections.marks, detections.n);
                T squared = 0, dot = 0;
                for(int i = 0; i < 3; i++){
                    squared += (e.mean.position[i] - position[i])*(e.mean.position[i] - position[i]);
                }
                for(int i = 0; i < 4; i++){
                    dot += e.mean.orientation[i]*q_true[i];
                }
                counts.position.push_back(std::sqrt(squared));
                counts.angle.push_back(2*std::acos(std::min((T)1, std::abs(dot)))*180/M_PI);
                counts.trials++;
                counts.fixes += counts.position.back() < 0.06 && counts.angle.back() < 4;
            }
        }
        n++;
    }
    constexpr int COLUMNS = 6;
    const int rows = (n + COLUMNS - 1)/COLUMNS;
    std::vector<unsigned char> image((size_t)rows*COLUMNS*frame.size());
    for(int i = 0; i < n; i++){
        for(int y = 0; y < CAMERA::HEIGHT; y++){
            std::copy_n(sheet.data() + ((size_t)i*CAMERA::HEIGHT + y)*CAMERA::WIDTH*3, CAMERA::WIDTH*3, image.data() + (((size_t)(i/COLUMNS)*CAMERA::HEIGHT + y)*COLUMNS + i % COLUMNS)*CAMERA::WIDTH*3);
        }
    }
    stbi_write_png((directory + "/detections.png").c_str(), COLUMNS*CAMERA::WIDTH, rows*CAMERA::HEIGHT, 3, image.data(), 0);
    for(const auto& [name, c]: summary){
        std::cout << name << ": found " << c.found << " of " << c.marks << " marks, " << c.wrong << " of " << c.detections << " detections unexplained, median error " << median(c.errors) << " px";
        if(c.trials){
            std::cout << "; one-frame pose fix within 6 cm and 4 deg " << c.fixes << " of " << c.trials << ", median " << median(c.position) << " m " << median(c.angle) << " deg";
        }
        std::cout << std::endl;
        metra::log("drone-racing/photos/" + name + "/recall", (double)c.found/c.marks);
    }
}
