#pragma once
#include "camera.h"
#include <rl_tools/hyperlux/operations_cpu_mux.h>
#include <rl_tools/hyperlux/datasets/procthor/operations_cpu.h>
#include <rl_tools/hyperlux/datasets/glb/operations_cpu.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

// Host-side construction of training rooms: a ProcTHOR home with the gate box standing on free floor
namespace rl_tools::racing::scene{
    struct Appearance{
        float white[3], orange[3], line[3], rim[3];
        float roughness;
        float opening_inset, outer_inset; // black rim widths
        float patch_half_width;
        unsigned scribble_seed;
    };
    template <typename RNG>
    Appearance sample_appearance(RNG& rng){
        auto uniform = [&](float low, float high){
            return std::uniform_real_distribution<float>(low, high)(rng);
        };
        Appearance a;
        const float white = uniform(0.72, 0.97), tint = uniform(-0.04, 0.04);
        const float orange[3] = {uniform(0.80, 0.98), uniform(0.26, 0.44), uniform(0.08, 0.24)};
        const float grey = uniform(0.45, 0.7), black = uniform(0.01, 0.06);
        for(int i = 0; i < 3; i++){
            a.white[i] = std::min(1.f, white + (i == 0 ? tint : i == 2 ? -tint : 0));
            a.orange[i] = orange[i];
            a.line[i] = grey;
            a.rim[i] = black;
        }
        a.roughness = uniform(0.5, 1);
        a.outer_inset = uniform(0.012, 0.020);
        a.opening_inset = uniform(0.008, 0.015);
        a.patch_half_width = uniform(0.085, 0.105);
        a.scribble_seed = rng();
        return a;
    }
    // print of a RunCam pop-up gate: hexagon pattern on white, orange patches with white lettering at the four side midpoints, black rims
    template <typename COURSE, typename DEVICE>
    hyperlux::Texture paint(DEVICE& device, const Appearance& a){
        constexpr int N = 768;
        using T = float;
        auto pixels = std::make_shared<std::vector<uint8_t>>(N*N*4, 255);
        std::mt19937 rng(a.scribble_seed);
        struct Stroke{ float x, y, w, h, slant; };
        std::vector<Stroke> strokes[4];
        for(auto& patch: strokes){
            const int n = 5 + rng() % 4;
            for(int i = 0; i < n; i++){
                const float letter = 0.11f/n;
                patch.push_back({-0.055f + letter*(i + 0.5f), 0.f, letter*(0.12f + 0.14f*(rng() % 100)/100), 0.010f + 0.012f*(rng() % 100)/100, 0.2f});
                patch.push_back({-0.055f + letter*(i + 0.6f), -0.012f + 0.024f*(rng() % 100)/100, letter*0.35f, 0.0025f, 0.f});
            }
        }
        for(int row = 0; row < N; row++){
            for(int column = 0; column < N; column++){
                const T y = ((column + (T)0.5)/N*2 - 1)*COURSE::OUTER_HALF, z = (1 - (row + (T)0.5)/N*2)*COURSE::OUTER_HALF;
                const T outer = rounded_square(device, y, z, COURSE::OUTER_HALF, COURSE::OUTER_RADIUS), inner = rounded_square(device, y, z, COURSE::OPENING_HALF, COURSE::OPENING_RADIUS);
                const float* color = a.white;
                // distance to the nearest hexagon border of a lattice with 22 mm pitch
                const T pitch = 0.022;
                const T u = y/pitch, v = z/(pitch*(T)0.866);
                T best = 1e3, second = 1e3;
                for(int j = (int)std::floor(v) - 1; j <= (int)std::floor(v) + 2; j++){
                    const T shift = (j & 1) ? 0.5 : 0;
                    for(int i = (int)std::floor(u) - 1; i <= (int)std::floor(u) + 2; i++){
                        const T dx = u - (i + shift), dy = (v - j)*(T)0.866;
                        const T d = std::sqrt(dx*dx + dy*dy);
                        if(d < best){
                            second = best;
                            best = d;
                        }
                        else{
                            second = std::min(second, d);
                        }
                    }
                }
                const bool line = second - best < 0.12;
                const int side = std::abs(y) > std::abs(z) ? (y > 0 ? 0 : 2) : (z > 0 ? 1 : 3);
                const T along = side % 2 == 0 ? z : y, across = side % 2 == 0 ? y : z;
                const T jag = 0.012*std::sin(across*300) + 0.006*std::sin(across*733 + side);
                if(std::abs(along) < a.patch_half_width + jag){
                    color = a.orange;
                    const T radial = std::abs(across) - COURSE::BAND;
                    for(const auto& s: strokes[side]){
                        const T dx = along - s.x - s.slant*radial, dy = radial - s.y;
                        if(std::abs(dx) < s.w && std::abs(dy) < s.h){
                            color = a.white;
                        }
                    }
                }
                else if(line){
                    color = a.line;
                }
                if(outer > -a.outer_inset || inner < a.opening_inset){
                    color = a.rim;
                }
                for(int c = 0; c < 3; c++){
                    (*pixels)[(row*N + column)*4 + c] = (uint8_t)(255*color[c]);
                }
            }
        }
        hyperlux::Texture texture;
        texture.pixels = pixels;
        texture.width = texture.height = N;
        return texture;
    }
    inline void boundary(float angle, float half, float radius, float& y, float& z){
        const float c = std::cos(angle), s = std::sin(angle);
        // ray march the rounded square: bisection on the signed distance
        float low = 0, high = 2*half;
        devices::DefaultCPU device;
        for(int i = 0; i < 24; i++){
            const float middle = (low + high)/2;
            (rounded_square(device, middle*c, middle*s, half, radius) < 0 ? low : high) = middle;
        }
        y = low*c;
        z = low*s;
    }
    inline void add_quad(hyperlux::Mesh& mesh, const float p[4][3], const float n[3], const float uv[4][2]){
        const int base = mesh.vertices.size()/3;
        for(int i = 0; i < 4; i++){
            mesh.vertices.insert(mesh.vertices.end(), p[i], p[i] + 3);
            mesh.normals.insert(mesh.normals.end(), n, n + 3);
            mesh.tex_coords.insert(mesh.tex_coords.end(), uv[i], uv[i] + 2);
        }
        for(int i: {0, 1, 2, 0, 2, 3}){
            mesh.indices.push_back(base + i);
        }
    }
    template <typename COURSE, typename DEVICE>
    hyperlux::Object gate_object(DEVICE& device, const Appearance& appearance){
        constexpr int SEGMENTS = 96;
        constexpr float THICKNESS = 0.005;
        hyperlux::Mesh print, rim;
        for(int i = 0; i < 3; i++){
            print.color[i] = 1;
            rim.color[i] = appearance.rim[i];
        }
        print.texture = paint<COURSE>(device, appearance);
        print.roughness = appearance.roughness;
        rim.roughness = 0.9;
        const float zero[4][2] = {};
        for(int k = 0; k < SEGMENTS; k++){
            const float angle[2] = {2*math::PI<float>*k/SEGMENTS, 2*math::PI<float>*(k + 1)/SEGMENTS};
            float outer[2][2], inner[2][2];
            for(int e = 0; e < 2; e++){
                boundary(angle[e], COURSE::OUTER_HALF, COURSE::OUTER_RADIUS, outer[e][0], outer[e][1]);
                boundary(angle[e], COURSE::OPENING_HALF, COURSE::OPENING_RADIUS, inner[e][0], inner[e][1]);
            }
            for(float side: {-1.f, 1.f}){
                const float x = side*THICKNESS/2;
                const float p[4][3] = {{x, inner[0][0], inner[0][1]}, {x, outer[0][0], outer[0][1]}, {x, outer[1][0], outer[1][1]}, {x, inner[1][0], inner[1][1]}};
                const float n[3] = {side, 0, 0};
                float uv[4][2];
                for(int i = 0; i < 4; i++){
                    uv[i][0] = (p[i][1]/COURSE::OUTER_HALF + 1)/2;
                    uv[i][1] = (1 - p[i][2]/COURSE::OUTER_HALF)/2;
                }
                add_quad(print, p, n, uv);
            }
            for(auto* ring: {outer, inner}){
                const float sign = ring == outer ? 1 : -1, h = THICKNESS;
                const float p[4][3] = {{-h, ring[0][0], ring[0][1]}, {h, ring[0][0], ring[0][1]}, {h, ring[1][0], ring[1][1]}, {-h, ring[1][0], ring[1][1]}};
                const float middle = (angle[0] + angle[1])/2;
                const float n[3] = {0, sign*std::cos(middle), sign*std::sin(middle)};
                add_quad(rim, p, n, zero);
            }
        }
        hyperlux::Object object;
        object.name = "gate";
        object.meshes = {print, rim};
        return object;
    }
    // black hook-and-loop straps that tie neighbouring gates together
    inline hyperlux::Object strap_object(){
        hyperlux::Mesh mesh;
        for(float& c: mesh.color){
            c = 0.02;
        }
        const float h[3] = {0.018, 0.018, 0.045};
        const float zero[4][2] = {};
        for(int axis = 0; axis < 3; axis++){
            for(float side: {-1.f, 1.f}){
                const int a = (axis + 1) % 3, b = (axis + 2) % 3;
                float p[4][3], n[3] = {0, 0, 0};
                n[axis] = side;
                for(int i = 0; i < 4; i++){
                    p[i][axis] = side*h[axis];
                    p[i][a] = (i == 1 || i == 2 ? 1 : -1)*h[a];
                    p[i][b] = (i >= 2 ? 1 : -1)*h[b];
                }
                add_quad(mesh, p, n, zero);
            }
        }
        hyperlux::Object object;
        object.name = "strap";
        object.meshes = {mesh};
        return object;
    }
    struct Site{
        float x, y, z, yaw;
        int obstructions; // triangles inside the flight volume
    };
    // Floor position with the fewest triangles in a volume of the given half size: ProcTHOR floors are horizontal, furniture is not annotated in the GLBs
    template <typename RNG>
    Site find_site(const hyperlux::Scene& scene, RNG& rng, float half, float height){
        struct Bounds{ float low[3], high[3]; };
        std::vector<Bounds> triangles;
        std::vector<std::array<float, 3>> floor;
        for(const auto& instance: scene.instances){
            const float* M = instance.transform;
            for(const auto& mesh: scene.objects[instance.object].meshes){
                for(size_t t = 0; t + 2 < mesh.indices.size(); t += 3){
                    Bounds b{{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}};
                    float p[3][3];
                    for(int k = 0; k < 3; k++){
                        const float* v = mesh.vertices.data() + 3*mesh.indices[t + k];
                        for(int i = 0; i < 3; i++){
                            p[k][i] = instance.identity ? v[i] : M[4*i]*v[0] + M[4*i + 1]*v[1] + M[4*i + 2]*v[2] + M[4*i + 3];
                            b.low[i] = std::min(b.low[i], p[k][i]);
                            b.high[i] = std::max(b.high[i], p[k][i]);
                        }
                    }
                    if(b.high[2] > 0.03f && b.low[2] < height){
                        triangles.push_back(b);
                    }
                    const float area = (p[1][0] - p[0][0])*(p[2][1] - p[0][1]) - (p[1][1] - p[0][1])*(p[2][0] - p[0][0]);
                    if(b.high[2] < 0.03f && b.low[2] > -0.05f && std::abs(area) > 0.5f){
                        for(int s = 0; s < 40; s++){
                            float u = std::uniform_real_distribution<float>(0, 1)(rng), v = std::uniform_real_distribution<float>(0, 1)(rng);
                            if(u + v > 1){
                                u = 1 - u;
                                v = 1 - v;
                            }
                            floor.push_back({p[0][0] + u*(p[1][0] - p[0][0]) + v*(p[2][0] - p[0][0]), p[0][1] + u*(p[1][1] - p[0][1]) + v*(p[2][1] - p[0][1]), b.high[2]});
                        }
                    }
                }
            }
        }
        Site best{0, 0, 0, 0, 1 << 30};
        std::shuffle(floor.begin(), floor.end(), rng);
        floor.resize(std::min<size_t>(floor.size(), 400));
        for(const auto& f: floor){
            int count = 0;
            for(const auto& b: triangles){
                count += b.high[0] > f[0] - half && b.low[0] < f[0] + half && b.high[1] > f[1] - half && b.low[1] < f[1] + half;
                if(count >= best.obstructions){
                    break;
                }
            }
            if(count < best.obstructions){
                best = {f[0], f[1], f[2], std::uniform_real_distribution<float>(-math::PI<float>, math::PI<float>)(rng), count};
            }
        }
        return best;
    }
    // places the course at the site and returns the site pose
    template <typename COURSE, typename DEVICE, typename RNG>
    Pose<float> add_course(DEVICE& device, hyperlux::Scene& scene, const Layout<float, COURSE::GATES>& layout, const Site& site, RNG& rng){
        Pose<float> base;
        base.position[0] = site.x;
        base.position[1] = site.y;
        base.position[2] = site.z;
        euler_to_matrix(device, site.yaw, 0.f, 0.f, base.rotation);
        const Appearance appearance = sample_appearance(rng);
        auto place = [&](const Pose<float>& local, size_t object){
            hyperlux::Instance instance;
            instance.object = object;
            instance.identity = false;
            float R[9], p[3];
            compose(base.rotation, local.rotation, R);
            to_parent(base, local.position, p);
            for(int i = 0; i < 3; i++){
                for(int j = 0; j < 3; j++){
                    instance.transform[4*i + j] = R[3*i + j];
                }
                instance.transform[4*i + 3] = p[i];
            }
            scene.instances.push_back(instance);
        };
        scene.objects.push_back(gate_object<COURSE>(device, appearance));
        for(int gate_i = 0; gate_i < COURSE::REAL_GATES; gate_i++){
            place(layout.gates[gate_i], scene.objects.size() - 1);
        }
        scene.objects.push_back(strap_object());
        for(int k = 0; k < 4; k++){
            Pose<float> strap;
            euler_to_matrix(device, std::uniform_real_distribution<float>(-0.5, 0.5)(rng), 0.f, 0.f, strap.rotation);
            strap.position[0] = (k & 1 ? 1 : -1)*0.29f;
            strap.position[1] = (k & 2 ? 1 : -1)*0.29f;
            strap.position[2] = 0.30f + std::uniform_real_distribution<float>(-0.03, 0.03)(rng);
            place(strap, scene.objects.size() - 1);
        }
        return base;
    }
}
