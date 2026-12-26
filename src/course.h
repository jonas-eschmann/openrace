#pragma once
#include "geometry.h"

namespace rl_tools::racing{
    template <typename T>
    struct GatePlacement{
        T x, y, z, yaw, pitch, roll; // metres, degrees; the gate's x axis is its printed-front-to-back direction
    };
    struct Passage{
        int gate;     // index into PLACEMENTS
        bool reverse; // fly against the gate's x axis
    };
    // Four RunCam 58 cm pop-up gates joined into an open-topped box. PLACEMENTS is the output of survey/photo_survey.py: origin on the floor at the box centre, x from the door towards the desk, y towards the bed.
    template <typename T>
    struct Box{
        static constexpr int REAL_GATES = 4;
        static constexpr int GATES = 8; // the last four are virtual: free-air windows that make the turnarounds explicit
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr GatePlacement<T> placement(int i){
            constexpr GatePlacement<T> VALUES[] = {
                {-0.283, -0.017, 0.290,   0.0, -1.6, -1.3},
                { 0.007, -0.285, 0.294,  92.6, -0.9,  1.8},
                { 0.283,  0.013, 0.290, 179.7, -0.8, -0.5},
                {-0.007,  0.288, 0.286, -87.3, -0.1,  1.0},
                { 0.56,  0.56, 0.42,  135, 0, 0},
                { 0.56, -0.56, 0.42,   45, 0, 0},
                {-0.56, -0.56, 0.42,  -45, 0, 0},
                {-0.56,  0.56, 0.42, -135, 0, 0},
            };
            return VALUES[i];
        }
        // Cloverleaf: straight through opposite gates, then a 270 degree left turn around a box corner
        static constexpr int PASSAGES = 12;
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr Passage passage(int i){
            constexpr Passage VALUES[] = {
                {0, false}, {2, true}, {4, false},
                {3, false}, {1, true}, {5, false},
                {2, false}, {0, true}, {6, false},
                {1, false}, {3, true}, {7, false},
            };
            return VALUES[i];
        }
        static constexpr T OUTER_HALF = 0.29, OUTER_RADIUS = 0.215;
        static constexpr T OPENING_HALF = 0.211, OPENING_RADIUS = 0.145;
        static constexpr T BAND = (OUTER_HALF + OPENING_HALF)/2;
        static constexpr T VIRTUAL_HALF = 0.33;
        // Flyable volume for the vehicle centre: fridge at y = -1.0, bed at y = +0.9, door at x = -1.45, desk at x = +1.75
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T arena_min(int i){
            constexpr T VALUES[] = {-1.20, -0.88, 0.05};
            return VALUES[i];
        }
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T arena_max(int i){
            constexpr T VALUES[] = { 1.20,  0.88, 1.60};
            return VALUES[i];
        }
        RL_TOOLS_FUNCTION_PLACEMENT static constexpr T start(int i){
            constexpr T VALUES[] = {-0.95, 0, 0.35, 0};
            return VALUES[i];
        } // x, y, z, yaw of the hover the race begins from
        // Slow way through the box for the hover policy: forwards through one gate, half a turn while it creeps over the middle, backwards through the opposite gate, and the same back.
        // The camera always looks at the box: flown straight through, it sees no mark from the far gate on.
        static constexpr T APPROACH_SECONDS = 5, TURN_SECONDS = 4, REST_SECONDS = 2, MIDDLE_HEIGHT = 0.29, TURN_FROM = 0.1; // the turn begins and ends this far from the middle: a little beyond it, the first camera direction shows only three marks
        static constexpr T CROSSING_SECONDS = 2*APPROACH_SECONDS + TURN_SECONDS + REST_SECONDS; // the return begins after the next one
        // over the middle the shuttle does not wait for the aircraft: only turning brings more marks into view
        RL_TOOLS_FUNCTION_PLACEMENT static bool turning(T seconds){
            const T t = seconds > 0 ? seconds - (int)(seconds/CROSSING_SECONDS)*CROSSING_SECONDS : (T)0;
            return t > APPROACH_SECONDS - 1 && t < APPROACH_SECONDS + TURN_SECONDS;
        }
        template <typename DEVICE>
        RL_TOOLS_FUNCTION_PLACEMENT static void shuttle(DEVICE& device, T seconds, T position[3], T& heading){ // negative: waits at the start
            const auto ease = [&](T s){
                s = math::clamp(device.math, s, (T)0, (T)1);
                return s*s*(3 - 2*s);
            };
            const int crossing = seconds > 0 ? (int)(seconds/CROSSING_SECONDS) : 0;
            const T t = seconds > 0 ? seconds - crossing*CROSSING_SECONDS : (T)0;
            const T in = ease(t/APPROACH_SECONDS), turn = ease((t - APPROACH_SECONDS)/TURN_SECONDS), out = ease((t - APPROACH_SECONDS - TURN_SECONDS)/APPROACH_SECONDS);
            const T side = crossing % 2 ? -1 : 1, outside = 1 - in + out; // 1 at both ends, 0 in the middle
            position[0] = side*((1 - in)*(start(0) + TURN_FROM) - TURN_FROM + 2*TURN_FROM*turn - out*(start(0) + TURN_FROM));
            position[1] = start(1);
            position[2] = MIDDLE_HEIGHT + (start(2) - MIDDLE_HEIGHT)*outside;
            heading = start(3) + math::PI<T>*(crossing % 2 + turn);
        }
        static constexpr int GATE_MARKS = 8;
        static constexpr int MARKS = REAL_GATES*GATE_MARKS;
    };
    template <typename T, int N>
    struct Layout{
        Pose<T> gates[N];
    };
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T radians(DEVICE&, T degrees){
        return degrees*math::PI<T>/180;
    }
    template <typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void nominal_layout(DEVICE& device, Layout<T, COURSE::GATES>& layout){
        for(int gate_i = 0; gate_i < COURSE::GATES; gate_i++){
            const GatePlacement<T> g = COURSE::placement(gate_i);
            layout.gates[gate_i].position[0] = g.x;
            layout.gates[gate_i].position[1] = g.y;
            layout.gates[gate_i].position[2] = g.z;
            euler_to_matrix(device, radians(device, g.yaw), radians(device, g.pitch), radians(device, g.roll), layout.gates[gate_i].rotation);
        }
    }
    // signed distance to a rounded square with half size h and corner radius r
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T rounded_square(DEVICE& device, T y, T z, T h, T r){
        const T dy = math::abs(device.math, y) - (h - r), dz = math::abs(device.math, z) - (h - r);
        const T oy = math::max(device.math, dy, (T)0), oz = math::max(device.math, dz, (T)0);
        return math::sqrt(device.math, oy*oy + oz*oz) + math::min(device.math, math::max(device.math, dy, dz), (T)0) - r;
    }
    // distance from a point to the nearest gate fabric
    template <typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T clearance(DEVICE& device, const Layout<T, COURSE::GATES>& layout, const T point[3]){
        T nearest = 1e3;
        for(int gate_i = 0; gate_i < COURSE::REAL_GATES; gate_i++){
            T local[3];
            to_local(layout.gates[gate_i], point, local);
            const T outside = rounded_square(device, local[1], local[2], COURSE::OUTER_HALF, COURSE::OUTER_RADIUS);
            const T inside = rounded_square(device, local[1], local[2], COURSE::OPENING_HALF, COURSE::OPENING_RADIUS);
            const T lateral = math::max(device.math, math::max(device.math, outside, -inside), (T)0);
            nearest = math::min(device.math, nearest, math::sqrt(device.math, lateral*lateral + local[0]*local[0]));
        }
        return nearest;
    }
    // position in the frame of a passage: x along the flight direction (negative before the gate), y left, z up
    template <typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void passage_local(DEVICE&, const Layout<T, COURSE::GATES>& layout, int passage_i, const T point[3], T local[3]){
        const Passage passage = COURSE::passage(passage_i);
        to_local(layout.gates[passage.gate], point, local);
        if(passage.reverse){
            local[0] = -local[0];
            local[1] = -local[1];
        }
    }
    template <typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void passage_point(DEVICE&, const Layout<T, COURSE::GATES>& layout, int passage_i, T x, T y, T z, T point[3]){
        const Passage passage = COURSE::passage(passage_i);
        const T sign = passage.reverse ? -1 : 1;
        const T local[3] = {sign*x, sign*y, z};
        to_parent(layout.gates[passage.gate], local, point);
    }
    template <typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT bool inside_opening(DEVICE& device, int passage_i, T y, T z){
        if(COURSE::passage(passage_i).gate < COURSE::REAL_GATES){
            return rounded_square(device, y, z, COURSE::OPENING_HALF, COURSE::OPENING_RADIUS) < 0;
        }
        return math::abs(device.math, y) < COURSE::VIRTUAL_HALF && math::abs(device.math, z) < COURSE::VIRTUAL_HALF;
    }
    // Detector marks of a gate: 0-3 centres of the orange patches (class 0), 4-7 centres of the white corner arcs (class 1)
    template <typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void mark_position(DEVICE&, const Layout<T, COURSE::GATES>& layout, int mark_i, T point[3]){
        const int k = mark_i % COURSE::GATE_MARKS;
        const T middle_radius = (COURSE::OUTER_RADIUS + COURSE::OPENING_RADIUS)/2;
        const T diagonal = COURSE::BAND - middle_radius + middle_radius*(T)0.70710678;
        const T a = k < 4 ? COURSE::BAND : diagonal;
        T local[3] = {0, 0, 0};
        if(k < 4){
            local[1 + (k & 1)] = k < 2 ? a : -a;
        }
        else{
            local[1] = (k & 1) ? a : -a;
            local[2] = (k & 2) ? a : -a;
        }
        to_parent(layout.gates[mark_i/COURSE::GATE_MARKS], local, point);
    }
    RL_TOOLS_FUNCTION_PLACEMENT inline int mark_class(int mark_i){
        return (mark_i % 8) < 4 ? 0 : 1;
    }
}
