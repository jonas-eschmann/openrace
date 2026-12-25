#pragma once
#include <rl_tools/rl_tools.h>

namespace rl_tools::racing{
    // Right-handed FLU frames: x forward, y left, z up. Rotations are row-major body-to-parent matrices, quaternions are w, x, y, z.
    template <typename T>
    struct Pose{
        T position[3];
        T rotation[9];
    };
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void rotate(const T R[9], const T v[3], T out[3]){
        for(int i = 0; i < 3; i++){
            out[i] = R[3*i]*v[0] + R[3*i + 1]*v[1] + R[3*i + 2]*v[2];
        }
    }
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void rotate_inverse(const T R[9], const T v[3], T out[3]){
        for(int i = 0; i < 3; i++){
            out[i] = R[i]*v[0] + R[3 + i]*v[1] + R[6 + i]*v[2];
        }
    }
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void compose(const T A[9], const T B[9], T out[9]){
        for(int i = 0; i < 3; i++){
            for(int j = 0; j < 3; j++){
                out[3*i + j] = A[3*i]*B[j] + A[3*i + 1]*B[3 + j] + A[3*i + 2]*B[6 + j];
            }
        }
    }
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void to_local(const Pose<T>& pose, const T point[3], T local[3]){
        const T d[3] = {point[0] - pose.position[0], point[1] - pose.position[1], point[2] - pose.position[2]};
        rotate_inverse(pose.rotation, d, local);
    }
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void to_parent(const Pose<T>& pose, const T local[3], T point[3]){
        rotate(pose.rotation, local, point);
        for(int i = 0; i < 3; i++){
            point[i] += pose.position[i];
        }
    }
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void quaternion_to_matrix(const T q[4], T R[9]){
        const T w = q[0], x = q[1], y = q[2], z = q[3];
        R[0] = 1 - 2*(y*y + z*z); R[1] = 2*(x*y - w*z);     R[2] = 2*(x*z + w*y);
        R[3] = 2*(x*y + w*z);     R[4] = 1 - 2*(x*x + z*z); R[5] = 2*(y*z - w*x);
        R[6] = 2*(x*z - w*y);     R[7] = 2*(y*z + w*x);     R[8] = 1 - 2*(x*x + y*y);
    }
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void matrix_to_quaternion(DEVICE& device, const T R[9], T q[4]){
        // the largest of the four candidates is numerically safe
        const T squares[4] = {1 + R[0] + R[4] + R[8], 1 + R[0] - R[4] - R[8], 1 - R[0] + R[4] - R[8], 1 - R[0] - R[4] + R[8]};
        int best = 0;
        for(int i = 1; i < 4; i++){
            best = squares[i] > squares[best] ? i : best;
        }
        const T products[4][4] = {
            {squares[0], R[7] - R[5], R[2] - R[6], R[3] - R[1]},
            {R[7] - R[5], squares[1], R[1] + R[3], R[2] + R[6]},
            {R[2] - R[6], R[1] + R[3], squares[2], R[5] + R[7]},
            {R[3] - R[1], R[2] + R[6], R[5] + R[7], squares[3]}
        };
        const T scale = 1/(2*math::sqrt(device.math, squares[best]));
        for(int i = 0; i < 4; i++){
            q[i] = products[best][i]*scale;
        }
    }
    // q <- q * exp(angle), second order and renormalized: accurate to 1e-4 rad for the sub-0.2 rad steps used here
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void integrate_rotation(DEVICE& device, T q[4], const T angle[3]){
        const T x = angle[0]/2, y = angle[1]/2, z = angle[2]/2;
        const T half_squared = x*x + y*y + z*z;
        const T dw = 1 - half_squared/2, s = 1 - half_squared/6;
        const T a = q[0], b = q[1], c = q[2], d = q[3];
        q[0] = a*dw - s*(b*x + c*y + d*z);
        q[1] = b*dw + s*(a*x + c*z - d*y);
        q[2] = c*dw + s*(a*y + d*x - b*z);
        q[3] = d*dw + s*(a*z + b*y - c*x);
        const T n = 1/math::sqrt(device.math, q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        for(int i = 0; i < 4; i++){
            q[i] *= n;
        }
    }
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void euler_to_matrix(DEVICE& device, T yaw, T pitch, T roll, T R[9]){
        const T cy = math::cos(device.math, yaw), sy = math::sin(device.math, yaw), cp = math::cos(device.math, pitch), sp = math::sin(device.math, pitch), cr = math::cos(device.math, roll), sr = math::sin(device.math, roll);
        R[0] = cy*cp; R[1] = cy*sp*sr - sy*cr; R[2] = cy*sp*cr + sy*sr;
        R[3] = sy*cp; R[4] = sy*sp*sr + cy*cr; R[5] = sy*sp*cr - cy*sr;
        R[6] = -sp;   R[7] = cp*sr;            R[8] = cp*cr;
    }
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void euler_to_quaternion(DEVICE& device, T yaw, T pitch, T roll, T q[4]){
        const T cy = math::cos(device.math, yaw/2), sy = math::sin(device.math, yaw/2), cp = math::cos(device.math, pitch/2), sp = math::sin(device.math, pitch/2), cr = math::cos(device.math, roll/2), sr = math::sin(device.math, roll/2);
        q[0] = cr*cp*cy + sr*sp*sy;
        q[1] = sr*cp*cy - cr*sp*sy;
        q[2] = cr*sp*cy + sr*cp*sy;
        q[3] = cr*cp*sy - sr*sp*cy;
    }
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T norm(DEVICE& device, const T v[3]){
        return math::sqrt(device.math, v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    }
}
