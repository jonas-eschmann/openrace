#pragma once
#include "estimator.h"
#include <algorithm>

// Repairs an estimate that marks were assigned to wrongly, for example after a gap in the video: tries poses around the present one and keeps the one that explains the detections best.
// Only for the flight program: too slow for the GPU simulation. The box looks the same from all four sides, so the search stays close to the present pose.
namespace rl_tools::racing{
    template <typename CAMERA, typename COURSE, typename DEVICE, typename T>
    bool relocate(DEVICE& device, Estimator<T>& e, const Layout<T, COURSE::GATES>& layout, const Mount<T>& mount, const Detection<T>* detections, int n_detections, int used, const T trusted[3], T trusted_seconds){
        constexpr int MIN_DETECTIONS = 6, STEPS = 2, MARGIN = 5; // MARGIN: detections it has to explain in addition, 3 replaced good estimates too often
        constexpr T SPACING = 0.12, MAX_SPEED = 1.5;
        if(n_detections < MIN_DETECTIONS){
            return false;
        }
        Estimator<T> best = e;
        int best_used = used;
        for(int x = -STEPS; x <= STEPS; x++){
            for(int y = -STEPS; y <= STEPS; y++){
                for(int z = -STEPS; z <= STEPS; z++){
                    Estimator<T> candidate = e;
                    const T offset[3] = {x*SPACING, y*SPACING, z*SPACING};
                    for(int i = 0; i < 3; i++){
                        candidate.mean.position[i] = trusted[i] + offset[i];
                    }
                    reset_covariance(candidate, (T)3);
                    if(update<CAMERA, COURSE>(device, candidate, layout, mount, detections, n_detections) < EstimatorParameters<T>::MIN_MARKS_LOST){
                        continue;
                    }
                    reset_covariance(candidate, (T)1);
                    update<CAMERA, COURSE>(device, candidate, layout, mount, detections, n_detections);
                    reset_covariance(candidate, (T)0.3); // how many detections fit the refined pose
                    const int explained = update<CAMERA, COURSE>(device, candidate, layout, mount, detections, n_detections);
                    if(explained > best_used){
                        best_used = explained;
                        best = candidate;
                    }
                }
            }
        }
        T moved = 0;
        for(int i = 0; i < 3; i++){
            moved += (best.mean.position[i] - trusted[i])*(best.mean.position[i] - trusted[i]);
        }
        if(best_used < used + MARGIN || best_used*10 < n_detections*6 || math::sqrt(device.math, moved) > (T)0.1 + MAX_SPEED*trusted_seconds){
            return false;
        }
        const Motion<T> before = e.mean;
        e = best;
        for(int i = 0; i < 3; i++){ // the velocity was corrected with wrong marks, too
            const T travelled = (best.mean.position[i] - trusted[i])/math::max(device.math, trusted_seconds, (T)0.1);
            e.mean.velocity[i] = math::clamp(device.math, travelled, (T)-1, (T)1);
            e.mean.rate[i] = before.rate[i];
        }
        e.mean.thrust_scale = before.thrust_scale;
        reset_covariance(e, (T)1);
        for(int i = 0; i < 3; i++){
            e.covariance[packed(error_state::VELOCITY + i, error_state::VELOCITY + i)] = (T)0.4*(T)0.4;
        }
        return true;
    }

    // How many detections a pose explains: each mark once, a detection right on its mark counts one, 8 pixels away nothing.
    template <typename CAMERA, typename COURSE, typename DEVICE, typename T>
    T explained(DEVICE& device, const Motion<T>& pose, const Layout<T, COURSE::GATES>& layout, const Mount<T>& mount, const Detection<T>* detections, int n_detections){
        constexpr T RANGE2 = 8*8;
        T R[9], optical_from_world[9], eye[3];
        quaternion_to_matrix(pose.orientation, R);
        rotate(R, mount.offset, eye);
        for(int i = 0; i < 3; i++){
            eye[i] += pose.position[i];
            for(int j = 0; j < 3; j++){
                optical_from_world[3*i + j] = mount.axes[3*i]*R[3*j] + mount.axes[3*i + 1]*R[3*j + 1] + mount.axes[3*i + 2]*R[3*j + 2];
            }
        }
        struct Pair{
            T distance2;
            int detection, mark;
        };
        Pair pairs[MAX_DETECTIONS*COURSE::MARKS];
        int n_pairs = 0;
        for(int mark_i = 0; mark_i < COURSE::MARKS; mark_i++){
            T mark[3], optical[3], pixel[2];
            mark_position<COURSE>(device, layout, mark_i, mark);
            const T ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
            rotate(optical_from_world, ray, optical);
            if(!project<CAMERA>(optical, pixel, (T)-8) || !mark_visible<CAMERA, COURSE>(device, layout, eye, mark_i, mark)){
                continue;
            }
            for(int i = 0; i < n_detections; i++){
                const T dx = detections[i].pixel[0] - pixel[0], dy = detections[i].pixel[1] - pixel[1];
                if(detections[i].mark_class == mark_class(mark_i) && dx*dx + dy*dy < RANGE2){
                    pairs[n_pairs++] = {dx*dx + dy*dy, i, mark_i};
                }
            }
        }
        std::sort(pairs, pairs + n_pairs, [](const Pair& a, const Pair& b){ return a.distance2 < b.distance2; });
        bool detection_used[MAX_DETECTIONS] = {}, mark_used[COURSE::MARKS] = {};
        T sum = 0;
        for(int i = 0; i < n_pairs; i++){
            if(!detection_used[pairs[i].detection] && !mark_used[pairs[i].mark]){
                detection_used[pairs[i].detection] = mark_used[pairs[i].mark] = true;
                sum += 1 - pairs[i].distance2/RANGE2;
            }
        }
        return sum;
    }

    struct Doubt{
        int frames; // consecutive ones in which the same other position explained the picture better
        float offset[3];
    };
    // In fast flight marks of the wrong gate can pull the estimate away while it stays certain, and then it rarely finds back by itself. So whenever it explains a frame badly,
    // positions around it are tried on the whole frame. It moves if one of them is much better, or better in two frames in a row.
    // Found with the recorded races: pushed off by 12 cm and 0.7 m/s, the estimate was still wrong after 0.2 s in 9 % of the cases instead of 72 %.
    template <typename CAMERA, typename COURSE, typename DEVICE, typename T>
    bool reconsider(DEVICE& device, Estimator<T>& e, Doubt& doubt, const Layout<T, COURSE::GATES>& layout, const Mount<T>& mount, const Detection<T>* detections, int n_detections){
        constexpr int MIN_DETECTIONS = 6;
        constexpr T SPACING[3] = {0.10, 0.10, 0.06};
        constexpr T EXPLAINED = 0.6, ACCEPTABLE = 0.5; // of the detections
        constexpr T BETTER = 3, MUCH_BETTER = 6;       // detections explained in addition
        constexpr T AGREEMENT = 0.08, MIN_MOVE = 0.03, MAX_MOVE = 0.3, VELOCITY_STD = 0.7;
        if(n_detections < MIN_DETECTIONS){
            return false;
        }
        const T present = explained<CAMERA, COURSE>(device, e.mean, layout, mount, detections, n_detections);
        if(present >= EXPLAINED*n_detections){
            doubt.frames = 0;
            return false;
        }
        Estimator<T> best = e;
        T most = 0;
        for(int x = -1; x <= 1; x++){
            for(int y = -1; y <= 1; y++){
                for(int z = -1; z <= 1; z++){
                    Estimator<T> candidate = e;
                    candidate.mean.position[0] += x*SPACING[0];
                    candidate.mean.position[1] += y*SPACING[1];
                    candidate.mean.position[2] += z*SPACING[2];
                    for(const T scale: {(T)2, (T)1, (T)0.5}){
                        reset_covariance(candidate, scale);
                        update<CAMERA, COURSE>(device, candidate, layout, mount, detections, n_detections);
                    }
                    const T score = explained<CAMERA, COURSE>(device, candidate.mean, layout, mount, detections, n_detections);
                    if(score > most){
                        most = score;
                        best = candidate;
                    }
                }
            }
        }
        T offset[3], moved2 = 0, change2 = 0;
        for(int i = 0; i < 3; i++){
            offset[i] = best.mean.position[i] - e.mean.position[i];
            moved2 += offset[i]*offset[i];
            change2 += (offset[i] - doubt.offset[i])*(offset[i] - doubt.offset[i]);
        }
        if(most < present + BETTER || most < ACCEPTABLE*n_detections || moved2 < MIN_MOVE*MIN_MOVE || moved2 > MAX_MOVE*MAX_MOVE){
            doubt.frames = 0;
            return false;
        }
        doubt.frames = doubt.frames > 0 && change2 < AGREEMENT*AGREEMENT ? doubt.frames + 1 : 1;
        for(int i = 0; i < 3; i++){
            doubt.offset[i] = offset[i];
        }
        if(doubt.frames < 2 && most < present + MUCH_BETTER){
            return false;
        }
        doubt.frames = 0;
        const Motion<T> before = e.mean;
        e = best;
        for(int i = 0; i < 3; i++){ // one frame says nothing about these
            e.mean.velocity[i] = before.velocity[i];
            e.mean.rate[i] = before.rate[i];
        }
        e.mean.thrust_scale = before.thrust_scale;
        reset_covariance(e, (T)1);
        for(int i = 0; i < 3; i++){
            e.covariance[packed(error_state::VELOCITY + i, error_state::VELOCITY + i)] = VELOCITY_STD*VELOCITY_STD;
        }
        return true;
    }
}
