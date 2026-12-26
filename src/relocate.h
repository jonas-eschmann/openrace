#pragma once
#include "estimator.h"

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
}
