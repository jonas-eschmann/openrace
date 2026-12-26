#pragma once
#include "camera.h"
#include "vehicle.h"

namespace rl_tools::racing{
    // The aircraft sends nothing back, so the only inertial knowledge is a model of how it answers the sticks we sent.
    template <typename T>
    struct Motion{
        T position[3];
        T velocity[3];
        T orientation[4];
        T rate[3];
        T rate_acceleration[3];  // closed rate loop as a second-order system; not part of the error state
        T acceleration;          // collective thrust acceleration at nominal thrust, not part of the error state
        T thrust_scale;          // battery, mass and motor deviation from the nominal vehicle
    };
    namespace error_state{
        constexpr int POSITION = 0, VELOCITY = 3, ORIENTATION = 6, RATE = 9, THRUST = 12, DIM = 13;
    }
    template <typename T_T>
    struct Estimator{
        using T = T_T;
        static constexpr int PACKED = error_state::DIM*(error_state::DIM + 1)/2;
        Motion<T> mean;
        T covariance[PACKED];
        int unexplained; // consecutive frames whose detections mostly disagree with the estimate
    };
    template <typename T>
    struct EstimatorParameters{
        static constexpr T POSITION_STD = 0.03, VELOCITY_STD = 0.2, TILT_STD = 0.05, YAW_STD = 0.05, RATE_STD = 0.4, THRUST_STD = 0.10;
        // continuous process noise densities (per sqrt(s))
        static constexpr T ACCELERATION_NOISE = 0.35, RATE_NOISE = 4.0, RATE_NOISE_RELATIVE = 0.04, THRUST_NOISE = 0.04, ORIENTATION_NOISE = 0.02;
        static constexpr T ACCELERATION_NOISE_RELATIVE = 0.02;
        static constexpr T PIXEL_STD = 2.0;                 // floor that also absorbs layout and calibration error
        static constexpr T LAYOUT_STD = 0.01;               // m by which a mark is not where the survey says
        static constexpr T GATE_CHI2 = 13.8;                // 2 dof, 0.1 %
        static constexpr T MAX_ASSOCIATION_DISTANCE = 26;   // pixels
        static constexpr T ALIGN_ABOVE_STD = 5;             // predicted pixel uncertainty that triggers the whole-frame alignment
        static constexpr T MAX_ALIGNMENT = 0.6, ALIGNMENT_TOLERANCE = 0.07, MIN_SEPARATION = 0.2; // rad
        static constexpr T ALIGNMENT_COST = 10;             // detections given up for a correction of 1 - cos(angle)
        static constexpr int ALIGNMENT_SEEDS = 4;           // detections that propose corrections
        static constexpr int PASSES = 3;                    // association and linearization rounds while uncertain, otherwise 2
        static constexpr int RELOCK_DETECTIONS = 6, RELOCK_FRAMES = 4;
        static constexpr int MIN_MARKS_LOST = 4;            // marks required for a fix once the position is uncertain
        static constexpr T LOST_POSITION_STD = 0.12;
    };
    constexpr int MAX_DETECTIONS = 40;
    template <typename T>
    struct Detection{
        T pixel[2];
        T std;
        int mark_class;
    };
    // what one update did, for the flight log
    template <typename T>
    struct Trace{
        Motion<T> prior;
        int marks[MAX_DETECTIONS]; // the mark each detection was used as, -1 if it was not used
    };
    // host/device calibration used by both the estimator and the simulator
    template <typename T>
    struct Mount{
        T axes[9]; // rows right, down, forward in body coordinates
        T offset[3];
    };
    RL_TOOLS_FUNCTION_PLACEMENT constexpr int packed(int i, int j){
        return i >= j ? i*(i + 1)/2 + j : j*(j + 1)/2 + i;
    }

    template <typename VEHICLE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void propagate_mean(DEVICE& device, Motion<T>& m, const T command[4], T dt){
        T R[9], v_body[3], a_body[3], a[3], angle[3] = {0, 0, 0};
        quaternion_to_matrix(m.orientation, R);
        rotate_inverse(R, m.velocity, v_body);
        const T previous = m.acceleration;
        constexpr int SUBSTEPS = 4;
        const T h = dt/SUBSTEPS, rising = h/VEHICLE::MOTOR_LAG, falling = h/VEHICLE::MOTOR_LAG_FALLING, blend = (rising + falling)/2;
        for(int substep = 0; substep < SUBSTEPS; substep++){
            T u[3], mix[4], throttle = math::clamp(device.math, command[0], (T)0, (T)1);
            for(int i = 0; i < 3; i++){
                u[i] = (VEHICLE::rate_p(i)*(command[1 + i] - m.rate[i]) - VEHICLE::rate_d(i)*m.rate_acceleration[i])/mixer_authority<VEHICLE, T>(i);
            }
            const T applied = mixer(device, u, throttle, mix);
            const T target = nominal_acceleration<VEHICLE>(device, throttle);
            m.acceleration += (target - m.acceleration)*(target > m.acceleration ? rising : falling);
            for(int i = 0; i < 3; i++){
                m.rate_acceleration[i] += (applied*u[i]*mixer_authority<VEHICLE, T>(i) - m.rate_acceleration[i])*blend;
                m.rate[i] += m.rate_acceleration[i]*h;
                angle[i] += m.rate[i]*h;
            }
        }
        const T thrust = m.thrust_scale*(previous + m.acceleration)/2;
        T drag = 1;
        if constexpr(VEHICLE::DRAG_POWER != 0){
            drag = rotor_drag(device, VEHICLE::DRAG_POWER, thrust);
        }
        for(int i = 0; i < 3; i++){
            a_body[i] = -VEHICLE::drag(i)*drag*v_body[i];
        }
        a_body[2] += thrust;
        T half[3] = {angle[0]/2, angle[1]/2, angle[2]/2};
        T middle[4] = {m.orientation[0], m.orientation[1], m.orientation[2], m.orientation[3]};
        integrate_rotation(device, middle, half);
        quaternion_to_matrix(middle, R);
        integrate_rotation(device, m.orientation, angle);
        rotate(R, a_body, a);
        a[2] -= VEHICLE::GRAVITY;
        for(int i = 0; i < 3; i++){
            m.position[i] += m.velocity[i]*dt + a[i]*dt*dt/2;
            m.velocity[i] += a[i]*dt;
        }
    }
    template <typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void reset_covariance(Estimator<T>& e, T scale = 1){
        using P = EstimatorParameters<T>;
        for(int i = 0; i < Estimator<T>::PACKED; i++){
            e.covariance[i] = 0;
        }
        constexpr T STD[error_state::DIM] = {P::POSITION_STD, P::POSITION_STD, P::POSITION_STD, P::VELOCITY_STD, P::VELOCITY_STD, P::VELOCITY_STD, P::TILT_STD, P::TILT_STD, P::YAW_STD, P::RATE_STD, P::RATE_STD, P::RATE_STD, P::THRUST_STD};
        for(int i = 0; i < error_state::DIM; i++){
            e.covariance[packed(i, i)] = scale*scale*STD[i]*STD[i];
        }
        e.unexplained = 0;
    }
    // orthonormal frame spanned by two unit vectors, as rows
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void pair_frame(DEVICE& device, const T a[3], const T b[3], T frame[9]){
        T sum = 0, difference = 0;
        for(int i = 0; i < 3; i++){
            frame[i] = a[i] + b[i];
            frame[3 + i] = b[i] - a[i];
            sum += frame[i]*frame[i];
            difference += frame[3 + i]*frame[3 + i];
        }
        sum = 1/math::sqrt(device.math, sum);
        difference = 1/math::sqrt(device.math, difference);
        for(int i = 0; i < 3; i++){
            frame[i] *= sum;
            frame[3 + i] *= difference;
        }
        frame[6] = frame[1]*frame[5] - frame[2]*frame[4];
        frame[7] = frame[2]*frame[3] - frame[0]*frame[5];
        frame[8] = frame[0]*frame[4] - frame[1]*frame[3];
    }
    template <typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT T chord2(DEVICE&, const T a[3], const T b[3]){
        return (a[0] - b[0])*(a[0] - b[0]) + (a[1] - b[1])*(a[1] - b[1]) + (a[2] - b[2])*(a[2] - b[2]);
    }
    // Finds the attitude correction (body-frame rotation vector) that brings most detections onto expected marks of their class when the attitude is off by more than the mark spacing.
    // Hypotheses come from pairs of detections matched to pairs of marks at a similar angular distance; all vectors are unit view rays.
    template <typename PARAMETERS, int MARKS, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void align(DEVICE& device, const T expected[MARKS][3], const bool available[MARKS], const T (*observed)[3], const Detection<T>* detections, int n_detections, T correction[3]){
        int members[2][MARKS], n_members[2] = {0, 0};
        for(int mark_i = 0; mark_i < MARKS; mark_i++){
            if(available[mark_i]){
                const int c = mark_class(mark_i);
                members[c][n_members[c]++] = mark_i;
            }
        }
        constexpr T TOLERANCE2 = PARAMETERS::ALIGNMENT_TOLERANCE*PARAMETERS::ALIGNMENT_TOLERANCE, LIMIT2 = PARAMETERS::MAX_ALIGNMENT*PARAMETERS::MAX_ALIGNMENT;
        T best_score = 0;
        const int stride = n_detections > PARAMETERS::ALIGNMENT_SEEDS ? n_detections/PARAMETERS::ALIGNMENT_SEEDS : 1;
        for(int seed_i = 0; seed_i < n_detections && seed_i < stride*PARAMETERS::ALIGNMENT_SEEDS; seed_i += stride){
            int partner = -1;
            T separation2 = PARAMETERS::MIN_SEPARATION*PARAMETERS::MIN_SEPARATION;
            for(int other_i = 0; other_i < n_detections; other_i++){
                const T distance2 = chord2(device, observed[seed_i], observed[other_i]);
                if(distance2 > separation2){
                    separation2 = distance2;
                    partner = other_i;
                }
            }
            if(partner < 0){
                continue;
            }
            T observed_frame[9];
            pair_frame(device, observed[seed_i], observed[partner], observed_frame);
            const int first = detections[seed_i].mark_class, second = detections[partner].mark_class;
            for(int i = 0; i < n_members[first]; i++){
                const T* a = expected[members[first][i]];
                if(chord2(device, a, observed[seed_i]) > LIMIT2){
                    continue;
                }
                for(int j = 0; j < n_members[second]; j++){
                    const T* b = expected[members[second][j]];
                    const T model2 = chord2(device, a, b);
                    if(chord2(device, b, observed[partner]) > LIMIT2 || model2 < (T)0.75*separation2 || model2 > (T)1.33*separation2){
                        continue;
                    }
                    T frame[9], Q[9]; // expected = Q observed
                    pair_frame(device, a, b, frame);
                    for(int row = 0; row < 3; row++){
                        for(int column = 0; column < 3; column++){
                            Q[3*row + column] = frame[row]*observed_frame[column] + frame[3 + row]*observed_frame[3 + column] + frame[6 + row]*observed_frame[6 + column];
                        }
                    }
                    const T cosine = (Q[0] + Q[4] + Q[8] - 1)/2;
                    if(cosine < 1 - LIMIT2/2){
                        continue;
                    }
                    T score = -PARAMETERS::ALIGNMENT_COST*(1 - cosine);
                    for(int other_i = 0; other_i < n_detections; other_i++){
                        T turned[3], nearest = TOLERANCE2;
                        rotate(Q, observed[other_i], turned);
                        const int c = detections[other_i].mark_class;
                        for(int k = 0; k < n_members[c]; k++){
                            nearest = math::min(device.math, nearest, chord2(device, turned, expected[members[c][k]]));
                        }
                        score += 1 - nearest/TOLERANCE2;
                    }
                    if(score > best_score){
                        best_score = score;
                        const T angle = math::acos(device.math, math::clamp(device.math, cosine, (T)-1, (T)1));
                        const T scale = angle < (T)1e-3 ? (T)0.5 : angle/(2*math::sin(device.math, angle));
                        correction[0] = scale*(Q[7] - Q[5]);
                        correction[1] = scale*(Q[2] - Q[6]);
                        correction[2] = scale*(Q[3] - Q[1]);
                    }
                }
            }
        }
    }
    // Orientation errors are body-frame: R_true = R exp([theta])
    template <typename VEHICLE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT void propagate(DEVICE& device, Estimator<T>& e, const T command[4], T dt){
        namespace s = error_state;
        using P = EstimatorParameters<T>;
        const Motion<T> before = e.mean;
        propagate_mean<VEHICLE>(device, e.mean, command, dt);
        T R[9];
        quaternion_to_matrix(before.orientation, R);
        const T thrust = before.thrust_scale*(before.acceleration + e.mean.acceleration)/2;
        const T w[3] = {(before.rate[0] + e.mean.rate[0])/2, (before.rate[1] + e.mean.rate[1])/2, (before.rate[2] + e.mean.rate[2])/2};
        T full[s::DIM][s::DIM], left[s::DIM][s::DIM];
        for(int i = 0; i < s::DIM; i++){
            for(int j = 0; j < s::DIM; j++){
                full[i][j] = e.covariance[packed(i, j)];
            }
        }
        // F applied to the rows: out = F*in, called for the columns with the transpose afterwards
        const T rate_decay = math::exp(device.math, -dt*60);
        auto transition = [&](const T in[s::DIM], T out[s::DIM]){
            const T* p = in + s::POSITION; const T* v = in + s::VELOCITY; const T* o = in + s::ORIENTATION; const T* r = in + s::RATE;
            for(int i = 0; i < 3; i++){
                const T dv = dt*(thrust*(R[3*i]*o[1] - R[3*i + 1]*o[0]) + R[3*i + 2]*e.mean.acceleration*in[s::THRUST]);
                out[s::POSITION + i] = p[i] + dt*(v[i] + dv/2);
                out[s::VELOCITY + i] = v[i]*(1 - VEHICLE::drag(0)*dt) + dv;
            }
            out[s::ORIENTATION + 0] = o[0] + dt*(w[2]*o[1] - w[1]*o[2] + r[0]);
            out[s::ORIENTATION + 1] = o[1] + dt*(w[0]*o[2] - w[2]*o[0] + r[1]);
            out[s::ORIENTATION + 2] = o[2] + dt*(w[1]*o[0] - w[0]*o[1] + r[2]);
            for(int i = 0; i < 3; i++){
                out[s::RATE + i] = r[i]*rate_decay;
            }
            out[s::THRUST] = in[s::THRUST];
        };
        for(int j = 0; j < s::DIM; j++){
            transition(full[j], left[j]); // rows of P F^T, using the symmetry of P
        }
        for(int j = 0; j < s::DIM; j++){
            T column[s::DIM], out[s::DIM];
            for(int i = 0; i < s::DIM; i++){
                column[i] = left[i][j];
            }
            transition(column, out);
            for(int i = j; i < s::DIM; i++){
                e.covariance[packed(i, j)] = out[i];
            }
        }
        const T acceleration_std = P::ACCELERATION_NOISE + P::ACCELERATION_NOISE_RELATIVE*thrust;
        for(int i = 0; i < 3; i++){
            e.covariance[packed(s::POSITION + i, s::POSITION + i)] += (T)1e-7;
            e.covariance[packed(s::VELOCITY + i, s::VELOCITY + i)] += acceleration_std*acceleration_std*dt;
            e.covariance[packed(s::ORIENTATION + i, s::ORIENTATION + i)] += P::ORIENTATION_NOISE*P::ORIENTATION_NOISE*dt;
            const T rate_std = P::RATE_NOISE + P::RATE_NOISE_RELATIVE*math::abs(device.math, e.mean.rate_acceleration[i]); // gains and lags are uncertain, so transients are predicted worst
            e.covariance[packed(s::RATE + i, s::RATE + i)] += rate_std*rate_std*dt;
        }
        e.covariance[packed(s::THRUST, s::THRUST)] += P::THRUST_NOISE*P::THRUST_NOISE*dt;
    }

    // One camera frame. Associates each detection with the nearest expected mark of its class and applies sequential 2D updates linearized at the prior.
    template <typename CAMERA, typename COURSE, typename DEVICE, typename T>
    RL_TOOLS_FUNCTION_PLACEMENT int update(DEVICE& device, Estimator<T>& e, const Layout<T, COURSE::GATES>& layout, const Mount<T>& mount, const Detection<T>* detections, int n_detections, Trace<T>* trace = nullptr){
        namespace s = error_state;
        using P = EstimatorParameters<T>;
        constexpr int DIM = s::DIM;
        T attitude_variance = 0;
        for(int i = 0; i < 3; i++){
            attitude_variance = math::max(device.math, attitude_variance, e.covariance[packed(s::ORIENTATION + i, s::ORIENTATION + i)] + 2*e.covariance[packed(i, i)]);
        }
        const bool uncertain = attitude_variance*CAMERA::FOCAL*CAMERA::FOCAL > P::ALIGN_ABOVE_STD*P::ALIGN_ABOVE_STD;
        T R[9], optical_from_world[9], position[3], eye[3], expected[COURSE::MARKS][2], rays[COURSE::MARKS][3];
        bool available[COURSE::MARKS];
        int in_view = 0; // marks that the estimate expects in the picture
        // the measurement is linearized at the prior moved by this error state
        T linearization[6] = {0, 0, 0, 0, 0, 0};
        const auto predict = [&](T border){
            T orientation[4] = {e.mean.orientation[0], e.mean.orientation[1], e.mean.orientation[2], e.mean.orientation[3]};
            integrate_rotation(device, orientation, linearization + 3);
            quaternion_to_matrix(orientation, R);
            rotate(R, mount.offset, eye);
            for(int i = 0; i < 3; i++){
                position[i] = e.mean.position[i] + linearization[i];
                eye[i] += position[i];
                for(int j = 0; j < 3; j++){
                    optical_from_world[3*i + j] = mount.axes[3*i]*R[3*j] + mount.axes[3*i + 1]*R[3*j + 1] + mount.axes[3*i + 2]*R[3*j + 2];
                }
            }
            in_view = 0;
            for(int mark_i = 0; mark_i < COURSE::MARKS; mark_i++){
                T mark[3], optical[3];
                mark_position<COURSE>(device, layout, mark_i, mark);
                const T ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
                rotate(optical_from_world, ray, optical);
                available[mark_i] = project<CAMERA>(optical, expected[mark_i], border) && mark_visible<CAMERA, COURSE>(device, layout, eye, mark_i, mark);
                in_view += available[mark_i] && expected[mark_i][0] > CAMERA::BORDER && expected[mark_i][0] < CAMERA::WIDTH - CAMERA::BORDER && expected[mark_i][1] > CAMERA::BORDER && expected[mark_i][1] < CAMERA::HEIGHT - CAMERA::BORDER;
                const T scale = 1/norm(device, ray);
                rotate_inverse(R, ray, rays[mark_i]);
                for(int i = 0; i < 3; i++){
                    rays[mark_i][i] *= scale;
                }
            }
        };
        if(uncertain && n_detections >= P::MIN_MARKS_LOST){
            predict(-(T)CAMERA::WIDTH/2); // marks outside the predicted image can be inside the real one
            T observed[MAX_DETECTIONS][3];
            for(int i = 0; i < n_detections; i++){
                const T optical[3] = {(detections[i].pixel[0] - CAMERA::WIDTH/(T)2)/CAMERA::FOCAL, (detections[i].pixel[1] - CAMERA::HEIGHT/(T)2)/CAMERA::FOCAL, 1};
                const T scale = 1/norm(device, optical);
                rotate_inverse(mount.axes, optical, observed[i]);
                for(int k = 0; k < 3; k++){
                    observed[i][k] *= scale;
                }
            }
            align<P, COURSE::MARKS>(device, rays, available, observed, detections, n_detections, linearization + 3);
        }
        predict(-P::MAX_ASSOCIATION_DISTANCE);
        const auto associate = [&](int matches[COURSE::MARKS]){
            int n_matches = 0;
            for(int detection_i = 0; detection_i < n_detections && n_matches < COURSE::MARKS; detection_i++){
                const Detection<T>& d = detections[detection_i];
                int best = -1;
                T best_distance = P::MAX_ASSOCIATION_DISTANCE*P::MAX_ASSOCIATION_DISTANCE, second = 1e9;
                for(int mark_i = 0; mark_i < COURSE::MARKS; mark_i++){
                    if(!available[mark_i] || mark_class(mark_i) != d.mark_class){
                        continue;
                    }
                    const T dx = d.pixel[0] - expected[mark_i][0], dy = d.pixel[1] - expected[mark_i][1];
                    const T distance = dx*dx + dy*dy;
                    if(distance < best_distance){
                        second = best_distance;
                        best_distance = distance;
                        best = mark_i;
                    }
                    else{
                        second = math::min(device.math, second, distance);
                    }
                }
                if(best >= 0 && best_distance*4 < second){ // ambiguous pairs (front and back gate overlapping) are dropped
                    available[best] = false;
                    matches[n_matches++] = detection_i*COURSE::MARKS + best;
                }
            }
            return n_matches;
        };
        const T position_variance = e.covariance[packed(0, 0)] + e.covariance[packed(1, 1)] + e.covariance[packed(2, 2)];
        if(trace != nullptr){
            trace->prior = e.mean;
            for(int i = 0; i < MAX_DETECTIONS; i++){
                trace->marks[i] = -1;
            }
        }
        T covariance[Estimator<T>::PACKED], delta[DIM];
        int used = 0;
        const int passes = uncertain ? P::PASSES : 2;
        for(int pass_i = 0; pass_i < passes; pass_i++){
            int matches[COURSE::MARKS];
            const int n_matches = associate(matches);
            if(position_variance > P::LOST_POSITION_STD*P::LOST_POSITION_STD && n_matches < (in_view < 2 ? 2 : in_view < P::MIN_MARKS_LOST ? in_view : P::MIN_MARKS_LOST)){ // in the middle of the box there are never more than three
                return 0;
            }
            for(int i = 0; i < Estimator<T>::PACKED; i++){
                covariance[i] = e.covariance[i];
            }
            used = 0;
            for(int i = 0; i < DIM; i++){
                delta[i] = 0;
            }
            for(int match_i = 0; match_i < n_matches; match_i++){
                const Detection<T>& d = detections[matches[match_i]/COURSE::MARKS];
                const int mark_i = matches[match_i] % COURSE::MARKS;
                T mark[3], optical[3], in_body[3];
                mark_position<COURSE>(device, layout, mark_i, mark);
                const T ray[3] = {mark[0] - eye[0], mark[1] - eye[1], mark[2] - eye[2]};
                const T arm[3] = {mark[0] - position[0], mark[1] - position[1], mark[2] - position[2]};
                rotate(optical_from_world, ray, optical);
                rotate_inverse(R, arm, in_body);
                const T inverse_depth = 1/optical[2];
                T H[2][6], PH[DIM][2], innovation[2];
                for(int k = 0; k < 2; k++){
                    T g[3]; // d pixel / d optical, expressed in the body frame
                    for(int j = 0; j < 3; j++){
                        g[j] = CAMERA::FOCAL*inverse_depth*(mount.axes[3*k + j] - optical[k]*inverse_depth*mount.axes[6 + j]);
                        H[k][j] = -CAMERA::FOCAL*inverse_depth*(optical_from_world[3*k + j] - optical[k]*inverse_depth*optical_from_world[6 + j]);
                    }
                    // d(R^T arm)/d theta = [in_body]x
                    H[k][3] = g[1]*in_body[2] - g[2]*in_body[1];
                    H[k][4] = g[2]*in_body[0] - g[0]*in_body[2];
                    H[k][5] = g[0]*in_body[1] - g[1]*in_body[0];
                    innovation[k] = d.pixel[k] - expected[mark_i][k];
                    for(int j = 0; j < 3; j++){
                        innovation[k] -= H[k][j]*(delta[s::POSITION + j] - linearization[j]) + H[k][3 + j]*(delta[s::ORIENTATION + j] - linearization[3 + j]);
                    }
                    for(int i = 0; i < DIM; i++){
                        PH[i][k] = 0;
                        for(int j = 0; j < 3; j++){
                            PH[i][k] += covariance[packed(i, s::POSITION + j)]*H[k][j] + covariance[packed(i, s::ORIENTATION + j)]*H[k][3 + j];
                        }
                    }
                }
                const T misplaced = CAMERA::FOCAL*inverse_depth*P::LAYOUT_STD; // much larger for the near marks inside the box
                const T variance = P::PIXEL_STD*P::PIXEL_STD + d.std*d.std + misplaced*misplaced;
                T S[3] = {variance, 0, variance}; // xx, xy, yy
                for(int j = 0; j < 3; j++){
                    S[0] += H[0][j]*PH[s::POSITION + j][0] + H[0][3 + j]*PH[s::ORIENTATION + j][0];
                    S[1] += H[0][j]*PH[s::POSITION + j][1] + H[0][3 + j]*PH[s::ORIENTATION + j][1];
                    S[2] += H[1][j]*PH[s::POSITION + j][1] + H[1][3 + j]*PH[s::ORIENTATION + j][1];
                }
                const T determinant = 1/(S[0]*S[2] - S[1]*S[1]);
                const T I[3] = {S[2]*determinant, -S[1]*determinant, S[0]*determinant};
                const T weighted[2] = {I[0]*innovation[0] + I[1]*innovation[1], I[1]*innovation[0] + I[2]*innovation[1]};
                if(innovation[0]*weighted[0] + innovation[1]*weighted[1] > P::GATE_CHI2){
                    continue;
                }
                used++;
                if(trace != nullptr && pass_i + 1 == passes){
                    trace->marks[matches[match_i]/COURSE::MARKS] = mark_i;
                }
                for(int i = 0; i < DIM; i++){
                    delta[i] += PH[i][0]*weighted[0] + PH[i][1]*weighted[1];
                    const T K0 = PH[i][0]*I[0] + PH[i][1]*I[1], K1 = PH[i][0]*I[1] + PH[i][1]*I[2];
                    for(int j = 0; j <= i; j++){
                        covariance[packed(i, j)] -= K0*PH[j][0] + K1*PH[j][1];
                    }
                }
            }
            if(pass_i + 1 < passes){
                for(int i = 0; i < 3; i++){
                    linearization[i] = delta[s::POSITION + i];
                    linearization[3 + i] = delta[s::ORIENTATION + i];
                }
                predict(-P::MAX_ASSOCIATION_DISTANCE);
            }
        }
        for(int i = 0; i < DIM; i++){
            const T floor = (T)1e-7;
            covariance[packed(i, i)] = math::max(device.math, covariance[packed(i, i)], floor);
        }
        for(int i = 0; i < Estimator<T>::PACKED; i++){
            e.covariance[i] = covariance[i];
        }
        for(int i = 0; i < 3; i++){
            e.mean.position[i] += delta[s::POSITION + i];
            e.mean.velocity[i] += delta[s::VELOCITY + i];
            e.mean.rate[i] += delta[s::RATE + i];
        }
        integrate_rotation(device, e.mean.orientation, delta + s::ORIENTATION);
        e.mean.thrust_scale = math::clamp(device.math, e.mean.thrust_scale + delta[s::THRUST], (T)0.5, (T)1.5);
        if(n_detections >= P::RELOCK_DETECTIONS){
            // compared with the marks in view as well: in the middle of the box there are only a few, and more false detections than that
            const int explainable = in_view < 2 ? 2 : in_view < n_detections ? in_view : n_detections;
            e.unexplained = used*2 < explainable ? e.unexplained + 1 : 0;
        }
        if(e.unexplained >= P::RELOCK_FRAMES){
            e.unexplained = 0;
            for(int i = 0; i < 3; i++){
                e.covariance[packed(i, i)] += (T)0.1*(T)0.1;
                e.covariance[packed(s::VELOCITY + i, s::VELOCITY + i)] += (T)0.3*(T)0.3;
                e.covariance[packed(s::ORIENTATION + i, s::ORIENTATION + i)] += (T)0.08*(T)0.08;
            }
        }
        return used;
    }
}
