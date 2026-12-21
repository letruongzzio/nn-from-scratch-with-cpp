#include "nn/core/initializers.hpp"
#include <cmath>
#include <cstddef>
#include <iostream>

using namespace std;
using namespace nn;

int main() {
    const size_t kFanIn = 128;
    const size_t kFanOut = 64;
    const size_t kSize = kFanIn * kFanOut;

    // 1. Xavier uniform: U(-limit, limit), limit = sqrt(6 / (128 + 64))
    const double kXavierLimit = sqrt(6.0 / static_cast<double>(kFanIn + kFanOut));
    const double kXavierStd = kXavierLimit / sqrt(3.0);

    Tensor xavier_a({kFanIn, kFanOut}, 99.0);
    Tensor xavier_b({kFanIn, kFanOut}, -50.0);
    Tensor xavier_c({kFanIn, kFanOut}, 0.0);

    initialize_weights(xavier_a, 42, InitType::Xavier);
    initialize_weights(xavier_b, 42, InitType::Xavier);
    initialize_weights(xavier_c, 123, InitType::Xavier);

    double xavier_sum = 0.0;
    bool differs_other_seed = false;

    for (size_t i = 0; i < kSize; i++) {
        double value = xavier_a.get(i);
        if (!(abs(value) <= kXavierLimit)) {
            cerr << "FAIL: Xavier out of bounds at index " << i << endl;
            return 1;
        }
        if (!(abs(value - xavier_b.get(i)) < 1e-8)) {
            cerr << "FAIL: Xavier reproducibility" << endl;
            return 1;
        }
        if (abs(value - xavier_c.get(i)) > 1e-8) {
            differs_other_seed = true;
        }
        xavier_sum += value;
    }

    if (!differs_other_seed) {
        cerr << "FAIL: Xavier identical for different seeds" << endl;
        return 1;
    }

    double xavier_mean = xavier_sum / static_cast<double>(kSize);
    double xavier_var_sum = 0.0;
    for (size_t i = 0; i < kSize; i++) {
        double diff = xavier_a.get(i) - xavier_mean;
        xavier_var_sum += diff * diff;
    }
    double xavier_std = sqrt(xavier_var_sum / static_cast<double>(kSize));

    if (!(abs(xavier_mean) < 0.01) || !(abs(xavier_std - kXavierStd) < 0.01)) {
        cerr << "FAIL: Xavier distribution stats" << endl;
        return 1;
    }

    cout << "PASS: Xavier initialization" << endl;

    // 2. Default argument must match InitType::Xavier
    Tensor default_init({kFanIn, kFanOut}, 0.0);
    initialize_weights(default_init, 42);

    for (size_t i = 0; i < kSize; i++) {
        if (!(abs(default_init.get(i) - xavier_a.get(i)) < 1e-8)) {
            cerr << "FAIL: Default strategy is not Xavier" << endl;
            return 1;
        }
    }

    cout << "PASS: Default initialization matches Xavier" << endl;

    // 3. He normal: N(0, sqrt(2 / fan_in)) -> stddev = sqrt(2 / 128) = 0.125
    const double kHeStd = sqrt(2.0 / static_cast<double>(kFanIn));

    Tensor he_a({kFanIn, kFanOut}, 99.0);
    Tensor he_b({kFanIn, kFanOut}, -50.0);

    initialize_weights(he_a, 42, InitType::He);
    initialize_weights(he_b, 42, InitType::He);

    double he_sum = 0.0;
    bool differs_from_xavier = false;

    for (size_t i = 0; i < kSize; i++) {
        double value = he_a.get(i);
        if (!(abs(value - he_b.get(i)) < 1e-8)) {
            cerr << "FAIL: He reproducibility" << endl;
            return 1;
        }
        if (abs(value - xavier_a.get(i)) > 1e-8) {
            differs_from_xavier = true;
        }
        he_sum += value;
    }

    if (!differs_from_xavier) {
        cerr << "FAIL: He identical to Xavier" << endl;
        return 1;
    }

    double he_mean = he_sum / static_cast<double>(kSize);
    double he_var_sum = 0.0;
    for (size_t i = 0; i < kSize; i++) {
        double diff = he_a.get(i) - he_mean;
        he_var_sum += diff * diff;
    }
    double he_std = sqrt(he_var_sum / static_cast<double>(kSize));

    if (!(abs(he_mean) < 0.01) || !(abs(he_std - kHeStd) < 0.01)) {
        cerr << "FAIL: He distribution stats" << endl;
        return 1;
    }

    cout << "PASS: He initialization" << endl;

    return 0;
}
