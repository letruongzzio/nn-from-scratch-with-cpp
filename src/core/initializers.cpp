#include "nn/core/initializers.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <random>

namespace nn {
using namespace std;

void initialize_weights(Tensor& weights, unsigned int seed, InitType type) {
    assert(weights.shape().size() == 2);
    assert(weights.size() > 0);

    size_t fan_in = weights.shape()[0];
    size_t fan_out = weights.shape()[1];

    mt19937 generator(seed);

    switch (type) {
        case InitType::Xavier: {
            double limit = sqrt(6.0 / static_cast<double>(fan_in + fan_out));
            uniform_real_distribution<double> distribution(-limit, limit);
            for (size_t i = 0; i < weights.size(); i++) {
                weights.set(i, distribution(generator));
            }
            break;
        }
        case InitType::He: {
            double stddev = sqrt(2.0 / static_cast<double>(fan_in));
            normal_distribution<double> distribution(0.0, stddev);
            for (size_t i = 0; i < weights.size(); i++) {
                weights.set(i, distribution(generator));
            }
            break;
        }
    }
}

} // namespace nn
