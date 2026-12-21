#ifndef NN_CORE_INITIALIZERS_HPP
#define NN_CORE_INITIALIZERS_HPP

#include "nn/core/tensor.hpp"

namespace nn {
using namespace std;

/**
 * @brief Supported weight initialization strategies.
 */
enum class InitType {
    Xavier,
    He
};

/**
 * @brief Initializes 2D weights ([fan_in, fan_out]) using Xavier uniform or He normal.
 * @param weights Tensor to modify in place.
 * @param seed Seed for reproducible initialization.
 * @param type Initialization strategy (defaults to InitType::Xavier).
 */
void initialize_weights(Tensor& weights,
                        unsigned int seed,
                        InitType type = InitType::Xavier);

} // namespace nn

#endif
