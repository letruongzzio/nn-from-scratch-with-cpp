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
 * @brief Initializes weights with a small random distribution (strategy to be agreed).
 * @param weights Tensor to modify.
 * @param seed Seed for reproducible initialization.
 */
void initialize_weights(Tensor& weights, unsigned int seed);

} // namespace nn

#endif
