#ifndef NN_CORE_PARAMETER_HPP
#define NN_CORE_PARAMETER_HPP

#include "nn/core/tensor.hpp"

namespace nn {
using namespace std;

/** @brief Holds a trainable tensor and its gradient of identical shape. */
class Parameter {
private:
    Tensor value_;
    Tensor gradient_;

public:
    /**
     * @brief Creates a parameter.
     * @param initial Initial trainable values.
     */
    Parameter(const Tensor& initial);

    /**
     * @brief Accesses weights or biases.
     * @return Mutable value tensor.
     */
    Tensor& value();

    /**
     * @brief Accesses accumulated derivatives.
     * @return Mutable gradient tensor.
     */
    Tensor& gradient();
};

} // namespace nn

#endif
