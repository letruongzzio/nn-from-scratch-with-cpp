#ifndef NN_LAYERS_LAYER_HPP
#define NN_LAYERS_LAYER_HPP

#include "nn/core/parameter.hpp"
#include <vector>

namespace nn {
using namespace std;

/** @brief Abstract interface for a differentiable network component. */
class Layer {
public:
    /** @brief Virtual destructor for polymorphic use. */
    virtual ~Layer() {}

    /**
     * @brief Computes layer output.
     * @param input Input tensor with a leading batch dimension.
     * @param training Whether intermediate values may be saved for backward.
     * @return Output tensor.
     */
    virtual Tensor forward(const Tensor& input, bool training) = 0;

    /**
     * @brief Computes input gradients and, when applicable, parameter gradients.
     * @param grad_output Derivative of the loss with respect to the last output.
     * @return Derivative with respect to the last input.
     * @pre A matching training forward has already run.
     */
    virtual Tensor backward(const Tensor& grad_output) = 0;

    /**
     * @brief Lists parameters belonging to this layer.
     * @return Non-owning pointers; empty for parameter-free layers.
     */
    virtual vector<Parameter*> parameters() = 0;
};

} // namespace nn

#endif
