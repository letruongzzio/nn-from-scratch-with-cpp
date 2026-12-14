#ifndef NN_ACTIVATIONS_SIGMOID_HPP
#define NN_ACTIVATIONS_SIGMOID_HPP

#include "nn/layers/layer.hpp"

namespace nn {
using namespace std;

/** @brief Logistic sigmoid activation. */
class Sigmoid : public Layer {
public:
    /** @copydoc Layer::forward */
    Tensor forward(const Tensor& input, bool training);

    /** @copydoc Layer::backward */
    Tensor backward(const Tensor& grad_output);

    /** @copydoc Layer::parameters */
    vector<Parameter*> parameters();

private:
    // TODO: decide what values to save for the backward pass.
};

} // namespace nn

#endif
