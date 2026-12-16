#ifndef NN_ACTIVATIONS_RELU_HPP
#define NN_ACTIVATIONS_RELU_HPP

#include "nn/layers/layer.hpp"

namespace nn {
using namespace std;

/** @brief Rectified linear activation. */
class ReLU : public Layer {
private:
    Tensor output_cache_;
    bool has_cache_ = false;

public:
    /** @copydoc Layer::forward */
    Tensor forward(const Tensor& input, bool training);

    /** @copydoc Layer::backward */
    Tensor backward(const Tensor& grad_output);

    /** @copydoc Layer::parameters */
    vector<Parameter*> parameters();
};

} // namespace nn

#endif
