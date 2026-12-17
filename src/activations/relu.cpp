#include "nn/activations/relu.hpp"
#include <cassert>

namespace nn {
using namespace std;

Tensor ReLU::forward(const Tensor& input, bool training) {

    Tensor output(input.shape());

    for (size_t i = 0; i < input.size(); i++) {
        double x = input.get(i);
        output.set(i, (x > 0.0 ? x : 0));
    }

    if (training) {
        output_cache_ = output;
        has_cache_ = true;
    }

    return output;
}

Tensor ReLU::backward(const Tensor& grad_output) {

    assert(has_cache_);
    assert(grad_output.shape() == output_cache_.shape());

    Tensor grad_input(grad_output.shape());

    for (size_t i = 0; i < grad_input.size(); i++) {
        double tmp = output_cache_.get(i);
        double derivative = (tmp > 0.0 ? 1.0 : 0.0);
        // \nabla_X L = G \odot f'(X)
        grad_input.set(i, grad_output.get(i) * derivative);
    }

    has_cache_ = false;

    return grad_input;
}

vector<Parameter*> ReLU::parameters() {
    // ReLU has no trainable parameters
    return vector<Parameter*>();
}

} // namespace nn
