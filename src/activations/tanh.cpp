#include "nn/activations/tanh.hpp"
#include <cassert>
#include <cmath>

namespace nn {
using namespace std;

Tensor Tanh::forward(const Tensor& input, bool training) {

    has_cache_ = false;

    Tensor output(input.shape());

    for (size_t i = 0; i < input.size(); i++) {
        output.set(i, tanh(input.get(i)));
    }

    if (training) {
        output_cache_ = output;
        has_cache_ = true;
    }

    return output;
}

Tensor Tanh::backward(const Tensor& grad_output) {

    assert(has_cache_);
    assert(grad_output.shape() == output_cache_.shape());

    Tensor grad_input(grad_output.shape());

    for (size_t i = 0; i < grad_output.size(); i++) {
        double a = output_cache_.get(i);
        double derivative = 1.0 - a * a;
        grad_input.set(i, grad_output.get(i) * derivative);
    }

    has_cache_ = false;

    return grad_input;
}

vector<Parameter*> Tanh::parameters() {
    return vector<Parameter*>();
}

} // namespace nn
