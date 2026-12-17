#include "nn/activations/sigmoid.hpp"
#include <cassert>

namespace nn {
using namespace std;

Tensor Sigmoid::forward(const Tensor& input, bool training) {

    Tensor output(input.shape());

    for (size_t i = 0; i < input.size(); i++) {
        double x = input.get(i);
        double a = 1.0 / (1.0 + exp(-x));
        output.set(i, a);
    }

    if (training) {
        output_cache_ = output;
        has_cache_ = true;
    }

    return output;
}

Tensor Sigmoid::backward(const Tensor& grad_output) {

    assert(has_cache_);
    assert(grad_output.shape() == output_cache_.shape());

    Tensor grad_input(grad_output.shape());

    for (size_t i = 0; i < grad_output.size(); i++) {
        double a = output_cache_.get(i);
        double derivative = a * (1.0 - a);
        grad_input.set(i, grad_output.get(i) * derivative);
    }

    has_cache_ = false;

    return grad_input;
}

vector<Parameter*> Sigmoid::parameters() {
    return vector<Parameter*>();
}

} // namespace nn
