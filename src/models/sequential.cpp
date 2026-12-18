#include "nn/models/sequential.hpp"
#include <cassert>

namespace nn {
using namespace std;

void Sequential::add(Layer& layer) {
    assert(&layer != this);
    assert(find(layers_.begin(), layers_.end(), &layer) == layers_.end());
    layers_.push_back(&layer);
}

Tensor Sequential::forward(const Tensor& input, bool training) {

    assert(!layers_.empty());

    Tensor output = input;

    for (size_t i = 0; i < layers_.size(); i++) {
        output = layers_[i]->forward(output, training);
    }

    backward_ready_ = training;

    return output;
}

Tensor Sequential::backward(const Tensor& grad_output) {

    assert(backward_ready_);

    backward_ready_= false;
    Tensor grad_input = grad_output;

    for (size_t i = layers_.size(); i > 0; i--) {
        grad_input = layers_[i - 1]->backward(grad_input);
    }

    return grad_input;
}

vector<Parameter*> Sequential::parameters() {

    vector<Parameter*> params;

    for (size_t i = 0; i < layers_.size(); i++) {
        vector<Parameter*> layer_params = layers_[i]->parameters();
        for (size_t j = 0; j < layer_params.size(); j++) {
            params.push_back(layer_params[j]);
        }
    }

    return params;
}

} // namespace nn
