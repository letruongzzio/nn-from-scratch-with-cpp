#include "nn/layers/dense.hpp"
#include "nn/core/operations.hpp"
#include "nn/core/initializers.hpp"
#include <cassert>

namespace nn {
using namespace std;

Dense::Dense(size_t in_features, size_t out_features, unsigned int seed)
    : weights_(Tensor({in_features, out_features})),
      bias_(Tensor({1, out_features})) {

    assert(in_features > 0 && out_features > 0);

    initialize_weights(weights_.value(), seed);

    has_cache_ = false;
}

Tensor Dense::forward(const Tensor& input, bool training) {

    assert(input.shape().size() == 2);
    assert(input.shape()[1] == weights_.value().shape()[0]);

    Tensor output = matmul(input, weights_.value());

    output = add_row_vector(output, bias_.value());

    if (training) {
        input_cache_ = input;
        has_cache_ = true;
    }

    return output;
}


/**
 * Let L be the loss, X the input, W the weights, and G = dL/dY the gradient
 * with respect to the layer output Y. For a batch:
 * - dL/dW = X^T @ G
 * - dL/db = sum G over the batch dimension
 * - dL/dX = G @ W^T
 */
Tensor Dense::backward(const Tensor& grad_output) {

    assert(has_cache_);
    assert(grad_output.shape().size() == 2);
    assert(grad_output.shape()[0] == input_cache_.shape()[0]);
    assert(grad_output.shape()[1] == weights_.value().shape()[1]);

    // Compute weight gradients
    Tensor grad_weights = matmul(
        transpose(input_cache_),
        grad_output
    );

    for (size_t i = 0; i < grad_weights.size(); i++) {
        weights_.gradient().set(
            i,
            weights_.gradient().get(i) + grad_weights.get(i)
        );
    }

    // Compute bias gradients
    Tensor grad_bias = sum_rows(grad_output);

    for (size_t i = 0; i < grad_bias.size(); i++) {
        bias_.gradient().set(
            i,
            bias_.gradient().get(i) + grad_bias.get(i)
        );
    }

    // Compute input gradients
    Tensor grad_input = matmul(
        grad_output,
        transpose(weights_.value())
    );

    has_cache_ = false;

    return grad_input;
}

vector<Parameter*> Dense::parameters() {

    vector<Parameter*> params;

    params.push_back(&weights_);
    params.push_back(&bias_);

    return params;
}

} // namespace nn
