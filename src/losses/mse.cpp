#include "nn/losses/mse.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nn {
using namespace std;
// TODO: implement the declared methods after agreeing on the design.
// Add a matching unit test before requesting review.
double MSE::forward(const Tensor& prediction, const Tensor& target) {
    vector<size_t> pred_shape = prediction.shape();
    vector<size_t> tar_shape = target.shape();

    if (pred_shape.size() != 2 || tar_shape.size() != 2) {
        throw invalid_argument("Prediction and target must be 2D tensors.");
    }

    if (pred_shape[0] != tar_shape[0] || pred_shape[1] != tar_shape[1]) {
        throw invalid_argument("Prediction and target must be the same shape.");
    }

    size_t n_sample = pred_shape[0];
    size_t n_class = pred_shape[1];

    if (n_sample == 0 || n_class == 0) {
        throw invalid_argument("Invalid tensor shape");
    }

    difference = Tensor({n_sample, n_class}, 0);

    double mse = 0.0;

    for (size_t i = 0; i < n_sample * n_class; ++i) {
        difference.set(i, prediction.get(i) - target.get(i));
        mse += difference.get(i) * difference.get(i);
    }
    has_cache_ = true;
    return mse / static_cast<double>(n_sample * n_class);
}

Tensor MSE::backward() {
    if (!has_cache_) {
        throw logic_error("backward() called before forward().");
    }

    vector<size_t> diff_shape = difference.shape();
    Tensor grad = Tensor(diff_shape, 0);

    size_t N = grad.size();

    for (size_t i = 0; i < N; ++i) {
        grad.set(i, 2 * difference.get(i) / static_cast<double>(N));
    }

    return grad;
}

} // namespace nn