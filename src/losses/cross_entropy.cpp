#include "nn/losses/cross_entropy.hpp"

#include <stdexcept>
#include <math.h>

namespace nn {
using namespace std;

// TODO: implement the declared methods after agreeing on the design.
// Add a matching unit test before requesting review.

    double CrossEntropyWithLogits::forward(const Tensor& prediction, const Tensor& target) {
        double cross_entropy = 0;

        vector<size_t> pred_shape = prediction.shape();
        vector<size_t> tar_shape = target.shape();

        if (pred_shape.size() != 2 || tar_shape.size() != 2) {
            throw invalid_argument("Prediction and target must be 2D tensors.");
        }

        size_t n_sample = pred_shape[0];
        size_t n_class = pred_shape[1];

        if (n_sample == 0 || n_class == 0) {
            throw invalid_argument("Invalid prediction shape.");
        }

        if (tar_shape[0] != n_sample || tar_shape[1] != 1) {
            throw invalid_argument("Target tensor must have the same number of classes.");
        }

        cross_grad = Tensor(pred_shape, 0);

        for (size_t i = 0; i < n_sample; i++) {
            double max_neu = prediction.get(i * n_class);
            for (size_t j = 1; j < n_class; j++) {
                if (prediction.get(i * n_class + j) > max_neu) {
                    max_neu = prediction.get(i * n_class + j);
                }
            }

            double sum_exp = 0.0;

            for (size_t j = 0; j < n_class; j++) {
                sum_exp += exp(prediction.get(i * n_class + j) - max_neu);
            }

            for (size_t j = 0; j < n_class; j++) {
                double grad = exp(prediction.get(i * n_class + j) - max_neu);
                grad /= sum_exp;
                if (j == static_cast<size_t>(target.get(i))) {
                    grad -= 1;
                }
                cross_grad.set(i * n_class + j, grad / static_cast<double>(n_sample));
            }

            size_t y = static_cast<size_t>(target.get(i));
            if (target.get(i) != static_cast<double>(y) || y >= n_class) {
                throw out_of_range("Invalid target vector.");
            }
            cross_entropy += log(sum_exp) - (prediction.get(i * n_class + y) - max_neu);
        }
        has_cache_ = true;
        return cross_entropy / static_cast<double>(n_sample);
    }

Tensor CrossEntropyWithLogits::backward() {
    if (!has_cache_) {
        throw logic_error("backward() called before forward().");
    }
    return cross_grad;
}
} // namespace nn
