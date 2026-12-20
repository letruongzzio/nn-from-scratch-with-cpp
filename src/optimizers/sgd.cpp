#include "nn/optimizers/sgd.hpp"

#include <stdexcept>

namespace nn {
using namespace std;

// TODO: implement the declared methods after agreeing on the design.
// Add a matching unit test before requesting review.
    SGD::SGD(double learning_rate) {
        if (learning_rate <= 0.0) {
            throw invalid_argument("learning_rate must be positive");
        }
        this->learning_rate_ = learning_rate;
    }

    void SGD::step(const vector<Parameter*>& parameters) {
        for (size_t i = 0; i < parameters.size(); i++) {
            Tensor& val = parameters[i]->value();
            Tensor& grad = parameters[i]->gradient();

            if (val.shape() != grad.shape()) {
                throw invalid_argument("Invalid parameter value and gradient.");
            }

            for (size_t j = 0; j < val.size(); j++) {
                val.set(j, val.get(j) - learning_rate_ * grad.get(j));
            }
        }
    }
} // namespace nn