#include "nn/optimizers/optimizer.hpp"

namespace nn {
using namespace std;

// TODO: implement the declared methods after agreeing on the design.
// Add a matching unit test before requesting review.
    void Optimizer::zero_grad(const vector<Parameter*>& parameters) {
        for (size_t i = 0; i < parameters.size(); i++) {
            Tensor& grad = parameters[i]->gradient();
            size_t total = grad.size();
            for (size_t j = 0; j < total; j++) {
                grad.set(j, 0.0);
            }
        }
    }
} // namespace nn