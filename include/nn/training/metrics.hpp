#ifndef NN_TRAINING_METRICS_HPP
#define NN_TRAINING_METRICS_HPP

#include "nn/core/tensor.hpp"

namespace nn {
using namespace std;

/**
 * @brief Computes classification accuracy.
 * @param logits Model outputs [B,C].
 * @param labels Class IDs [B,1].
 * @return Fraction of correct predictions in [0,1].
 */
double accuracy(const Tensor& logits, const Tensor& labels);

} // namespace nn

#endif
