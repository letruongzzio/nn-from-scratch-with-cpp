#ifndef NN_LOSSES_CROSS_ENTROPY_HPP
#define NN_LOSSES_CROSS_ENTROPY_HPP

#include "nn/losses/loss.hpp"

namespace nn {
using namespace std;

/** @brief Multiclass cross entropy: logits [B,C], class IDs [B,1]; mean over B. */
class CrossEntropyWithLogits : public Loss {
public:
    /** @copydoc Loss::forward */
    double forward(const Tensor& prediction, const Tensor& target);

    /** @copydoc Loss::backward */
    Tensor backward();

private:
    Tensor cross_grad;
    bool has_cache_ = false;
    // TODO: decide which intermediate values to store.
};

} // namespace nn

#endif
