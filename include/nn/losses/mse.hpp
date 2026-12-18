#ifndef NN_LOSSES_MSE_HPP
#define NN_LOSSES_MSE_HPP

#include "nn/losses/loss.hpp"

namespace nn {
using namespace std;

/** @brief Mean squared error over all scalar elements; prediction and target have equal shapes. */
class MSE : public Loss {
public:
    /** @copydoc Loss::forward */
    double forward(const Tensor& prediction, const Tensor& target);

    /** @copydoc Loss::backward */
    Tensor backward();

private:
    Tensor difference;
    bool has_cache_ = false;
    // TODO: decide which intermediate values to store.
};

}

#endif
