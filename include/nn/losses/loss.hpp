#ifndef NN_LOSSES_LOSS_HPP
#define NN_LOSSES_LOSS_HPP

#include "nn/core/tensor.hpp"

namespace nn {
using namespace std;

/** @brief Abstract interface for a scalar training objective. */
class Loss {
public:
    /** @brief Virtual destructor for polymorphic use. */
    virtual ~Loss() {}

    /**
     * @brief Evaluates the mean loss.
     * @param prediction Model output.
     * @param target Expected output or labels, depending on the loss.
     * @return Scalar mean loss.
     */
    virtual double forward(const Tensor& prediction, const Tensor& target) = 0;

    /**
     * @brief Computes the loss gradient.
     * @return Gradient with the same shape as prediction.
     * @pre A matching forward has already run.
     */
    virtual Tensor backward() = 0;
};

} // namespace nn

#endif
