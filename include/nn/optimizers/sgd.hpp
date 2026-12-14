#ifndef NN_OPTIMIZERS_SGD_HPP
#define NN_OPTIMIZERS_SGD_HPP

#include "nn/optimizers/optimizer.hpp"

namespace nn {
using namespace std;

/** @brief Stochastic gradient descent optimizer. */
class SGD : public Optimizer {
private:
    double learning_rate_;

public:
    /**
     * @brief Creates SGD.
     * @param learning_rate Positive step size.
     */
    SGD(double learning_rate);

    /** @copydoc Optimizer::step */
    void step(const vector<Parameter*>& parameters);
};

} // namespace nn

#endif
