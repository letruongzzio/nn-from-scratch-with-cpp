#ifndef NN_OPTIMIZERS_OPTIMIZER_HPP
#define NN_OPTIMIZERS_OPTIMIZER_HPP

#include "nn/core/parameter.hpp"
#include <vector>

namespace nn {
using namespace std;

/** @brief Abstract interface for updating trainable parameters. */
class Optimizer {
public:
    /** @brief Virtual destructor for polymorphic use. */
    virtual ~Optimizer() {}

    /**
     * @brief Updates parameter values using their gradients.
     * @param parameters Non-owning pointers to the model parameters.
     */
    virtual void step(const vector<Parameter*>& parameters) = 0;

    /**
     * @brief Clears gradients before a new training step.
     * @param parameters Non-owning pointers to the model parameters.
     */
    void zero_grad(const vector<Parameter*>& parameters);
};

} // namespace nn

#endif
