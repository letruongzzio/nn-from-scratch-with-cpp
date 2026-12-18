#ifndef NN_MODELS_SEQUENTIAL_HPP
#define NN_MODELS_SEQUENTIAL_HPP

#include "nn/layers/layer.hpp"
#include <vector>

namespace nn {
using namespace std;

/**
 * @brief Composes layers in insertion order.
 * @details Borrows layers; their creator retains ownership and must keep them alive.
 */
class Sequential : public Layer {
private:
    vector<Layer*> layers_;
    bool backward_ready_ = false;

public:
    /**
     * @brief Appends a layer without taking ownership.
     * @param layer Existing layer, which must outlive the model.
     */
    void add(Layer& layer);

    /** @copydoc Layer::forward */
    Tensor forward(const Tensor& input, bool training) ;

    /** @copydoc Layer::backward */
    Tensor backward(const Tensor& grad_output);

    /** @copydoc Layer::parameters */
    vector<Parameter*> parameters();
};

} // namespace nn

#endif
