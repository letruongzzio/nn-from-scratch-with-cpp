#ifndef NN_LAYERS_DENSE_HPP
#define NN_LAYERS_DENSE_HPP

#include "nn/layers/layer.hpp"

namespace nn {
using namespace std;

/** @brief Fully connected layer mapping [B,Fin] to [B,Fout]. */
class Dense : public Layer {
public:
    /**
     * @brief Creates a dense layer.
     * @param in_features Number of input features.
     * @param out_features Number of output features.
     */
    Dense(size_t in_features, size_t out_features);

    /** @copydoc Layer::forward */
    Tensor forward(const Tensor& input, bool training);

    /** @copydoc Layer::backward */
    Tensor backward(const Tensor& grad_output);

    /** @copydoc Layer::parameters */
    vector<Parameter*> parameters();

private:
    // TODO: choose and declare weight, bias and saved input members.
};

} // namespace nn

#endif
