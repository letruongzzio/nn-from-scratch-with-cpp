#ifndef NN_LAYERS_DENSE_HPP
#define NN_LAYERS_DENSE_HPP

#include "nn/layers/layer.hpp"

namespace nn {
using namespace std;

/** @brief Fully connected layer mapping [B,Fin] to [B,Fout]. */
class Dense : public Layer {
private:
    Parameter weights_;
    Parameter bias_;
    Tensor input_cache_;
    bool has_cache_ = false;

public:
    /**
     * @brief Creates a dense layer.
     * @param in_features Number of input features.
     * @param out_features Number of output features.
     * @param seed Random seed for weight initialization.
     */
    Dense(size_t in_features, size_t out_features, unsigned int seed = 0);

    /** @copydoc Layer::forward */
    Tensor forward(const Tensor& input, bool training) override;

    /** @copydoc Layer::backward */
    Tensor backward(const Tensor& grad_output) override;

    /** @copydoc Layer::parameters */
    vector<Parameter*> parameters() override;
};

} // namespace nn

#endif
