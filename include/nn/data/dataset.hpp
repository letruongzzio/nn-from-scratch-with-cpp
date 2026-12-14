#ifndef NN_DATA_DATASET_HPP
#define NN_DATA_DATASET_HPP

#include "nn/core/tensor.hpp"

namespace nn {
using namespace std;

/** @brief One sample, without the leading batch axis. */
struct Sample {
    Tensor input;  ///< Input features.
    Tensor target; ///< Target values or label.
};

/** @brief Abstract indexed dataset. */
class Dataset {
public:
    /** @brief Virtual destructor for polymorphic use. */
    virtual ~Dataset() {}

    /**
     * @brief Counts samples.
     * @return Dataset size.
     */
    virtual size_t size() const = 0;

    /**
     * @brief Reads one sample.
     * @param index Zero-based sample index.
     * @return Input and target.
     * @pre index < size().
     */
    virtual Sample get(size_t index) const = 0;
};

} // namespace nn

#endif
