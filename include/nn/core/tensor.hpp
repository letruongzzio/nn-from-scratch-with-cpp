#ifndef NN_CORE_TENSOR_HPP
#define NN_CORE_TENSOR_HPP

#include <vector>
#include <cstddef>

namespace nn {
using namespace std;

/** @brief Stores a small numerical tensor in row-major order. */
class Tensor {
private:
    vector<size_t> shape_;
    vector<double> values_;

public:
    /** @brief Creates an empty tensor for later assignment. */
    Tensor();

    /**
     * @brief Creates a tensor filled with one value.
     * @param shape Positive dimensions in axis order.
     * @param value Initial value of each element.
     * @pre Shape is nonempty and its product fits in size_t and available memory.
     */
    Tensor(const vector<size_t>& shape, double value = 0.0);

    /**
     * @brief Returns the dimensions.
     * @return Read-only reference to the shape.
     */
    const vector<size_t>& shape() const;

    /**
     * @brief Counts scalar elements.
     * @return Number of stored values.
     */
    size_t size() const;

    /**
     * @brief Reads one scalar using a flat index.
     * @param index Zero-based index.
     * @return Stored scalar.
     * @pre index < size().
     */
    double get(size_t index) const;

    /**
     * @brief Changes one scalar using a flat index.
     * @param index Zero-based index.
     * @param value New scalar value.
     * @pre index < size().
     */
    void set(size_t index, double value);
};

} // namespace nn

#endif
