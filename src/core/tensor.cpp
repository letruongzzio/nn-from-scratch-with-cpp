#include "nn/core/tensor.hpp"
#include <cassert>

namespace nn {
using namespace std;

Tensor::Tensor() {
}

Tensor::Tensor(const vector<size_t>& shape, double value) {
    assert(!shape.empty());
    shape_ = shape;
    size_t count = 1;
    for (size_t i = 0; i < shape_.size(); i++) {
        assert(shape_[i] > 0);
        assert(count <= values_.max_size() / shape_[i]);
        count *= shape_[i];
    }
    values_ = vector<double>(count, value);
}

const vector<size_t>& Tensor::shape() const {
    return shape_;
}

size_t Tensor::size() const {
    return values_.size();
}

double Tensor::get(size_t index) const {
    assert(index < size());
    return values_[index];
}

void Tensor::set(size_t index, double value) {
    assert(index < size());
    values_[index] = value;
}

} // namespace nn
