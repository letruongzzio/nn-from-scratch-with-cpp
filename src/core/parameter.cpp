#include "nn/core/parameter.hpp"

namespace nn {
using namespace std;

// TODO: implement Parameter and its accessors; preserve matching shapes.
    Parameter::Parameter(const Tensor& initial){
        value_ = initial;
        gradient_ = Tensor(initial.shape(), 0.0);
    }

    Tensor& Parameter::value() {
        return value_;
    }

    Tensor& Parameter::gradient() {
        return gradient_;
    }
} // namespace nn
