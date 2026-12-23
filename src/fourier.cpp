#include "nn/fourier.hpp"
#include "nn/core/operations.hpp"

#include <cassert>
#include <cmath>

namespace nn {
using namespace std;

namespace {

constexpr double kTwoPi = 2.0 * 3.14159265358979323846;

void fill_dft_matrices(size_t n, Tensor& cos_mat, Tensor& sin_mat) {
    double scale = 1.0 / sqrt(static_cast<double>(n));
    double angle_step = kTwoPi / static_cast<double>(n);

    for (size_t u = 0; u < n; u++) {
        for (size_t x = 0; x < n; x++) {
            double angle = angle_step * static_cast<double>(u) * static_cast<double>(x);
            size_t index = u * n + x;
            cos_mat.set(index, scale * cos(angle));
            sin_mat.set(index, scale * sin(angle));
        }
    }
}

} // namespace

FourierTransform2D::FourierTransform2D(size_t rows, size_t cols)
    : rows_(rows),
      cols_(cols),
      c_rows_({rows, rows}, 0.0),
      s_rows_({rows, rows}, 0.0),
      c_cols_({cols, cols}, 0.0),
      s_cols_({cols, cols}, 0.0) {
    assert(rows > 0);
    assert(cols > 0);

    fill_dft_matrices(rows_, c_rows_, s_rows_);
    fill_dft_matrices(cols_, c_cols_, s_cols_);
}

ComplexSpectrum FourierTransform2D::dft2d(const Tensor& image) const {
    assert(image.shape().size() == 2);
    assert(image.shape()[0] == rows_);
    assert(image.shape()[1] == cols_);

    // F = (C_M - i S_M) * X * (C_N - i S_N)
    Tensor a = matmul(c_rows_, image);
    Tensor b = matmul(s_rows_, image);

    Tensor real = matmul(a, c_cols_) - matmul(b, s_cols_);
    Tensor imag = (matmul(a, s_cols_) + matmul(b, c_cols_)) * (-1.0);

    return {real, imag};
}

Tensor FourierTransform2D::idft2d(const ComplexSpectrum& spectrum) const {
    assert(spectrum.real.shape().size() == 2);
    assert(spectrum.imag.shape().size() == 2);
    assert(spectrum.real.shape()[0] == rows_);
    assert(spectrum.real.shape()[1] == cols_);
    assert(spectrum.imag.shape() == spectrum.real.shape());

    // X = Re( (C_M + i S_M) * (R + i I) * (C_N + i S_N) )
    Tensor a = matmul(c_rows_, spectrum.real) - matmul(s_rows_, spectrum.imag);
    Tensor b = matmul(c_rows_, spectrum.imag) + matmul(s_rows_, spectrum.real);

    return matmul(a, c_cols_) - matmul(b, s_cols_);
}

size_t FourierTransform2D::rows() const {
    return rows_;
}

size_t FourierTransform2D::cols() const {
    return cols_;
}

Tensor modulus(const ComplexSpectrum& spectrum) {
    assert(spectrum.real.shape().size() == 2);
    assert(spectrum.real.shape() == spectrum.imag.shape());

    Tensor result(spectrum.real.shape(), 0.0);

    for (size_t i = 0; i < spectrum.real.size(); i++) {
        double re = spectrum.real.get(i);
        double im = spectrum.imag.get(i);
        result.set(i, sqrt(re * re + im * im));
    }

    return result;
}

Tensor log_modulus(const ComplexSpectrum& spectrum) {
    Tensor mag = magnitude(spectrum);
    Tensor result(mag.shape(), 0.0);

    for (size_t i = 0; i < mag.size(); i++) {
        result.set(i, log1p(mag.get(i)));
    }

    return result;
}

Tensor fftshift(const Tensor& spectrum) {
    assert(spectrum.shape().size() == 2);

    size_t rows = spectrum.shape()[0];
    size_t cols = spectrum.shape()[1];
    size_t row_shift = rows / 2;
    size_t col_shift = cols / 2;

    Tensor result({rows, cols}, 0.0);

    for (size_t r = 0; r < rows; r++) {
        size_t shifted_r = (r + row_shift) % rows;
        for (size_t c = 0; c < cols; c++) {
            size_t shifted_c = (c + col_shift) % cols;
            result.set(shifted_r * cols + shifted_c, spectrum.get(r * cols + c));
        }
    }

    return result;
}

Tensor apply_frequency_mask(const Tensor& spectrum, const Tensor& mask) {
    assert(spectrum.shape().size() == 2);
    assert(mask.shape() == spectrum.shape());

    Tensor result(spectrum.shape(), 0.0);

    for (size_t i = 0; i < spectrum.size(); i++) {
        result.set(i, spectrum.get(i) * mask.get(i));
    }

    return result;
}

} // namespace nn
