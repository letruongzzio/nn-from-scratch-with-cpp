#ifndef NN_FFT_FOURIER_HPP
#define NN_FFT_FOURIER_HPP

#include "nn/core/tensor.hpp"
#include <cstddef>

namespace nn {
using namespace std;

/**
 * @brief Complex 2D frequency spectrum stored as two real 2D tensors.
 */
struct ComplexSpectrum {
    Tensor real;
    Tensor imag;
};

/**
 * @brief 2D Discrete Fourier Transform (ortho normalization) implemented
 *        with precomputed real cosine and sine matrices.
 */
class FourierTransform2D {
public:
    /**
     * @brief Precomputes the orthonormal cosine/sine matrices for shape [rows, cols].
     */
    FourierTransform2D(size_t rows, size_t cols);

    /**
     * @brief Computes the forward 2D DFT of a real 2D tensor [rows, cols].
     *        Matches np.fft.fft2(image, norm="ortho").
     */
    ComplexSpectrum dft2d(const Tensor& image) const;

    /**
     * @brief Computes the real part of the inverse 2D DFT for a spectrum [rows, cols].
     *        Exact for Hermitian-symmetric spectra coming from real images.
     */
    Tensor idft2d(const ComplexSpectrum& spectrum) const;

    size_t rows() const;
    size_t cols() const;

private:
    size_t rows_;
    size_t cols_;
    Tensor c_rows_; // [rows, rows]
    Tensor s_rows_; // [rows, rows]
    Tensor c_cols_; // [cols, cols]
    Tensor s_cols_; // [cols, cols]
};

/**
 * @brief Computes |F(u, v)| = sqrt(Re^2 + Im^2) element-wise.
 */
Tensor modulus(const ComplexSpectrum& spectrum);

/**
 * @brief Computes log(1 + |F(u, v)|) element-wise.
 */
Tensor log_mod(const ComplexSpectrum& spectrum);

/**
 * @brief Shifts the zero-frequency (DC) component to the center of a 2D tensor.
 *        Matches np.fft.fftshift for both even and odd dimensions.
 */
Tensor fftshift(const Tensor& spectrum);

/**
 * @brief Multiplies a 2D spectrum element-wise by a mask of identical shape.
 */
Tensor apply_frequency_mask(const Tensor& spectrum, const Tensor& mask);

} // namespace nn

#endif
