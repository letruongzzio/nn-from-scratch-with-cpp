#include "nn/fft/fourier.hpp"
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

using namespace std;
using namespace nn;

int main() {
    const double kTol = 1e-8;

    // 1. Exact 4x4 reference test (matches np.fft.fft2(image, norm="ortho"))
    // image = [[1, 2, 0, 0],
    //          [0, 0, 3, 0],
    //          [0, 0, 0, 0],
    //          [0, 4, 0, 0]]
    Tensor image({4, 4}, 0.0);
    image.set(0, 1.0);   // (0, 0)
    image.set(1, 2.0);   // (0, 1)
    image.set(6, 3.0);   // (1, 2)
    image.set(13, 4.0);  // (3, 1)

    FourierTransform2D ft4(4, 4);
    ComplexSpectrum spectrum = ft4.dft2d(image);

    vector<size_t> expected_shape = {4, 4};
    if (spectrum.real.shape() != expected_shape || spectrum.imag.shape() != expected_shape) {
        cerr << "FAIL: dft2d output shape" << endl;
        return 1;
    }

    vector<double> expected_real = {
        2.5,  -0.5,  -0.5,  -0.5,
        0.75,  1.25, -0.25, -0.75,
       -1.0,   1.0,   0.0,   1.0,
        0.75, -0.75, -0.25,  1.25
    };

    vector<double> expected_imag = {
        0.0,  -1.5,   0.0,   1.5,
        0.25,  0.25, -1.75,  1.25,
        0.0,   0.5,   0.0,  -0.5,
       -0.25, -1.25,  1.75, -0.25
    };

    for (size_t i = 0; i < expected_real.size(); i++) {
        if (!(abs(spectrum.real.get(i) - expected_real[i]) < kTol) ||
            !(abs(spectrum.imag.get(i) - expected_imag[i]) < kTol)) {
            cerr << "FAIL: dft2d 4x4 values at index " << i << endl;
            return 1;
        }
    }

    cout << "PASS: dft2d 4x4 exact reference" << endl;

    // 2. Round-trip reconstruction on 4x4
    Tensor reconstructed = ft4.idft2d(spectrum);
    if (reconstructed.shape() != expected_shape) {
        cerr << "FAIL: idft2d output shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < image.size(); i++) {
        if (!(abs(reconstructed.get(i) - image.get(i)) < kTol)) {
            cerr << "FAIL: idft2d 4x4 round-trip at index " << i << endl;
            return 1;
        }
    }

    cout << "PASS: idft2d 4x4 round-trip" << endl;

    // 3. Parseval's theorem on 4x4: sum(X^2) == sum(|F|^2)
    double spatial_energy = 0.0;
    double spectral_energy = 0.0;
    for (size_t i = 0; i < image.size(); i++) {
        double x = image.get(i);
        double re = spectrum.real.get(i);
        double im = spectrum.imag.get(i);
        spatial_energy += x * x;
        spectral_energy += re * re + im * im;
    }

    if (!(abs(spatial_energy - spectral_energy) < kTol)) {
        cerr << "FAIL: Parseval theorem (4x4)" << endl;
        return 1;
    }

    cout << "PASS: Parseval theorem (4x4)" << endl;

    // 4. modulus and log_mod
    Tensor mod_spec = modulus(spectrum);
    Tensor log_mod_spec = log_mod(spectrum);

    if (mod_spec.shape() != expected_shape || log_mod_spec.shape() != expected_shape) {
        cerr << "FAIL: modulus / log_mod shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < mod_spec.size(); i++) {
        double expected_m = sqrt(expected_real[i] * expected_real[i] +
                                 expected_imag[i] * expected_imag[i]);
        double expected_lm = log1p(expected_m);
        if (!(abs(mod_spec.get(i) - expected_m) < kTol) ||
            !(abs(log_mod_spec.get(i) - expected_lm) < kTol)) {
            cerr << "FAIL: modulus / log_mod at index " << i << endl;
            return 1;
        }
    }

    if (!(abs(mod_spec.get(0) - 2.5) < kTol) || !(abs(mod_spec.get(10) - 0.0) < kTol) ||
        !(abs(log_mod_spec.get(0) - log(3.5)) < kTol) || !(abs(log_mod_spec.get(10) - 0.0) < kTol)) {
        cerr << "FAIL: modulus / log_mod spot checks" << endl;
        return 1;
    }

    cout << "PASS: modulus and log_mod" << endl;

    // 5. fftshift on 4x4 (DC at (0, 0) moves to (2, 2), i.e., flat index 10)
    Tensor shifted = fftshift(mod_spec);
    if (shifted.shape() != expected_shape) {
        cerr << "FAIL: fftshift 4x4 shape" << endl;
        return 1;
    }

    for (size_t r = 0; r < 4; r++) {
        for (size_t c = 0; c < 4; c++) {
            size_t sr = (r + 2) % 4;
            size_t sc = (c + 2) % 4;
            if (!(abs(shifted.get(sr * 4 + sc) - mod_spec.get(r * 4 + c)) < kTol)) {
                cerr << "FAIL: fftshift 4x4 values" << endl;
                return 1;
            }
        }
    }

    if (!(abs(shifted.get(2 * 4 + 2) - 2.5) < kTol)) {
        cerr << "FAIL: fftshift 4x4 DC placement" << endl;
        return 1;
    }

    cout << "PASS: fftshift 4x4" << endl;

    // 6. apply_frequency_mask (identity mask and DC removal mask)
    Tensor ones_mask({4, 4}, 1.0);
    Tensor masked_all = apply_frequency_mask(mod_spec, ones_mask);
    for (size_t i = 0; i < mod_spec.size(); i++) {
        if (!(abs(masked_all.get(i) - mod_spec.get(i)) < kTol)) {
            cerr << "FAIL: apply_frequency_mask identity" << endl;
            return 1;
        }
    }

    Tensor no_dc_mask({4, 4}, 1.0);
    no_dc_mask.set(0, 0.0);
    Tensor masked_no_dc = apply_frequency_mask(mod_spec, no_dc_mask);
    if (!(abs(masked_no_dc.get(0) - 0.0) < kTol)) {
        cerr << "FAIL: apply_frequency_mask DC not zeroed" << endl;
        return 1;
    }
    for (size_t i = 1; i < mod_spec.size(); i++) {
        if (!(abs(masked_no_dc.get(i) - mod_spec.get(i)) < kTol)) {
            cerr << "FAIL: apply_frequency_mask modified non-DC entry" << endl;
            return 1;
        }
    }

    cout << "PASS: apply_frequency_mask" << endl;

    // 7. Odd rectangular 3x5 test (round-trip, DC, Parseval, fftshift)
    const size_t kRows = 3;
    const size_t kCols = 5;
    Tensor rect({kRows, kCols}, 0.0);
    double rect_sum = 0.0;
    double rect_energy = 0.0;

    for (size_t i = 0; i < kRows * kCols; i++) {
        double value = static_cast<double>(i) - 4.5;
        rect.set(i, value);
        rect_sum += value;
        rect_energy += value * value;
    }

    FourierTransform2D ft_rect(kRows, kCols);
    ComplexSpectrum rect_spec = ft_rect.dft2d(rect);
    Tensor rect_rec = ft_rect.idft2d(rect_spec);

    double expected_dc = rect_sum / sqrt(static_cast<double>(kRows * kCols));
    if (!(abs(rect_spec.real.get(0) - expected_dc) < kTol) ||
        !(abs(rect_spec.imag.get(0) - 0.0) < kTol)) {
        cerr << "FAIL: 3x5 DC component" << endl;
        return 1;
    }

    double rect_spec_energy = 0.0;
    for (size_t i = 0; i < rect.size(); i++) {
        if (!(abs(rect_rec.get(i) - rect.get(i)) < kTol)) {
            cerr << "FAIL: 3x5 round-trip at index " << i << endl;
            return 1;
        }
        double re = rect_spec.real.get(i);
        double im = rect_spec.imag.get(i);
        rect_spec_energy += re * re + im * im;
    }

    if (!(abs(rect_energy - rect_spec_energy) < kTol)) {
        cerr << "FAIL: 3x5 Parseval theorem" << endl;
        return 1;
    }

    // For odd shape (3, 5), fftshift moves DC (0, 0) to (3/2, 5/2) = (1, 2)
    Tensor rect_shifted = fftshift(modulus(rect_spec));
    if (!(abs(rect_shifted.get(1 * kCols + 2) - abs(expected_dc)) < kTol)) {
        cerr << "FAIL: 3x5 fftshift DC placement" << endl;
        return 1;
    }

    cout << "PASS: 3x5 odd rectangular DFT and fftshift" << endl;

    return 0;
}
