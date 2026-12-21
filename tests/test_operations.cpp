#include "nn/core/operations.hpp"
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

using namespace std;
using namespace nn;

int main() {

    // A = [[1, 2, 3], [4, 5, 6]]
    Tensor a({2, 3});
    a.set(0, 1.0);
    a.set(1, 2.0);
    a.set(2, 3.0);
    a.set(3, 4.0);
    a.set(4, 5.0);
    a.set(5, 6.0);

    // B = [[7, 8], [9, 10], [11, 12]]
    Tensor b({3, 2});
    b.set(0, 7.0);
    b.set(1, 8.0);
    b.set(2, 9.0);
    b.set(3, 10.0);
    b.set(4, 11.0);
    b.set(5, 12.0);

    // A * B = [[58, 64], [139, 154]]
    Tensor matmul_out = matmul(a, b);
    vector<double> expected_matmul = {58.0, 64.0, 139.0, 154.0};
    vector<size_t> expected_matmul_shape = {2, 2};

    if (matmul_out.shape() != expected_matmul_shape) {
        cerr << "FAIL: matmul shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < expected_matmul.size(); i++) {
        if (!(abs(matmul_out.get(i) - expected_matmul[i]) < 1e-8)) {
            cerr << "FAIL: matmul" << endl;
            return 1;
        }
    }

    cout << "PASS: matmul" << endl;

    //  A^T = [[1, 4], [2, 5], [3, 6]]
    Tensor transpose_out = transpose(a);
    vector<double> expected_transpose = {1.0, 4.0, 2.0, 5.0, 3.0, 6.0};
    vector<size_t> expected_transpose_shape = {3, 2};

    if (transpose_out.shape() != expected_transpose_shape) {
        cerr << "FAIL: transpose shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < expected_transpose.size(); i++) {
        if (!(abs(transpose_out.get(i) - expected_transpose[i]) < 1e-8)) {
            cerr << "FAIL: transpose" << endl;
            return 1;
        }
    }

    cout << "PASS: transpose" << endl;

    //  A + [[10, -2, 0.5]] = [[11, 0, 3.5], [14, 3, 6.5]]
    Tensor row({1, 3});
    row.set(0, 10.0);
    row.set(1, -2.0);
    row.set(2, 0.5);

    Tensor add_out = add_row_vector(a, row);
    vector<double> expected_add = {11.0, 0.0, 3.5, 14.0, 3.0, 6.5};
    vector<size_t> expected_add_shape = {2, 3};

    if (add_out.shape() != expected_add_shape) {
        cerr << "FAIL: add_row_vector shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < expected_add.size(); i++) {
        if (!(abs(add_out.get(i) - expected_add[i]) < 1e-8)) {
            cerr << "FAIL: add_row_vector" << endl;
            return 1;
        }
    }

    cout << "PASS: add_row_vector" << endl;

    // sum(A) = [[5, 7, 9]]
    Tensor sum_out = sum_rows(a);
    vector<double> expected_sum = {5.0, 7.0, 9.0};
    vector<size_t> expected_sum_shape = {1, 3};

    if (sum_out.shape() != expected_sum_shape) {
        cerr << "FAIL: sum_rows shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < expected_sum.size(); i++) {
        if (!(abs(sum_out.get(i) - expected_sum[i]) < 1e-8)) {
            cerr << "FAIL: sum_rows" << endl;
            return 1;
        }
    }

    cout << "PASS: sum_rows" << endl;

    return 0;
    // 5. Test operator+ / operator- / scalar * / hadamard
    Tensor x({2, 2});
    x.set(0, 1.0);
    x.set(1, 2.0);
    x.set(2, 3.0);
    x.set(3, 4.0);

    Tensor y({2, 2});
    y.set(0, 5.0);
    y.set(1, -1.0);
    y.set(2, 0.0);
    y.set(3, 2.0);

    vector<size_t> expected_xy_shape = {2, 2};

    Tensor sum_xy = x + y;
    vector<double> expected_sum_xy = {6.0, 1.0, 3.0, 6.0};
    if (sum_xy.shape() != expected_xy_shape) {
        cerr << "FAIL: operator+ shape" << endl;
        return 1;
    }
    for (size_t i = 0; i < expected_sum_xy.size(); i++) {
        if (!(abs(sum_xy.get(i) - expected_sum_xy[i]) < 1e-8)) {
            cerr << "FAIL: operator+" << endl;
            return 1;
        }
    }
    cout << "PASS: operator+" << endl;

    Tensor diff_xy = x - y;
    vector<double> expected_diff_xy = {-4.0, 3.0, 3.0, 2.0};
    if (diff_xy.shape() != expected_xy_shape) {
        cerr << "FAIL: operator- shape" << endl;
        return 1;
    }
    for (size_t i = 0; i < expected_diff_xy.size(); i++) {
        if (!(abs(diff_xy.get(i) - expected_diff_xy[i]) < 1e-8)) {
            cerr << "FAIL: operator-" << endl;
            return 1;
        }
    }
    cout << "PASS: operator-" << endl;

    Tensor scaled_right = x * 2.5;
    Tensor scaled_left = 2.5 * x;
    vector<double> expected_scaled = {2.5, 5.0, 7.5, 10.0};
    if (scaled_right.shape() != expected_xy_shape || scaled_left.shape() != expected_xy_shape) {
        cerr << "FAIL: scalar operator* shape" << endl;
        return 1;
    }
    for (size_t i = 0; i < expected_scaled.size(); i++) {
        if (!(abs(scaled_right.get(i) - expected_scaled[i]) < 1e-8) ||
            !(abs(scaled_left.get(i) - expected_scaled[i]) < 1e-8)) {
            cerr << "FAIL: scalar operator*" << endl;
            return 1;
        }
    }
    cout << "PASS: scalar operator*" << endl;

    Tensor hadamard_xy = hadamard(x, y);
    vector<double> expected_hadamard = {5.0, -2.0, 0.0, 8.0};
    if (hadamard_xy.shape() != expected_xy_shape) {
        cerr << "FAIL: hadamard shape" << endl;
        return 1;
    }
    for (size_t i = 0; i < expected_hadamard.size(); i++) {
        if (!(abs(hadamard_xy.get(i) - expected_hadamard[i]) < 1e-8)) {
            cerr << "FAIL: hadamard" << endl;
            return 1;
        }
    }
    cout << "PASS: hadamard" << endl;
}
