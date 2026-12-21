#include "nn/core/parameter.hpp"
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

using namespace std;
using namespace nn;

int main() {

    // initial = [[1, -2], [3, 4]]
    Tensor initial({2, 2});
    initial.set(0, 1.0);
    initial.set(1, -2.0);
    initial.set(2, 3.0);
    initial.set(3, 4.0);

    Parameter param(initial);

    // 1. Test value shape and initial copy
    vector<size_t> expected_shape = {2, 2};
    vector<double> expected_value = {1.0, -2.0, 3.0, 4.0};

    if (param.value().shape() != expected_shape) {
        cerr << "FAIL: Parameter value shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < expected_value.size(); i++) {
        if (!(abs(param.value().get(i) - expected_value[i]) < 1e-8)) {
            cerr << "FAIL: Parameter value copy" << endl;
            return 1;
        }
    }

    cout << "PASS: Parameter value init" << endl;

    // 2. Test gradient shape and zero initialization
    vector<double> expected_grad = {0.0, 0.0, 0.0, 0.0};

    if (param.gradient().shape() != expected_shape) {
        cerr << "FAIL: Parameter gradient shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < expected_grad.size(); i++) {
        if (!(abs(param.gradient().get(i) - expected_grad[i]) < 1e-8)) {
            cerr << "FAIL: Parameter gradient zero init" << endl;
            return 1;
        }
    }

    cout << "PASS: Parameter gradient init" << endl;

    // 3. Test independence from original tensor
    initial.set(0, 99.0);

    if (!(abs(param.value().get(0) - 1.0) < 1e-8)) {
        cerr << "FAIL: Parameter value independence" << endl;
        return 1;
    }

    cout << "PASS: Parameter value independence" << endl;

    // 4. Test mutable references for value() and gradient()
    param.value().set(1, 5.0);
    param.gradient().set(2, -0.5);

    if (!(abs(param.value().get(1) - 5.0) < 1e-8)) {
        cerr << "FAIL: Parameter value mutation" << endl;
        return 1;
    }

    if (!(abs(param.gradient().get(2) - (-0.5)) < 1e-8)) {
        cerr << "FAIL: Parameter gradient mutation" << endl;
        return 1;
    }

    cout << "PASS: Parameter mutation" << endl;

    return 0;
}
