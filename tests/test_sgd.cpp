//
// Created by Lenovo on 12/20/2026.
//

#include "nn/core/parameter.hpp"
#include "nn/optimizers/sgd.hpp"

#include <cmath>
#include <iostream>
#include <vector>

using namespace std;
using namespace nn;

int main() {
    const double kEps = 1e-9;

    vector<size_t> shape = {2, 2};
    Tensor w_init(shape, 0.0);
    for (size_t i = 0; i < 4; i++) {
        w_init.set(i, static_cast<double>(i));
    }

    Parameter w(w_init);
    for (size_t i = 0; i < 4; i++) {
        w.gradient().set(i, 2.0);
    }

    SGD sgd(0.5);
    vector<Parameter*> params = {&w};

    sgd.step(params);
    for (size_t i = 0; i < 4; i++) {
        if (fabs(w.value().get(i) - (static_cast<double>(i) - 1.0)) > kEps) {
            cerr << "FAIL: SGD step" << endl;
            return 1;
        }
    }

    sgd.zero_grad(params);
    for (size_t i = 0; i < 4; i++) {
        if (fabs(w.gradient().get(i)) > kEps) {
            cerr << "FAIL: Optimizer zero_grad" << endl;
            return 1;
        }
    }

    cout << "PASS: SGD" << endl;
    return 0;
}