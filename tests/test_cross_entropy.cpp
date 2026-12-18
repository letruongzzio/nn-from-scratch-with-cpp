//
// Created by Lenovo on 12/18/2026.
//
#include "nn/losses/cross_entropy.hpp"
#include <cmath>
#include <iostream>
#include <vector>

using namespace std;
using namespace nn;

int main() {
    const double kEps = 1e-9;
    CrossEntropyWithLogits ce;

    vector<size_t> pred_shape = {2, 2};
    vector<size_t> tar_shape = {2, 1};
    Tensor pred(pred_shape, 0.0);
    Tensor target(tar_shape, 0.0);
    target.set(0, 0.0);
    target.set(1, 1.0);

    double loss = ce.forward(pred, target);
    if (fabs(loss - log(2.0)) > kEps) {
        cerr << "FAIL: CrossEntropy forward" << endl;
        return 1;
    }

    Tensor grad = ce.backward();
    if (fabs(grad.get(0) + 0.25) > kEps || fabs(grad.get(1) - 0.25) > kEps ||
        fabs(grad.get(2) - 0.25) > kEps || fabs(grad.get(3) + 0.25) > kEps) {
        cerr << "FAIL: CrossEntropy backward" << endl;
        return 1;
    }

    cout << "PASS: CrossEntropy" << endl;
    return 0;
}