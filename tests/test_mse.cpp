#include "nn/losses/mse.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace std;
using namespace nn;

int main() {
    MSE mse;
    vector<size_t> shape = {2, 4};
    Tensor target(shape, 0.0);
    Tensor pred(shape, 0.0);

    for (int i = 0; i < 8; i++) {
        pred.set(i, i);
        target.set(i, i - 1);
    }
    double loss = mse.forward(pred, target);

    if(loss != 1){
        cerr << "FAIL: MSE forward" << endl;
        return 1;
    }

    Tensor grad = mse.backward();

    for (int i = 0; i < 8; i++) {
        if(grad.get(i) != 1.0/4.0){
            cerr << "FAIL: MSE forward" << endl;
            return 1;
        }
    }
    cout << "PASS: MSE" << endl;
    return 0;
}