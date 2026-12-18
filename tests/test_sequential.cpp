#include "nn/activations/relu.hpp"
#include "nn/activations/sigmoid.hpp"
#include "nn/layers/dense.hpp"
#include "nn/losses/mse.hpp"
#include "nn/models/sequential.hpp"
#include <iostream>

using namespace std;
using namespace nn;

int main() {
    Dense dense1(2, 3);
    ReLU relu;
    Dense dense2(3, 1);
    Sigmoid sigmoid;

    Sequential model;
    model.add(dense1);
    model.add(relu);
    model.add(dense2);
    model.add(sigmoid);

    Tensor input({1, 2});
    Tensor output = model.forward(input, true);

    Tensor target({1, 1});
    MSE loss;
    loss.forward(output, target);
    Tensor grad_output = loss.backward();

    model.backward(grad_output);

    cout << "PASS: Sequential runs forward and backward" << endl;

    return 0;
}
