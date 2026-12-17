#include "nn/activations/relu.hpp"
#include "nn/activations/sigmoid.hpp"
#include "nn/activations/tanh.hpp"

#include <cmath>
#include <iostream>

using namespace std;
using namespace nn;

int main() {
    ReLU relu;

    Tensor input({6});
    Tensor grad_output({6});

    for (size_t i = 0; i < 6; i++) {
        input.set(i, i - 2.0); // -2, -1, 0, 1, 2, 3
        grad_output.set(i, i + 1.0); // 1, 2, 3, 4, 5, 6
    }

    Tensor output = relu.forward(input, true);
    Tensor grad_input = relu.backward(grad_output);

    vector<double> expected_output = {0, 0, 0, 1, 2, 3};
    vector<double> expected_gradient = {0, 0, 0, 4, 5, 6};

    for (size_t i = 0; i < 6; i++) {
        if (abs(output.get(i) - expected_output[i]) > 1e-8 ||
            abs(grad_input.get(i) - expected_gradient[i]) > 1e-8) {
            cerr << "FAIL: ReLU" << endl;
            return 1;
        }
    }

    cout << "PASS: ReLU" << endl;

    //TODO: Write test for sigmoid & tanh

    return 0;
}
