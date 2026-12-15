#include "nn/layers/dense.hpp"
#include <iostream>
#include <cmath>

using namespace std;
using namespace nn;

int main() {

    Dense layer(2, 2, 42);

    vector<Parameter*> params = layer.parameters();

    Tensor& weights = params[0]->value();
    Tensor& bias = params[1]->value();

    // W = [[1, -1], [2, 1]]
    weights.set(0, 1.0);
    weights.set(1, -1.0);
    weights.set(2, 2.0);
    weights.set(3, 1.0);

    // b = [0, 1]
    bias.set(0, 0.0);
    bias.set(1, 1.0);

    // X = [[1, 2], [3, 4]]
    Tensor input({2, 2});

    input.set(0, 1.0);
    input.set(1, 2.0);
    input.set(2, 3.0);
    input.set(3, 4.0);

    Tensor output = layer.forward(input, true);

    vector<double> expected = {5.0, 2.0, 11.0, 2.0};
    vector<size_t> expected_shape = {2, 2};

    if (output.shape() != expected_shape) {
        cerr << "FAIL: Output shape" << endl;
        return 1;
    }

    for (size_t i = 0; i < expected.size(); i++) {
        if (!(abs(output.get(i) - expected[i]) < 1e-8)) {
            cerr << "FAIL: Dense forward" << endl;
            return 1;
        }
    }

    cout << "PASS: Dense forward" << endl;

    //TODO: Test Dense backward

    return 0;
}
