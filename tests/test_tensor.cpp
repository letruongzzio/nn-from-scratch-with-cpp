#include "nn/core/tensor.hpp"
#include <iostream>
#include <vector>

using namespace std;
using namespace nn;

/**
 * @brief Checks small, hand-computed Tensor storage examples.
 * @return 0 on success.
 */
int main() {
    vector<size_t> shape;
    shape.push_back(2);
    shape.push_back(3);
    Tensor tensor(shape, 1.0);

    if (tensor.size() != 6 || tensor.shape() != shape || tensor.get(0) != 1.0) {
        cerr << "FAIL: Tensor construction" << endl;
        return 1;
    }

    tensor.set(2, 4.0);
    if (tensor.get(2) != 4.0 || tensor.get(1) != 1.0) {
        cerr << "FAIL: Tensor indexing" << endl;
        return 1;
    }

    cout << "PASS: Tensor storage" << endl;
    return 0;
}
