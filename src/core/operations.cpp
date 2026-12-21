#include "nn/core/operations.hpp"
#include <cassert>
namespace nn {
using namespace std;

// TODO: implement the declared methods after agreeing on the design.
// Add a matching unit test before requesting review.
Tensor matmul(const Tensor& lhs, const Tensor& rhs) {
    const vector<size_t>& lhs_shape = lhs.shape();
    const vector<size_t>& rhs_shape = rhs.shape();
assert(lhs_shape.size() == 2);
    assert(rhs_shape.size() == 2);
    assert(lhs_shape[1] == rhs_shape[0]);    

    size_t rows = lhs_shape[0];
    size_t colmn = rhs_shape[1];
    
    
    Tensor final({rows, colmn}, 0.0);
    
    for (size_t i=0 ; i<rows ;i++){                                              // the general coeff for C=A*B is c_ij = sum(a_ik * b_kj)
        for (size_t j=0 ; j<colmn; j++){  
            double sum = 0.0;
            for (size_t k = 0; k < lhs_shape[1]; k++) {                             
                double a = lhs.get(i * lhs_shape[1] + k);                        //formula of the flat  index for a matrix (M,N) is i*N + j 
                double b = rhs.get(k * colmn + j);
                
                sum += a * b;
            }
            final.set(i * colmn + j, sum);
        }
    }

return final;
}
// This func has an o(mkn^3) time complexity ,  we can still optimize it by changing the order of indexes to have a better usage of the cpu power but it would imply to modify the privacy of values


Tensor transpose(const Tensor& input) {
    const vector<size_t>& input_shape = input.shape();
   assert(input_shape.size() == 2);

    size_t rows = input_shape[0];
    size_t colmn = input_shape[1];

    Tensor result({colmn, rows}, 0.0);

    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < colmn; j++) {
            double value = input.get(i * colmn + j);
            result.set(j * rows + i, value);
        }
    }

    return result; }



    Tensor add_row_vector(const Tensor& matrix, const Tensor& row) {
    const vector<size_t>& matrix_shape = matrix.shape();

    assert(matrix_shape.size() == 2);

    size_t rows = matrix_shape[0];
    size_t colmn = matrix_shape[1];

    assert(row.shape().size() == 2);
    assert(row.shape()[0] == 1);
    assert(row.shape()[1] == colmn);

    Tensor result({rows, colmn}, 0.0);

    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < colmn; j++) {
            size_t index = i * colmn + j;
            double value = matrix.get(index) + row.get(j);
            result.set(index, value);
        }
    }

    return result;
}

Tensor sum_rows(const Tensor& matrix) {
    const vector<size_t>& matrix_shape = matrix.shape();

    assert(matrix_shape.size() == 2);

    size_t rows = matrix_shape[0];
    size_t colmn = matrix_shape[1];

    Tensor result({1, colmn}, 0.0);

    for (size_t j = 0; j < colmn; j++) {
        double sum = 0.0;
        for (size_t i = 0; i < rows; i++) {
            sum += matrix.get(i * colmn + j);
        }
        result.set(j, sum);
    }

    return result;
}
Tensor operator+(const Tensor& lhs, const Tensor& rhs) {
    assert(lhs.shape() == rhs.shape());

    Tensor result(lhs.shape(), 0.0);
    for (size_t i = 0; i < lhs.size(); i++) {
        result.set(i, lhs.get(i) + rhs.get(i));
    }
    return result;
}

Tensor operator-(const Tensor& lhs, const Tensor& rhs) {
    assert(lhs.shape() == rhs.shape());

    Tensor result(lhs.shape(), 0.0);
    for (size_t i = 0; i < lhs.size(); i++) {
        result.set(i, lhs.get(i) - rhs.get(i));
    }
    return result;
}
Tensor operator*(const Tensor& tensor, double scalar) {
    Tensor result(tensor.shape(), 0.0);

    for (size_t i = 0; i < tensor.size(); i++) {
        result.set(i, tensor.get(i) * scalar);
    }

    return result;
}

Tensor operator*(double scalar, const Tensor& tensor) {
    return tensor * scalar;
}

Tensor hadamard(const Tensor& lhs, const Tensor& rhs) {
    assert(lhs.shape() == rhs.shape());

    Tensor result(lhs.shape(), 0.0);

    for (size_t i = 0; i < lhs.size(); i++) {
        result.set(i, lhs.get(i) * rhs.get(i));
    }

    return result;
}

// Test_operations needs to be created to finish this part

} // namespace nn
