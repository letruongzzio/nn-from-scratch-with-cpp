#ifndef NN_CORE_OPERATIONS_HPP
#define NN_CORE_OPERATIONS_HPP

#include "nn/core/tensor.hpp"

namespace nn {
using namespace std;

/**
 * @brief Multiplies two matrices.
 * @param lhs Left matrix [M,K].
 * @param rhs Right matrix [K,N].
 * @return Matrix [M,N].
 */
Tensor matmul(const Tensor& lhs, const Tensor& rhs);

/**
 * @brief Transposes a matrix.
 * @param input Matrix [M,N].
 * @return Matrix [N,M].
 */
Tensor transpose(const Tensor& input);

/**
 * @brief Adds the same row to each matrix row.
 * @param matrix Matrix [M,N].
 * @param row Row [1,N].
 * @return Matrix [M,N].
 */
Tensor add_row_vector(const Tensor& matrix, const Tensor& row);

/**
 * @brief Sums rows.
 * @param matrix Matrix [M,N].
 * @return Matrix [1,N].
 */
Tensor sum_rows(const Tensor& matrix);

Tensor operator+(const Tensor& lhs, const Tensor& rhs);
Tensor operator-(const Tensor& lhs, const Tensor& rhs);

Tensor operator*(const Tensor& tensor, double scalar);
Tensor operator*(double scalar, const Tensor& tensor);
Tensor hadamard(const Tensor& lhs, const Tensor& rhs);
} // namespace nn

#endif
