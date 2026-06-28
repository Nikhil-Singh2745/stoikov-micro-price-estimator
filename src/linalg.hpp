#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

struct Matrix {
    int rows, cols;
    std::vector<double> data;

    Matrix(int r, int c, double val = 0.0)
        : rows(r), cols(c), data(r * c, val) {}

    double& operator()(int i, int j)       { return data[i * cols + j]; }
    double  operator()(int i, int j) const { return data[i * cols + j]; }

    static Matrix eye(int n) {
        Matrix m(n, n, 0.0);
        for (int i = 0; i < n; ++i) m(i, i) = 1.0;
        return m;
    }
};

inline Matrix operator-(const Matrix& A, const Matrix& B) {
    Matrix C(A.rows, A.cols);
    for (int k = 0; k < (int)A.data.size(); ++k) C.data[k] = A.data[k] - B.data[k];
    return C;
}

inline Matrix matmul(const Matrix& A, const Matrix& B) {
    Matrix C(A.rows, B.cols, 0.0);
    for (int i = 0; i < A.rows; ++i)
        for (int k = 0; k < A.cols; ++k) {
            if (A(i, k) == 0.0) continue;
            for (int j = 0; j < B.cols; ++j)
                C(i, j) += A(i, k) * B(k, j);
        }
    return C;
}

inline std::vector<double> matvec(const Matrix& A, const std::vector<double>& v) {
    std::vector<double> w(A.rows, 0.0);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j)
            w[i] += A(i, j) * v[j];
    return w;
}

// Solve Ax = b via Gaussian elimination with partial pivoting.
inline std::vector<double> solve(Matrix A, std::vector<double> b) {
    int n = A.rows;
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        for (int row = col + 1; row < n; ++row)
            if (std::abs(A(row, col)) > std::abs(A(pivot, col)))
                pivot = row;
        std::swap(b[col], b[pivot]);
        for (int j = 0; j < n; ++j) std::swap(A(col, j), A(pivot, j));

        if (std::abs(A(col, col)) < 1e-14)
            throw std::runtime_error("singular matrix in solve()");

        double inv = 1.0 / A(col, col);
        for (int row = col + 1; row < n; ++row) {
            double f = A(row, col) * inv;
            b[row] -= f * b[col];
            for (int j = col; j < n; ++j)
                A(row, j) -= f * A(col, j);
        }
    }
    std::vector<double> x(n);
    for (int i = n - 1; i >= 0; --i) {
        x[i] = b[i];
        for (int j = i + 1; j < n; ++j) x[i] -= A(i, j) * x[j];
        x[i] /= A(i, i);
    }
    return x;
}

// Solve AX = B column-by-column; A is copied per column (20x20, negligible cost).
inline Matrix solve_mat(const Matrix& A, const Matrix& B) {
    Matrix X(B.rows, B.cols, 0.0);
    for (int j = 0; j < B.cols; ++j) {
        std::vector<double> col(B.rows);
        for (int i = 0; i < B.rows; ++i) col[i] = B(i, j);
        auto x = solve(A, col);
        for (int i = 0; i < B.rows; ++i) X(i, j) = x[i];
    }
    return X;
}
