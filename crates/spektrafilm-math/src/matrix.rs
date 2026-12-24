//! Products of 3x3 matrices in f64.
//!
//! Each sum goes from left to right. The renders depend on this order, so do
//! not change it.

/// Multiply two 3x3 matrices: `left · right`.
#[inline]
pub fn matrix_product(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    left.map(|row| {
        [0, 1, 2].map(|c| row[0] * right[0][c] + row[1] * right[1][c] + row[2] * right[2][c])
    })
}

/// Multiply a 3x3 matrix by a column vector: `matrix · vector`.
#[inline]
pub fn matrix_vector_product(matrix: &[[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    matrix.map(|row| row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEFT: [[f64; 3]; 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
    const RIGHT: [[f64; 3]; 3] = [[2.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 3.0]];

    #[test]
    fn matrix_product_multiplies_rows_by_columns() {
        let expected = [[5.0, 2.0, 10.0], [14.0, 5.0, 22.0], [24.0, 8.0, 37.0]];
        assert_eq!(matrix_product(&LEFT, &RIGHT), expected);
    }

    #[test]
    fn matrix_vector_product_uses_a_column_vector() {
        assert_eq!(
            matrix_vector_product(&LEFT, [1.0, 0.0, 2.0]),
            [7.0, 16.0, 27.0]
        );
    }
}
