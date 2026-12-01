use std::ops::{Index, IndexMut, Mul};

use crate::ShortVec;

#[derive(Debug, Clone)]
pub struct Matrix {
    /// Row-major / C-ordered matrix data.
    data: Vec<f64>,
    nrows: usize,
    ncols: usize,
}

impl AsRef<Matrix> for Matrix {
    fn as_ref(&self) -> &Matrix {
        self
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        &self.data[index.0 * self.ncols + index.1]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        &mut self.data[index.0 * self.ncols + index.1]
    }
}

/// Matrix-matrix product.
///
/// # Panics
///
/// If the left operand's column count does not match the right operand's row count.
/// Use [Matrix::try_matmul_matrix] for a fallible version.
impl Mul<&Matrix> for &Matrix {
    type Output = Matrix;

    fn mul(self, rhs: &Matrix) -> Self::Output {
        self.try_matmul_matrix(rhs).unwrap()
    }
}

/// Matrix-matrix product; see the impl for `&Matrix`.
impl Mul<Matrix> for Matrix {
    type Output = Matrix;

    fn mul(self, rhs: Matrix) -> Self::Output {
        &self * &rhs
    }
}

impl Matrix {
    pub fn builder(row_vecs: bool) -> MatrixBuilder {
        MatrixBuilder::new(row_vecs)
    }

    /// A matrix of the given shape filled with zeros.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            data: vec![0.0; nrows * ncols],
            nrows,
            ncols,
        }
    }

    pub fn new_identity(ndim: usize) -> Self {
        let data = vec![0.0; ndim * ndim];
        let mut mat = Self {
            data,
            nrows: ndim,
            ncols: ndim,
        };
        for idx in 0..ndim {
            mat[(idx, idx)] = 1.0;
        }
        mat
    }

    /// Row-major/ C order data
    pub fn try_new(data: Vec<f64>, ncols: usize) -> Result<Self, String> {
        // TODO: check homogeneity
        if !data.len().is_multiple_of(ncols) {
            return Err(format!(
                "Matrix data length {} is not divisible by ncols {}",
                data.len(),
                ncols
            ));
        }
        let nrows = data.len() / ncols;
        Ok(Self { data, nrows, ncols })
    }

    pub fn try_new_colmaj(mut data: Vec<f64>, nrows: usize) -> Result<Self, String> {
        // TODO: check homogeneity
        if !data.len().is_multiple_of(nrows) {
            return Err(format!(
                "Matrix data length {} is not divisible by nrows {}",
                data.len(),
                nrows
            ));
        }
        let ncols = data.len() / nrows;
        for f_idx in 0..data.len() {
            let r = f_idx % nrows;
            let c = f_idx / nrows;
            let new_idx = r * ncols + c;
            if new_idx > f_idx {
                data.swap(f_idx, new_idx);
            }
        }
        Ok(Self { data, nrows, ncols })
    }

    pub fn transpose(&self) -> Matrix {
        let mut data = vec![0.0; self.data.len()];
        for (r_idx, row) in self.rows().enumerate() {
            for (c_idx, val) in row.iter().enumerate() {
                data[c_idx * self.nrows + r_idx] = *val;
            }
        }
        Matrix {
            data,
            nrows: self.ncols,
            ncols: self.nrows,
        }
    }

    pub fn matmul(&self, coord: &[f64]) -> ShortVec<f64> {
        let mut result = smallvec::smallvec![f64::NAN; self.nrows];
        self.matmul_into(coord, &mut result);
        result
    }

    pub fn matmul_into(&self, coord: &[f64], buf: &mut [f64]) {
        buf.fill(0.0);
        for (idx, d) in self.data.iter().enumerate() {
            let r = idx / self.ncols;
            let c = idx % self.ncols;
            buf[r] += d * coord[c];
        }
    }

    /// Matrix-matrix product `self * other`.
    ///
    /// Fails if `self.ncols() != other.nrows()`.
    pub fn try_matmul_matrix(&self, other: &Matrix) -> Result<Matrix, String> {
        if self.ncols != other.nrows {
            return Err(format!(
                "Matrix: cannot multiply {}x{} by {}x{}",
                self.nrows, self.ncols, other.nrows, other.ncols
            ));
        }
        let mut data = vec![0.0; self.nrows * other.ncols];
        // i-k-j loop order: the inner loop walks contiguous rows of both
        // `other` and the output, which is cache-friendly for row-major data.
        for (self_row, out_row) in self.rows().zip(data.chunks_exact_mut(other.ncols)) {
            for (a, other_row) in self_row.iter().zip(other.rows()) {
                for (o, b) in out_row.iter_mut().zip(other_row.iter()) {
                    *o += a * b;
                }
            }
        }
        Ok(Matrix {
            data,
            nrows: self.nrows,
            ncols: other.ncols,
        })
    }

    /// N.B. Coordinate "columns" are the _rows_ of the input and output matrices.
    pub fn matmul_transposed_into(&self, coord_cols: &[&[f64]], buf: &mut [&mut [f64]]) {
        for (buf_col, mat_row) in buf.iter_mut().zip(self.data.chunks(self.ncols)) {
            buf_col.fill(0.0);
            for (mat_val, coord_col) in mat_row.iter().zip(coord_cols.iter()) {
                // our hottest loop is iterating over long arrays in lock step
                for (c, b) in coord_col.iter().zip(buf_col.iter_mut()) {
                    *b += c * mat_val;
                }
            }
        }
    }

    pub fn get(&self, row: usize, col: usize) -> Option<&f64> {
        self.data.get(row * self.ncols + col)
    }

    fn rows(&self) -> impl Iterator<Item = &[f64]> {
        self.data.chunks(self.ncols)
    }

    /// Whether this matrix is an identity matrix,
    /// i.e. a square matrix with 1s on the main diagonal and 0s elsewhere.
    pub fn is_identity(&self) -> bool {
        if self.ncols != self.nrows {
            return false;
        }
        for (row_idx, row) in self.rows().enumerate() {
            for (col_idx, val) in row.iter().enumerate() {
                if row_idx == col_idx {
                    if *val != 1.0 {
                        return false;
                    }
                } else if *val != 0.0 {
                    return false;
                }
            }
        }
        true
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Also means that the columns are orthonormal.
    pub(crate) fn has_orthonormal_rows(&self) -> bool {
        let mut rows: Vec<&[f64]> = Vec::with_capacity(self.nrows());
        for this_row in self.rows() {
            if magnitude(this_row) - 1.0 > 1e-10 {
                return false;
            }

            for prev_row in rows.iter() {
                let dp = dot(this_row, prev_row);
                if dp.abs() > 1e-10 {
                    return false;
                }
            }

            rows.push(this_row)
        }
        true
    }

    /// Exact inverse of a square, non-singular matrix.
    ///
    /// Uses Gauss-Jordan elimination with partial pivoting.
    /// Returns `None` if the matrix is not square,
    /// or if it is singular (or numerically close to it).
    pub fn inverse(&self) -> Option<Matrix> {
        if self.nrows != self.ncols {
            return None;
        }
        let n = self.nrows;
        let mut a = self.data.clone();
        let mut inv = Matrix::new_identity(n).data;

        // pivots smaller than this, relative to the largest entry, count as zero
        let scale = self.data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let tol = scale * (n as f64) * f64::EPSILON;

        for col in 0..n {
            let pivot_row = (col..n)
                .max_by(|&r1, &r2| a[r1 * n + col].abs().total_cmp(&a[r2 * n + col].abs()))?;
            let pivot = a[pivot_row * n + col];
            if pivot.abs() <= tol {
                return None;
            }
            if pivot_row != col {
                for c in 0..n {
                    a.swap(col * n + c, pivot_row * n + c);
                    inv.swap(col * n + c, pivot_row * n + c);
                }
            }
            for c in 0..n {
                a[col * n + c] /= pivot;
                inv[col * n + c] /= pivot;
            }
            for r in 0..n {
                if r == col {
                    continue;
                }
                let factor = a[r * n + col];
                if factor == 0.0 {
                    continue;
                }
                for c in 0..n {
                    a[r * n + c] -= factor * a[col * n + c];
                    inv[r * n + c] -= factor * inv[col * n + c];
                }
            }
        }
        Some(Matrix {
            data: inv,
            nrows: n,
            ncols: n,
        })
    }

    /// Left inverse `L` such that `L * self = I`.
    ///
    /// - For a square matrix, this is the exact [Matrix::inverse].
    /// - For a tall matrix (more rows than columns) with full column rank,
    ///   this is the Moore-Penrose pseudoinverse `(AᵀA)⁻¹Aᵀ`.
    ///
    /// Returns `None` for wide matrices (no left inverse exists)
    /// and for rank-deficient ones.
    pub fn left_inverse(&self) -> Option<Matrix> {
        if self.nrows == self.ncols {
            return self.inverse();
        }
        if self.nrows < self.ncols {
            return None;
        }
        let at = self.transpose();
        // AᵀA is invertible iff A has full column rank
        let ata_inv = at.try_matmul_matrix(self).ok()?.inverse()?;
        ata_inv.try_matmul_matrix(&at).ok()
    }

    pub fn determinant(&self) -> Result<f64, String> {
        if self.nrows() != self.ncols() {
            return Err("MatrixGet: determinant only defined for square matrices".to_string());
        }
        let n = self.nrows();
        if n == 0 {
            return Ok(1.0);
        }

        // Gaussian elimination with partial pivoting: O(n^3).
        // The determinant is the product of the pivots,
        // negated once for every row swap.
        let mut a = self.data.clone();
        let mut det = 1.0;
        for col in 0..n {
            // pick the row with the largest magnitude in this column, for stability
            let pivot_row = (col..n)
                .max_by(|&r1, &r2| a[r1 * n + col].abs().total_cmp(&a[r2 * n + col].abs()))
                .unwrap();
            let pivot = a[pivot_row * n + col];
            if pivot == 0.0 {
                return Ok(0.0);
            }
            if pivot_row != col {
                for c in 0..n {
                    a.swap(col * n + c, pivot_row * n + c);
                }
                det = -det;
            }
            det *= pivot;

            for r in (col + 1)..n {
                let factor = a[r * n + col] / pivot;
                if factor == 0.0 {
                    continue;
                }
                for c in col..n {
                    a[r * n + c] -= factor * a[col * n + c];
                }
            }
        }
        Ok(det)
    }
}

/// Panics if vectors have different lengths.
fn dot(v1: &[f64], v2: &[f64]) -> f64 {
    if v1.len() != v2.len() {
        panic!("dot: vector length mismatch: {} vs {}", v1.len(), v2.len());
    }
    v1.iter().zip(v2.iter()).map(|(a, b)| a * b).sum()
}

fn magnitude(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[derive(Debug, Clone)]
pub struct MatrixBuilder {
    row_vecs: bool,
    dim_len: Option<usize>,
    data: Vec<f64>,
}

impl MatrixBuilder {
    fn new(row_vecs: bool) -> Self {
        Self {
            row_vecs,
            dim_len: None,
            data: Default::default(),
        }
    }

    pub fn add_vec(&mut self, vec: &[f64]) -> Result<&mut Self, String> {
        if let Some(len) = self.dim_len {
            if len != vec.len() {
                return Err(format!(
                    "MatrixBuilder: inconsistent vector length {}, expected {}",
                    vec.len(),
                    len
                ));
            }
        } else {
            self.dim_len = Some(vec.len());
        }
        self.data.extend_from_slice(vec);
        Ok(self)
    }

    pub fn build(self) -> Matrix {
        let dim_len = self.dim_len.unwrap_or(0);
        if self.row_vecs {
            Matrix::try_new(self.data, dim_len).expect("MatrixBuilder: inconsistent state")
        } else {
            Matrix::try_new_colmaj(self.data, dim_len).expect("MatrixBuilder: inconsistent state")
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tests::{as_muts, as_refs, vec_of_vec};

    use super::*;
    use approx::{assert_relative_eq, assert_ulps_eq};
    use faer::rand::SeedableRng;
    use faer::stats::prelude::{Rng, SmallRng};

    fn new_rng() -> SmallRng {
        SmallRng::seed_from_u64(1991)
    }

    #[test_log::test]
    fn test_inverse_random() {
        let mut rng = new_rng();
        for ndim in 1..=6 {
            let data: Vec<f64> = (0..ndim * ndim)
                .map(|_| rng.random::<f64>() * 10.0)
                .collect();
            let a = Matrix::try_new(data, ndim).unwrap();
            let inv = a.inverse().unwrap();
            let product = &inv * &a;
            let identity = Matrix::new_identity(ndim);
            assert_ulps_eq!(
                product.data.as_slice(),
                identity.data.as_slice(),
                epsilon = 1e-10
            );
        }
    }

    #[test]
    fn test_inverse_singular() {
        // second row is twice the first
        let a = Matrix::try_new(vec![1.0, 2.0, 2.0, 4.0], 2).unwrap();
        assert!(a.inverse().is_none());
        assert!(a.left_inverse().is_none());
    }

    #[test]
    fn test_inverse_non_square() {
        let a = Matrix::try_new(vec![1.0; 6], 3).unwrap();
        assert!(a.inverse().is_none());
    }

    #[test]
    fn test_left_inverse_tall() {
        // 3x2 with full column rank
        let a = Matrix::try_new(vec![1.0, 2.0, 0.0, 1.0, 3.0, -1.0], 2).unwrap();
        let l = a.left_inverse().unwrap();
        assert_eq!((l.nrows(), l.ncols()), (2, 3));
        let product = &l * &a;
        let identity = Matrix::new_identity(2);
        assert_ulps_eq!(
            product.data.as_slice(),
            identity.data.as_slice(),
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_left_inverse_wide_or_rank_deficient() {
        // 2x3: no left inverse exists
        let wide = Matrix::try_new(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 3).unwrap();
        assert!(wide.left_inverse().is_none());
        // 3x2 with identical columns: rank 1
        let deficient = Matrix::try_new(vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0], 2).unwrap();
        assert!(deficient.left_inverse().is_none());
    }

    #[test_log::test]
    fn test_determinant() {
        let mut rng = new_rng();
        for idx in 0..100 {
            let ndim = idx / 10 + 1;
            let mut data = vec![];
            for _ in 0..(ndim * ndim) {
                data.push(rng.random::<f64>() * 10.0);
            }
            let my_mat = Matrix::try_new(data, ndim).unwrap();
            let my_det = my_mat.determinant().unwrap();

            let faer_mat = faer::Mat::from_fn(my_mat.nrows(), my_mat.ncols(), |row, col| {
                my_mat[(row, col)]
            });
            let faer_det = faer_mat.determinant();
            log::debug!("iteration={idx}, ndim={ndim}, my_det={my_det}, faer_det={faer_det}");
            assert_relative_eq!(my_det, faer_det, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_transpose_non_square() {
        // 2x3 -> 3x2
        let a = Matrix::try_new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3).unwrap();
        let t = a.transpose();
        assert_eq!((t.nrows(), t.ncols()), (3, 2));
        let expected = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        assert_ulps_eq!(t.data.as_slice(), expected.as_slice());
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                assert_eq!(a[(r, c)], t[(c, r)]);
            }
        }
    }

    #[test]
    fn test_matmul_matrix_known() {
        // 2x3 * 3x2 -> 2x2
        let a = Matrix::try_new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3).unwrap();
        let b = Matrix::try_new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 2).unwrap();
        let c = &a * &b;
        assert_eq!((c.nrows(), c.ncols()), (2, 2));
        let expected = [58.0, 64.0, 139.0, 154.0];
        assert_ulps_eq!(c.data.as_slice(), expected.as_slice());
    }

    #[test]
    fn test_matmul_matrix_identity() {
        let a = Matrix::try_new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3).unwrap();
        let left = &Matrix::new_identity(2) * &a;
        let right = &a * &Matrix::new_identity(3);
        assert_ulps_eq!(left.data.as_slice(), a.data.as_slice());
        assert_ulps_eq!(right.data.as_slice(), a.data.as_slice());
    }

    #[test]
    fn test_matmul_matrix_mismatch() {
        let a = Matrix::try_new(vec![1.0; 6], 3).unwrap();
        assert!(a.try_matmul_matrix(&a).is_err());
    }

    #[test]
    fn test_matmul_matrix_vs_faer() {
        let mut rng = new_rng();
        for (m, k, n) in [(1, 1, 1), (3, 4, 2), (4, 4, 4), (5, 2, 7)] {
            let a_data: Vec<f64> = (0..m * k).map(|_| rng.random::<f64>() * 10.0).collect();
            let b_data: Vec<f64> = (0..k * n).map(|_| rng.random::<f64>() * 10.0).collect();
            let a = Matrix::try_new(a_data, k).unwrap();
            let b = Matrix::try_new(b_data, n).unwrap();
            let c = a.try_matmul_matrix(&b).unwrap();

            let fa = faer::Mat::from_fn(m, k, |r, col| a[(r, col)]);
            let fb = faer::Mat::from_fn(k, n, |r, col| b[(r, col)]);
            let fc = &fa * &fb;
            for r in 0..m {
                for col in 0..n {
                    assert_relative_eq!(c[(r, col)], fc[(r, col)], max_relative = 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_matmul_into() {
        #[rustfmt::skip]
        let data = vec![
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0
        ];
        let mat = Matrix::try_new(data, 3).unwrap();
        let mut out = vec![f64::NAN; 3];
        mat.matmul_into(&[10.0, 100.0, 1000.0], &mut out);
        let expected: [f64; 3] = [3210.0, 6540.0, 9870.0];
        assert_ulps_eq!(out.as_slice(), expected.as_slice());
    }

    #[test_log::test]
    fn test_matmul_columns_into() {
        #[rustfmt::skip]
        let data = vec![
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0
        ];
        let mat = Matrix::try_new(data, 3).unwrap();

        let col_len = 5;
        let mut out = vec_of_vec(3, col_len, f64::NAN);
        let mut out_muts = as_muts(&mut out);

        let columns = vec![
            vec![10.0; col_len],
            vec![100.0; col_len],
            vec![1000.0; col_len],
        ];
        let col_refs = as_refs(&columns);

        mat.matmul_transposed_into(&col_refs, &mut out_muts);

        let expected: [f64; 3] = [3210.0, 6540.0, 9870.0];
        for idx in 0..col_len {
            let got: Vec<_> = out.iter().map(|c| c[idx]).collect();
            assert_ulps_eq!(got.as_slice(), expected.as_slice());
        }
    }
}
