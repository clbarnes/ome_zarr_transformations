use smallvec::ToSmallVec;

use crate::{ShortVec, Transformation, matrix::Matrix};

#[derive(Debug, Clone)]
pub struct Affine {
    /// For a transform from N to M dimensions,
    /// this has M rows and N columns
    unaugmented: Matrix,
    translation: ShortVec<f64>,
}

impl Affine {
    pub fn try_new(unaugmented: Matrix, translation: &[f64]) -> Result<Self, String> {
        // TODO: check for homogeneity
        if unaugmented.nrows() != translation.len() {
            return Err(
                "Affine: dimension mismatch between unaugmented matrix and translation vector"
                    .to_string(),
            );
        }
        Ok(Self {
            unaugmented,
            translation: translation.to_smallvec(),
        })
    }

    /// The linear part of the transformation:
    /// an `output_ndim` x `input_ndim` matrix.
    pub fn matrix(&self) -> &Matrix {
        &self.unaugmented
    }

    /// The translation part of the transformation, of length `output_ndim`.
    pub fn translation(&self) -> &[f64] {
        &self.translation
    }

    /// Create an Affine transform from an augmented matrix,
    /// i.e. which includes the translation as the last column
    /// and a bottom row of [0, 0, ..., 1].
    pub fn try_from_augmented(augmented: &Matrix) -> Result<Self, String> {
        let nrows = augmented.nrows() - 1;
        let ncols = augmented.ncols() - 1;

        let mut unaugmented_data = Vec::with_capacity(nrows * ncols);
        let mut translation = ShortVec::with_capacity(nrows);

        for r in 0..nrows {
            for c in 0..ncols {
                unaugmented_data.push(augmented[(r, c)]);
            }
            translation.push(augmented[(r, ncols)]);
        }

        let unaugmented = Matrix::try_new(unaugmented_data, ncols)?;

        Ok(Self {
            unaugmented,
            translation,
        })
    }

    /// Create an Affine transform from a matrix which includes the translation as the last column,
    /// but does not have the augmented matrix's bottom row of [0, 0, ..., 1].
    pub fn try_from_translated(augmented: &Matrix) -> Result<Self, String> {
        let nrows = augmented.nrows();
        let ncols = augmented.ncols() - 1;

        let mut unaugmented_data = Vec::with_capacity(nrows * ncols);
        let mut translation = ShortVec::with_capacity(nrows);

        for r in 0..nrows {
            for c in 0..ncols {
                unaugmented_data.push(augmented[(r, c)]);
            }
            translation.push(augmented[(r, ncols)]);
        }

        let unaugmented = Matrix::try_new(unaugmented_data, ncols)?;

        Ok(Self {
            unaugmented,
            translation,
        })
    }

    /// Chain two affines into a single affine which applies `self` first, then `next`.
    ///
    /// For `self` = `(A1, t1)` and `next` = `(A2, t2)`,
    /// the result is `(A2 * A1, A2 * t1 + t2)`.
    ///
    /// Fails if `next`'s input dimensionality does not match `self`'s output dimensionality.
    pub fn try_chain(&self, next: &Affine) -> Result<Self, String> {
        if next.input_ndim() != self.output_ndim() {
            return Err(format!(
                "Affine: cannot chain {}D output into {}D input",
                self.output_ndim(),
                next.input_ndim()
            ));
        }
        let unaugmented = next.unaugmented.try_matmul_matrix(&self.unaugmented)?;
        let mut translation: ShortVec<f64> = smallvec::smallvec![f64::NAN; next.output_ndim()];
        next.transform_into(&self.translation, &mut translation);
        Ok(Self {
            unaugmented,
            translation,
        })
    }
}

impl Transformation for Affine {
    fn to_affine(&self) -> Option<Affine> {
        Some(self.clone())
    }
    fn transform_into(&self, pt: &[f64], buf: &mut [f64]) {
        self.unaugmented.matmul_into(pt, buf);
        for (o, t) in buf.iter_mut().zip(self.translation.iter()) {
            *o += t;
        }
    }

    fn input_ndim(&self) -> usize {
        self.unaugmented.ncols()
    }

    fn output_ndim(&self) -> usize {
        self.unaugmented.nrows()
    }

    /// For `y = Ax + t`, returns `x = L(y - t)` where `L` is a left inverse of `A`.
    ///
    /// - Square, full-rank `A`: the exact inverse.
    /// - Full column rank (more outputs than inputs, e.g. embedding 2D into 3D):
    ///   the pseudoinverse. `inverse(forward(x)) == x` holds,
    ///   and points off the embedded subspace are projected onto it (least squares).
    /// - Otherwise (projections to fewer dimensions, or rank-deficient `A`):
    ///   `None`, as information is lost and cannot be recovered.
    fn invert(&self) -> Option<std::sync::Arc<dyn Transformation>> {
        let inv = self.unaugmented.left_inverse()?;
        // x = L y - L t
        let mut translation: ShortVec<f64> = smallvec::smallvec![f64::NAN; inv.nrows()];
        inv.matmul_into(&self.translation, &mut translation);
        for t in translation.iter_mut() {
            *t = -*t;
        }
        Some(std::sync::Arc::new(Self {
            unaugmented: inv,
            translation,
        }))
    }

    fn is_identity(&self) -> bool {
        if self.translation.iter().any(|t| *t != 0.0) {
            return false;
        }
        self.unaugmented.is_identity()
    }

    fn column_transform_into(&self, columns: &[&[f64]], bufs: &mut [&mut [f64]]) {
        self.unaugmented.matmul_transposed_into(columns, bufs);
        for (col, t) in bufs.iter_mut().zip(self.translation.iter()) {
            for c in col.iter_mut() {
                *c += t;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Affine;
    use crate::{
        Matrix, Transformation,
        tests::{
            COORDS_3D_1000, check_inverse_transform_bulk, check_inverse_transform_col,
            check_inverse_transform_coord, check_to_affine, check_transform_bulk,
            check_transform_col,
        },
    };
    use approx::assert_relative_eq;

    fn make_transform() -> Affine {
        // todo: better test case
        #[rustfmt::skip]
        let arr = vec![
            1.0, 0.0, 0.0, 20.0,
            0.0, 1.0, 0.0, -3.0,
            0.0, 0.0, 1.0, 2.5,
        ];
        Affine::try_from_translated(&Matrix::try_new(arr, 4).unwrap()).unwrap()
    }

    #[test_log::test]
    fn test_bulk() {
        check_transform_bulk(make_transform());
    }

    #[test_log::test]
    fn test_columns() {
        check_transform_col(make_transform());
    }

    #[test_log::test]
    fn test_inverse() {
        check_inverse_transform_coord(make_transform());
    }

    #[test_log::test]
    fn test_inverse_bulk() {
        check_inverse_transform_bulk(make_transform());
    }

    #[test_log::test]
    fn test_inverse_columns() {
        check_inverse_transform_col(make_transform());
    }

    #[test]
    fn test_chain_matches_sequential() {
        // 3D -> 2D
        #[rustfmt::skip]
        let first = Affine::try_from_translated(&Matrix::try_new(vec![
            1.0, 2.0, 0.5, 10.0,
            -1.0, 0.0, 3.0, -4.0,
        ], 4).unwrap()).unwrap();
        // 2D -> 4D
        #[rustfmt::skip]
        let second = Affine::try_from_translated(&Matrix::try_new(vec![
            2.0, 0.0, 1.0,
            0.0, 3.0, -2.0,
            1.0, 1.0, 0.0,
            -0.5, 4.0, 7.0,
        ], 3).unwrap()).unwrap();

        let chained = first.try_chain(&second).unwrap();
        assert_eq!(chained.input_ndim(), 3);
        assert_eq!(chained.output_ndim(), 4);

        let mut mid = vec![f64::NAN; 2];
        let mut expected = vec![f64::NAN; 4];
        let mut got = vec![f64::NAN; 4];
        for pt in COORDS_3D_1000.iter() {
            first.transform_into(pt, &mut mid);
            second.transform_into(&mid, &mut expected);
            chained.transform_into(pt, &mut got);
            assert_relative_eq!(got.as_slice(), expected.as_slice(), max_relative = 1e-12);
        }
    }

    #[test]
    fn test_chain_dimension_mismatch() {
        let t = make_transform(); // 3D -> 3D
        let two_d = Affine::try_new(Matrix::new_identity(2), &[0.0, 0.0]).unwrap();
        assert!(t.try_chain(&two_d).is_err());
    }

    /// Non-trivial square, invertible affine.
    fn make_general() -> Affine {
        #[rustfmt::skip]
        let arr = vec![
            2.0, 0.5, -1.0, 20.0,
            0.0, 3.0, 0.25, -3.0,
            1.0, -1.0, 4.0, 2.5,
        ];
        Affine::try_from_translated(&Matrix::try_new(arr, 4).unwrap()).unwrap()
    }

    #[test_log::test]
    fn test_inverse_general() {
        check_inverse_transform_coord(make_general());
    }

    #[test_log::test]
    fn test_inverse_general_bulk() {
        check_inverse_transform_bulk(make_general());
    }

    #[test_log::test]
    fn test_inverse_general_columns() {
        check_inverse_transform_col(make_general());
    }

    #[test]
    fn test_inverse_full_column_rank() {
        // 3D -> 4D embedding
        #[rustfmt::skip]
        let t = Affine::try_from_translated(&Matrix::try_new(vec![
            1.0, 0.0, 2.0, 5.0,
            0.0, 1.0, 0.0, -1.0,
            3.0, 1.0, 1.0, 0.5,
            0.0, 2.0, -1.0, 7.0,
        ], 4).unwrap()).unwrap();
        let inv = t.invert().unwrap();
        assert_eq!((inv.input_ndim(), inv.output_ndim()), (4, 3));

        let mut mid = vec![f64::NAN; 4];
        let mut back = vec![f64::NAN; 3];
        for pt in COORDS_3D_1000.iter() {
            t.transform_into(pt, &mut mid);
            inv.transform_into(&mid, &mut back);
            assert_relative_eq!(pt.as_slice(), back.as_slice(), max_relative = 1e-9);
        }
    }

    #[test]
    fn test_inverse_none() {
        // 3D -> 2D projection
        let proj = Affine::try_from_translated(
            &Matrix::try_new(vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0], 4).unwrap(),
        )
        .unwrap();
        assert!(proj.invert().is_none());
        // square but singular
        let singular = Affine::try_new(
            Matrix::try_new(vec![1.0, 2.0, 2.0, 4.0], 2).unwrap(),
            &[1.0, 1.0],
        )
        .unwrap();
        assert!(singular.invert().is_none());
    }

    #[test_log::test]
    fn test_to_affine() {
        check_to_affine(make_transform());
    }
}
