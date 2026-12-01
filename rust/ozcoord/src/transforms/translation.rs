use std::sync::Arc;

use smallvec::ToSmallVec;

use crate::{Matrix, ShortVec, Transformation, transforms::Affine};

/// Translate each coordinate by adding a constant value.
#[derive(Debug, Clone)]
pub struct Translation {
    translation: ShortVec<f64>,
}

impl Translation {
    pub fn try_new(translate: &[f64]) -> Result<Self, String> {
        for t in translate.iter() {
            if t.is_nan() {
                return Err("Translation is NaN".into());
            }
            if t.is_infinite() {
                return Err("Translation is infinite".into());
            }
        }
        Ok(Self {
            translation: translate.to_smallvec(),
        })
    }
}

impl Transformation for Translation {
    fn transform_into(&self, pt: &[f64], buf: &mut [f64]) {
        for ((o, p), t) in buf.iter_mut().zip(pt.iter()).zip(self.translation.iter()) {
            *o = t + p;
        }
    }

    fn column_transform_into(&self, columns: &[&[f64]], bufs: &mut [&mut [f64]]) {
        for ((col_in, buf_in), t) in columns
            .iter()
            .zip(bufs.iter_mut())
            .zip(self.translation.iter())
        {
            for (c, b) in col_in.iter().zip(buf_in.iter_mut()) {
                *b = c + t;
            }
        }
    }

    fn invert(&self) -> Option<Arc<dyn Transformation>> {
        Some(Arc::new(Translation {
            translation: self.translation.iter().map(|t| -t).collect(),
        }))
    }

    fn input_ndim(&self) -> usize {
        self.translation.len()
    }

    fn output_ndim(&self) -> usize {
        self.translation.len()
    }

    fn is_identity(&self) -> bool {
        self.translation.iter().all(|t| *t == 0.0)
    }

    fn to_affine(&self) -> Option<Affine> {
        let n = self.translation.len();
        Some(Affine::try_new(Matrix::new_identity(n), &self.translation).expect("square matrix"))
    }
}

#[cfg(test)]
mod tests {
    use super::Translation;
    use crate::tests::{
        check_inverse_transform_bulk, check_inverse_transform_col, check_inverse_transform_coord,
        check_to_affine, check_transform_bulk, check_transform_col,
    };

    fn make_transform() -> Translation {
        Translation::try_new(&[1.0, 0.5, 2.0]).unwrap()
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

    #[test_log::test]
    fn test_to_affine() {
        check_to_affine(make_transform());
    }
}
