use std::collections::BTreeSet;

use crate::{Matrix, ShortVec, Transformation, transforms::Affine};

#[derive(Debug, Clone)]
pub struct ProjectAxis {
    input_ndim: usize,
    output_indices: ShortVec<Option<usize>>,
}

impl ProjectAxis {
    pub fn builder(input_ndim: usize) -> ProjectAxisBuilder {
        ProjectAxisBuilder::new(input_ndim)
    }

    // /// `dropped_inputs`` must be sorted in ascending order, and `created_outputs` must be sorted in descending order.
    // /// Both must have unique elements within range of `0..input_ndim` and `0..output_ndim` respectively.
    // pub fn new_unchecked(
    //     input_ndim: usize,
    //     dropped_inputs: ShortVec<usize>,
    //     created_outputs: ShortVec<usize>,
    // ) -> Self {
    //     Self {
    //         input_ndim,
    //         dropped_inputs,
    //         created_outputs,
    //     }
    // }
}

impl Transformation for ProjectAxis {
    fn transform_into(&self, pt: &[f64], buf: &mut [f64]) {
        for (o, &i) in buf.iter_mut().zip(self.output_indices.iter()) {
            if let Some(i) = i {
                *o = pt[i];
            } else {
                *o = 0.0;
            }
        }
    }

    fn column_transform_into(&self, columns: &[&[f64]], bufs: &mut [&mut [f64]]) {
        for (c, &i) in bufs.iter_mut().zip(self.output_indices.iter()) {
            if let Some(i) = i {
                c.copy_from_slice(columns[i]);
            } else {
                c.fill(0.0);
            }
        }
    }

    /// Succeeds if no input dimensions are dropped,
    /// i.e. the transformation only reorders inputs and/or creates new zero-valued outputs.
    ///
    /// The inverse drops the created outputs again.
    /// This is the same rule as [Affine](crate::transforms::Affine)'s invert,
    /// as such a ProjectAxis has a full-column-rank matrix:
    /// `inverse(forward(x)) == x` holds,
    /// and any values in the created dimensions are discarded (least squares).
    ///
    /// Returns `None` if any input is dropped,
    /// as those values cannot be recovered.
    fn invert(&self) -> Option<std::sync::Arc<dyn Transformation>> {
        let persisted = self.output_indices.iter().filter(|o| o.is_some()).count();
        if persisted != self.input_ndim {
            return None;
        }

        // new output `input_idx` is read from old output `out_idx`
        let mut inv_output_indices: ShortVec<Option<usize>> =
            smallvec::smallvec![None; self.input_ndim];
        for (out_idx, input_idx) in self.output_indices.iter().enumerate() {
            if let Some(input_idx) = input_idx {
                inv_output_indices[*input_idx] = Some(out_idx);
            }
        }

        Some(std::sync::Arc::new(Self {
            input_ndim: self.output_ndim(),
            output_indices: inv_output_indices,
        }))
    }

    fn is_identity(&self) -> bool {
        self.output_indices.len() == self.input_ndim
            && self
                .output_indices
                .iter()
                .enumerate()
                .all(|(i, &o)| o == Some(i))
    }

    fn input_ndim(&self) -> usize {
        self.input_ndim
    }

    fn output_ndim(&self) -> usize {
        self.output_indices.len()
    }

    fn to_affine(&self) -> Option<Affine> {
        // Persisted outputs pick out one input; created outputs are rows of zeros.
        let mut mat = Matrix::zeros(self.output_indices.len(), self.input_ndim);
        for (out_idx, in_idx) in self.output_indices.iter().enumerate() {
            if let Some(in_idx) = in_idx {
                mat[(out_idx, *in_idx)] = 1.0;
            }
        }
        Some(
            Affine::try_new(mat, &vec![0.0; self.output_indices.len()])
                .expect("translation length matches matrix rows"),
        )
    }
}

pub struct ProjectAxisBuilder {
    input_ndim: usize,
    dropped_inputs: BTreeSet<usize>,
    created_outputs: BTreeSet<usize>,
}

impl ProjectAxisBuilder {
    pub fn new(input_ndim: usize) -> Self {
        Self {
            input_ndim,
            dropped_inputs: Default::default(),
            created_outputs: Default::default(),
        }
    }

    pub fn drop_inputs(mut self, indices: impl IntoIterator<Item = usize>) -> Result<Self, String> {
        for idx in indices {
            if idx >= self.input_ndim {
                return Err(format!(
                    "Cannot drop input index {} for input_ndim {}",
                    idx, self.input_ndim
                ));
            }
            self.dropped_inputs.insert(idx);
        }
        Ok(self)
    }

    pub fn create_outputs(
        mut self,
        indices: impl IntoIterator<Item = usize>,
    ) -> Result<Self, String> {
        let persisted = self.input_ndim - self.dropped_inputs.len();
        for idx in indices {
            self.created_outputs.insert(idx);
        }
        if self
            .created_outputs
            .last()
            .is_some_and(|mx| *mx >= persisted + self.created_outputs.len())
        {
            return Err(format!(
                "Cannot create output index {} for persisted_ndim {}",
                self.created_outputs.last().unwrap(),
                persisted
            ));
        }
        Ok(self)
    }

    pub fn build(self) -> ProjectAxis {
        let mut inputs_iter = (0..self.input_ndim)
            .into_iter()
            .filter(|idx| !self.dropped_inputs.contains(idx));
        let len = self.input_ndim + self.created_outputs.len() - self.dropped_inputs.len();
        let output_indices = (0..len)
            .into_iter()
            .map(|idx| {
                if self.created_outputs.contains(&idx) {
                    // This output is created, so it doesn't correspond to an input
                    None
                } else {
                    // This output corresponds to the next input
                    let input_idx = inputs_iter.next().unwrap();
                    Some(input_idx)
                }
            })
            .collect();

        ProjectAxis {
            input_ndim: self.input_ndim,
            output_indices,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ProjectAxis;
    use crate::{
        Transformation,
        tests::{COORDS_3D_1000, check_to_affine},
    };

    #[test_log::test]
    fn test_to_affine_drop_and_create() {
        // 3D -> drop input 1 -> create output 0 -> 3D
        let t = ProjectAxis::builder(3)
            .drop_inputs([1])
            .unwrap()
            .create_outputs([0])
            .unwrap()
            .build();
        assert_eq!((t.input_ndim(), t.output_ndim()), (3, 3));
        check_to_affine(t);
    }

    #[test_log::test]
    fn test_to_affine_non_square() {
        // 3D -> 2D
        let t = ProjectAxis::builder(3).drop_inputs([0]).unwrap().build();
        assert_eq!((t.input_ndim(), t.output_ndim()), (3, 2));
        check_to_affine(t);
    }

    #[test]
    fn test_inverse_dropped_input_is_none() {
        let t = ProjectAxis::builder(3).drop_inputs([0]).unwrap().build();
        assert!(t.invert().is_none());
        let t = ProjectAxis::builder(3)
            .drop_inputs([1])
            .unwrap()
            .create_outputs([0])
            .unwrap()
            .build();
        assert!(t.invert().is_none());
    }

    #[test]
    fn test_inverse_created_outputs() {
        // 2D -> 4D: create outputs 0 and 2
        let t = ProjectAxis::builder(2)
            .create_outputs([0, 2])
            .unwrap()
            .build();
        assert_eq!((t.input_ndim(), t.output_ndim()), (2, 4));
        let inv = t.invert().unwrap();
        assert_eq!((inv.input_ndim(), inv.output_ndim()), (4, 2));

        let mut mid = [f64::NAN; 4];
        let mut back = [f64::NAN; 2];
        for pt in COORDS_3D_1000.iter() {
            let pt = &pt[..2];
            t.transform_into(pt, &mut mid);
            inv.transform_into(&mid, &mut back);
            assert_eq!(pt, back.as_slice());
        }

        // the inverse matches the pseudoinverse of the forward matrix
        let pinv = t.to_affine().unwrap().invert().unwrap();
        let y = [9.0, 1.0, -7.0, 2.0];
        let (mut a, mut b) = ([f64::NAN; 2], [f64::NAN; 2]);
        inv.transform_into(&y, &mut a);
        pinv.transform_into(&y, &mut b);
        assert_eq!(a, b);
        assert_eq!(a, [1.0, 2.0]);
    }
}
