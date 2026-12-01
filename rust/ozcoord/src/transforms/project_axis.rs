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

    fn invert(&self) -> Option<std::sync::Arc<dyn Transformation>> {
        let new_input_ndim = self.output_ndim();

        let mut b = Self::builder(new_input_ndim);
        b.created_outputs.extend(0..self.input_ndim);
        for (i, o) in self.output_indices.iter().enumerate() {
            if let Some(input_idx) = o {
                b.created_outputs.remove(input_idx);
            } else {
                b.dropped_inputs.insert(i);
            }
        }

        Some(std::sync::Arc::new(b.build()))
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
    use crate::{Transformation, tests::check_to_affine};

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
}
