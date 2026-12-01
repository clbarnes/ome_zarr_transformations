use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use smallvec::smallvec;

use crate::{
    Matrix, ShortVec, Transformation,
    transforms::{Affine, Identity},
};

impl ByDimension {
    /// Create a new builder for a ByDimension transform.
    pub fn builder(in_ndim: usize, out_ndim: usize) -> ByDimensionBuilder {
        ByDimensionBuilder::new(in_ndim, out_ndim)
    }
}

#[derive(Debug)]
struct SubTransform {
    transform: Arc<dyn Transformation>,
    in_dims: Vec<usize>,
    out_dims: Vec<usize>,
}

impl SubTransform {
    fn try_new(
        transform: Arc<dyn Transformation>,
        in_dims: &[usize],
        out_dims: &[usize],
    ) -> Result<Self, String> {
        if in_dims.len() != transform.input_ndim() || out_dims.len() != transform.output_ndim() {
            return Err("Transform dimensionality does not match given dimension indices".into());
        }
        Ok(Self {
            transform,
            in_dims: in_dims.to_vec(),
            out_dims: out_dims.to_vec(),
        })
    }

    fn is_identity(&self) -> bool {
        self.transform.is_identity()
    }
}

#[derive(Debug)]
pub struct ByDimension(Vec<SubTransform>);

impl Transformation for ByDimension {
    fn transform_into(&self, pt: &[f64], buf: &mut [f64]) {
        let mut ordered_pt: ShortVec<f64> = smallvec![f64::NAN; pt.len()];
        let mut ordered_buf: ShortVec<f64> = smallvec![f64::NAN; buf.len()];
        for bt in self.0.iter() {
            for (i, o) in bt.in_dims.iter().zip(ordered_pt.iter_mut()) {
                *o = pt[*i];
            }
            bt.transform.transform_into(
                &ordered_pt[..bt.in_dims.len()],
                &mut ordered_buf[..bt.out_dims.len()],
            );
            for (out_dim, val) in bt.out_dims.iter().zip(ordered_buf.iter()) {
                buf[*out_dim] = *val;
            }
        }
    }

    fn bulk_transform_into(&self, pts: &[&[f64]], bufs: &mut [&mut [f64]]) {
        // todo: vecs might be faster here as we index a lot
        let mut ordered_pt = vec![f64::NAN; pts.len()];
        let mut ordered_buf = vec![f64::NAN; bufs.len()];

        // We don't delegate to inner bulk_transform_into implementations here
        // because that would involve allocating new output buffer outer vecs.
        for (pt, buf) in pts.iter().zip(bufs.iter_mut()) {
            for bt in self.0.iter() {
                for (i, o) in bt.in_dims.iter().zip(ordered_pt.iter_mut()) {
                    *o = pt[*i];
                }
                bt.transform.transform_into(
                    &ordered_pt[..bt.in_dims.len()],
                    &mut ordered_buf[..bt.out_dims.len()],
                );
                for (out_dim, val) in bt.out_dims.iter().zip(ordered_buf.iter()) {
                    buf[*out_dim] = *val;
                }
            }
        }
    }

    fn column_transform_into(&self, columns: &[&[f64]], bufs: &mut [&mut [f64]]) {
        let mut input_cols = Vec::with_capacity(columns.len());
        let mut order: Vec<usize> = (0..bufs.len()).collect();
        let mut swaps = Vec::with_capacity(bufs.len());
        let mut start = 0;

        for bt in self.0.iter() {
            // create an inner cols vec which contains references into the original
            input_cols.clear();
            for &idx in bt.in_dims.iter() {
                input_cols.push(columns[idx])
            }

            // Swap the desired output columns for this transform so that they are contiguous and correctly ordered.
            // We can't create a new vec because the compiler can't guarantee
            // we wouldn't have 2 mutable references to the same column.
            for (local_tgt_idx, desired_idx) in bt.out_dims.iter().enumerate() {
                let tgt_idx = local_tgt_idx + start;
                // skipping items we've already swapped to the front
                let src_idx = order[tgt_idx..]
                    .iter()
                    .enumerate()
                    // find the current location of the desired output column
                    .find_map(|(sub_idx, loc)| (desired_idx == loc).then_some(sub_idx + tgt_idx))
                    .unwrap();

                // already in the right place
                if src_idx == local_tgt_idx {
                    continue;
                }
                // swap the columns
                bufs.swap(tgt_idx, src_idx);
                // update the column map
                order.swap(tgt_idx, src_idx);
                // log that we have made this swap, so we can undo it later
                swaps.push((tgt_idx, src_idx));
            }

            let end = start + bt.out_dims.len();
            bt.transform
                .column_transform_into(&input_cols, &mut bufs[start..end]);
            start = end;
        }

        // Put the output columns back again.
        // This is not required in all workflows but it's cheap.
        for (a, b) in swaps.into_iter().rev() {
            bufs.swap(a, b);
        }
    }

    fn invert(&self) -> Option<Arc<dyn Transformation>> {
        let mut out = Vec::with_capacity(self.0.len());
        for bt in self.0.iter() {
            out.push(SubTransform {
                transform: bt.transform.invert()?,
                in_dims: bt.out_dims.clone(),
                out_dims: bt.in_dims.clone(),
            });
        }
        Some(Arc::new(Self(out)))
    }

    fn input_ndim(&self) -> usize {
        self.0.iter().map(|bt| bt.in_dims.len()).sum()
    }

    fn output_ndim(&self) -> usize {
        self.0.iter().map(|bt| bt.out_dims.len()).sum()
    }

    fn is_identity(&self) -> bool {
        self.0
            .iter()
            .all(|st| st.is_identity() && st.in_dims == st.out_dims)
    }

    /// Succeeds if every sub-transform can be expressed as an affine.
    ///
    /// Each sub-affine's matrix entries and translation are scattered
    /// into the rows and columns given by its output and input dimensions.
    fn to_affine(&self) -> Option<Affine> {
        let mut mat = Matrix::zeros(self.output_ndim(), self.input_ndim());
        let mut translation = vec![0.0; self.output_ndim()];
        for st in self.0.iter() {
            let sub = st.transform.to_affine()?;
            let sub_mat = sub.matrix();
            for (sub_r, &r) in st.out_dims.iter().enumerate() {
                translation[r] = sub.translation()[sub_r];
                for (sub_c, &c) in st.in_dims.iter().enumerate() {
                    mat[(r, c)] = sub_mat[(sub_r, sub_c)];
                }
            }
        }
        Some(Affine::try_new(mat, &translation).expect("translation length matches matrix rows"))
    }
}

pub struct ByDimensionBuilder {
    in_dims: BTreeSet<usize>,
    out_dims: BTreeSet<usize>,
    sub_transforms: Vec<SubTransform>,
    identity_mappings: BTreeMap<usize, usize>,
}

impl ByDimensionBuilder {
    fn new(in_ndim: usize, out_ndim: usize) -> Self {
        Self {
            in_dims: (0..in_ndim).collect(),
            out_dims: (0..out_ndim).collect(),
            sub_transforms: Vec::with_capacity(in_ndim.max(out_ndim)),
            identity_mappings: BTreeMap::new(),
        }
    }

    pub fn add_any(
        &mut self,
        transform: Arc<dyn Transformation>,
        in_dims: &[usize],
        out_dims: &[usize],
    ) -> Result<&mut Self, String> {
        let st = SubTransform::try_new(transform, in_dims, out_dims)?;

        for &out_dim in &st.out_dims {
            if !self.out_dims.remove(&out_dim) {
                return Err(format!("Output index {} already used", out_dim));
            }
        }

        for &in_dim in &st.in_dims {
            if !self.in_dims.remove(&in_dim) {
                return Err(format!("Input index {} already used", in_dim));
            }
        }

        self.sub_transforms.push(st);

        Ok(self)
    }

    pub fn add_transform(
        &mut self,
        transform: impl Transformation + 'static,
        in_dims: &[usize],
        out_dims: &[usize],
    ) -> Result<&mut Self, String> {
        self.add_any(Arc::new(transform), in_dims, out_dims)
    }

    /// If the unassigned dimensions have the same lengths,
    /// zip them in ascending order as an identity transform.
    ///
    /// e.g. if input dimensions `1, 3, 7` and output dimensions `0, 5, 6` are unassigned,
    /// add an identity transformation mapping 1 -> 0, 3 -> 5, and 7 -> 6.
    pub fn infer_identities(&mut self) -> Result<(), String> {
        if self.in_dims.len() != self.out_dims.len() {
            return Err(format!(
                "{} in-dims and {} out-dims left unassigned",
                self.in_dims.len(),
                self.out_dims.len()
            ));
        }

        for (from, to) in self
            .in_dims
            .iter()
            .copied()
            .zip(self.out_dims.iter().copied())
        {
            self.identity_mappings.insert(from, to);
        }
        self.in_dims.clear();
        self.out_dims.clear();
        Ok(())
    }

    fn optimise_identity(&mut self) {
        let mut identity_mappings = Vec::with_capacity(self.sub_transforms.len());
        self.sub_transforms.retain(|st| {
            if !st.is_identity() {
                return true;
            }
            identity_mappings.extend(st.in_dims.iter().copied().zip(st.out_dims.iter().copied()));
            false
        });
        identity_mappings.sort_by_key(|pair| pair.1);
        let mut in_dims = Vec::with_capacity(identity_mappings.len());
        let mut out_dims = in_dims.clone();
        for (i, o) in identity_mappings {
            in_dims.push(i);
            out_dims.push(o);
        }
        self.sub_transforms.push(
            SubTransform::try_new(Arc::new(Identity::new(in_dims.len())), &in_dims, &out_dims)
                .unwrap(),
        );
    }

    /// Return the [ByDimension] with the transformations given.
    ///
    /// See [ByDimensionBuilder::build_any] for a version which tries to optimise
    /// away unnecessary transformations.
    pub fn build(self) -> Result<ByDimension, String> {
        if !self.in_dims.is_empty() || !self.out_dims.is_empty() {
            return Err(format!(
                "{} in-dims and {} out-dims left unassigned",
                self.in_dims.len(),
                self.out_dims.len()
            ));
        }
        Ok(ByDimension(self.sub_transforms))
    }

    /// If multiple identity transformations are given, condense them into one.
    /// If the transformation is equivalent to an Identity, return that.
    /// If it is equivalent to a single other transform, return that.
    /// Otherwise, return the bydimension.
    pub fn build_any(mut self) -> Result<Arc<dyn Transformation>, String> {
        self.optimise_identity();
        let bd = self.build()?;
        if bd.is_identity() {
            return Ok(Arc::new(Identity::new(bd.input_ndim())));
        }

        if bd.0.len() == 1 {
            let t = &bd.0[0];

            if t.in_dims
                .iter()
                .zip(t.out_dims.iter())
                .enumerate()
                .all(|(idx, (ind, outd))| idx == *ind && ind == outd)
            {
                return Ok(t.transform.clone());
            }
        }

        Ok(Arc::new(bd))
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_ulps_eq;

    use super::ByDimension;
    use crate::tests::{as_muts, as_refs, vec_of_vec};
    use crate::tests::{
        check_inverse_transform_bulk, check_inverse_transform_col, check_inverse_transform_coord,
        check_to_affine, check_transform_bulk, check_transform_col,
    };
    use crate::{
        Matrix, Transformation,
        transforms::{Bijection, Rotation, Scale, Translation},
    };

    #[test_log::test]
    fn test_to_affine() {
        check_to_affine(make_transform());
    }

    #[test_log::test]
    fn test_to_affine_mixed_shapes() {
        // 4D -> 4D: a 90-degree 2D rotation on inputs [3, 0] -> outputs [1, 2],
        // and a 2D translation on inputs [1, 2] -> outputs [3, 0]
        #[rustfmt::skip]
        let rot = Rotation::try_new(Matrix::try_new(vec![
            0.0, -1.0,
            1.0, 0.0,
        ], 2).unwrap()).unwrap();
        let mut b = ByDimension::builder(4, 4);
        b.add_transform(rot, &[3, 0], &[1, 2])
            .unwrap()
            .add_transform(
                Translation::try_new(&[5.0, -2.0]).unwrap(),
                &[1, 2],
                &[3, 0],
            )
            .unwrap();
        let bd = b.build().unwrap();

        let aff = bd.to_affine().unwrap();
        let pt = [1.0, 2.0, 3.0, 4.0];
        let mut expected = [f64::NAN; 4];
        let mut got = [f64::NAN; 4];
        bd.transform_into(&pt, &mut expected);
        aff.transform_into(&pt, &mut got);
        assert_ulps_eq!(expected.as_slice(), got.as_slice());
    }

    #[test]
    fn test_to_affine_non_affine_part() {
        // a Bijection whose forward has no affine form makes the whole ByDimension non-affine
        let mut inner = ByDimension::builder(1, 1);
        inner
            .add_transform(Scale::try_new(&[2.0]).unwrap(), &[0], &[0])
            .unwrap();
        let mut fwd_inner = ByDimension::builder(1, 1);
        fwd_inner
            .add_transform(
                Bijection::try_new(NotAffine, NotAffine).unwrap(),
                &[0],
                &[0],
            )
            .unwrap();
        let mut b = ByDimension::builder(2, 2);
        b.add_transform(fwd_inner.build().unwrap(), &[0], &[0])
            .unwrap()
            .add_transform(inner.build().unwrap(), &[1], &[1])
            .unwrap();
        assert!(b.build().unwrap().to_affine().is_none());
    }

    /// A 1D transformation with no affine form.
    #[derive(Debug)]
    struct NotAffine;

    impl Transformation for NotAffine {
        fn transform_into(&self, pt: &[f64], buf: &mut [f64]) {
            buf[0] = pt[0] * pt[0];
        }

        fn invert(&self) -> Option<std::sync::Arc<dyn Transformation>> {
            None
        }

        fn is_identity(&self) -> bool {
            false
        }

        fn input_ndim(&self) -> usize {
            1
        }

        fn output_ndim(&self) -> usize {
            1
        }
    }

    fn make_transform() -> ByDimension {
        let mut builder = ByDimension::builder(3, 3);
        builder
            .add_transform(
                Translation::try_new(&[-1.0, 2.0]).unwrap(),
                &[0, 2],
                &[1, 0],
            )
            .unwrap()
            .add_transform(Scale::try_new(&[100.0]).unwrap(), &[1], &[2])
            .unwrap();
        builder.build().unwrap()
    }

    #[test_log::test]
    fn test_columns_manual() {
        let cols = vec![vec![1.0, 4.0], vec![2.0, 5.0], vec![3.0, 6.0]];
        let col_refs = as_refs(&cols);

        let mut out = vec_of_vec(3, 2, f64::NAN);
        let mut out_mut = as_muts(&mut out);

        let t = make_transform();
        t.column_transform_into(&col_refs, &mut out_mut);

        let expected = vec![vec![5.0, 8.0], vec![0.0, 3.0], vec![200.0, 500.0]];
        log::debug!("Got cols {out:?}");
        log::debug!("Expected cols {expected:?}");
        for (actual_col, expected_col) in out.iter().zip(expected.iter()) {
            assert_ulps_eq!(actual_col.as_slice(), expected_col.as_slice());
        }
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
}
