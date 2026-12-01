use std::sync::Arc;

use crate::{
    ShortVec, Transformation,
    transforms::{Affine, Identity},
};
use smallvec::smallvec;

/// Apply a sequence of transforms in order.
#[derive(Debug)]
pub struct Sequence {
    transforms: Vec<Arc<dyn Transformation>>,
    /// How wide should the buffers be
    max_inner_ndim: usize,
}

impl Sequence {
    fn try_new(transforms: Vec<Arc<dyn Transformation>>) -> Result<Self, String> {
        if transforms.len() < 2 {
            return Err("Sequence must have >= 2 non-identity transformations".into());
        }
        let max_inner_ndim = transforms
            .iter()
            .skip(1)
            .map(|t| t.input_ndim())
            .max()
            .unwrap();
        Ok(Self {
            transforms,
            max_inner_ndim,
        })
    }

    pub fn builder() -> SequenceBuilder {
        Default::default()
    }

    /// Simplify this sequence into an equivalent transformation with fewer parts.
    ///
    /// - Identity parts are skipped.
    /// - Each run of neighbouring parts which can be expressed as affines
    ///   is chained into a single [Affine].
    /// - Parts which cannot be expressed as affines are kept as-is.
    ///
    /// e.g. `[translation, scale, displacements, identity]` becomes `[affine, displacements]`.
    ///
    /// Returns an [Identity] if every part is an identity,
    /// the single remaining part if only one is left,
    /// or otherwise a new [Sequence].
    pub fn simplify(&self) -> Arc<dyn Transformation> {
        let mut parts = self.simplified_parts().map(SimplifiedPart::into_arc);
        let Some(first) = parts.next() else {
            return Arc::new(Identity::new(self.input_ndim()));
        };
        let Some(second) = parts.next() else {
            return first;
        };
        let mut transforms = Vec::with_capacity(self.transforms.len());
        transforms.push(first);
        transforms.push(second);
        transforms.extend(parts);
        Arc::new(Sequence::try_new(transforms).expect(">= 2 transforms"))
    }

    /// Lazily produce the parts which [Sequence::simplify] would produce, in order.
    fn simplified_parts(&self) -> SimplifiedParts<'_> {
        SimplifiedParts {
            transforms: self.transforms.iter(),
            queued: None,
        }
    }

    fn transform_into_inner<'a>(
        &self,
        pt: &[f64],
        out_buf: &mut [f64],
        mut buf0: &'a mut [f64],
        mut buf1: &'a mut [f64],
    ) -> (&'a mut [f64], &'a mut [f64]) {
        for (idx, t) in self.transforms.iter().enumerate() {
            let input_ndim = t.input_ndim();
            let output_ndim = t.output_ndim();

            if idx == 0 {
                t.transform_into(pt, &mut buf1[..output_ndim]);
            } else if idx == self.transforms.len() - 1 {
                t.transform_into(&buf0[..input_ndim], out_buf);
            } else {
                t.transform_into(&buf0[..input_ndim], &mut buf1[..output_ndim]);
            }
            (buf0, buf1) = (buf1, buf0);
        }
        (buf0, buf1)
    }
}

impl Transformation for Sequence {
    fn transform_into(&self, pt: &[f64], buf: &mut [f64]) {
        let mut buf0: ShortVec<f64> = smallvec![f64::NAN; self.max_inner_ndim];
        let mut buf1: ShortVec<f64> = smallvec![f64::NAN; self.max_inner_ndim];
        self.transform_into_inner(pt, buf, buf0.as_mut_slice(), buf1.as_mut_slice());
    }

    fn bulk_transform_into(&self, pts: &[&[f64]], bufs: &mut [&mut [f64]]) {
        let mut buf = vec![f64::NAN; self.max_inner_ndim * 2];
        let (mut buf0, mut buf1) = buf.split_at_mut(self.max_inner_ndim);

        // delegating to inner bulk_transform_into method would mean a lot of extra
        // allocations as we'd need to trim and extend the inner bufs.
        for (pt, buf) in pts.iter().zip(bufs.iter_mut()) {
            (buf0, buf1) = self.transform_into_inner(pt, buf, buf0, buf1);
        }
    }

    fn column_transform_into(&self, columns: &[&[f64]], bufs: &mut [&mut [f64]]) {
        let n_pts = columns.first().map_or(0, |c| c.len());
        if n_pts == 0 {
            // nothing to do; also avoids chunks_exact(0) panicking
            return;
        }

        // Intermediate results live in one flat allocation, split into two halves
        // which alternate as source and destination.
        // Each half holds up to `max_inner_ndim` planar columns of `n_pts` values.
        // Per-step column views are built in stack-allocated ShortVecs.
        // todo: re-use the output bufs as intermediate storage where wide enough?
        let half_len = self.max_inner_ndim * n_pts;
        let mut storage = vec![f64::NAN; half_len * 2];
        let (mut src, mut dst) = storage.split_at_mut(half_len);

        let last_idx = self.transforms.len() - 1;

        for (idx, t) in self.transforms.iter().enumerate() {
            let in_ndim = t.input_ndim();
            let out_ndim = t.output_ndim();

            // sequence is guaranteed to have length >= 2
            if idx == 0 {
                let mut outs: ShortVec<&mut [f64]> =
                    dst.chunks_exact_mut(n_pts).take(out_ndim).collect();
                t.column_transform_into(columns, &mut outs);
            } else if idx == last_idx {
                let ins: ShortVec<&[f64]> = src.chunks_exact(n_pts).take(in_ndim).collect();
                t.column_transform_into(&ins, bufs);
            } else {
                let ins: ShortVec<&[f64]> = src.chunks_exact(n_pts).take(in_ndim).collect();
                let mut outs: ShortVec<&mut [f64]> =
                    dst.chunks_exact_mut(n_pts).take(out_ndim).collect();
                t.column_transform_into(&ins, &mut outs);
            }

            // this step's output is the next step's input
            std::mem::swap(&mut src, &mut dst);
        }
    }

    fn invert(&self) -> Option<Arc<dyn Transformation>> {
        let mut inv_transforms = Vec::with_capacity(self.transforms.len());
        for t in self.transforms.iter().rev() {
            inv_transforms.push(t.invert()?);
        }
        Some(Arc::new(Sequence::try_new(inv_transforms).unwrap()))
    }

    fn input_ndim(&self) -> usize {
        self.transforms.first().unwrap().input_ndim()
    }

    fn output_ndim(&self) -> usize {
        self.transforms.last().unwrap().output_ndim()
    }

    fn is_identity(&self) -> bool {
        self.transforms.iter().all(|t| t.is_identity())
    }

    /// Succeeds if [Sequence::simplify] reduces this sequence to a single affine,
    /// or if every part is an identity.
    fn to_affine(&self) -> Option<Affine> {
        let mut parts = self.simplified_parts();
        let aff = match parts.next() {
            None => return Identity::new(self.input_ndim()).to_affine(),
            Some(SimplifiedPart::Other(_)) => return None,
            Some(SimplifiedPart::Affine(aff)) => aff,
        };
        // The first affine run only ends at a non-affine part (or the end),
        // so any further part means this sequence is not affine.
        // Its chaining work is not done, as the iterator is lazy.
        parts.next().is_none().then_some(aff)
    }
}

/// Iterator over the parts of a simplified [Sequence]; see [Sequence::simplify].
struct SimplifiedParts<'a> {
    transforms: std::slice::Iter<'a, Arc<dyn Transformation>>,
    /// A non-affine part found while chaining an affine run,
    /// to be yielded after that run.
    queued: Option<Arc<dyn Transformation>>,
}

impl Iterator for SimplifiedParts<'_> {
    type Item = SimplifiedPart;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(t) = self.queued.take() {
            return Some(SimplifiedPart::Other(t));
        }
        // affine built up from the current run of affine-compatible parts
        let mut pending: Option<Affine> = None;
        for t in self.transforms.by_ref() {
            if t.is_identity() {
                continue;
            }
            match t.to_affine() {
                Some(aff) => {
                    pending = Some(match pending {
                        Some(prev) => prev
                            .try_chain(&aff)
                            .expect("sequence parts have matching dimensionality"),
                        None => aff,
                    });
                }
                None => match pending {
                    Some(prev) => {
                        self.queued = Some(t.clone());
                        return Some(SimplifiedPart::Affine(prev));
                    }
                    None => return Some(SimplifiedPart::Other(t.clone())),
                },
            }
        }
        pending.map(SimplifiedPart::Affine)
    }
}

impl std::iter::FusedIterator for SimplifiedParts<'_> {}

/// One part of a simplified [Sequence].
enum SimplifiedPart {
    /// A run of affine-compatible parts, chained together.
    Affine(Affine),
    /// A part which cannot be expressed as an affine.
    Other(Arc<dyn Transformation>),
}

impl SimplifiedPart {
    fn into_arc(self) -> Arc<dyn Transformation> {
        match self {
            SimplifiedPart::Affine(aff) => Arc::new(aff),
            SimplifiedPart::Other(t) => t,
        }
    }
}

#[derive(Debug, Default)]
pub struct SequenceBuilder(Vec<Arc<dyn Transformation>>);

impl SequenceBuilder {
    pub fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    pub(crate) fn add_arced(&mut self, t: Arc<dyn Transformation>) -> Result<&mut Self, String> {
        if let Some(last_ndim) = self.0.last().map(|prev| prev.output_ndim())
            && t.input_ndim() != last_ndim
        {
            return Err("New transformation input dimensionality does not match previous output dimensionality".into());
        }
        self.0.push(t);
        Ok(self)
    }

    pub fn add_transform<T: Transformation + 'static>(
        &mut self,
        t: T,
    ) -> Result<&mut Self, String> {
        self.add_arced(Arc::new(t))
    }

    /// Try to build a sequence.
    /// Fails if the sequence has fewer than 2 transformations.
    /// Does not skip identity transformations.
    pub fn build(self) -> Result<Sequence, String> {
        Sequence::try_new(self.0)
    }

    /// Build any type of transformation which can represent this sequence.
    /// Fails if the sequence has no transformations.
    ///
    /// If all transformations are identity, returns a single identity transformation.
    /// If there is only one non-identity transformation, returns that.
    /// Otherwise, returns the sequence of non-identity transformations.
    pub fn build_any(mut self) -> Result<Arc<dyn Transformation>, String> {
        let Some(ndim) = self.0.last().map(|t| t.input_ndim()) else {
            return Err("No transforms given".into());
        };
        self.0.retain(|t| !t.is_identity());
        let t = match self.0.len() {
            0 => Arc::new(Identity::new(ndim)),
            1 => self.0.pop().unwrap(),
            _ => Arc::new(Sequence::try_new(self.0)?),
        };
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::Sequence;
    use crate::tests::{
        COORDS_3D_1000, check_inverse_transform_bulk, check_inverse_transform_col,
        check_inverse_transform_coord, check_to_affine, check_transform_bulk, check_transform_col,
    };
    use crate::transforms::{Affine, Displacements, Identity, Scale, Translation};
    use crate::{ArrayProvider, Transformation};
    use approx::assert_relative_eq;

    /// A non-affine part: adds a constant offset via an [ArrayProvider].
    #[derive(Debug)]
    struct ConstOffset(Vec<f64>);

    impl ArrayProvider for ConstOffset {
        fn get_into(&self, _pt: &[f64], buf: &mut [f64]) {
            buf.copy_from_slice(&self.0);
        }

        fn index_len(&self) -> usize {
            self.0.len()
        }

        fn output_len(&self) -> usize {
            self.0.len()
        }
    }

    fn displacements() -> Arc<dyn Transformation> {
        Arc::new(Displacements::new(ConstOffset(vec![0.25, -1.0, 3.0])))
    }

    fn scale() -> Arc<dyn Transformation> {
        Arc::new(Scale::try_new(&[1.0, 0.5, 2.0]).unwrap())
    }

    fn translation() -> Arc<dyn Transformation> {
        Arc::new(Translation::try_new(&[10.0, -6.0, 0.5]).unwrap())
    }

    fn identity() -> Arc<dyn Transformation> {
        Arc::new(Identity::new(3))
    }

    /// Assert that two transformations give the same output for every test point.
    fn assert_equivalent(a: &dyn Transformation, b: &dyn Transformation) {
        let mut out_a = vec![f64::NAN; a.output_ndim()];
        let mut out_b = vec![f64::NAN; b.output_ndim()];
        for pt in COORDS_3D_1000.iter() {
            a.transform_into(pt, &mut out_a);
            b.transform_into(pt, &mut out_b);
            assert_relative_eq!(out_a.as_slice(), out_b.as_slice(), max_relative = 1e-12);
        }
    }

    /// Debug-print a transformation and return just its type name, e.g. "Affine".
    fn type_name(t: &dyn Transformation) -> String {
        let s = format!("{t:?}");
        s.split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap()
            .to_string()
    }

    #[test]
    fn test_simplify_example() {
        // [translation, scale, displacements, identity] -> [affine, displacements]
        let seq =
            Sequence::try_new(vec![translation(), scale(), displacements(), identity()]).unwrap();
        let names: Vec<_> = seq
            .simplified_parts()
            .map(|p| type_name(p.into_arc().as_ref()))
            .collect();
        assert_eq!(names, ["Affine", "Displacements"]);
        assert_equivalent(&seq, seq.simplify().as_ref());
    }

    #[test]
    fn test_simplify_non_affine_in_middle() {
        // two separate affine runs either side of a non-affine part
        let seq = Sequence::try_new(vec![
            scale(),
            translation(),
            displacements(),
            identity(),
            translation(),
            scale(),
        ])
        .unwrap();
        let names: Vec<_> = seq
            .simplified_parts()
            .map(|p| type_name(p.into_arc().as_ref()))
            .collect();
        assert_eq!(names, ["Affine", "Displacements", "Affine"]);
        assert_equivalent(&seq, seq.simplify().as_ref());
    }

    #[test]
    fn test_simplify_all_affine() {
        let seq = Sequence::try_new(vec![scale(), identity(), translation()]).unwrap();
        let simplified = seq.simplify();
        assert_eq!(type_name(simplified.as_ref()), "Affine");
        assert_equivalent(&seq, simplified.as_ref());
    }

    #[test]
    fn test_simplify_all_identity() {
        let seq = Sequence::try_new(vec![identity(), identity()]).unwrap();
        let simplified = seq.simplify();
        assert!(simplified.is_identity());
        assert_eq!(simplified.input_ndim(), 3);
    }

    #[test]
    fn test_simplify_lone_non_affine() {
        let seq = Sequence::try_new(vec![identity(), displacements()]).unwrap();
        assert_eq!(type_name(seq.simplify().as_ref()), "Displacements");
    }

    #[test_log::test]
    fn test_to_affine() {
        check_to_affine(make_transform());
    }

    #[test]
    fn test_to_affine_all_identity() {
        let seq = Sequence::try_new(vec![identity(), identity()]).unwrap();
        let aff: Affine = seq.to_affine().unwrap();
        assert!(aff.is_identity());
    }

    #[test]
    fn test_to_affine_with_non_affine() {
        let seq = Sequence::try_new(vec![scale(), displacements()]).unwrap();
        assert!(seq.to_affine().is_none());
    }

    fn make_transform() -> Sequence {
        Sequence::try_new(vec![
            Arc::new(Scale::try_new(&[1.0, 0.5, 2.0]).unwrap()),
            Arc::new(Translation::try_new(&[10.0, -6.0, 0.5]).unwrap()),
        ])
        .unwrap()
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
