use crate::value::BoundedIndex;

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq)]
pub enum Layout {
    ColumnMajor,
    #[default]
    RowMajor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Indexer {
    pub(crate) layout: Layout,
    shape: Vec<usize>,
}

impl Indexer {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    fn contiguous_dimension(&self) -> usize {
        match self.layout {
            Layout::ColumnMajor => 0,
            Layout::RowMajor => *self.shape.last().unwrap(),
        }
    }

    fn linear_idx(&self, index: &[usize]) -> Option<usize> {
        let mut total = 0;
        let mut prev_s = 1;
        match self.layout {
            Layout::ColumnMajor => {
                let mut prev_s = 1;
                for (s, i) in self.shape.iter().zip(index.iter()) {
                    if i >= s {
                        return None;
                    }
                    total += i * prev_s;
                    prev_s = *s;
                }
                Some(total)
            }
            Layout::RowMajor => {
                for (s, i) in self.shape.iter().rev().zip(index.iter().rev()) {
                    if i >= s {
                        return None;
                    }
                    total += i * prev_s;
                    prev_s = *s;
                }
                Some(total)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct VecNdArray<T> {
    data: Vec<T>,
    pub(crate) indexer: Indexer,
}

impl<T> VecNdArray<T> {
    pub fn new_row_major(data: Vec<T>, shape: &[usize]) -> Result<Self, String> {
        let indexer = Indexer {
            layout: Layout::RowMajor,
            shape: shape.to_vec(),
        };
        Self::try_new(data, indexer)
    }

    pub fn new_column_major(data: Vec<T>, shape: &[usize]) -> Result<Self, String> {
        let indexer = Indexer {
            layout: Layout::ColumnMajor,
            shape: shape.to_vec(),
        };
        Self::try_new(data, indexer)
    }

    fn try_new(data: Vec<T>, indexer: Indexer) -> Result<Self, String> {
        if data.len() != indexer.numel() {
            return Err(format!(
                "data with {} elements does not match shape with {} elements",
                data.len(),
                indexer.numel()
            ));
        }
        Ok(Self { data, indexer })
    }

    pub fn chunks(&self) -> Option<impl Iterator<Item = &[T]>> {
        let d = self.indexer.contiguous_dimension();
        let s = self.indexer.shape()[d];
        Some(self.data.chunks_exact(s))
    }

    pub fn chunks_mut(&mut self) -> Option<impl Iterator<Item = &mut [T]>> {
        let d = self.indexer.contiguous_dimension();
        let s = self.indexer.shape()[d];
        Some(self.data.chunks_exact_mut(s))
    }

    pub fn into_data(self) -> Vec<T> {
        self.data
    }

    pub fn ndim(&self) -> usize {
        self.indexer.shape().len()
    }

    pub fn shape(&self) -> &[usize] {
        self.indexer.shape()
    }

    /// Get the element at the given index, or `None` if out of bounds.
    pub fn get(&self, coord: &[usize]) -> Option<T>
    where
        T: Copy,
    {
        self.indexer.linear_idx(coord).map(|idx| self.data[idx])
    }
}

impl<T: Copy> BoundedIndex<T> for VecNdArray<T> {
    fn get(&self, coord: &[usize]) -> Option<T> {
        VecNdArray::get(self, coord)
    }

    fn get_unchecked(&self, coord: &[usize]) -> T {
        VecNdArray::get(self, coord).unwrap()
    }

    fn extents(&self) -> &[usize] {
        self.shape()
    }
}

impl<T> AsRef<[T]> for VecNdArray<T> {
    fn as_ref(&self) -> &[T] {
        self.data.as_ref()
    }
}

impl<T> AsMut<[T]> for VecNdArray<T> {
    fn as_mut(&mut self) -> &mut [T] {
        self.data.as_mut_slice()
    }
}
