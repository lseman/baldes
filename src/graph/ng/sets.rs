//! Ordered global element sets. Graph validation bounds the domain at 1024.
#[derive(Clone, Copy)]
pub(super) struct ElementSet<const WORDS: usize>([u128; WORDS]);

impl<const WORDS: usize> Default for ElementSet<WORDS> {
    fn default() -> Self {
        Self([0; WORDS])
    }
}

impl<const WORDS: usize> ElementSet<WORDS> {
    pub(super) fn insert(&mut self, id: usize) {
        self.0[id / 128] |= 1 << (id % 128);
    }

    pub(super) fn elements(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(index, &word)| {
            let mut bits = word;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let id = index * 128 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(id)
            })
        })
    }

    pub(super) fn intersection(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    pub(super) fn union(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] | other.0[i]))
    }
}

impl<const WORDS: usize> FromIterator<usize> for ElementSet<WORDS> {
    fn from_iter<T: IntoIterator<Item = usize>>(values: T) -> Self {
        let mut set = Self::default();
        for id in values {
            set.insert(id);
        }
        set
    }
}
