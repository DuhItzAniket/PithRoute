/// Compute the minimum number of bytes required to hold `num_channels` 1-bit flags.
#[inline]
pub const fn bitmask_byte_len(num_channels: usize) -> usize {
    num_channels.div_ceil(8)
}

/// Zero-copy read-only view over a packed channel importance bitmask.
/// Bit `i` (LSB-first within each byte) is `1` if channel `i` is retained.
#[derive(Debug, Clone, Copy)]
pub struct BitmaskView<'a> {
    bytes: &'a [u8],
    num_channels: usize,
}

impl<'a> BitmaskView<'a> {
    #[inline]
    pub fn new(bytes: &'a [u8], num_channels: usize) -> Self {
        Self {
            bytes,
            num_channels,
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline]
    pub fn num_channels(&self) -> usize {
        self.num_channels
    }

    /// Returns `true` if channel `idx` is retained in the bitmask.
    #[inline]
    pub fn is_retained(&self, idx: usize) -> bool {
        if idx >= self.num_channels {
            return false;
        }
        let byte_idx = idx >> 3;
        let bit_idx = idx & 7;
        self.bytes
            .get(byte_idx)
            .map(|&b| ((b >> bit_idx) & 1) != 0)
            .unwrap_or(false)
    }

    /// Count the total number of retained channels using hardware `POPCNT`.
    #[inline]
    pub fn count_retained(&self) -> usize {
        let full_bytes = self.num_channels >> 3;
        let rem_bits = self.num_channels & 7;
        let mut count = 0usize;

        for &b in self.bytes.iter().take(full_bytes) {
            count += b.count_ones() as usize;
        }
        if rem_bits > 0 {
            if let Some(&last) = self.bytes.get(full_bytes) {
                let mask = (1u8 << rem_bits) - 1;
                count += (last & mask).count_ones() as usize;
            }
        }
        count
    }

    /// Iterate over indices of all retained channels in ascending order.
    #[inline]
    pub fn iter_retained(&self) -> RetainedChannelIter<'a> {
        RetainedChannelIter {
            bytes: self.bytes,
            num_channels: self.num_channels,
            byte_idx: 0,
            current_word: self.bytes.first().copied().unwrap_or(0),
        }
    }
}

/// Fast bit-scanning iterator over set bits in a `BitmaskView`.
pub struct RetainedChannelIter<'a> {
    bytes: &'a [u8],
    num_channels: usize,
    byte_idx: usize,
    current_word: u8,
}

impl<'a> Iterator for RetainedChannelIter<'a> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.current_word != 0 {
                let tz = self.current_word.trailing_zeros() as usize;
                self.current_word &= self.current_word - 1;
                let idx = (self.byte_idx << 3) + tz;
                if idx < self.num_channels {
                    return Some(idx);
                }
                return None;
            }
            self.byte_idx += 1;
            if self.byte_idx >= self.bytes.len() || (self.byte_idx << 3) >= self.num_channels {
                return None;
            }
            self.current_word = self.bytes[self.byte_idx];
        }
    }
}

/// Mutable bitmask writer operating directly on a caller-provided slice (zero heap allocation).
pub struct BitmaskMut<'a> {
    bytes: &'a mut [u8],
    num_channels: usize,
}

impl<'a> BitmaskMut<'a> {
    #[inline]
    pub fn new(bytes: &'a mut [u8], num_channels: usize) -> Self {
        Self {
            bytes,
            num_channels,
        }
    }

    /// Clear all bits in the mask.
    #[inline]
    pub fn clear(&mut self) {
        self.bytes.fill(0);
    }

    /// Mark all `num_channels` bits as retained.
    #[inline]
    pub fn set_all(&mut self) {
        let full_bytes = self.num_channels >> 3;
        let rem_bits = self.num_channels & 7;
        for b in self.bytes.iter_mut().take(full_bytes) {
            *b = 0xFF;
        }
        if rem_bits > 0 {
            if let Some(last) = self.bytes.get_mut(full_bytes) {
                *last = (1u8 << rem_bits) - 1;
            }
        }
    }

    /// Mark channel `idx` as retained.
    #[inline]
    pub fn set(&mut self, idx: usize) {
        if idx < self.num_channels {
            let byte_idx = idx >> 3;
            let bit_idx = idx & 7;
            if let Some(b) = self.bytes.get_mut(byte_idx) {
                *b |= 1u8 << bit_idx;
            }
        }
    }

    /// Mark channel `idx` as pruned.
    #[inline]
    pub fn unset(&mut self, idx: usize) {
        if idx < self.num_channels {
            let byte_idx = idx >> 3;
            let bit_idx = idx & 7;
            if let Some(b) = self.bytes.get_mut(byte_idx) {
                *b &= !(1u8 << bit_idx);
            }
        }
    }

    #[inline]
    pub fn as_view(&self) -> BitmaskView<'_> {
        BitmaskView::new(self.bytes, self.num_channels)
    }
}

/// Pack a slice of boolean channel retention flags into a compact bitmask byte vector.
pub fn pack_bool_mask(flags: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; bitmask_byte_len(flags.len())];
    let mut writer = BitmaskMut::new(&mut out, flags.len());
    for (i, &keep) in flags.iter().enumerate() {
        if keep {
            writer.set(i);
        }
    }
    out
}

/// Unpack a compact bitmask byte slice into a `Vec<bool>` of length `num_channels`.
pub fn unpack_bool_mask(bytes: &[u8], num_channels: usize) -> Vec<bool> {
    let view = BitmaskView::new(bytes, num_channels);
    (0..num_channels).map(|i| view.is_retained(i)).collect()
}
