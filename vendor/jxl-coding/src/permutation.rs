use jxl_bitstream::Bitstream;

/// Read a permutation from the entropy encoded stream.
pub fn read_permutation(
    bitstream: &mut Bitstream,
    decoder: &mut crate::Decoder,
    size: u32,
    skip: u32,
) -> crate::CodingResult<Vec<usize>> {
    let end = decoder.read_varint(bitstream, get_context(size))?;
    if end > size - skip {
        tracing::error!(size, skip, end, "Invalid permutation");
        return Err(crate::Error::InvalidPermutation);
    }

    let mut lehmer = vec![0u32; end as usize];
    let mut prev_val = 0u32;
    for (idx, val) in lehmer.iter_mut().enumerate() {
        let idx = idx as u32;
        *val = decoder.read_varint(bitstream, get_context(prev_val))?;
        if *val >= size - skip - idx {
            tracing::error!(idx = idx + skip, size, lehmer = *val, "Invalid permutation");
            return Err(crate::Error::InvalidPermutation);
        }
        prev_val = *val;
    }

    // GigaViewer patch: select the k-th remaining slot with a Fenwick tree
    // (O(n log n)) instead of Vec::remove (O(n^2) memmoves). A 55k-entry
    // JPEG XL TOC permutation drops from ~95 ms to ~2.5 ms.
    let n = (size - skip) as usize;
    let mut bit = vec![0u32; n + 1];
    for i in 1..=n {
        bit[i] += 1;
        let j = i + (i & i.wrapping_neg());
        if j <= n {
            bit[j] += bit[i];
        }
    }
    let highest = 1usize << (usize::BITS - 1 - n.leading_zeros());
    let mut alive = vec![true; n];
    let mut permutation = Vec::with_capacity(size as usize);
    for idx in 0..skip {
        permutation.push(idx as usize);
    }
    for &k in &lehmer {
        let mut pos = 0usize;
        let mut rem = k;
        let mut step = highest;
        while step > 0 {
            let next = pos + step;
            if next <= n && bit[next] <= rem {
                rem -= bit[next];
                pos = next;
            }
            step >>= 1;
        }
        permutation.push(pos + skip as usize);
        alive[pos] = false;
        let mut i = pos + 1;
        while i <= n {
            bit[i] -= 1;
            i += i & i.wrapping_neg();
        }
    }
    for (idx, &is_alive) in alive.iter().enumerate() {
        if is_alive {
            permutation.push(idx + skip as usize);
        }
    }

    Ok(permutation)
}

fn get_context(x: u32) -> u32 {
    crate::add_log2_ceil(x).min(7)
}
