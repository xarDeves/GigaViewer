//! Compact human-readable formatting for the HUD.

pub fn fmt_u32(v: u32) -> String {
    fmt_u64(v as u64)
}

pub fn fmt_u64(v: u64) -> String {
    let s = v.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub fn fmt_pixels(pixels: u64) -> String {
    if pixels >= 1_000_000_000 {
        format!("{:.2} GP", pixels as f64 / 1e9)
    } else {
        format!("{:.1} MP", pixels as f64 / 1e6)
    }
}

pub fn fmt_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} GB", value / GIB)
    } else if value >= MIB {
        format!("{:.1} MB", value / MIB)
    } else if value >= KIB {
        format!("{:.0} KB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn fmt_percent(pct: f64) -> String {
    if pct >= 100.0 {
        format!("{pct:.0}%")
    } else if pct >= 10.0 {
        format!("{pct:.1}%")
    } else {
        format!("{pct:.2}%")
    }
}

pub fn fmt_lod_scale(zoom: f64, ppp: f32, level: u32) -> String {
    let scale = zoom * ppp as f64 * 2.0f64.powi(level.min(63) as i32);
    format!("{scale:.2}")
}

/// Truncates to at most `max_chars` characters, including the `...` suffix.
pub fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    if max_chars <= 3 {
        return ".".repeat(max_chars);
    }
    let mut out: String = s.chars().take(max_chars - 3).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_numbers_and_sizes() {
        assert_eq!(fmt_u64(0), "0");
        assert_eq!(fmt_u64(999), "999");
        assert_eq!(fmt_u64(1_234), "1,234");
        assert_eq!(fmt_u64(218_985), "218,985");
        assert_eq!(fmt_pixels(240_000_000), "240.0 MP");
        assert_eq!(fmt_pixels(7_070_000_000), "7.07 GP");
        assert_eq!(fmt_bytes(512), "512 B");
        assert_eq!(fmt_bytes(1536), "2 KB");
        assert_eq!(fmt_bytes(5 * 1024 * 1024), "5.0 MB");
        assert_eq!(fmt_percent(5.0), "5.00%");
        assert_eq!(fmt_percent(42.5), "42.5%");
        assert_eq!(fmt_percent(150.0), "150%");
        assert_eq!(fmt_lod_scale(1.0, 1.0, 0), "1.00");
        assert_eq!(fmt_lod_scale(1.0, 1.0, 30), "1073741824.00");
        assert_eq!(fmt_lod_scale(1.0, 1.0, 32), "4294967296.00");
    }

    #[test]
    fn truncation_never_exceeds_limit() {
        assert_eq!(truncate("hello", 10), "hello");
        assert_eq!(truncate("hello", 5), "hello");
        assert_eq!(truncate("hello world", 8), "hello...");
        assert_eq!(truncate("hello", 3), "...");
        assert_eq!(truncate("hello", 0), "");
        assert_eq!(truncate("αβγδεζ", 5).chars().count(), 5);
    }
}
