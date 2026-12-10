include!("units.rs");

#[kani::proof]
fn parquet_preserves_bits() {
    let value: u64 = kani::any();
    assert_eq!(parquet_unsigned(value) as u64, value);
}

#[kani::proof]
fn branch_selects_its_slot() {
    let is_b: bool = kani::any();
    let branch = if is_b { Branch::B } else { Branch::A };
    assert_eq!(branch.index(), usize::from(is_b));
}
