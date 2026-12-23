fn reference(chunks: &[Vec<u8>]) -> usize {
    chunks.iter().map(|chunk| chunk.clone().len()).sum()
}

fn optimized(chunks: &[Vec<u8>]) -> usize {
    chunks.iter().map(Vec::len).sum()
}

fn main() {
    let chunks = vec![vec![1, 2, 3], vec![4, 5]];
    assert_eq!(optimized(&chunks), reference(&chunks));
    println!("{}", optimized(&chunks));
}
