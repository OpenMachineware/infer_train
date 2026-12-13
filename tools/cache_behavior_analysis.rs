// Cache behavior analysis for GEMM
// Analyze memory access patterns and estimate cache efficiency
use clap::Parser;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "8960")]
    out_features: usize,
    #[arg(long, default_value = "1536")]
    in_features: usize,
    #[arg(long, default_value = "512")]
    n_tokens: usize,
    #[arg(long, default_value = "8")]
    n_threads: usize,
}

fn main() {
    let args = Args::parse();

    println!("=== Cache Behavior Analysis ===");
    println!(
        "Shape: {}x{} x {}x{}",
        args.out_features, args.in_features, args.in_features, args.n_tokens
    );
    println!("Threads: {}", args.n_threads);
    println!();

    let nb = args.in_features / 256; // Number of K blocks

    // Block sizes
    let q5k_block_size = std::mem::size_of::<infer_train::types::BlockQ5_Kx8>();
    let q8k_block_size = std::mem::size_of::<infer_train::types::BlockQ8_Kx4>();

    // Data sizes
    let n_row_groups = args.out_features / 8;
    let n_token_groups = args.n_tokens / 4;

    let weight_total_bytes = n_row_groups * nb * q5k_block_size;
    let input_total_bytes = n_token_groups * nb * q8k_block_size;
    let output_total_bytes = args.n_tokens * args.out_features * 4;

    println!("=== Data Sizes ===");
    println!("BlockQ5_Kx8 size: {} bytes", q5k_block_size);
    println!("BlockQ8_Kx4 size: {} bytes", q8k_block_size);
    println!(
        "Weight matrix: {} MB ({} blocks)",
        weight_total_bytes as f64 / 1e6,
        n_row_groups * nb
    );
    println!(
        "Input matrix: {} MB ({} blocks)",
        input_total_bytes as f64 / 1e6,
        n_token_groups * nb
    );
    println!("Output matrix: {} MB", output_total_bytes as f64 / 1e6);
    println!();

    // Cache parameters (M1 Max)
    let l1_size = 192 * 1024; // 192 KB per P-core (estimated)
    let l2_size = 4 * 1024 * 1024; // 4 MB shared per cluster
    let l3_size = 48 * 1024 * 1024; // 48 MB total

    println!("=== Cache Sizes (M1 Max) ===");
    println!("L1: {} KB per core", l1_size / 1024);
    println!("L2: {} MB per cluster", l2_size / (1024 * 1024));
    println!("L3: {} MB total", l3_size / (1024 * 1024));
    println!();

    // Chunk analysis
    // Using 256 chunk size (from interleaved GEMM)
    let chunk_size = 256;
    let nchunk0 = (args.out_features + chunk_size - 1) / chunk_size;
    let nchunk1 = (args.n_tokens + chunk_size - 1) / chunk_size;

    // Work per chunk
    let cols_per_chunk = (args.out_features + nchunk0 - 1) / nchunk0;
    let tokens_per_chunk = (args.n_tokens + nchunk1 - 1) / nchunk1;

    // Weight blocks accessed per chunk
    let col_groups_per_chunk = cols_per_chunk / 8;
    let weight_blocks_per_chunk = col_groups_per_chunk * nb;

    // Input blocks accessed per chunk
    let token_groups_per_chunk = tokens_per_chunk / 4;
    let input_blocks_per_chunk = token_groups_per_chunk * nb;

    // Memory touched per chunk
    let weight_per_chunk = weight_blocks_per_chunk * q5k_block_size;
    let input_per_chunk = input_blocks_per_chunk * q8k_block_size;
    let output_per_chunk = tokens_per_chunk * cols_per_chunk * 4;
    let total_per_chunk = weight_per_chunk + input_per_chunk + output_per_chunk;

    println!("=== Chunk Analysis ===");
    println!("Chunk size: {}", chunk_size);
    println!("nchunk0 (columns): {}", nchunk0);
    println!("nchunk1 (tokens): {}", nchunk1);
    println!("Total chunks: {}", nchunk0 * nchunk1);
    println!();
    println!("Columns per chunk: {}", cols_per_chunk);
    println!("Tokens per chunk: {}", tokens_per_chunk);
    println!();
    println!(
        "Weight per chunk: {} KB ({} blocks)",
        weight_per_chunk / 1024,
        weight_blocks_per_chunk
    );
    println!(
        "Input per chunk: {} KB ({} blocks)",
        input_per_chunk / 1024,
        input_blocks_per_chunk
    );
    println!("Output per chunk: {} KB", output_per_chunk / 1024);
    println!("Total per chunk: {} KB", total_per_chunk / 1024);
    println!();

    // Cache fitting analysis
    println!("=== Cache Fitting ===");
    println!("Weight per chunk fits in L1: {}", weight_per_chunk < l1_size);
    println!("Total per chunk fits in L1: {}", total_per_chunk < l1_size);
    println!("Total per chunk fits in L2: {}", total_per_chunk < l2_size);
    println!();

    // Multi-threading cache contention
    let n_active_threads = args.n_threads.min(nchunk0 * nchunk1);
    let working_set_per_thread = total_per_chunk;
    let total_working_set = working_set_per_thread * n_active_threads;

    println!("=== Multi-threading Analysis ===");
    println!("Active threads: {}", n_active_threads);
    println!("Working set per thread: {} KB", working_set_per_thread / 1024);
    println!(
        "Total working set: {} MB",
        total_working_set as f64 / (1024.0 * 1024.0)
    );
    println!("Fits in L3: {}", total_working_set < l3_size);
    println!();

    // Estimate cache reuse
    // K dimension reuse: each K block is used by multiple (col_groups × token_groups)
    // With nb = 6 (1536/256), each K block is used by:
    let col_groups_total = args.out_features / 8;
    let token_groups_total = args.n_tokens / 4;
    let k_reuse = col_groups_total as f64 * token_groups_total as f64
        / (nchunk0 * nchunk1) as f64;

    println!("=== Reuse Analysis ===");
    println!("K blocks (nb): {}", nb);
    println!("Column groups total: {}", col_groups_total);
    println!("Token groups total: {}", token_groups_total);
    println!("Estimated K block reuse factor: {:.1}x", k_reuse);
    println!();

    // Memory bandwidth analysis
    // With interleaved format, we access:
    // - weight[col_group * nb + b] for each (col_group, b)
    // - input[token_group * nb + b] for each (token_group, b)
    // Both are sequential within the b loop

    println!("=== Memory Access Pattern ===");
    println!("Weight access: Sequential within K loop (good)");
    println!("Input access: Sequential within K loop (good)");
    println!("Output access: Row-major, sequential (good)");
    println!();

    // Potential issues
    println!("=== Potential Issues ===");
    if weight_per_chunk > l1_size {
        println!(
            "⚠️  Weight per chunk exceeds L1 cache - may cause cache thrashing"
        );
    }
    if total_working_set > l3_size {
        println!(
            "⚠️  Total working set exceeds L3 cache - threads will compete for memory"
        );
    }

    // Compute vs memory bound
    let flops_per_chunk =
        2 * cols_per_chunk * args.in_features * tokens_per_chunk;
    let bytes_per_chunk = total_per_chunk;
    let arithmetic_intensity = flops_per_chunk as f64 / bytes_per_chunk as f64;

    println!("=== Arithmetic Intensity ===");
    println!("FLOPS per chunk: {:.2e}", flops_per_chunk as f64);
    println!("Bytes per chunk: {:.2e}", bytes_per_chunk as f64);
    println!("Arithmetic intensity: {:.1} FLOPS/byte", arithmetic_intensity);
    println!();

    // Roofline threshold
    let peak_bandwidth_gbs = 400.0; // M1 Max
    let peak_gflops = 2500.0; // M1 Max CPU
    let roofline_threshold = peak_gflops / peak_bandwidth_gbs; // FLOPS/byte

    println!("Roofline threshold: {:.1} FLOPS/byte", roofline_threshold);
    if arithmetic_intensity > roofline_threshold {
        println!("Status: Compute bound (AI > roofline)");
    } else {
        println!("Status: Memory bound (AI < roofline)");
    }

    // Cache miss estimation
    // Assume each weight block is loaded once per use
    // If L1 cannot hold weight_per_chunk, we get L1 misses
    let weight_blocks_per_l1 = l1_size / q5k_block_size;
    let l1_miss_rate = if weight_blocks_per_chunk > weight_blocks_per_l1 {
        1.0 - (weight_blocks_per_l1 as f64 / weight_blocks_per_chunk as f64)
    } else {
        0.0
    };

    println!();
    println!("=== Cache Miss Estimation ===");
    println!("Weight blocks that fit in L1: {}", weight_blocks_per_l1);
    println!("Weight blocks needed per chunk: {}", weight_blocks_per_chunk);
    println!("Estimated L1 miss rate: {:.1}%", l1_miss_rate * 100.0);
}
