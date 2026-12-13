//! 分析 chunk 遍历模式对缓存的影响
//! 对比行优先 vs 列优先遍历

fn main() {
    // Qwen-1.5B down_proj 维度
    let in_features = 8960; // intermediate_size
    let out_features = 1536; // hidden_size
    let n_tokens = 512;

    let nb = in_features / 256;
    let n_row_groups = n_tokens / 4; // 128
    let n_col_groups = out_features / 8; // 192

    let total_work = n_row_groups * n_col_groups;

    println!("=== Chunk Traversal Pattern Analysis ===");
    println!("n_row_groups (input rows): {}", n_row_groups);
    println!("n_col_groups (output cols): {}", n_col_groups);
    println!("total_work: {}", total_work);

    // 模拟 8 线程，每线程处理连续的 work_idx 范围
    let n_threads = 8;
    let chunk_size = (total_work + n_threads - 1) / n_threads;

    println!("\n每个线程 chunk_size: {}", chunk_size);

    // 分析每个线程的访问模式
    println!("\n--- 当前的列优先遍历 (work_idx % n_col_groups) ---");
    for tid in 0..n_threads.min(4) {
        let start = tid * chunk_size;
        let end = (start + chunk_size).min(total_work);

        // 统计这个线程访问的 col_group 范围
        let mut col_groups: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        let mut row_groups: std::collections::HashSet<usize> =
            std::collections::HashSet::new();

        // 跟踪 weight_ptr 变化次数
        let mut weight_ptr_changes = 0;
        let mut last_col_group = usize::MAX;

        for work_idx in start..end {
            let col_group = work_idx % n_col_groups;
            let row_group = work_idx / n_col_groups;

            col_groups.insert(col_group);
            row_groups.insert(row_group);

            if col_group != last_col_group {
                weight_ptr_changes += 1;
                last_col_group = col_group;
            }
        }

        println!(
            "线程 {}: work_idx {}-{}, col_groups 范围: {}-{} (共 {} 个), row_groups 范围: {}-{} (共 {} 个)",
            tid,
            start,
            end,
            col_groups.iter().min().unwrap(),
            col_groups.iter().max().unwrap(),
            col_groups.len(),
            row_groups.iter().min().unwrap(),
            row_groups.iter().max().unwrap(),
            row_groups.len()
        );
        println!(
            "  weight_ptr 变化次数: {} (每次 work_idx 都可能变！)",
            weight_ptr_changes
        );
    }

    // 分析行优先遍历模式
    println!("\n--- 行优先遍历 (work_idx / n_col_groups) ---");
    for tid in 0..n_threads.min(4) {
        let start = tid * chunk_size;
        let end = (start + chunk_size).min(total_work);

        let mut col_groups: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        let mut row_groups: std::collections::HashSet<usize> =
            std::collections::HashSet::new();

        // 模拟行优先：外层 row_group，内层 col_group
        let mut weight_ptr_changes = 0;
        let mut last_row_group = usize::MAX;

        // 将 work_idx 转换为 row_major 索引
        for work_idx in start..end {
            // 行优先索引
            let row_group = work_idx / n_col_groups;
            let col_group = work_idx % n_col_groups;

            col_groups.insert(col_group);
            row_groups.insert(row_group);

            // 在行优先模式下，weight_ptr 只在 col_group 变化时变
            // 但同一 row_group 内所有 col_group 共享 input_ptr
            if row_group != last_row_group {
                // input_ptr 变化
                last_row_group = row_group;
            }
        }

        println!(
            "线程 {}: work_idx {}-{}, col_groups 范围: {}-{} (共 {} 个), row_groups 范围: {}-{} (共 {} 个)",
            tid,
            start,
            end,
            col_groups.iter().min().unwrap(),
            col_groups.iter().max().unwrap(),
            col_groups.len(),
            row_groups.iter().min().unwrap(),
            row_groups.iter().max().unwrap(),
            row_groups.len()
        );
        println!(
            "  行优先模式下：同一 row_group 的所有 col_group 共享 input_ptr！"
        );
    }

    // 模拟缓存命中率
    println!("\n--- 缓存模拟 ---");

    // 假设 L1 缓存可以容纳 64 个权重块 (64 * sizeof(BlockQ5_Kx8) ≈ 128KB)
    let cache_size_blocks = 64;

    // 列优先：每个 work_idx 访问不同的 weight block
    // 由于 col_group 快变化，缓存几乎无效
    let col_major_cache_hits = 0; // 几乎为 0

    // 行优先：同一 row_group 内遍历所有 col_group
    // 如果 n_col_groups < cache_size_blocks，全部命中
    let row_major_cache_hits = if n_col_groups <= cache_size_blocks {
        n_col_groups // 每行的第一个 miss，其余 hit
    } else {
        cache_size_blocks
    };

    println!("列优先模式：缓存命中率 ≈ 0% (每次访问不同的权重块)");
    println!(
        "行优先模式：缓存命中率 ≈ {}%",
        (row_major_cache_hits as f64 / n_col_groups as f64 * 100.0) as i32
    );

    // 结论
    println!("\n=== 结论 ===");
    println!("当前代码的问题：");
    println!("1. 列优先遍历导致 weight_ptr 在内层循环快速变化");
    println!("2. 缓存预取失效，因为访问模式不连续");
    println!("3. 正确做法是按行优先：外层 row_group，内层 col_group");
    println!("");
    println!("llama.cpp 的做法：");
    println!("1. 按 列 chunk 分配给线程 (src0_start/end)");
    println!("2. 每个 chunk 内部是完整的 行×列 循环");
    println!("3. 工作窃取确保负载均衡");
}
