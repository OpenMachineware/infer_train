// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

use clap::{Parser, Subcommand};
use infer_train::inference::{ForwardExecutor, SimpleModel};
use infer_train::model::GGUFFile;
use infer_train::tokenizer::{ChatMessage, ChatTemplate, create_tokenizer};
use infer_train::types::KvCacheType;
use std::io::{self, Write};

#[derive(Parser, Debug)]
#[command(name = "infer_train")]
#[command(about = "Unified inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// CLI inference mode
    Cli {
        /// Path to GGUF model file
        #[arg(short, long)]
        model: String,

        /// Prompt to generate (if not provided, enters interactive mode)
        #[arg(short, long)]
        prompt: Option<String>,

        /// System prompt
        #[arg(short, long, default_value = "You are a helpful assistant.")]
        system: String,

        /// Maximum tokens to generate
        #[arg(long, default_value = "128")]
        max_tokens: usize,

        /// Temperature for sampling
        #[arg(short, long, default_value = "0.7")]
        temperature: f32,

        /// KV cache type: f16 (default) or q8_0
        #[arg(long, default_value = "f16")]
        kv_type: String,

        /// Show tensor summary
        #[arg(long)]
        show_tensors: bool,

        /// Disable chat template, use raw prompt directly
        #[arg(long)]
        no_chat_template: bool,
    },
}

fn main() {
    // Initialize logger (only in debug-log feature)
    #[cfg(feature = "debug-log")]
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("debug"),
    )
    .init();

    if let Err(e) = run() {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Cli {
            model,
            prompt,
            system,
            max_tokens,
            temperature,
            kv_type,
            show_tensors,
            no_chat_template,
        } => run_cli(
            &model,
            prompt.as_deref(),
            &system,
            max_tokens,
            temperature,
            &kv_type,
            show_tensors,
            no_chat_template,
        ),
    }
}

fn run_cli(
    model_path: &str,
    prompt: Option<&str>,
    system: &str,
    max_tokens: usize,
    temperature: f32,
    kv_type: &str,
    show_tensors: bool,
    no_chat_template: bool,
) -> Result<(), String> {
    println!("infer_train - unified inference engine");
    println!("Loading model: {}", model_path);

    // Parse KV cache type
    let kv_cache_type = KvCacheType::from_str(kv_type).ok_or_else(|| {
        format!("Invalid KV cache type: {}. Use 'f16' or 'q8_0'", kv_type)
    })?;
    println!("KV cache type: {:?}", kv_cache_type);

    // Load GGUF file for tokenizer
    let gguf = GGUFFile::load(model_path)?;
    print_model_info(&gguf);

    // Print weight dimensions for verification
    print_weight_dimensions(&gguf);

    // Create tokenizer
    let meta = gguf.tokenizer_metadata()?;
    let tokenizer = create_tokenizer(meta).map_err(|e| e.to_string())?;

    // Load model with backend
    println!("\n=== Loading Model with Backend ===");
    let model = SimpleModel::load(model_path, tokenizer)?;

    // Print model config
    let config = model.config();
    println!("Layers: {}", config.n_layers);
    println!("Hidden size: {}", config.hidden_size);
    println!("Heads: {} (KV: {})", config.n_heads, config.n_kv_heads);
    println!("Head dim: {}", config.head_dim());
    println!("Vocab size: {}", config.vocab_size);
    println!("Intermediate: {}", config.intermediate_size);
    println!("Context length: {}", config.context_length);

    // Show tensor summary if requested
    if show_tensors {
        model.print_tensor_summary();
    }

    // Get chat template
    let chat_template_str = gguf.kv.iter().find_map(|(key, value)| {
        if key == "tokenizer.chat_template" {
            if let infer_train::model::GGUFValue::String(s) = value {
                return Some(s.clone());
            }
        }
        None
    });

    let chat_template = if let Some(template_str) = chat_template_str {
        println!("Chat template found ({} chars)", template_str.len());
        Some(ChatTemplate::new(&template_str)?)
    } else {
        println!("No chat template found in model");
        None
    };

    // Run inference loop
    if let Some(prompt) = prompt {
        run_single_prompt(
            model,
            chat_template.as_ref(),
            system,
            prompt,
            max_tokens,
            temperature,
            kv_cache_type,
            no_chat_template,
        )?;
    } else {
        run_interactive(
            model,
            chat_template.as_ref(),
            system,
            max_tokens,
            temperature,
            kv_cache_type,
        )?;
    }

    Ok(())
}

fn print_model_info(gguf: &GGUFFile) {
    println!("\n=== Model Info ===");
    println!("GGUF version: {}", gguf.version);
    println!("Number of tensors: {}", gguf.tensors.len());
    println!("Number of KV pairs: {}", gguf.kv.len());

    // Print some key metadata
    let keys_to_show = [
        "general.name",
        "general.architecture",
        "general.quantization_type",
        "general.file_type",
    ];

    for key in &keys_to_show {
        if let Some(value) = gguf.kv.get(*key) {
            println!("{}: {:?}", key, value);
        }
    }

    // Count tensor types
    let mut quant_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for tensor in &gguf.tensors {
        let qname = format!("{:?}", tensor.quant_type);
        *quant_counts.entry(qname).or_insert(0) += 1;
    }

    println!("\nQuantization types:");
    for (qname, count) in &quant_counts {
        println!("  {}: {} tensors", qname, count);
    }
}

fn print_weight_dimensions(gguf: &GGUFFile) {
    println!("\n=== Weight Dimension Analysis ===");

    // Key weight patterns to check
    let key_patterns = [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "output.weight",
        "token_embd.weight",
    ];

    for pattern in &key_patterns {
        if let Some(tensor) = gguf.tensors.iter().find(|t| t.name == *pattern) {
            println!(
                "  {}: dims={:?} (format: [dim0, dim1, ...])",
                pattern, tensor.dims
            );
            if tensor.dims.len() == 2 {
                println!(
                    "    -> Memory layout: [{}, {}]",
                    tensor.dims[0], tensor.dims[1]
                );
            } else if tensor.dims.len() == 1 {
                println!("    -> Vector: [{}]", tensor.dims[0]);
            }
        }
    }

    // Check if weights are transposed by comparing with model config
    if let Some(attn_q) =
        gguf.tensors.iter().find(|t| t.name == "blk.0.attn_q.weight")
    {
        if let Some(ffn_gate) =
            gguf.tensors.iter().find(|t| t.name == "blk.0.ffn_gate.weight")
        {
            println!("\n  Transposition Analysis:");
            if attn_q.dims.len() == 2 {
                println!(
                    "    attn_q: [{}, {}] - if dim[0] < dim[1], likely transposed",
                    attn_q.dims[0], attn_q.dims[1]
                );
            }
            if ffn_gate.dims.len() == 2 {
                println!(
                    "    ffn_gate: [{}, {}] - if dim[0] > dim[1], likely normal",
                    ffn_gate.dims[0], ffn_gate.dims[1]
                );
            }
        }
    }
}

fn run_single_prompt(
    model: SimpleModel,
    chat_template: Option<&ChatTemplate>,
    system: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    kv_cache_type: KvCacheType,
    no_chat_template: bool,
) -> Result<(), String> {
    println!("\n=== Processing Prompt ===");
    println!("System: {}", system);
    println!("User: {}", prompt);
    println!("KV cache type: {:?}", kv_cache_type);

    // Apply chat template or use raw prompt
    let prompt_text = if no_chat_template {
        // Raw prompt mode: use prompt directly without chat template
        prompt.to_string()
    } else if let Some(ct) = chat_template {
        // Apply chat template with system + user messages
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: system.to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            },
        ];
        ct.apply_with_options(&messages, true)?
    } else {
        // No chat template available, use simple format
        format!("System: {}\nUser: {}\nAssistant:", system, prompt)
    };

    // Create forward executor first (takes ownership of model)
    let mut executor = ForwardExecutor::new_with_kv_type(model, kv_cache_type);

    // Get tokenizer and tokenize
    let tokens = {
        let tokenizer = executor.model.tokenizer();
        let tokens =
            tokenizer.encode(&prompt_text).map_err(|e| e.to_string())?;
        eprintln!("\n=== Full prompt text ===");
        eprintln!("{}", prompt_text);
        eprintln!("=== End prompt text ===");
        eprintln!("Prompt tokens count: {}", tokens.len());
        tokens
    };

    // Generate (mutable borrow)
    println!("\n=== Generating ===");
    let output_tokens = executor.generate(&tokens, max_tokens, temperature);

    // Debug: print generated tokens and logits
    let new_tokens = &output_tokens[tokens.len()..];
    println!("Generated {} tokens: {:?}", new_tokens.len(), new_tokens);

    // Print logits stats
    let logits = &executor.logits_buf;
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let min_logit = logits.iter().cloned().fold(f32::INFINITY, f32::min);
    println!(
        "Final logits: min={}, max={}, len={}",
        min_logit,
        max_logit,
        logits.len()
    );

    // Find top 5 tokens
    let mut sorted_logits: Vec<(usize, f32)> =
        logits.iter().cloned().enumerate().collect();
    sorted_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("Top 5 tokens:");
    for (i, score) in sorted_logits.iter().take(5) {
        println!("  token {}: score={:.4}", i, score);
    }

    // Decode after mutable borrow ends
    let new_text = {
        let tokenizer = executor.model.tokenizer();
        tokenizer.decode(new_tokens).map_err(|e| e.to_string())?
    };

    println!("\nAssistant: {}", new_text);

    Ok(())
}

fn run_interactive(
    model: SimpleModel,
    chat_template: Option<&ChatTemplate>,
    system: &str,
    max_tokens: usize,
    temperature: f32,
    kv_cache_type: KvCacheType,
) -> Result<(), String> {
    println!("\n=== Interactive Mode ===");
    println!("System: {}", system);
    println!("KV cache type: {:?}", kv_cache_type);
    println!(
        "Type 'quit' to exit, 'clear' to clear history, 'info' for model info.\n"
    );

    let mut executor = ForwardExecutor::new_with_kv_type(model, kv_cache_type);

    let mut history: Vec<ChatMessage> = vec![ChatMessage {
        role: "system".to_string(),
        content: system.to_string(),
    }];

    loop {
        print!("User: ");
        io::stdout().flush().map_err(|e| e.to_string())?;

        let mut input = String::new();
        io::stdin().read_line(&mut input).map_err(|e| e.to_string())?;
        let input = input.trim();

        if input == "quit" {
            break;
        }
        if input == "clear" {
            history = vec![ChatMessage {
                role: "system".to_string(),
                content: system.to_string(),
            }];
            // Reset executor (clears KV cache)
            executor.reset();
            println!("History cleared.\n");
            continue;
        }
        if input == "info" {
            println!("Model config: {:?}", executor.model.config());
            continue;
        }

        if input.is_empty() {
            continue;
        }

        // Add to history
        history.push(ChatMessage {
            role: "user".to_string(),
            content: input.to_string(),
        });

        // Apply chat template
        let prompt_text = if let Some(ct) = chat_template {
            ct.apply_with_options(&history, true)?
        } else {
            let mut s = String::new();
            for msg in &history {
                s.push_str(&format!("{}: {}\n", msg.role, msg.content));
            }
            s.push_str("Assistant:");
            s
        };

        // Tokenize
        let tokens = {
            let tokenizer = executor.model.tokenizer();
            tokenizer.encode(&prompt_text).map_err(|e| e.to_string())?
        };

        // Generate
        let output_tokens = executor.generate(&tokens, max_tokens, temperature);

        // Decode new tokens
        let new_tokens = &output_tokens[tokens.len()..];
        let response = {
            let tokenizer = executor.model.tokenizer();
            tokenizer.decode(new_tokens).map_err(|e| e.to_string())?
        };

        println!("Assistant: {}\n", response);

        // Add response to history
        history.push(ChatMessage {
            role: "assistant".to_string(),
            content: response,
        });
    }

    println!("Goodbye!");
    Ok(())
}
