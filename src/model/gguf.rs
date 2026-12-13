// SPDX-License-Identifier: Apache-2.0-or-later
// Copyright 2026 Jia Liu

// GGUF file format parser
//
// GGUF binary format structure:
// 1. Magic "GGUF" (4 bytes)
// 2. Version (uint32)
// 3. Number of tensors (int64)
// 4. Number of KV pairs (int64)
// 5. KV pairs
// 6. Tensor info
// 7. Tensor data (aligned)

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use memmap2::Mmap;

use crate::types::QuantType;

// GGUF magic number
const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian

// Default alignment for tensor data
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

// GGUF value types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum GGUFType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

// GGUF value
#[derive(Debug, Clone)]
pub enum GGUFValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(GGUFArrayType, Vec<GGUFValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

// Array element type (for GGUFValue::Array)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GGUFArrayType(pub GGUFType);

// Tensor metadata
#[derive(Debug, Clone)]
pub struct GGUFTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub quant_type: QuantType,
    pub offset: u64,
    /// Strides in bytes for each dimension (GGML nb[] array)
    /// strides[0] = block size
    /// strides[i] = strides[i-1] * (dims[i-1] / block_elements)
    pub strides: Vec<u64>,
}

// Parsed GGUF file
#[derive(Debug)]
pub struct GGUFFile {
    pub version: u32,
    pub alignment: u64,
    pub kv: HashMap<String, GGUFValue>,
    pub tensors: Vec<GGUFTensorInfo>,
    pub data_offset: u64,
    /// Memory-mapped tensor data (avoids copying entire model into heap)
    /// File is kept open to maintain the mmap
    #[cfg(target_os = "macos")]
    pub data: Mmap,
    #[cfg(not(target_os = "macos"))]
    pub data: Vec<u8>,
    #[cfg(target_os = "macos")]
    _file: Option<File>,
}

impl GGUFFile {
    /// Parse a GGUF file from path
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let file = File::open(path)
            .map_err(|e| format!("Failed to open {}: {}", path.display(), e))?;

        #[cfg(target_os = "macos")]
        {
            // Parse header using BufReader
            let mut reader = BufReader::new(&file);
            let (version, alignment, kv, tensors, data_offset) =
                Self::parse_header(&mut reader)?;

            // Create mmap for tensor data
            let mmap = unsafe { Mmap::map(&file) }
                .map_err(|e| format!("Failed to mmap file: {}", e))?;

            Ok(GGUFFile {
                version,
                alignment,
                kv,
                tensors,
                data_offset,
                data: mmap,
                _file: Some(file),
            })
        }

        #[cfg(not(target_os = "macos"))]
        {
            let mut reader = BufReader::new(file);
            Self::parse(&mut reader)
        }
    }

    /// Parse header only (for mmap implementation)
    fn parse_header<R: Read + Seek>(
        reader: &mut R,
    ) -> Result<
        (u32, u64, HashMap<String, GGUFValue>, Vec<GGUFTensorInfo>, u64),
        String,
    > {
        // 1. Magic
        let magic = read_u32(reader)?;
        if magic != GGUF_MAGIC {
            return Err(format!(
                "Invalid GGUF magic: expected 0x{:08x}, got 0x{:08x}",
                GGUF_MAGIC, magic
            ));
        }

        // 2. Version
        let version = read_u32(reader)?;

        // 3. Number of tensors
        let n_tensors = read_i64(reader)? as usize;

        // 4. Number of KV pairs
        let n_kv = read_i64(reader)? as usize;

        // 5. Parse KV pairs
        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = read_string(reader)?;
            let value = read_value(reader)?;
            kv.insert(key, value);
        }

        // Get alignment from metadata
        let alignment = match kv.get("general.alignment") {
            Some(GGUFValue::Uint32(v)) => *v as u64,
            Some(GGUFValue::Int32(v)) => *v as u64,
            Some(GGUFValue::Uint64(v)) => *v,
            Some(GGUFValue::Int64(v)) => *v as u64,
            _ => GGUF_DEFAULT_ALIGNMENT,
        };

        // 6. Parse tensor info
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_string(reader)?;
            let n_dims = read_u32(reader)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_i64(reader)? as u64);
            }
            let quant_type = read_quant_type(reader)?;
            let offset = read_u64(reader)?;

            // Calculate strides (GGML nb[] array)
            let block_size = quant_type.block_size() as u64;
            let block_elements = quant_type.block_elements() as u64;

            let mut strides = Vec::with_capacity(n_dims);
            if dims.is_empty() {
                strides.push(block_size);
            } else {
                strides.push(block_size);
                for i in 1..n_dims {
                    let prev_dim = dims[i - 1];
                    let stride = if block_elements > 1 {
                        strides[i - 1]
                            * ((prev_dim + block_elements - 1) / block_elements)
                    } else {
                        strides[i - 1] * prev_dim
                    };
                    strides.push(stride);
                }
            }

            tensors.push(GGUFTensorInfo {
                name,
                dims,
                quant_type,
                offset,
                strides,
            });
        }

        // Calculate data offset (aligned)
        let current_pos = reader
            .stream_position()
            .map_err(|e| format!("Stream position error: {}", e))?;
        let data_offset = align_to(current_pos, alignment);

        Ok((version, alignment, kv, tensors, data_offset))
    }

    /// Parse GGUF from reader (non-macOS fallback)
    #[cfg(not(target_os = "macos"))]
    pub fn parse<R: Read + Seek>(reader: &mut R) -> Result<Self, String> {
        // 1. Magic
        let magic = read_u32(reader)?;
        if magic != GGUF_MAGIC {
            return Err(format!(
                "Invalid GGUF magic: expected 0x{:08x}, got 0x{:08x}",
                GGUF_MAGIC, magic
            ));
        }

        // 2. Version
        let version = read_u32(reader)?;

        // 3. Number of tensors
        let n_tensors = read_i64(reader)? as usize;

        // 4. Number of KV pairs
        let n_kv = read_i64(reader)? as usize;

        // 5. Parse KV pairs
        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = read_string(reader)?;
            let value = read_value(reader)?;
            kv.insert(key, value);
        }

        // Get alignment from metadata
        let alignment = match kv.get("general.alignment") {
            Some(GGUFValue::Uint32(v)) => *v as u64,
            Some(GGUFValue::Int32(v)) => *v as u64,
            Some(GGUFValue::Uint64(v)) => *v,
            Some(GGUFValue::Int64(v)) => *v as u64,
            _ => GGUF_DEFAULT_ALIGNMENT,
        };

        // 6. Parse tensor info
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_string(reader)?;
            let n_dims = read_u32(reader)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_i64(reader)? as u64);
            }
            let quant_type = read_quant_type(reader)?;
            let offset = read_u64(reader)?;

            // Calculate strides (GGML nb[] array)
            // nb[0] = block_size
            // nb[i] = nb[i-1] * (ne[i-1] / blck_size) for quantized, or nb[i-1] * ne[i-1] for f32/f16
            let block_size = quant_type.block_size() as u64;
            let block_elements = quant_type.block_elements() as u64;

            let mut strides = Vec::with_capacity(n_dims);
            if dims.is_empty() {
                strides.push(block_size);
            } else {
                strides.push(block_size);
                for i in 1..n_dims {
                    // For quantized types: nb[i] = nb[i-1] * ceil(ne[i-1] / blck_size)
                    // For unquantized: nb[i] = nb[i-1] * ne[i-1]
                    let prev_dim = dims[i - 1];
                    let stride = if block_elements > 1 {
                        // Quantized: need to account for block alignment
                        strides[i - 1]
                            * ((prev_dim + block_elements - 1) / block_elements)
                    } else {
                        strides[i - 1] * prev_dim
                    };
                    strides.push(stride);
                }
            }

            tensors.push(GGUFTensorInfo {
                name,
                dims,
                quant_type,
                offset,
                strides,
            });
        }

        // Calculate data offset (aligned)
        let current_pos = reader
            .stream_position()
            .map_err(|e| format!("Stream position error: {}", e))?;
        let data_offset = align_to(current_pos, alignment);

        // Read tensor data
        reader
            .seek(SeekFrom::Start(data_offset))
            .map_err(|e| format!("Seek error: {}", e))?;
        let data_len = reader
            .seek(SeekFrom::End(0))
            .map_err(|e| format!("Seek error: {}", e))?
            as usize
            - data_offset as usize;
        reader
            .seek(SeekFrom::Start(data_offset))
            .map_err(|e| format!("Seek error: {}", e))?;

        let mut data = vec![0u8; data_len];
        reader
            .read_exact(&mut data)
            .map_err(|e| format!("Read tensor data error: {}", e))?;

        Ok(GGUFFile {
            version,
            alignment,
            kv,
            tensors,
            data_offset,
            data,
            #[cfg(target_os = "macos")]
            _file: None,
        })
    }

    /// Get a metadata value by key
    pub fn get_meta<T: FromGGUFValue>(&self, key: &str) -> Option<T> {
        self.kv.get(key).and_then(|v| T::from_gguf(v))
    }

    /// Get tensor data slice by name
    pub fn get_tensor_data(&self, name: &str) -> Option<&[u8]> {
        for tensor in &self.tensors {
            if tensor.name == name {
                let size = Self::tensor_size(tensor);

                #[cfg(target_os = "macos")]
                {
                    // For mmap: data is the entire file, so add data_offset
                    let start =
                        tensor.offset as usize + self.data_offset as usize;
                    if start + size > self.data.len() {
                        eprintln!(
                            "[GGUF-ERROR] Tensor {} offset {} + size {} exceeds data len {}",
                            tensor.name,
                            start,
                            size,
                            self.data.len()
                        );
                        return None;
                    }
                    return Some(&self.data[start..start + size]);
                }

                #[cfg(not(target_os = "macos"))]
                {
                    // For Vec<u8>: data is just tensor data section, offset is relative
                    let start = tensor.offset as usize;
                    if start + size > self.data.len() {
                        eprintln!(
                            "[GGUF-ERROR] Tensor {} offset {} + size {} exceeds data len {}",
                            tensor.name,
                            tensor.offset,
                            size,
                            self.data.len()
                        );
                        return None;
                    }
                    return Some(&self.data[start..start + size]);
                }
            }
        }
        None
    }

    /// Calculate tensor size in bytes
    pub fn tensor_size(tensor: &GGUFTensorInfo) -> usize {
        use crate::types::{QK_K, QK4_0, QK8_0};

        let n_elements: u64 = tensor.dims.iter().product();

        match tensor.quant_type {
            QuantType::F32 => (n_elements * 4) as usize,
            QuantType::F16 | QuantType::BF16 => (n_elements * 2) as usize,

            // Q4_0: 18 bytes per 32 elements
            QuantType::Q4_0 => {
                let n_blocks = (n_elements + QK4_0 as u64 - 1) / QK4_0 as u64;
                (n_blocks * 18) as usize
            }
            // Q4_1: 20 bytes per 32 elements
            QuantType::Q4_1 => {
                let n_blocks = (n_elements + QK4_0 as u64 - 1) / QK4_0 as u64;
                (n_blocks * 20) as usize
            }
            // Q5_0: 22 bytes per 32 elements
            QuantType::Q5_0 => {
                let n_blocks = (n_elements + QK4_0 as u64 - 1) / QK4_0 as u64;
                (n_blocks * 22) as usize
            }
            // Q5_1: 24 bytes per 32 elements
            QuantType::Q5_1 => {
                let n_blocks = (n_elements + QK4_0 as u64 - 1) / QK4_0 as u64;
                (n_blocks * 24) as usize
            }
            // Q8_0: 34 bytes per 32 elements
            QuantType::Q8_0 => {
                let n_blocks = (n_elements + QK8_0 as u64 - 1) / QK8_0 as u64;
                (n_blocks * 34) as usize
            }
            // Q8_1: 36 bytes per 32 elements
            QuantType::Q8_1 => {
                let n_blocks = (n_elements + QK8_0 as u64 - 1) / QK8_0 as u64;
                (n_blocks * 36) as usize
            }

            // K-quant formats (256 elements per block)
            // Q4_K: 144 bytes per 256 elements
            QuantType::Q4_K => {
                let n_blocks = (n_elements + QK_K as u64 - 1) / QK_K as u64;
                (n_blocks * 144) as usize
            }
            // Q5_K: 176 bytes per 256 elements
            QuantType::Q5_K => {
                let n_blocks = (n_elements + QK_K as u64 - 1) / QK_K as u64;
                (n_blocks * 176) as usize
            }
            // Q6_K: 210 bytes per 256 elements
            QuantType::Q6_K => {
                let n_blocks = (n_elements + QK_K as u64 - 1) / QK_K as u64;
                (n_blocks * 210) as usize
            }
            // Q8_K: 292 bytes per 256 elements
            QuantType::Q8_K => {
                let n_blocks = (n_elements + QK_K as u64 - 1) / QK_K as u64;
                (n_blocks * 292) as usize
            }

            // IQ formats (256 elements per block)
            // IQ4_XS: 136 bytes per 256 elements
            QuantType::IQ4_XS => {
                let n_blocks = (n_elements + QK_K as u64 - 1) / QK_K as u64;
                (n_blocks * 136) as usize
            }
            // IQ4_NL: 18 bytes per 32 elements (same as Q4_0)
            QuantType::IQ4_NL => {
                let n_blocks = (n_elements + QK4_0 as u64 - 1) / QK4_0 as u64;
                (n_blocks * 18) as usize
            }

            // Fallback for unsupported types
            _ => (n_elements) as usize,
        }
    }
}

// Helper functions

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).map_err(|e| format!("Read error: {}", e))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i64<R: Read>(reader: &mut R) -> Result<i64, String> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).map_err(|e| format!("Read error: {}", e))?;
    Ok(i64::from_le_bytes(buf))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).map_err(|e| format!("Read error: {}", e))?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string<R: Read>(reader: &mut R) -> Result<String, String> {
    let len = read_u64(reader)? as usize;
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Read string error: {}", e))?;
    String::from_utf8(buf).map_err(|e| format!("Invalid UTF-8 string: {}", e))
}

fn read_value<R: Read>(reader: &mut R) -> Result<GGUFValue, String> {
    let type_id = read_i32(reader)?;
    let gguf_type = GGUFType::try_from(type_id)?;
    match gguf_type {
        GGUFType::Uint8 => {
            let mut buf = [0u8; 1];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint8(buf[0]))
        }
        GGUFType::Int8 => {
            let mut buf = [0u8; 1];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int8(buf[0] as i8))
        }
        GGUFType::Uint16 => {
            let mut buf = [0u8; 2];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint16(u16::from_le_bytes(buf)))
        }
        GGUFType::Int16 => {
            let mut buf = [0u8; 2];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int16(i16::from_le_bytes(buf)))
        }
        GGUFType::Uint32 => {
            let mut buf = [0u8; 4];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint32(u32::from_le_bytes(buf)))
        }
        GGUFType::Int32 => {
            let mut buf = [0u8; 4];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int32(i32::from_le_bytes(buf)))
        }
        GGUFType::Float32 => {
            let mut buf = [0u8; 4];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Float32(f32::from_le_bytes(buf)))
        }
        GGUFType::Bool => {
            let mut buf = [0u8; 1];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Bool(buf[0] != 0))
        }
        GGUFType::String => {
            let s = read_string(reader)?;
            Ok(GGUFValue::String(s))
        }
        GGUFType::Array => {
            let elem_type_id = read_i32(reader)?;
            let elem_type = GGUFType::try_from(elem_type_id)?;
            let n = read_u64(reader)? as usize;
            let mut elements = Vec::with_capacity(n);
            for _ in 0..n {
                elements.push(read_value_of_type(reader, elem_type)?);
            }
            Ok(GGUFValue::Array(GGUFArrayType(elem_type), elements))
        }
        GGUFType::Uint64 => {
            let mut buf = [0u8; 8];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint64(u64::from_le_bytes(buf)))
        }
        GGUFType::Int64 => {
            let mut buf = [0u8; 8];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int64(i64::from_le_bytes(buf)))
        }
        GGUFType::Float64 => {
            let mut buf = [0u8; 8];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Float64(f64::from_le_bytes(buf)))
        }
    }
}

fn read_value_of_type<R: Read>(
    reader: &mut R,
    gguf_type: GGUFType,
) -> Result<GGUFValue, String> {
    match gguf_type {
        GGUFType::Uint8 => {
            let mut buf = [0u8; 1];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint8(buf[0]))
        }
        GGUFType::Int8 => {
            let mut buf = [0u8; 1];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int8(buf[0] as i8))
        }
        GGUFType::Uint16 => {
            let mut buf = [0u8; 2];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint16(u16::from_le_bytes(buf)))
        }
        GGUFType::Int16 => {
            let mut buf = [0u8; 2];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int16(i16::from_le_bytes(buf)))
        }
        GGUFType::Uint32 => {
            let mut buf = [0u8; 4];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint32(u32::from_le_bytes(buf)))
        }
        GGUFType::Int32 => {
            let mut buf = [0u8; 4];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int32(i32::from_le_bytes(buf)))
        }
        GGUFType::Float32 => {
            let mut buf = [0u8; 4];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Float32(f32::from_le_bytes(buf)))
        }
        GGUFType::Bool => {
            let mut buf = [0u8; 1];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Bool(buf[0] != 0))
        }
        GGUFType::String => {
            let s = read_string(reader)?;
            Ok(GGUFValue::String(s))
        }
        GGUFType::Uint64 => {
            let mut buf = [0u8; 8];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Uint64(u64::from_le_bytes(buf)))
        }
        GGUFType::Int64 => {
            let mut buf = [0u8; 8];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Int64(i64::from_le_bytes(buf)))
        }
        GGUFType::Float64 => {
            let mut buf = [0u8; 8];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            Ok(GGUFValue::Float64(f64::from_le_bytes(buf)))
        }
        _ => Err(format!("Unsupported array element type: {:?}", gguf_type)),
    }
}

fn read_i32<R: Read>(reader: &mut R) -> Result<i32, String> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).map_err(|e| format!("Read error: {}", e))?;
    Ok(i32::from_le_bytes(buf))
}

fn read_quant_type<R: Read>(reader: &mut R) -> Result<QuantType, String> {
    let type_id = read_i32(reader)?;
    QuantType::try_from(type_id)
}

fn align_to(offset: u64, alignment: u64) -> u64 {
    ((offset + alignment - 1) / alignment) * alignment
}

impl TryFrom<i32> for GGUFType {
    type Error = String;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(GGUFType::Uint8),
            1 => Ok(GGUFType::Int8),
            2 => Ok(GGUFType::Uint16),
            3 => Ok(GGUFType::Int16),
            4 => Ok(GGUFType::Uint32),
            5 => Ok(GGUFType::Int32),
            6 => Ok(GGUFType::Float32),
            7 => Ok(GGUFType::Bool),
            8 => Ok(GGUFType::String),
            9 => Ok(GGUFType::Array),
            10 => Ok(GGUFType::Uint64),
            11 => Ok(GGUFType::Int64),
            12 => Ok(GGUFType::Float64),
            _ => Err(format!("Unknown GGUF type: {}", value)),
        }
    }
}

// Trait for extracting typed values from GGUFValue
pub trait FromGGUFValue: Sized {
    fn from_gguf(value: &GGUFValue) -> Option<Self>;
}

impl FromGGUFValue for i32 {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Int32(v) => Some(*v),
            GGUFValue::Int64(v) => Some(*v as i32),
            _ => None,
        }
    }
}

impl FromGGUFValue for i64 {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Int32(v) => Some(*v as i64),
            GGUFValue::Int64(v) => Some(*v),
            _ => None,
        }
    }
}

impl FromGGUFValue for u32 {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Uint32(v) => Some(*v),
            GGUFValue::Int32(v) if *v >= 0 => Some(*v as u32),
            _ => None,
        }
    }
}

impl FromGGUFValue for u64 {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Uint32(v) => Some(*v as u64),
            GGUFValue::Uint64(v) => Some(*v),
            GGUFValue::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
}

impl FromGGUFValue for f32 {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Float32(v) => Some(*v),
            GGUFValue::Float64(v) => Some(*v as f32),
            _ => None,
        }
    }
}

impl FromGGUFValue for String {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::String(v) => Some(v.clone()),
            _ => None,
        }
    }
}

impl FromGGUFValue for bool {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

impl FromGGUFValue for Vec<String> {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Array(_, elements) => {
                let mut result = Vec::with_capacity(elements.len());
                for elem in elements {
                    match elem {
                        GGUFValue::String(s) => result.push(s.clone()),
                        _ => return None,
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }
}

impl FromGGUFValue for Vec<i32> {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Array(_, elements) => {
                let mut result = Vec::with_capacity(elements.len());
                for elem in elements {
                    match elem {
                        GGUFValue::Int32(v) => result.push(*v),
                        GGUFValue::Int64(v) => result.push(*v as i32),
                        GGUFValue::Float32(v) => result.push(*v as i32),
                        _ => return None,
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }
}

impl FromGGUFValue for Vec<f32> {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Array(_, elements) => {
                let mut result = Vec::with_capacity(elements.len());
                for elem in elements {
                    match elem {
                        GGUFValue::Float32(v) => result.push(*v),
                        GGUFValue::Float64(v) => result.push(*v as f32),
                        _ => return None,
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }
}

impl FromGGUFValue for Vec<u8> {
    fn from_gguf(value: &GGUFValue) -> Option<Self> {
        match value {
            GGUFValue::Array(_, elements) => {
                let mut result = Vec::with_capacity(elements.len());
                for elem in elements {
                    match elem {
                        GGUFValue::Uint8(v) => result.push(*v),
                        GGUFValue::Int32(v) if *v >= 0 && *v <= 255 => {
                            result.push(*v as u8)
                        }
                        GGUFValue::Uint32(v) if *v <= 255 => {
                            result.push(*v as u8)
                        }
                        _ => return None,
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }
}

// Tokenizer type enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerType {
    SPM,  // SentencePiece (LLaMA 1/2)
    BPE,  // Byte Pair Encoding (GPT-2, LLaMA 3, Qwen)
    WPM,  // WordPiece (BERT)
    UGM,  // Unigram (T5)
    RWKV, // RWKV
}

impl std::fmt::Display for TokenizerType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TokenizerType::SPM => write!(f, "spm"),
            TokenizerType::BPE => write!(f, "bpe"),
            TokenizerType::WPM => write!(f, "wpm"),
            TokenizerType::UGM => write!(f, "ugm"),
            TokenizerType::RWKV => write!(f, "rwkv"),
        }
    }
}

impl TryFrom<&str> for TokenizerType {
    type Error = String;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        match s.to_lowercase().as_str() {
            "spm" | "sentencepiece" | "llama" => Ok(TokenizerType::SPM),
            "bpe" | "gpt2" | "gpt-2" | "llama3" | "qwen2" | "deepseek" => {
                Ok(TokenizerType::BPE)
            }
            "wpm" | "wordpiece" => Ok(TokenizerType::WPM),
            "ugm" | "unigram" => Ok(TokenizerType::UGM),
            "rwkv" => Ok(TokenizerType::RWKV),
            _ => Err(format!("Unknown tokenizer type: {}", s)),
        }
    }
}

// Token type from GGUF (matches reference implementation)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl TokenType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => TokenType::Normal,
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => TokenType::Normal,
        }
    }
}

// Tokenizer metadata extracted from GGUF
#[derive(Debug, Clone)]
pub struct TokenizerMetadata {
    /// Tokenizer type (SPM, BPE, WPM, UGM, RWKV)
    pub tokenizer_type: TokenizerType,
    /// Token strings (indexed by token ID)
    pub tokens: Vec<String>,
    /// Token types (indexed by token ID)
    pub token_types: Vec<TokenType>,
    /// BPE merge rules (pairs of tokens to merge)
    pub merges: Vec<(String, String)>,
    /// Token scores (used by SPM)
    pub scores: Vec<f32>,
    /// BOS token ID
    pub bos_token_id: Option<u32>,
    /// EOS token ID
    pub eos_token_id: Option<u32>,
    /// UNK token ID
    pub unk_token_id: Option<u32>,
    /// PAD token ID
    pub pad_token_id: Option<u32>,
    /// Pre-tokenizer type (for models with special pre-processing)
    pub pre: Option<String>,
    /// Add BOS token flag
    pub add_bos: bool,
    /// Add EOS token flag
    pub add_eos: bool,
    /// Byte fallback flag (for SPM)
    pub byte_fallback: bool,
}

impl GGUFFile {
    /// Extract tokenizer metadata from GGUF KV pairs
    pub fn tokenizer_metadata(&self) -> Result<TokenizerMetadata, String> {
        // Tokenizer type
        let tokenizer_type =
            match self.get_meta::<String>("tokenizer.ggml.model") {
                Some(s) => TokenizerType::try_from(s.as_str())?,
                None => return Err("Missing tokenizer.ggml.model".to_string()),
            };

        // Tokens list
        let tokens: Vec<String> = self
            .get_meta("tokenizer.ggml.tokens")
            .ok_or("Missing tokenizer.ggml.tokens")?;

        // BPE merges (optional, required for BPE)
        let merges: Vec<(String, String)> = self
            .get_meta::<Vec<String>>("tokenizer.ggml.merges")
            .map(|v| {
                v.iter()
                    .filter_map(|s| {
                        let parts: Vec<&str> = s.split(' ').collect();
                        if parts.len() == 2 {
                            Some((parts[0].to_string(), parts[1].to_string()))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Token scores (optional)
        let scores: Vec<f32> =
            self.get_meta("tokenizer.ggml.scores").unwrap_or_default();

        // BOS token ID
        let bos_token_id = self.get_meta("tokenizer.ggml.bos_token_id");

        // EOS token ID
        let eos_token_id = self.get_meta("tokenizer.ggml.eos_token_id");

        // UNK token ID
        let unk_token_id = self.get_meta("tokenizer.ggml.unknown_token_id");

        // PAD token ID
        let pad_token_id = self.get_meta("tokenizer.ggml.padding_token_id");

        // Pre-tokenizer type
        let pre = self.get_meta("tokenizer.ggml.pre");

        // Add BOS flag (default true for SPM/BPE)
        let add_bos = self.get_meta("tokenizer.ggml.add_bos_token").unwrap_or(
            matches!(tokenizer_type, TokenizerType::SPM | TokenizerType::BPE),
        );

        // Add EOS flag (default true for SPM, false for BPE)
        let add_eos = self
            .get_meta("tokenizer.ggml.add_eos_token")
            .unwrap_or(matches!(tokenizer_type, TokenizerType::SPM));

        // Byte fallback (SPM only)
        let byte_fallback =
            self.get_meta("tokenizer.ggml.byte_fallback").unwrap_or(false);

        // Token types (optional, identifies special tokens)
        let token_types: Vec<TokenType> = self
            .get_meta::<Vec<u8>>("tokenizer.ggml.token_type")
            .map(|v| v.iter().map(|&t| TokenType::from_u8(t)).collect())
            .unwrap_or_else(|| {
                // Default all tokens to Normal
                vec![TokenType::Normal; tokens.len()]
            });

        Ok(TokenizerMetadata {
            tokenizer_type,
            tokens,
            token_types,
            merges,
            scores,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            pad_token_id,
            pre,
            add_bos,
            add_eos,
            byte_fallback,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf_type_conversion() {
        assert_eq!(GGUFType::try_from(0), Ok(GGUFType::Uint8));
        assert_eq!(GGUFType::try_from(5), Ok(GGUFType::Int32));
        assert_eq!(GGUFType::try_from(8), Ok(GGUFType::String));
        assert_eq!(
            GGUFType::try_from(-1),
            Err("Unknown GGUF type: -1".to_string())
        );
    }

    #[test]
    fn test_align_to() {
        assert_eq!(align_to(0, 32), 0);
        assert_eq!(align_to(1, 32), 32);
        assert_eq!(align_to(31, 32), 32);
        assert_eq!(align_to(32, 32), 32);
        assert_eq!(align_to(33, 32), 64);
    }
}
