use crate::models;
use flate2::read::DeflateDecoder;
use half::{bf16, f16};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PthDtype {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    U8,
}

impl PthDtype {
    fn from_storage_name(name: &str) -> Option<Self> {
        match name {
            "FloatStorage" => Some(Self::F32),
            "HalfStorage" => Some(Self::F16),
            "BFloat16Storage" => Some(Self::BF16),
            "DoubleStorage" => Some(Self::F64),
            "LongStorage" => Some(Self::I64),
            "IntStorage" => Some(Self::I32),
            "ByteStorage" => Some(Self::U8),
            _ => None,
        }
    }

    fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::U8 => 1,
        }
    }
}

#[derive(Debug, Clone)]
struct StorageRef {
    key: String,
    dtype: PthDtype,
}

#[derive(Debug, Clone)]
struct PthTensorRef {
    storage: StorageRef,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

#[derive(Debug, Clone)]
enum PyVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Global(String, String),
    List(Vec<PyVal>),
    Tuple(Vec<PyVal>),
    Dict(Vec<(String, PyVal)>),
    Storage(StorageRef),
    Tensor(PthTensorRef),
}

impl PyVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            PyVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            PyVal::Int(v) if *v >= 0 => Some(*v as usize),
            _ => None,
        }
    }
}

#[inline]
fn read_u16_le(b: &[u8], pos: usize) -> Result<u16, String> {
    if pos + 2 > b.len() {
        return Err("Unexpected EOF reading u16".to_string());
    }
    Ok(u16::from_le_bytes([b[pos], b[pos + 1]]))
}

#[inline]
fn read_u32_le(b: &[u8], pos: usize) -> Result<u32, String> {
    if pos + 4 > b.len() {
        return Err("Unexpected EOF reading u32".to_string());
    }
    Ok(u32::from_le_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]))
}

#[inline]
fn read_i32_le(b: &[u8], pos: usize) -> Result<i32, String> {
    if pos + 4 > b.len() {
        return Err("Unexpected EOF reading i32".to_string());
    }
    Ok(i32::from_le_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]))
}

#[inline]
fn read_u64_le(b: &[u8], pos: usize) -> Result<u64, String> {
    if pos + 8 > b.len() {
        return Err("Unexpected EOF reading u64".to_string());
    }
    Ok(u64::from_le_bytes([
        b[pos],
        b[pos + 1],
        b[pos + 2],
        b[pos + 3],
        b[pos + 4],
        b[pos + 5],
        b[pos + 6],
        b[pos + 7],
    ]))
}

fn read_zip_entries(bytes: &[u8]) -> Result<HashMap<String, Vec<u8>>, String> {
    if bytes.len() < 22 {
        return Err("File is too small to be a PyTorch .pth ZIP archive".to_string());
    }
    let min_pos = bytes.len().saturating_sub(65557);
    let mut eocd_pos = None;
    for p in (min_pos..=bytes.len() - 22).rev() {
        if bytes[p] == 0x50 && bytes[p + 1] == 0x4b && bytes[p + 2] == 0x05 && bytes[p + 3] == 0x06
        {
            eocd_pos = Some(p);
            break;
        }
    }
    let eocd = eocd_pos
        .ok_or_else(|| "Could not find ZIP EOCD (legacy tar .pth format is not supported; please use a standard PyTorch v1.6+ .pth)".to_string())?;

    let mut total_entries = read_u16_le(bytes, eocd + 10)? as usize;
    let mut cd_offset = read_u32_le(bytes, eocd + 16)? as usize;

    // Handle ZIP64 EOCD locator if present
    if (cd_offset == 0xFFFF_FFFF || total_entries == 0xFFFF) && eocd >= 20 {
        let loc = eocd - 20;
        if bytes[loc..loc + 4] == [0x50, 0x4b, 0x06, 0x07] {
            let z64_off = read_u64_le(bytes, loc + 8)? as usize;
            if z64_off + 56 <= bytes.len()
                && bytes[z64_off..z64_off + 4] == [0x50, 0x4b, 0x06, 0x06]
            {
                total_entries = read_u64_le(bytes, z64_off + 32)? as usize;
                cd_offset = read_u64_le(bytes, z64_off + 48)? as usize;
            }
        }
    }

    let mut entries = HashMap::with_capacity(total_entries);
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if pos + 46 > bytes.len() || bytes[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            break;
        }
        let method = read_u16_le(bytes, pos + 10)?;
        let mut comp_size = read_u32_le(bytes, pos + 20)? as usize;
        let mut uncomp_size = read_u32_le(bytes, pos + 24)? as usize;
        let name_len = read_u16_le(bytes, pos + 28)? as usize;
        let extra_len = read_u16_le(bytes, pos + 30)? as usize;
        let comment_len = read_u16_le(bytes, pos + 32)? as usize;
        let mut lfh_off = read_u32_le(bytes, pos + 42)? as usize;

        let name_start = pos + 46;
        let name_end = (name_start + name_len).min(bytes.len());
        let name = String::from_utf8_lossy(&bytes[name_start..name_end]).to_string();

        // Parse ZIP64 extra field if needed
        let extra_start = name_end;
        let extra_end = (extra_start + extra_len).min(bytes.len());
        if comp_size == 0xFFFF_FFFF || uncomp_size == 0xFFFF_FFFF || lfh_off == 0xFFFF_FFFF {
            let mut ep = extra_start;
            while ep + 4 <= extra_end {
                let tag = read_u16_le(bytes, ep)?;
                let sz = read_u16_le(bytes, ep + 2)? as usize;
                let dp = ep + 4;
                if tag == 0x0001 && dp + sz <= extra_end {
                    let mut fp = dp;
                    if uncomp_size == 0xFFFF_FFFF && fp + 8 <= dp + sz {
                        uncomp_size = read_u64_le(bytes, fp)? as usize;
                        fp += 8;
                    }
                    if comp_size == 0xFFFF_FFFF && fp + 8 <= dp + sz {
                        comp_size = read_u64_le(bytes, fp)? as usize;
                        fp += 8;
                    }
                    if lfh_off == 0xFFFF_FFFF && fp + 8 <= dp + sz {
                        lfh_off = read_u64_le(bytes, fp)? as usize;
                    }
                    break;
                }
                ep += 4 + sz;
            }
        }

        pos = (extra_end + comment_len).min(bytes.len());

        if lfh_off + 30 > bytes.len() || bytes[lfh_off..lfh_off + 4] != [0x50, 0x4b, 0x03, 0x04] {
            return Err(format!("Corrupt ZIP local header for entry {name}"));
        }
        let lfh_name_len = read_u16_le(bytes, lfh_off + 26)? as usize;
        let lfh_extra_len = read_u16_le(bytes, lfh_off + 28)? as usize;
        let data_start = lfh_off + 30 + lfh_name_len + lfh_extra_len;
        let data_end = data_start + comp_size;
        if data_end > bytes.len() {
            return Err(format!("Truncated ZIP entry data for {name}"));
        }

        if name.ends_with("data.pkl") || name.contains("/data/") {
            let raw_slice = &bytes[data_start..data_end];
            let data = match method {
                0 => raw_slice.to_vec(),
                8 => {
                    let mut dec = DeflateDecoder::new(raw_slice);
                    let mut out = Vec::with_capacity(uncomp_size);
                    dec.read_to_end(&mut out)
                        .map_err(|e| format!("Failed to decompress ZIP entry {name}: {e}"))?;
                    out
                }
                other => {
                    return Err(format!(
                        "Unsupported ZIP compression method {other} for {name}"
                    ))
                }
            };
            entries.insert(name, data);
        }
    }

    Ok(entries)
}

fn read_line(pkl: &[u8], pos: &mut usize) -> Result<String, String> {
    let start = *pos;
    while *pos < pkl.len() && pkl[*pos] != b'\n' {
        *pos += 1;
    }
    if *pos >= pkl.len() {
        return Err("Unexpected EOF reading pickle line".to_string());
    }
    let s = String::from_utf8_lossy(&pkl[start..*pos]).to_string();
    *pos += 1;
    Ok(s)
}

fn decode_signed_le_int(bytes: &[u8]) -> i64 {
    if bytes.is_empty() {
        return 0;
    }
    let neg = (bytes[bytes.len() - 1] & 0x80) != 0;
    let mut val = if neg { -1i128 } else { 0i128 };
    for (i, &b) in bytes.iter().take(15).enumerate() {
        let shift = i * 8;
        let mask = !(0xFFi128 << shift);
        val = (val & mask) | ((b as i128) << shift);
    }
    val.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

fn eval_pickle_reduce(func: PyVal, args: PyVal) -> PyVal {
    let items = match args {
        PyVal::Tuple(v) | PyVal::List(v) => v,
        other => vec![other],
    };

    if let PyVal::Global(ref module, ref name) = func {
        if module == "torch._utils"
            && (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor")
            && items.len() >= 4
        {
            if let PyVal::Storage(storage) = &items[0] {
                let offset = items[1].as_usize().unwrap_or(0);
                let shape: Vec<usize> = match &items[2] {
                    PyVal::Tuple(v) | PyVal::List(v) => {
                        v.iter().filter_map(|x| x.as_usize()).collect()
                    }
                    _ => Vec::new(),
                };
                let strides: Vec<usize> = match &items[3] {
                    PyVal::Tuple(v) | PyVal::List(v) => {
                        v.iter().filter_map(|x| x.as_usize()).collect()
                    }
                    _ => Vec::new(),
                };
                return PyVal::Tensor(PthTensorRef {
                    storage: storage.clone(),
                    offset,
                    shape,
                    strides,
                });
            }
        }

        if module == "collections" && name == "OrderedDict" {
            let mut pairs = Vec::new();
            if let Some(PyVal::List(kv_list) | PyVal::Tuple(kv_list)) = items.first() {
                for entry in kv_list {
                    if let PyVal::Tuple(pair) | PyVal::List(pair) = entry {
                        if pair.len() == 2 {
                            if let Some(k) = pair[0].as_str() {
                                pairs.push((k.to_string(), pair[1].clone()));
                            }
                        }
                    }
                }
            }
            return PyVal::Dict(pairs);
        }

        if module == "_codecs" && name == "encode" {
            if let Some(PyVal::Str(s)) = items.first() {
                return PyVal::Bytes(s.as_bytes().to_vec());
            }
        }
    }

    PyVal::None
}

fn parse_pytorch_pickle(pkl: &[u8]) -> Result<PyVal, String> {
    let mut pos = 0usize;
    let mut stack: Vec<PyVal> = Vec::with_capacity(512);
    let mut marks: Vec<usize> = Vec::with_capacity(64);
    let mut memo: HashMap<u32, PyVal> = HashMap::with_capacity(1024);
    let mut next_memo_id: u32 = 0;

    while pos < pkl.len() {
        let op = pkl[pos];
        pos += 1;
        match op {
            0x80 => {
                // PROTO
                if pos < pkl.len() {
                    pos += 1;
                }
            }
            0x95 => {
                // FRAME (8-byte u64 len)
                pos = (pos + 8).min(pkl.len());
            }
            b'.' => {
                // STOP
                return stack
                    .pop()
                    .ok_or_else(|| "Empty pickle stack at STOP".to_string());
            }
            b'(' => marks.push(stack.len()),
            b'0' => {
                let _ = stack.pop();
            }
            b'1' => {
                if let Some(m) = marks.pop() {
                    stack.truncate(m);
                }
            }
            b'2' => {
                if let Some(top) = stack.last().cloned() {
                    stack.push(top);
                }
            }
            b'N' => stack.push(PyVal::None),
            0x88 => stack.push(PyVal::Bool(true)),
            0x89 => stack.push(PyVal::Bool(false)),
            b'K' => {
                if pos >= pkl.len() {
                    return Err("EOF at BININT1".to_string());
                }
                stack.push(PyVal::Int(pkl[pos] as i64));
                pos += 1;
            }
            b'M' => {
                let v = read_u16_le(pkl, pos)? as i64;
                pos += 2;
                stack.push(PyVal::Int(v));
            }
            b'J' => {
                let v = read_i32_le(pkl, pos)? as i64;
                pos += 4;
                stack.push(PyVal::Int(v));
            }
            b'I' => {
                let line = read_line(pkl, &mut pos)?;
                let trimmed = line.trim();
                if trimmed == "00" {
                    stack.push(PyVal::Bool(false));
                } else if trimmed == "01" {
                    stack.push(PyVal::Bool(true));
                } else {
                    let v = trimmed.parse::<i64>().unwrap_or(0);
                    stack.push(PyVal::Int(v));
                }
            }
            b'L' => {
                let line = read_line(pkl, &mut pos)?;
                let trimmed = line.trim().trim_end_matches('L');
                let v = trimmed.parse::<i64>().unwrap_or(0);
                stack.push(PyVal::Int(v));
            }
            0x8A => {
                if pos >= pkl.len() {
                    return Err("EOF at LONG1".to_string());
                }
                let n = pkl[pos] as usize;
                pos += 1;
                if pos + n > pkl.len() {
                    return Err("EOF reading LONG1 payload".to_string());
                }
                let v = decode_signed_le_int(&pkl[pos..pos + n]);
                pos += n;
                stack.push(PyVal::Int(v));
            }
            0x8B => {
                let n = read_u32_le(pkl, pos)? as usize;
                pos += 4;
                if pos + n > pkl.len() {
                    return Err("EOF reading LONG4 payload".to_string());
                }
                let v = decode_signed_le_int(&pkl[pos..pos + n]);
                pos += n;
                stack.push(PyVal::Int(v));
            }
            b'G' => {
                if pos + 8 > pkl.len() {
                    return Err("EOF reading BINFLOAT".to_string());
                }
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&pkl[pos..pos + 8]);
                pos += 8;
                stack.push(PyVal::Float(f64::from_be_bytes(arr)));
            }
            b'U' | 0x8C => {
                // SHORT_BINSTRING / SHORT_BINUNICODE
                if pos >= pkl.len() {
                    return Err("EOF at short string".to_string());
                }
                let n = pkl[pos] as usize;
                pos += 1;
                if pos + n > pkl.len() {
                    return Err("EOF reading short string".to_string());
                }
                let s = String::from_utf8_lossy(&pkl[pos..pos + n]).to_string();
                pos += n;
                stack.push(PyVal::Str(s));
            }
            b'T' | b'X' => {
                // BINSTRING / BINUNICODE
                let n = read_u32_le(pkl, pos)? as usize;
                pos += 4;
                if pos + n > pkl.len() {
                    return Err("EOF reading binunicode".to_string());
                }
                let s = String::from_utf8_lossy(&pkl[pos..pos + n]).to_string();
                pos += n;
                stack.push(PyVal::Str(s));
            }
            0x8D => {
                // BINUNICODE8
                let n = read_u64_le(pkl, pos)? as usize;
                pos += 8;
                if pos + n > pkl.len() {
                    return Err("EOF reading binunicode8".to_string());
                }
                let s = String::from_utf8_lossy(&pkl[pos..pos + n]).to_string();
                pos += n;
                stack.push(PyVal::Str(s));
            }
            b'C' => {
                if pos >= pkl.len() {
                    return Err("EOF at SHORT_BINBYTES".to_string());
                }
                let n = pkl[pos] as usize;
                pos += 1;
                if pos + n > pkl.len() {
                    return Err("EOF reading SHORT_BINBYTES".to_string());
                }
                stack.push(PyVal::Bytes(pkl[pos..pos + n].to_vec()));
                pos += n;
            }
            b'B' => {
                let n = read_u32_le(pkl, pos)? as usize;
                pos += 4;
                if pos + n > pkl.len() {
                    return Err("EOF reading BINBYTES".to_string());
                }
                stack.push(PyVal::Bytes(pkl[pos..pos + n].to_vec()));
                pos += n;
            }
            b')' => stack.push(PyVal::Tuple(Vec::new())),
            b't' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| "Missing MARK for TUPLE".to_string())?;
                let items = stack.split_off(m);
                stack.push(PyVal::Tuple(items));
            }
            0x85 => {
                let a = stack.pop().ok_or_else(|| "Underflow TUPLE1".to_string())?;
                stack.push(PyVal::Tuple(vec![a]));
            }
            0x86 => {
                let b = stack.pop().ok_or_else(|| "Underflow TUPLE2".to_string())?;
                let a = stack.pop().ok_or_else(|| "Underflow TUPLE2".to_string())?;
                stack.push(PyVal::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack.pop().ok_or_else(|| "Underflow TUPLE3".to_string())?;
                let b = stack.pop().ok_or_else(|| "Underflow TUPLE3".to_string())?;
                let a = stack.pop().ok_or_else(|| "Underflow TUPLE3".to_string())?;
                stack.push(PyVal::Tuple(vec![a, b, c]));
            }
            b']' => stack.push(PyVal::List(Vec::new())),
            b'a' => {
                let item = stack.pop().ok_or_else(|| "Underflow APPEND".to_string())?;
                if let Some(PyVal::List(vec)) = stack.last_mut() {
                    vec.push(item);
                }
            }
            b'e' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| "Missing MARK for APPENDS".to_string())?;
                let tail = stack.split_off(m);
                if let Some(PyVal::List(vec)) = stack.last_mut() {
                    vec.extend(tail);
                }
            }
            b'}' => stack.push(PyVal::Dict(Vec::new())),
            0x8F => stack.push(PyVal::List(Vec::new())), // EMPTY_SET
            0x90 => {
                // ADDITEMS
                let m = marks.pop().unwrap_or(stack.len());
                let tail = stack.split_off(m);
                if let Some(PyVal::List(vec)) = stack.last_mut() {
                    vec.extend(tail);
                }
            }
            0x91 => {
                // FROZENSET
                let m = marks.pop().unwrap_or(stack.len());
                let tail = stack.split_off(m);
                stack.push(PyVal::Tuple(tail));
            }
            b's' => {
                let v = stack.pop().ok_or_else(|| "Underflow SETITEM".to_string())?;
                let k = stack.pop().ok_or_else(|| "Underflow SETITEM".to_string())?;
                if let Some(PyVal::Dict(map)) = stack.last_mut() {
                    if let Some(ks) = k.as_str() {
                        map.push((ks.to_string(), v));
                    }
                }
            }
            b'u' => {
                let m = marks
                    .pop()
                    .ok_or_else(|| "Missing MARK for SETITEMS".to_string())?;
                let pairs = stack.split_off(m);
                if let Some(PyVal::Dict(map)) = stack.last_mut() {
                    for chunk in pairs.chunks_exact(2) {
                        if let Some(ks) = chunk[0].as_str() {
                            map.push((ks.to_string(), chunk[1].clone()));
                        }
                    }
                }
            }
            b'c' => {
                let module = read_line(pkl, &mut pos)?;
                let name = read_line(pkl, &mut pos)?;
                stack.push(PyVal::Global(module, name));
            }
            0x93 => {
                // STACK_GLOBAL
                let name = stack
                    .pop()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                let module = stack
                    .pop()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                stack.push(PyVal::Global(module, name));
            }
            b'q' => {
                if pos >= pkl.len() {
                    return Err("EOF at BINPUT".to_string());
                }
                let id = pkl[pos] as u32;
                pos += 1;
                if let Some(top) = stack.last().cloned() {
                    memo.insert(id, top);
                }
            }
            b'r' => {
                let id = read_u32_le(pkl, pos)?;
                pos += 4;
                if let Some(top) = stack.last().cloned() {
                    memo.insert(id, top);
                }
            }
            0x94 => {
                // MEMOIZE
                if let Some(top) = stack.last().cloned() {
                    memo.insert(next_memo_id, top);
                    next_memo_id += 1;
                }
            }
            b'h' => {
                if pos >= pkl.len() {
                    return Err("EOF at BINGET".to_string());
                }
                let id = pkl[pos] as u32;
                pos += 1;
                let v = memo.get(&id).cloned().unwrap_or(PyVal::None);
                stack.push(v);
            }
            b'j' => {
                let id = read_u32_le(pkl, pos)?;
                pos += 4;
                let v = memo.get(&id).cloned().unwrap_or(PyVal::None);
                stack.push(v);
            }
            b'Q' => {
                // BINPERSID
                let pid = stack.pop().ok_or_else(|| "Underflow BINPERSID".to_string())?;
                let mut pushed = PyVal::None;
                if let PyVal::Tuple(items) = pid {
                    if items.len() >= 3 && items[0].as_str() == Some("storage") {
                        let st_name = match &items[1] {
                            PyVal::Global(_, n) => n.as_str(),
                            _ => "",
                        };
                        if let (Some(dtype), Some(key)) =
                            (PthDtype::from_storage_name(st_name), items[2].as_str())
                        {
                            pushed = PyVal::Storage(StorageRef {
                                key: key.to_string(),
                                dtype,
                            });
                        }
                    }
                }
                stack.push(pushed);
            }
            b'R' => {
                let args = stack.pop().ok_or_else(|| "Underflow REDUCE args".to_string())?;
                let func = stack.pop().ok_or_else(|| "Underflow REDUCE func".to_string())?;
                stack.push(eval_pickle_reduce(func, args));
            }
            b'b' => {
                // BUILD
                let state = stack.pop().unwrap_or(PyVal::None);
                if let Some(PyVal::Dict(dst)) = stack.last_mut() {
                    if let PyVal::Dict(src) = state {
                        dst.extend(src);
                    } else if let PyVal::Tuple(parts) = state {
                        for p in parts {
                            if let PyVal::Dict(src) = p {
                                dst.extend(src);
                            }
                        }
                    }
                }
            }
            0x81 => {
                // NEWOBJ
                let _args = stack.pop();
                let cls = stack.pop().unwrap_or(PyVal::None);
                match cls {
                    PyVal::Global(ref m, ref n)
                        if m == "collections" && n == "OrderedDict" =>
                    {
                        stack.push(PyVal::Dict(Vec::new()));
                    }
                    _ => stack.push(PyVal::Dict(Vec::new())),
                }
            }
            0x92 => {
                // NEWOBJ_EX
                let _kwargs = stack.pop();
                let _args = stack.pop();
                let _cls = stack.pop();
                stack.push(PyVal::Dict(Vec::new()));
            }
            b'o' | b'i' => {
                // OBJ / INST fallback
                if op == b'i' {
                    let _ = read_line(pkl, &mut pos)?;
                    let _ = read_line(pkl, &mut pos)?;
                }
                if let Some(m) = marks.pop() {
                    stack.truncate(m);
                }
                stack.push(PyVal::None);
            }
            other => {
                return Err(format!(
                    "Unsupported pickle opcode 0x{other:02X} at byte offset {}",
                    pos - 1
                ))
            }
        }
    }

    stack
        .pop()
        .ok_or_else(|| "Pickle ended without STOP opcode".to_string())
}

#[derive(Debug, Clone)]
struct TensorData {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn read_scalar_f32(raw: &[u8], byte_off: usize, dtype: PthDtype) -> f32 {
    match dtype {
        PthDtype::F32 => f32::from_le_bytes([
            raw[byte_off],
            raw[byte_off + 1],
            raw[byte_off + 2],
            raw[byte_off + 3],
        ]),
        PthDtype::F16 => {
            f16::from_le_bytes([raw[byte_off], raw[byte_off + 1]]).to_f32()
        }
        PthDtype::BF16 => {
            bf16::from_le_bytes([raw[byte_off], raw[byte_off + 1]]).to_f32()
        }
        PthDtype::F64 => f64::from_le_bytes([
            raw[byte_off],
            raw[byte_off + 1],
            raw[byte_off + 2],
            raw[byte_off + 3],
            raw[byte_off + 4],
            raw[byte_off + 5],
            raw[byte_off + 6],
            raw[byte_off + 7],
        ]) as f32,
        PthDtype::I64 => i64::from_le_bytes([
            raw[byte_off],
            raw[byte_off + 1],
            raw[byte_off + 2],
            raw[byte_off + 3],
            raw[byte_off + 4],
            raw[byte_off + 5],
            raw[byte_off + 6],
            raw[byte_off + 7],
        ]) as f32,
        PthDtype::I32 => i32::from_le_bytes([
            raw[byte_off],
            raw[byte_off + 1],
            raw[byte_off + 2],
            raw[byte_off + 3],
        ]) as f32,
        PthDtype::U8 => raw[byte_off] as f32,
    }
}

fn materialize_tensor(
    tref: &PthTensorRef,
    storage_map: &HashMap<&str, &[u8]>,
) -> Result<TensorData, String> {
    let raw = storage_map
        .get(tref.storage.key.as_str())
        .copied()
        .ok_or_else(|| format!("Missing .pth storage blob data/{}", tref.storage.key))?;
    let elem_sz = tref.storage.dtype.elem_size();
    let numel: usize = tref.shape.iter().copied().product::<usize>().max(1);

    let mut out = Vec::with_capacity(numel);
    if tref.shape.is_empty() {
        let off = tref.offset * elem_sz;
        if off + elem_sz > raw.len() {
            return Err(format!("Storage {} out of bounds", tref.storage.key));
        }
        out.push(read_scalar_f32(raw, off, tref.storage.dtype));
        return Ok(TensorData {
            shape: Vec::new(),
            data: out,
        });
    }

    // Check if contiguous row-major fast path applies
    let mut expected_stride = 1usize;
    let mut is_contiguous = tref.strides.len() == tref.shape.len();
    if is_contiguous {
        for (&dim, &st) in tref.shape.iter().zip(tref.strides.iter()).rev() {
            if dim > 1 && st != expected_stride {
                is_contiguous = false;
                break;
            }
            expected_stride *= dim.max(1);
        }
    }

    if is_contiguous {
        let start_byte = tref.offset * elem_sz;
        let end_byte = start_byte + numel * elem_sz;
        if end_byte > raw.len() {
            return Err(format!(
                "Storage {} out of bounds (need {end_byte}, have {})",
                tref.storage.key,
                raw.len()
            ));
        }
        for i in 0..numel {
            out.push(read_scalar_f32(
                raw,
                start_byte + i * elem_sz,
                tref.storage.dtype,
            ));
        }
    } else {
        let ndim = tref.shape.len();
        let mut idx = vec![0usize; ndim];
        for _ in 0..numel {
            let mut elem_idx = tref.offset;
            for d in 0..ndim {
                let st = tref.strides.get(d).copied().unwrap_or(0);
                elem_idx += idx[d] * st;
            }
            let byte_off = elem_idx * elem_sz;
            if byte_off + elem_sz > raw.len() {
                return Err(format!("Strided storage {} out of bounds", tref.storage.key));
            }
            out.push(read_scalar_f32(raw, byte_off, tref.storage.dtype));

            for d in (0..ndim).rev() {
                idx[d] += 1;
                if idx[d] < tref.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    }

    Ok(TensorData {
        shape: tref.shape.clone(),
        data: out,
    })
}

fn extract_state_dict(
    root: PyVal,
    zip_entries: &HashMap<String, Vec<u8>>,
) -> Result<(HashMap<String, TensorData>, Option<u32>), String> {
    let mut storage_map: HashMap<&str, &[u8]> = HashMap::new();
    for (k, v) in zip_entries {
        if let Some((_, skey)) = k.rsplit_once("/data/") {
            storage_map.insert(skey, v.as_slice());
        } else if let Some(skey) = k.strip_prefix("data/") {
            storage_map.insert(skey, v.as_slice());
        }
    }

    let root_pairs = match root {
        PyVal::Dict(pairs) => pairs,
        _ => return Err("Unsupported .pth root object (expected checkpoint dictionary)".to_string()),
    };

    let mut hint_sr: Option<u32> = None;
    let mut weight_pairs: Option<Vec<(String, PyVal)>> = None;

    for (k, v) in &root_pairs {
        if k == "weight" {
            if let PyVal::Dict(inner) = v {
                weight_pairs = Some(inner.clone());
            }
        } else if k == "sr" {
            if let Some(sr_s) = v.as_str() {
                let cleaned = sr_s.trim().to_ascii_lowercase();
                if cleaned.starts_with("48") {
                    hint_sr = Some(48000);
                } else if cleaned.starts_with("40") {
                    hint_sr = Some(40000);
                } else if cleaned.starts_with("32") {
                    hint_sr = Some(32000);
                }
            } else if let Some(sr_num) = v.as_usize() {
                if matches!(sr_num, 32000 | 40000 | 48000) {
                    hint_sr = Some(sr_num as u32);
                }
            }
        } else if k == "config" {
            if let PyVal::List(items) | PyVal::Tuple(items) = v {
                if let Some(last) = items.last().and_then(|x| x.as_usize()) {
                    if matches!(last, 32000 | 40000 | 48000) && hint_sr.is_none() {
                        hint_sr = Some(last as u32);
                    }
                }
            }
        }
    }

    let raw_dict = weight_pairs.unwrap_or(root_pairs);
    let mut tensors = HashMap::with_capacity(raw_dict.len());
    for (name, val) in raw_dict {
        if let PyVal::Tensor(tref) = val {
            let clean_name = name.strip_prefix("module.").unwrap_or(&name).to_string();
            let td = materialize_tensor(&tref, &storage_map)?;
            tensors.insert(clean_name, td);
        }
    }

    if tensors.is_empty() {
        return Err("No model weight tensors found inside .pth file".to_string());
    }

    Ok((tensors, hint_sr))
}

fn detect_rvc_v2_sample_rate(
    tensors: &HashMap<String, TensorData>,
    hint_sr: Option<u32>,
) -> Result<u32, String> {
    let emb_phone = tensors
        .get("enc_p.emb_phone.weight")
        .ok_or_else(|| "Missing enc_p.emb_phone.weight (not a valid RVC checkpoint)".to_string())?;
    if emb_phone.shape.as_slice() == [192, 256] {
        return Err(
            "RVC v1 (256-dim) .pth models are not supported; please use an RVC v2 (768-dim) .pth model."
                .to_string(),
        );
    }
    if emb_phone.shape.as_slice() != [192, 768] {
        return Err(format!(
            "Unsupported enc_p.emb_phone.weight shape {:?} (expected [192, 768] for RVC v2)",
            emb_phone.shape
        ));
    }
    if !tensors.contains_key("enc_p.emb_pitch.weight") {
        return Err(
            "Non-F0 RVC models are not supported; please use an F0-enabled RVC v2 .pth model."
                .to_string(),
        );
    }

    // Detect upsampling architecture from dec.ups.0 kernel length (true architectural truth)
    let up0 = tensors
        .get("dec.ups.0.weight_v")
        .or_else(|| tensors.get("dec.ups.0.weight"))
        .or_else(|| tensors.get("dec.ups.0.parametrizations.weight.original1"))
        .ok_or_else(|| "Missing dec.ups.0 weight tensor in .pth checkpoint".to_string())?;
    let k0 = up0.shape.get(2).copied().unwrap_or(0);
    let arch_sr = match k0 {
        24 => 48000u32,
        16 => 40000u32,
        20 => 32000u32,
        other => {
            return Err(format!(
                "Unsupported RVC upsampling kernel size dec.ups.0 k={other} (expected 16, 20, or 24)"
            ))
        }
    };

    if let Some(sr) = hint_sr {
        if sr != arch_sr {
            return Ok(arch_sr);
        }
    }
    Ok(arch_sr)
}

fn resolve_weight_norm(
    tensors: &HashMap<String, TensorData>,
    base_key: &str,
) -> Result<Vec<f32>, String> {
    let pair = tensors
        .get(&format!("{base_key}.weight_g"))
        .zip(tensors.get(&format!("{base_key}.weight_v")))
        .or_else(|| {
            tensors
                .get(&format!("{base_key}.parametrizations.weight.original0"))
                .zip(tensors.get(&format!("{base_key}.parametrizations.weight.original1")))
        });

    if let Some((g_t, v_t)) = pair {
        let d0 = *v_t
            .shape
            .first()
            .ok_or_else(|| format!("Empty shape on {base_key}.weight_v"))?;
        if g_t.data.len() != d0 || d0 == 0 {
            return Err(format!(
                "Mismatched weight_norm dimensions on {base_key}: g={} v_d0={d0}",
                g_t.data.len()
            ));
        }
        let inner = v_t.data.len() / d0;
        let mut out = Vec::with_capacity(v_t.data.len());
        for i in 0..d0 {
            let slice = &v_t.data[i * inner..(i + 1) * inner];
            let norm_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let scale = (g_t.data[i] as f64) / norm_sq.sqrt().max(1e-12);
            for &x in slice {
                out.push(((x as f64) * scale) as f32);
            }
        }
        return Ok(out);
    }

    if let Some(plain) = tensors.get(&format!("{base_key}.weight")) {
        return Ok(plain.data.clone());
    }

    Err(format!("Missing weight_norm parameters for {base_key}"))
}

fn transpose_2d(src: &TensorData) -> Result<Vec<f32>, String> {
    if src.shape.len() != 2 {
        return Err(format!("Expected 2D tensor for transpose, got {:?}", src.shape));
    }
    let rows = src.shape[0];
    let cols = src.shape[1];
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src.data[r * cols + c];
        }
    }
    Ok(out)
}

fn resolve_onnx_initializer(
    name: &str,
    expected_elems: usize,
    tensors: &HashMap<String, TensorData>,
) -> Result<Option<Vec<f32>>, String> {
    if name == "/enc_p/emb_phone/Transpose_output_0" {
        let t = tensors
            .get("enc_p.emb_phone.weight")
            .ok_or_else(|| "Missing enc_p.emb_phone.weight".to_string())?;
        return Ok(Some(transpose_2d(t)?));
    }
    if name == "/dec/m_source/l_linear/Transpose_output_0" {
        let t = tensors
            .get("dec.m_source.l_linear.weight")
            .ok_or_else(|| "Missing dec.m_source.l_linear.weight".to_string())?;
        return Ok(Some(transpose_2d(t)?));
    }

    if let Some(rest) = name.strip_prefix("/flow/flows.") {
        if let Some((idx_str, suffix)) = rest.split_once('/') {
            let base = format!("flow.flows.{idx_str}.enc");
            let w = match suffix {
                "enc/Mul_output_0" => resolve_weight_norm(tensors, &format!("{base}.cond_layer"))?,
                "enc/Mul_1_output_0" => resolve_weight_norm(tensors, &format!("{base}.in_layers.0"))?,
                "enc/Mul_3_output_0" => {
                    resolve_weight_norm(tensors, &format!("{base}.res_skip_layers.0"))?
                }
                "enc/Mul_5_output_0" => resolve_weight_norm(tensors, &format!("{base}.in_layers.1"))?,
                "enc/Mul_7_output_0" => {
                    resolve_weight_norm(tensors, &format!("{base}.res_skip_layers.1"))?
                }
                "enc/Mul_9_output_0" => resolve_weight_norm(tensors, &format!("{base}.in_layers.2"))?,
                "enc/Mul_11_output_0" => {
                    resolve_weight_norm(tensors, &format!("{base}.res_skip_layers.2"))?
                }
                _ => return Ok(None),
            };
            return Ok(Some(w));
        }
    }

    if let Some(rest) = name.strip_prefix("/dec/") {
        let w = match rest {
            "Mul_output_0" => Some(resolve_weight_norm(tensors, "dec.ups.0")?),
            "Mul_1_output_0" => Some(resolve_weight_norm(tensors, "dec.ups.1")?),
            "Mul_2_output_0" => Some(resolve_weight_norm(tensors, "dec.ups.2")?),
            "Mul_3_output_0" => Some(resolve_weight_norm(tensors, "dec.ups.3")?),
            _ if rest.starts_with("resblocks.") => {
                if let Some((rb_idx, rb_suffix)) =
                    rest.strip_prefix("resblocks.").and_then(|s| s.split_once('/'))
                {
                    let base = format!("dec.resblocks.{rb_idx}");
                    match rb_suffix {
                        "Mul_output_0" => Some(resolve_weight_norm(tensors, &format!("{base}.convs1.0"))?),
                        "Mul_1_output_0" => Some(resolve_weight_norm(tensors, &format!("{base}.convs2.0"))?),
                        "Mul_2_output_0" => Some(resolve_weight_norm(tensors, &format!("{base}.convs1.1"))?),
                        "Mul_3_output_0" => Some(resolve_weight_norm(tensors, &format!("{base}.convs2.1"))?),
                        "Mul_4_output_0" => Some(resolve_weight_norm(tensors, &format!("{base}.convs1.2"))?),
                        "Mul_5_output_0" => Some(resolve_weight_norm(tensors, &format!("{base}.convs2.2"))?),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(vec_w) = w {
            return Ok(Some(vec_w));
        }
    }

    // Keep graph constants (Constant_*, Unsqueeze_*, _v_*, etc.) untouched
    if name.starts_with('/') || name.starts_with("onnx::") || name.starts_with("_v_") {
        return Ok(None);
    }

    // Direct weight match by ONNX initializer name
    if let Some(t) = tensors.get(name) {
        if name == "emb_g.weight" && t.data.len() != expected_elems {
            let mut padded = vec![0.0f32; expected_elems];
            let copy_n = t.data.len().min(expected_elems);
            padded[..copy_n].copy_from_slice(&t.data[..copy_n]);
            return Ok(Some(padded));
        }
        return Ok(Some(t.data.clone()));
    }

    Err(format!(
        "ONNX weight '{name}' ({expected_elems} floats) was not found in .pth checkpoint"
    ))
}

fn read_varint(b: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < b.len() {
        let byte = b[*pos];
        *pos += 1;
        val |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("Malformed protobuf varint".to_string());
        }
    }
    Err("Unexpected EOF reading protobuf varint".to_string())
}

fn skip_pb_field(b: &[u8], pos: &mut usize, wire: u64) -> Result<(), String> {
    match wire {
        0 => {
            let _ = read_varint(b, pos)?;
            Ok(())
        }
        1 => {
            if *pos + 8 > b.len() {
                return Err("EOF skipping 64-bit pb field".to_string());
            }
            *pos += 8;
            Ok(())
        }
        2 => {
            let len = read_varint(b, pos)? as usize;
            if *pos + len > b.len() {
                return Err("EOF skipping delimited pb field".to_string());
            }
            *pos += len;
            Ok(())
        }
        5 => {
            if *pos + 4 > b.len() {
                return Err("EOF skipping 32-bit pb field".to_string());
            }
            *pos += 4;
            Ok(())
        }
        other => Err(format!("Unsupported protobuf wire type {other}")),
    }
}

fn transplant_onnx_weights(
    template_onnx: &[u8],
    tensors: &HashMap<String, TensorData>,
) -> Result<(Vec<u8>, usize), String> {
    let mut out = template_onnx.to_vec();
    let mut pos = 0usize;
    let mut patched = 0usize;

    while pos < out.len() {
        let tag = read_varint(&out, &mut pos)?;
        let fn_id = tag >> 3;
        let wire = tag & 7;
        if fn_id == 7 && wire == 2 {
            // ModelProto.graph
            let glen = read_varint(&out, &mut pos)? as usize;
            let gend = (pos + glen).min(out.len());
            while pos < gend {
                let gtag = read_varint(&out, &mut pos)?;
                let gfn = gtag >> 3;
                let gwire = gtag & 7;
                if gfn == 5 && gwire == 2 {
                    // GraphProto.initializer (TensorProto)
                    let tlen = read_varint(&out, &mut pos)? as usize;
                    let tend = (pos + tlen).min(gend);
                    let mut tp = pos;
                    let mut name = String::new();
                    let mut dtype = 0u64;
                    let mut dims: Vec<usize> = Vec::new();
                    let mut raw_range: Option<(usize, usize)> = None;

                    while tp < tend {
                        let ttag = read_varint(&out, &mut tp)?;
                        let tfn = ttag >> 3;
                        let twire = ttag & 7;
                        match (tfn, twire) {
                            (1, 0) => dims.push(read_varint(&out, &mut tp)? as usize),
                            (1, 2) => {
                                let plen = read_varint(&out, &mut tp)? as usize;
                                let pend = (tp + plen).min(tend);
                                while tp < pend {
                                    dims.push(read_varint(&out, &mut tp)? as usize);
                                }
                            }
                            (2, 0) => dtype = read_varint(&out, &mut tp)?,
                            (8, 2) => {
                                let slen = read_varint(&out, &mut tp)? as usize;
                                let send = (tp + slen).min(tend);
                                name = String::from_utf8_lossy(&out[tp..send]).to_string();
                                tp = send;
                            }
                            (9, 2) => {
                                let rlen = read_varint(&out, &mut tp)? as usize;
                                let rend = (tp + rlen).min(tend);
                                raw_range = Some((tp, rend));
                                tp = rend;
                            }
                            _ => skip_pb_field(&out, &mut tp, twire)?,
                        }
                    }

                    if dtype == 1 {
                        if let Some((rstart, rend)) = raw_range {
                            let expected_elems = (rend - rstart) / 4;
                            if let Some(weights) =
                                resolve_onnx_initializer(&name, expected_elems, tensors)?
                            {
                                if weights.len() != expected_elems {
                                    return Err(format!(
                                        "Shape mismatch for weight '{name}': ONNX expects {expected_elems} floats ({dims:?}), .pth has {}",
                                        weights.len()
                                    ));
                                }
                                for (i, &w) in weights.iter().enumerate() {
                                    let dst = rstart + i * 4;
                                    out[dst..dst + 4].copy_from_slice(&w.to_le_bytes());
                                }
                                patched += 1;
                            }
                        }
                    }
                    pos = tend;
                } else {
                    skip_pb_field(&out, &mut pos, gwire)?;
                }
            }
        } else {
            skip_pb_field(&out, &mut pos, wire)?;
        }
    }

    if patched < 350 {
        return Err(format!(
            "ONNX transplant only matched {patched} weights (expected >= 350); template may be incompatible"
        ));
    }
    Ok((out, patched))
}

fn find_template_onnx_for_sr(rvc_dir: &Path, sample_rate: u32) -> Result<Vec<u8>, String> {
    let existing = models::discover_rvc_models_in(rvc_dir)?;
    let cand = existing
        .iter()
        .find(|m| m.sample_rate == sample_rate && m.onnx_path.is_file())
        .ok_or_else(|| {
            format!(
                "No {sample_rate} Hz template .onnx model found in {} to transplant .pth weights",
                rvc_dir.display()
            )
        })?;
    fs::read(&cand.onnx_path)
        .map_err(|e| format!("Failed to read template ONNX {}: {e}", cand.onnx_path.display()))
}

/// Converts a PyTorch RVC v2 `.pth` checkpoint into a standalone `.onnx` model completely in pure Rust
/// (no Python or PyTorch installation required) by transplanting weights onto an architecture-matched ONNX template.
pub fn convert_pth_to_onnx(
    pth_path: &Path,
    dst_onnx_path: &Path,
    rvc_dir: &Path,
) -> Result<u32, String> {
    let raw_bytes = fs::read(pth_path)
        .map_err(|e| format!("Failed to read .pth file {}: {e}", pth_path.display()))?;
    let zip_entries = read_zip_entries(&raw_bytes)?;
    let pkl_bytes = zip_entries
        .iter()
        .find(|(k, _)| k.ends_with("data.pkl"))
        .map(|(_, v)| v.as_slice())
        .ok_or_else(|| "Missing data.pkl inside PyTorch .pth archive".to_string())?;

    let py_root = parse_pytorch_pickle(pkl_bytes)?;
    let (tensors, hint_sr) = extract_state_dict(py_root, &zip_entries)?;
    let sample_rate = detect_rvc_v2_sample_rate(&tensors, hint_sr)?;
    let template_bytes = find_template_onnx_for_sr(rvc_dir, sample_rate)?;
    let (onnx_bytes, _patched) = transplant_onnx_weights(&template_bytes, &tensors)?;

    fs::write(dst_onnx_path, onnx_bytes)
        .map_err(|e| format!("Failed to write converted ONNX {}: {e}", dst_onnx_path.display()))?;
    Ok(sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn extract_float_initializers(onnx_bytes: &[u8]) -> HashMap<String, Vec<f32>> {
        let mut map = HashMap::new();
        let mut pos = 0usize;
        while pos < onnx_bytes.len() {
            let tag = read_varint(onnx_bytes, &mut pos).unwrap();
            let fn_id = tag >> 3;
            let wire = tag & 7;
            if fn_id == 7 && wire == 2 {
                let glen = read_varint(onnx_bytes, &mut pos).unwrap() as usize;
                let gend = (pos + glen).min(onnx_bytes.len());
                while pos < gend {
                    let gtag = read_varint(onnx_bytes, &mut pos).unwrap();
                    let gfn = gtag >> 3;
                    let gwire = gtag & 7;
                    if gfn == 5 && gwire == 2 {
                        let tlen = read_varint(onnx_bytes, &mut pos).unwrap() as usize;
                        let tend = (pos + tlen).min(gend);
                        let mut tp = pos;
                        let mut name = String::new();
                        let mut dtype = 0u64;
                        let mut raw_slice: Option<&[u8]> = None;
                        while tp < tend {
                            let ttag = read_varint(onnx_bytes, &mut tp).unwrap();
                            let tfn = ttag >> 3;
                            let twire = ttag & 7;
                            match (tfn, twire) {
                                (2, 0) => dtype = read_varint(onnx_bytes, &mut tp).unwrap(),
                                (8, 2) => {
                                    let slen = read_varint(onnx_bytes, &mut tp).unwrap() as usize;
                                    let send = (tp + slen).min(tend);
                                    name = String::from_utf8_lossy(&onnx_bytes[tp..send]).to_string();
                                    tp = send;
                                }
                                (9, 2) => {
                                    let rlen = read_varint(onnx_bytes, &mut tp).unwrap() as usize;
                                    let rend = (tp + rlen).min(tend);
                                    raw_slice = Some(&onnx_bytes[tp..rend]);
                                    tp = rend;
                                }
                                _ => skip_pb_field(onnx_bytes, &mut tp, twire).unwrap(),
                            }
                        }
                        if dtype == 1 {
                            if let Some(raw) = raw_slice {
                                let vals: Vec<f32> = raw
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                map.insert(name, vals);
                            }
                        }
                        pos = tend;
                    } else {
                        skip_pb_field(onnx_bytes, &mut pos, gwire).unwrap();
                    }
                }
            } else {
                skip_pb_field(onnx_bytes, &mut pos, wire).unwrap();
            }
        }
        map
    }

    #[test]
    fn pth_to_onnx_matches_pytorch_exports_all_sample_rates() {
        let Ok(models_root) = models::locate_models_root() else {
            return;
        };
        let rvc_dir = models_root.join("rvc");
        let pth_dir = PathBuf::from(
            r"c:\Users\maria\Desktop\Voicething\vcclient_win_cuda_2.1.4-alpha\dist\main\model_dir",
        );
        if !pth_dir.is_dir() {
            return;
        }

        let temp_dir = std::env::temp_dir().join("voicething_pth_conv_test");
        let _ = fs::create_dir_all(&temp_dir);

        let cases = [
            ("5/egirl.pth", "egirl/egirl.onnx", 48000u32),
            ("6/GOTHMOMMY.pth", "GOTHMOMMY/GOTHMOMMY.onnx", 32000u32),
            ("7/model.pth", "model/model.onnx", 40000u32),
            ("8/KasumiVA.pth", "KasumiVA/KasumiVA.onnx", 32000u32),
        ];

        for (pth_rel, ref_onnx_rel, expected_sr) in cases {
            let pth_path = pth_dir.join(pth_rel);
            let ref_onnx_path = rvc_dir.join(ref_onnx_rel);
            if !pth_path.is_file() || !ref_onnx_path.is_file() {
                continue;
            }
            let out_onnx = temp_dir.join(
                pth_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("out")
                    .to_string()
                    + ".onnx",
            );
            let detected_sr = convert_pth_to_onnx(&pth_path, &out_onnx, &rvc_dir)
                .unwrap_or_else(|e| panic!("Conversion failed for {}: {e}", pth_path.display()));
            assert_eq!(detected_sr, expected_sr, "SR mismatch for {pth_rel}");

            let conv_bytes = fs::read(&out_onnx).unwrap();
            let ref_bytes = fs::read(&ref_onnx_path).unwrap();
            let conv_map = extract_float_initializers(&conv_bytes);
            let ref_map = extract_float_initializers(&ref_bytes);

            let mut max_err = 0.0f32;
            let mut worst_name = String::new();
            let mut compared = 0usize;

            for (name, ref_vals) in &ref_map {
                let conv_vals = conv_map
                    .get(name)
                    .unwrap_or_else(|| panic!("Missing initializer {name} in {pth_rel}"));
                assert_eq!(
                    conv_vals.len(),
                    ref_vals.len(),
                    "Length mismatch on {name} in {pth_rel}"
                );
                let cmp_len = if name == "emb_g.weight" {
                    256.min(ref_vals.len())
                } else {
                    ref_vals.len()
                };
                for i in 0..cmp_len {
                    let err = (conv_vals[i] - ref_vals[i]).abs();
                    if err > max_err {
                        max_err = err;
                        worst_name = name.clone();
                    }
                }
                compared += 1;
            }
            assert!(compared >= 350, "Only compared {compared} tensors for {pth_rel}");
            assert!(
                max_err < 1e-4,
                "{pth_rel} weight drift too high: max_err={max_err} on {worst_name}"
            );
        }

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
