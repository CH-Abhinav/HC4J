//! Zero-dependency GGUF (`gpt2` ByteLevel BPE + `llama` SentencePiece) and
//! HuggingFace `tokenizer.json` tokenizer with incremental [`StreamDecoder`].

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use hc4rs::io::gguf::{GgufFile, GgufValue};
use hc4rs::{Hc4jError, Hc4jResult};

use crate::json::JsonValue;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitBehavior {
    Isolated,
    Removed,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

impl SplitBehavior {
    fn from_hf_str(s: &str) -> Self {
        match s {
            "Removed" => Self::Removed,
            "MergedWithPrevious" => Self::MergedWithPrevious,
            "MergedWithNext" => Self::MergedWithNext,
            "Contiguous" => Self::Contiguous,
            _ => Self::Isolated,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegexKind {
    Gpt2,
    Qwen2,
    Llama3,
    WordsOnly,
    Whitespace,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitPattern {
    Literal(String),
    Regex(RegexKind),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrependScheme {
    First,
    Always,
    Never,
}

#[derive(Debug, Clone)]
pub enum NormalizerStep {
    Prepend(String),
    Replace(String, String),
    Lowercase,
    Strip { left: bool, right: bool },
}

#[derive(Debug, Clone)]
pub enum PreTokenStep {
    Split {
        pattern: SplitPattern,
        behavior: SplitBehavior,
        invert: bool,
    },
    Digits {
        individual_digits: bool,
    },
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
    },
    Metaspace {
        replacement: char,
        prepend_scheme: PrependScheme,
        split: bool,
    },
    WhitespaceSplit,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(u32, u32), u32>,
    scores: Option<Vec<f32>>,
    special_token_ids: HashSet<u32>,
    special_tokens_sorted: Vec<(String, u32)>,
    byte_tokens: [Option<u32>; 256],
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    normalizers: Vec<NormalizerStep>,
    pre_tokenizers: Vec<PreTokenStep>,
    is_sentencepiece: bool,
    is_byte_level_decoder: bool,
    sp_add_space_prefix: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
}

impl Tokenizer {
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(String::as_str)
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_token_ids.contains(&id)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Hc4jResult<Self> {
        let meta = gguf.metadata();
        let model_kind = meta
            .get("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .unwrap_or("gpt2");

        let tokens_ref = meta
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_string_array)
            .ok_or(Hc4jError::InvalidParam(
                "GGUF missing tokenizer.ggml.tokens array",
            ))?;
        let vocab: Vec<String> = tokens_ref.into_iter().map(str::to_owned).collect();

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut byte_tokens = [None; 256];
        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(tok.clone()).or_insert(id);
            if let Some(byte_val) = parse_byte_token_hex(tok) {
                byte_tokens[byte_val as usize] = Some(id);
            }
        }

        let mut special_token_ids = HashSet::new();
        if let Some(GgufValue::Array(types)) = meta.get("tokenizer.ggml.token_type") {
            for (idx, val) in types.iter().enumerate() {
                if let Some(kind) = val.as_u32() {
                    // llama.cpp GGUF token_type: 3 = CONTROL (BOS/EOS/special), 4 = USER_DEFINED
                    if kind == 3 {
                        special_token_ids.insert(idx as u32);
                    }
                    if kind == 6
                        && let Some(tok) = vocab.get(idx)
                        && let Some(b) = parse_byte_token_hex(tok)
                    {
                        byte_tokens[b as usize] = Some(idx as u32);
                    }
                }
            }
        }

        let bos_token_id = meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u32)
            .filter(|&id| (id as usize) < vocab.len());
        let eos_token_id = meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u32)
            .filter(|&id| (id as usize) < vocab.len());
        if let Some(id) = bos_token_id {
            special_token_ids.insert(id);
        }
        if let Some(id) = eos_token_id {
            special_token_ids.insert(id);
        }

        let mut merges = HashMap::new();
        if let Some(merge_strs) = meta
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_string_array)
        {
            for (rank, line) in merge_strs.iter().enumerate() {
                if let Some((a, b)) = split_merge_pair(line)
                    && let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b))
                {
                    merges.entry((ia, ib)).or_insert(rank as u32);
                }
            }
        }

        let scores = meta
            .get("tokenizer.ggml.scores")
            .and_then(GgufValue::as_f32_array);

        let is_sentencepiece = model_kind.eq_ignore_ascii_case("llama");
        let add_bos_token = meta
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(is_sentencepiece);
        let add_eos_token = meta
            .get("tokenizer.ggml.add_eos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let sp_add_space_prefix = meta
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(GgufValue::as_bool)
            .unwrap_or(true);

        let pre_name = meta
            .get("tokenizer.ggml.pre")
            .and_then(GgufValue::as_str)
            .unwrap_or("default");

        let pre_tokenizers = if is_sentencepiece {
            Vec::new()
        } else {
            build_gguf_pre_tokenizers(pre_name)
        };

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();
        let special_tokens_sorted = build_sorted_specials(&vocab, &special_token_ids);

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            scores,
            special_token_ids,
            special_tokens_sorted,
            byte_tokens,
            byte_encoder,
            byte_decoder,
            normalizers: Vec::new(),
            pre_tokenizers,
            is_sentencepiece,
            is_byte_level_decoder: !is_sentencepiece,
            sp_add_space_prefix,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            add_eos_token,
        })
    }

    pub fn from_hf_json_file(path: &Path) -> Hc4jResult<Self> {
        let json_path = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        let raw = fs::read_to_string(&json_path)
            .map_err(|_| Hc4jError::InvalidParam("failed to read tokenizer.json"))?;
        let mut tok = Self::from_hf_json_str(&raw)?;

        // Enrich optional BOS/EOS/add_bos_token from sibling tokenizer_config.json if present.
        if let Some(parent) = json_path.parent() {
            let cfg_path = parent.join("tokenizer_config.json");
            if cfg_path.is_file()
                && let Ok(cfg_raw) = fs::read_to_string(cfg_path)
                && let Ok(cfg_json) = JsonValue::parse(&cfg_raw)
            {
                if let Some(add_bos) = cfg_json.get("add_bos_token").and_then(JsonValue::as_bool) {
                    tok.add_bos_token = add_bos;
                }
                if let Some(add_eos) = cfg_json.get("add_eos_token").and_then(JsonValue::as_bool) {
                    tok.add_eos_token = add_eos;
                }
                if tok.bos_token_id.is_none()
                    && let Some(bos_str) = extract_token_field(cfg_json.get("bos_token"))
                    && let Some(&id) = tok.token_to_id.get(bos_str)
                {
                    tok.bos_token_id = Some(id);
                }
                if tok.eos_token_id.is_none()
                    && let Some(eos_str) = extract_token_field(cfg_json.get("eos_token"))
                    && let Some(&id) = tok.token_to_id.get(eos_str)
                {
                    tok.eos_token_id = Some(id);
                }
            }
        }
        Ok(tok)
    }

    pub fn from_hf_json_str(raw: &str) -> Hc4jResult<Self> {
        let root = JsonValue::parse(raw)
            .map_err(|_| Hc4jError::InvalidParam("invalid JSON in tokenizer.json"))?;
        let model = root
            .get("model")
            .ok_or(Hc4jError::InvalidParam("tokenizer.json missing model object"))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(JsonValue::as_object)
            .ok_or(Hc4jError::InvalidParam("tokenizer.json missing model.vocab"))?;

        let mut max_id = 0usize;
        for v in vocab_obj.values() {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        let added = root
            .get("added_tokens")
            .and_then(JsonValue::as_array)
            .unwrap_or(&[]);
        for item in added {
            if let Some(id) = item.get("id").and_then(JsonValue::as_u64) {
                max_id = max_id.max(id as usize);
            }
        }

        let mut vocab = vec![String::new(); max_id + 1];
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (k, v) in vocab_obj {
            if let Some(id_u64) = v.as_u64() {
                let id = id_u64 as usize;
                vocab[id] = k.clone();
                token_to_id.insert(k.clone(), id as u32);
            }
        }

        let mut special_token_ids = HashSet::new();
        for item in added {
            if let (Some(content), Some(id_u64)) = (
                item.get("content").and_then(JsonValue::as_str),
                item.get("id").and_then(JsonValue::as_u64),
            ) {
                let id = id_u64 as usize;
                if id >= vocab.len() {
                    vocab.resize(id + 1, String::new());
                }
                vocab[id] = content.to_owned();
                token_to_id.insert(content.to_owned(), id as u32);
                if item.get("special").and_then(JsonValue::as_bool) == Some(true) {
                    special_token_ids.insert(id as u32);
                }
            }
        }

        // Merges: supports both `"a b"` and `["a", "b"]`.
        let mut merges = HashMap::new();
        if let Some(merge_arr) = model.get("merges").and_then(JsonValue::as_array) {
            for (rank, entry) in merge_arr.iter().enumerate() {
                let pair = if let Some(s) = entry.as_str() {
                    split_merge_pair(s)
                } else if let Some(arr) = entry.as_array()
                    && arr.len() >= 2
                {
                    match (arr[0].as_str(), arr[1].as_str()) {
                        (Some(a), Some(b)) => Some((a, b)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((a, b)) = pair
                    && let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b))
                {
                    merges.entry((ia, ib)).or_insert(rank as u32);
                }
            }
        }

        // Byte fallback array (<0x00> .. <0xFF>).
        let mut byte_tokens = [None; 256];
        for (idx, tok) in vocab.iter().enumerate() {
            if let Some(b) = parse_byte_token_hex(tok) {
                byte_tokens[b as usize] = Some(idx as u32);
            }
        }

        let mut normalizers = Vec::new();
        if let Some(norm) = root.get("normalizer")
            && !norm.is_null()
        {
            parse_normalizer(norm, &mut normalizers);
        }

        let mut pre_tokenizers = Vec::new();
        if let Some(pt) = root.get("pre_tokenizer")
            && !pt.is_null()
        {
            parse_pre_tokenizer(pt, &mut pre_tokenizers);
        }

        // Inspect post_processor & decoder for special BOS/EOS detection & ByteLevel decoding.
        let mut bos_token_id = None;
        let mut eos_token_id = None;
        let mut add_bos_token = false;
        let mut add_eos_token = false;
        if let Some(pp) = root.get("post_processor")
            && !pp.is_null()
        {
            inspect_post_processor(
                pp,
                &mut special_token_ids,
                &mut bos_token_id,
                &mut eos_token_id,
                &mut add_bos_token,
                &mut add_eos_token,
            );
        }

        // Special-only BOS/EOS fallback (matches BpeTokenizer.java: never promote plain vocab tokens without special=true!).
        if bos_token_id.is_none() {
            for cand in ["<bos>", "<|begin_of_text|>", "<s>"] {
                if let Some(&id) = token_to_id.get(cand)
                    && special_token_ids.contains(&id)
                {
                    bos_token_id = Some(id);
                    break;
                }
            }
        }
        if eos_token_id.is_none() {
            for cand in ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>", "<eos>", "</s>"] {
                if let Some(&id) = token_to_id.get(cand)
                    && special_token_ids.contains(&id)
                {
                    eos_token_id = Some(id);
                    break;
                }
            }
        }

        let is_byte_level_decoder = root
            .get("decoder")
            .map(has_byte_level_node)
            .unwrap_or(false)
            || pre_tokenizers
                .iter()
                .any(|p| matches!(p, PreTokenStep::ByteLevel { .. }));

        let is_sentencepiece = pre_tokenizers
            .iter()
            .any(|p| matches!(p, PreTokenStep::Metaspace { .. }))
            && !is_byte_level_decoder;

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();
        let special_tokens_sorted = build_sorted_specials(&vocab, &special_token_ids);

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            scores: None,
            special_token_ids,
            special_tokens_sorted,
            byte_tokens,
            byte_encoder,
            byte_decoder,
            normalizers,
            pre_tokenizers,
            is_sentencepiece,
            is_byte_level_decoder,
            sp_add_space_prefix: false,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            add_eos_token,
        })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special_tokens && self.add_bos_token
            && let Some(bos) = self.bos_token_id
        {
            out.push(bos);
        }

        if text.is_empty() {
            if add_special_tokens && self.add_eos_token
                && let Some(eos) = self.eos_token_id
            {
                out.push(eos);
            }
            return out;
        }

        let segments = self.split_on_special_tokens(text);
        for seg in segments {
            match seg {
                Segment::Special(id) => out.push(id),
                Segment::Text(slice) => {
                    let normalized = self.apply_normalizers(slice);
                    if normalized.is_empty() {
                        continue;
                    }
                    if self.is_sentencepiece && self.pre_tokenizers.is_empty() {
                        self.encode_sentencepiece_gguf(&normalized, &mut out);
                    } else {
                        let pieces = self.apply_pre_tokenizers(&normalized);
                        for piece in pieces {
                            if self.scores.is_some() && !self.is_byte_level_decoder {
                                self.encode_piece_with_scores(&piece, &mut out);
                            } else {
                                self.encode_piece_with_merges(&piece, &mut out);
                            }
                        }
                    }
                }
            }
        }

        if add_special_tokens && self.add_eos_token
            && let Some(eos) = self.eos_token_id
        {
            out.push(eos);
        }
        out
    }

    pub fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> String {
        let mut decoder = StreamDecoder::new();
        let mut out = String::new();
        for &id in tokens {
            out.push_str(&decoder.push(self, id, skip_special_tokens));
        }
        out.push_str(&decoder.flush());
        out
    }

    /// Appends raw decoded bytes for a single token ID into `bytes_out` (without lossy UTF-8 replacement
    /// until `StreamDecoder` flushes complete UTF-8 scalar values).
    fn decode_token_raw_bytes(&self, token_id: u32, skip_special_tokens: bool, bytes_out: &mut Vec<u8>) {
        if skip_special_tokens && self.special_token_ids.contains(&token_id) {
            return;
        }
        let Some(tok) = self.vocab.get(token_id as usize) else {
            return;
        };
        if !skip_special_tokens && self.special_token_ids.contains(&token_id) {
            bytes_out.extend_from_slice(tok.as_bytes());
            return;
        }
        if let Some(b) = parse_byte_token_hex(tok) {
            bytes_out.push(b);
            return;
        }
        if self.is_byte_level_decoder {
            for ch in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    bytes_out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes_out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        } else {
            for ch in tok.chars() {
                if ch == '\u{2581}' {
                    bytes_out.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes_out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }

    fn split_on_special_tokens<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        if self.special_tokens_sorted.is_empty() {
            return vec![Segment::Text(text)];
        }
        let mut segments = Vec::new();
        let mut pos = 0usize;
        let mut text_start = 0usize;
        while pos < text.len() {
            let tail = &text[pos..];
            let mut matched = None;
            for (pat, id) in &self.special_tokens_sorted {
                if tail.starts_with(pat.as_str()) {
                    matched = Some((pat.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if pos > text_start {
                    segments.push(Segment::Text(&text[text_start..pos]));
                }
                segments.push(Segment::Special(id));
                pos += len;
                text_start = pos;
            } else {
                let ch_len = tail.chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }
        if text_start < text.len() {
            segments.push(Segment::Text(&text[text_start..]));
        }
        segments
    }

    fn apply_normalizers(&self, input: &str) -> String {
        if self.normalizers.is_empty() {
            return input.to_owned();
        }
        let mut cur = input.to_owned();
        for step in &self.normalizers {
            match step {
                NormalizerStep::Prepend(p) => {
                    if !cur.is_empty() {
                        cur = format!("{p}{cur}");
                    }
                }
                NormalizerStep::Replace(from, to) => {
                    if !from.is_empty() {
                        cur = cur.replace(from, to);
                    }
                }
                NormalizerStep::Lowercase => {
                    cur = cur.to_lowercase();
                }
                NormalizerStep::Strip { left, right } => {
                    let trimmed = match (*left, *right) {
                        (true, true) => cur.trim(),
                        (true, false) => cur.trim_start(),
                        (false, true) => cur.trim_end(),
                        (false, false) => cur.as_str(),
                    };
                    cur = trimmed.to_owned();
                }
            }
        }
        cur
    }

    fn apply_pre_tokenizers(&self, input: &str) -> Vec<String> {
        if self.pre_tokenizers.is_empty() {
            return vec![input.to_owned()];
        }
        let mut pieces = vec![input.to_owned()];
        let mut is_first_piece_overall = true;
        for step in &self.pre_tokenizers {
            let mut next = Vec::with_capacity(pieces.len());
            match step {
                PreTokenStep::Split {
                    pattern,
                    behavior,
                    invert,
                } => {
                    for p in &pieces {
                        split_with_pattern(p, pattern, behavior, *invert, &mut next);
                    }
                }
                PreTokenStep::Digits { individual_digits } => {
                    for p in &pieces {
                        split_digits(p, *individual_digits, &mut next);
                    }
                }
                PreTokenStep::ByteLevel {
                    add_prefix_space,
                    use_regex,
                } => {
                    let mut intermediate = Vec::new();
                    if *use_regex {
                        for p in &pieces {
                            let s = if *add_prefix_space && is_first_piece_overall && !p.starts_with(' ') {
                                format!(" {p}")
                            } else {
                                p.clone()
                            };
                            is_first_piece_overall = false;
                            split_regex(&s, &RegexKind::Gpt2, &mut intermediate);
                        }
                    } else {
                        for p in &pieces {
                            let s = if *add_prefix_space && is_first_piece_overall && !p.starts_with(' ') {
                                format!(" {p}")
                            } else {
                                p.clone()
                            };
                            is_first_piece_overall = false;
                            intermediate.push(s);
                        }
                    }
                    for chunk in intermediate {
                        next.push(self.encode_gpt2_bytes(chunk.as_bytes()));
                    }
                }
                PreTokenStep::Metaspace {
                    replacement,
                    prepend_scheme,
                    split,
                } => {
                    for (idx, p) in pieces.iter().enumerate() {
                        let should_prepend = match prepend_scheme {
                            PrependScheme::Always => !p.starts_with(*replacement) && !p.starts_with(' '),
                            PrependScheme::First => idx == 0 && is_first_piece_overall && !p.starts_with(*replacement) && !p.starts_with(' '),
                            PrependScheme::Never => false,
                        };
                        is_first_piece_overall = false;
                        let mut transformed = String::with_capacity(p.len() + 4);
                        if should_prepend && !p.is_empty() {
                            transformed.push(*replacement);
                        }
                        for ch in p.chars() {
                            transformed.push(if ch == ' ' { *replacement } else { ch });
                        }
                        if *split {
                            split_on_metaspace(&transformed, *replacement, &mut next);
                        } else if !transformed.is_empty() {
                            next.push(transformed);
                        }
                    }
                }
                PreTokenStep::WhitespaceSplit => {
                    for p in &pieces {
                        for w in p.split_whitespace() {
                            next.push(w.to_owned());
                        }
                    }
                }
            }
            pieces = next;
        }
        pieces
    }

    fn encode_gpt2_bytes(&self, bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(self.byte_encoder[b as usize]);
        }
        out
    }

    fn encode_piece_with_merges(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.token_to_id.get(piece) {
            out.push(id);
            return;
        }

        let mut ids: Vec<u32> = Vec::with_capacity(piece.len());
        let mut ch_buf = [0u8; 4];
        for ch in piece.chars() {
            let s = ch.encode_utf8(&mut ch_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            } else {
                // Fallback: raw UTF-8 bytes mapped via <0xXX> or GPT-2 byte tokens.
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_tokens[b as usize] {
                        ids.push(bid);
                    } else {
                        let mapped = self.byte_encoder[b as usize];
                        let mut ms_buf = [0u8; 4];
                        let ms = mapped.encode_utf8(&mut ms_buf);
                        if let Some(&id) = self.token_to_id.get(ms) {
                            ids.push(id);
                        }
                    }
                }
            }
        }

        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = None;
            let mut best_merged = 0u32;
            for i in 0..(ids.len() - 1) {
                let pair = (ids[i], ids[i + 1]);
                if let Some(&rank) = self.merges.get(&pair)
                    && rank < best_rank
                    && let Some(&merged_id) = self
                        .token_to_id
                        .get(&format!("{}{}", self.vocab[pair.0 as usize], self.vocab[pair.1 as usize]))
                {
                    best_rank = rank;
                    best_idx = Some(i);
                    best_merged = merged_id;
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            ids[idx] = best_merged;
            ids.remove(idx + 1);
        }

        out.extend_from_slice(&ids);
    }

    fn encode_sentencepiece_gguf(&self, text: &str, out: &mut Vec<u32>) {
        let mut prepared = String::with_capacity(text.len() + 4);
        if self.sp_add_space_prefix && !text.starts_with(' ') && !text.starts_with('\u{2581}') {
            prepared.push('\u{2581}');
        }
        for ch in text.chars() {
            prepared.push(if ch == ' ' { '\u{2581}' } else { ch });
        }
        self.encode_piece_with_scores(&prepared, out);
    }

    fn encode_piece_with_scores(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.token_to_id.get(piece) {
            out.push(id);
            return;
        }

        let mut ids: Vec<u32> = Vec::with_capacity(piece.len());
        let mut ch_buf = [0u8; 4];
        for ch in piece.chars() {
            let s = ch.encode_utf8(&mut ch_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_tokens[b as usize] {
                        ids.push(bid);
                    }
                }
            }
        }

        if !self.merges.is_empty() {
            // Unpack merges-based BPE over characters.
            while ids.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_idx = None;
                let mut best_merged = 0u32;
                for i in 0..(ids.len() - 1) {
                    let pair = (ids[i], ids[i + 1]);
                    if let Some(&rank) = self.merges.get(&pair)
                        && rank < best_rank
                        && let Some(&merged_id) = self.token_to_id.get(&format!(
                            "{}{}",
                            self.vocab[pair.0 as usize],
                            self.vocab[pair.1 as usize]
                        ))
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                        best_merged = merged_id;
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                ids[idx] = best_merged;
                ids.remove(idx + 1);
            }
            out.extend_from_slice(&ids);
            return;
        }

        let Some(scores) = &self.scores else {
            out.extend_from_slice(&ids);
            return;
        };

        // Score-based SentencePiece BPE merge loop (highest score wins, matching llama.cpp).
        while ids.len() >= 2 {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = None;
            let mut best_merged = 0u32;
            for i in 0..(ids.len() - 1) {
                let merged_str = format!(
                    "{}{}",
                    self.vocab[ids[i] as usize],
                    self.vocab[ids[i + 1] as usize]
                );
                if let Some(&merged_id) = self.token_to_id.get(&merged_str) {
                    let sc = scores.get(merged_id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = Some(i);
                        best_merged = merged_id;
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            ids[idx] = best_merged;
            ids.remove(idx + 1);
        }

        out.extend_from_slice(&ids);
    }
}

/// Incremental UTF-8 safe streaming decoder across token boundaries.
#[derive(Debug, Default, Clone)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, tokenizer: &Tokenizer, token_id: u32, skip_special_tokens: bool) -> String {
        tokenizer.decode_token_raw_bytes(token_id, skip_special_tokens, &mut self.pending);
        self.drain_valid_utf8()
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid_utf8(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // Safety: `from_utf8` verified `..valid_up_to` is valid UTF-8.
                        let prefix = std::str::from_utf8(&self.pending[..valid_up_to])
                            .unwrap_or_default()
                            .to_owned();
                        out.push_str(&prefix);
                        self.pending.drain(..valid_up_to);
                    }
                    if err.error_len().is_none() {
                        // Incomplete multi-byte sequence at the tail: wait for next token.
                        break;
                    }
                    // Truly invalid byte: emit replacement char and advance past it.
                    let bad_len = err.error_len().unwrap_or(1);
                    out.push('\u{FFFD}');
                    self.pending.drain(..bad_len);
                }
            }
        }
        out
    }
}

enum Segment<'a> {
    Special(u32),
    Text(&'a str),
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut encoder = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in 0u8..=255 {
        if (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE {
            is_direct[b as usize] = true;
            encoder[b as usize] = b as char;
        }
    }
    let mut n = 0u32;
    for b in 0..256usize {
        if !is_direct[b] {
            encoder[b] = char::from_u32(256 + n).unwrap_or(' ');
            n += 1;
        }
    }
    let mut decoder = HashMap::with_capacity(256);
    for (b, &ch) in encoder.iter().enumerate() {
        decoder.insert(ch, b as u8);
    }
    (encoder, decoder)
}

fn build_sorted_specials(vocab: &[String], special_ids: &HashSet<u32>) -> Vec<(String, u32)> {
    let mut out = Vec::new();
    for &id in special_ids {
        if let Some(tok) = vocab.get(id as usize)
            && !tok.is_empty()
        {
            out.push((tok.clone(), id));
        }
    }
    out.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
    out
}

fn parse_byte_token_hex(tok: &str) -> Option<u8> {
    let bytes = tok.as_bytes();
    if bytes.len() == 6 && bytes.starts_with(b"<0x") && bytes[5] == b'>' {
        let hex = &tok[3..5];
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn split_merge_pair(line: &str) -> Option<(&str, &str)> {
    let space = line.find(' ')?;
    let left = &line[..space];
    let right = &line[(space + 1)..];
    if left.is_empty() || right.is_empty() {
        None
    } else {
        Some((left, right))
    }
}

fn extract_token_field(val: Option<&JsonValue>) -> Option<&str> {
    let v = val?;
    v.as_str()
        .or_else(|| v.get("content").and_then(JsonValue::as_str))
}

fn build_gguf_pre_tokenizers(pre: &str) -> Vec<PreTokenStep> {
    let p = pre.to_ascii_lowercase();
    if p.contains("llama3") || p.contains("llama-bpe") || p.contains("llama-v3") {
        vec![
            PreTokenStep::Split {
                pattern: SplitPattern::Regex(RegexKind::Llama3),
                behavior: SplitBehavior::Isolated,
                invert: false,
            },
            PreTokenStep::ByteLevel {
                add_prefix_space: false,
                use_regex: false,
            },
        ]
    } else if p.contains("qwen2") {
        vec![
            PreTokenStep::Split {
                pattern: SplitPattern::Regex(RegexKind::Qwen2),
                behavior: SplitBehavior::Isolated,
                invert: false,
            },
            PreTokenStep::ByteLevel {
                add_prefix_space: false,
                use_regex: false,
            },
        ]
    } else if p.contains("smollm") {
        vec![
            PreTokenStep::Digits {
                individual_digits: true,
            },
            PreTokenStep::ByteLevel {
                add_prefix_space: false,
                use_regex: true,
            },
        ]
    } else {
        vec![PreTokenStep::ByteLevel {
            add_prefix_space: false,
            use_regex: true,
        }]
    }
}

fn parse_normalizer(node: &JsonValue, out: &mut Vec<NormalizerStep>) {
    let kind = node.get("type").and_then(JsonValue::as_str).unwrap_or("");
    match kind {
        "Sequence" => {
            if let Some(items) = node.get("normalizers").and_then(JsonValue::as_array) {
                for item in items {
                    parse_normalizer(item, out);
                }
            }
        }
        "Prepend" => {
            if let Some(p) = node.get("prepend").and_then(JsonValue::as_str) {
                out.push(NormalizerStep::Prepend(p.to_owned()));
            }
        }
        "Replace" => {
            let from = node
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let to = node
                .get("content")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            if !from.is_empty() {
                out.push(NormalizerStep::Replace(from.to_owned(), to.to_owned()));
            }
        }
        "Lowercase" => out.push(NormalizerStep::Lowercase),
        "Strip" => {
            let left = node
                .get("strip_left")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let right = node
                .get("strip_right")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            out.push(NormalizerStep::Strip { left, right });
        }
        // NFC/NFD: pass through valid UTF-8 unchanged without external unicode tables.
        _ => {}
    }
}

fn parse_pre_tokenizer(node: &JsonValue, out: &mut Vec<PreTokenStep>) {
    let kind = node.get("type").and_then(JsonValue::as_str).unwrap_or("");
    match kind {
        "Sequence" => {
            if let Some(items) = node.get("pretokenizers").and_then(JsonValue::as_array) {
                for item in items {
                    parse_pre_tokenizer(item, out);
                }
            }
        }
        "ByteLevel" => {
            let add_prefix_space = node
                .get("add_prefix_space")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let use_regex = node
                .get("use_regex")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            out.push(PreTokenStep::ByteLevel {
                add_prefix_space,
                use_regex,
            });
        }
        "Digits" => {
            let individual_digits = node
                .get("individual_digits")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            out.push(PreTokenStep::Digits { individual_digits });
        }
        "Metaspace" => {
            let replacement = node
                .get("replacement")
                .and_then(JsonValue::as_str)
                .and_then(|s| s.chars().next())
                .unwrap_or('\u{2581}');
            let prepend_scheme = match node
                .get("prepend_scheme")
                .and_then(JsonValue::as_str)
                .unwrap_or("always")
            {
                "first" => PrependScheme::First,
                "never" => PrependScheme::Never,
                _ => PrependScheme::Always,
            };
            let split = node.get("split").and_then(JsonValue::as_bool).unwrap_or(true);
            out.push(PreTokenStep::Metaspace {
                replacement,
                prepend_scheme,
                split,
            });
        }
        "Split" => {
            let behavior = node
                .get("behavior")
                .and_then(JsonValue::as_str)
                .map(SplitBehavior::from_hf_str)
                .unwrap_or(SplitBehavior::Isolated);
            let invert = node.get("invert").and_then(JsonValue::as_bool).unwrap_or(false);
            let pat = node.get("pattern");
            let pattern = if let Some(lit) = pat.and_then(|p| p.get("String")).and_then(JsonValue::as_str) {
                SplitPattern::Literal(lit.to_owned())
            } else if let Some(rx) = pat.and_then(|p| p.get("Regex")).and_then(JsonValue::as_str) {
                SplitPattern::Regex(classify_regex(rx))
            } else {
                SplitPattern::Regex(RegexKind::Whitespace)
            };
            out.push(PreTokenStep::Split {
                pattern,
                behavior,
                invert,
            });
        }
        "WhitespaceSplit" | "Whitespace" => out.push(PreTokenStep::WhitespaceSplit),
        _ => {}
    }
}

fn classify_regex(rx: &str) -> RegexKind {
    if rx.contains("\\p{N}{1,3}") {
        RegexKind::Llama3
    } else if rx.contains("[^\\r\\n\\p{L}\\p{N}]?\\p{L}+") || rx.contains("\\p{N}") {
        RegexKind::Qwen2
    } else if rx.contains("'s|'t") {
        RegexKind::Gpt2
    } else if rx.contains("\\w") {
        RegexKind::WordsOnly
    } else {
        RegexKind::Whitespace
    }
}

fn inspect_post_processor(
    node: &JsonValue,
    special_ids: &mut HashSet<u32>,
    bos_id: &mut Option<u32>,
    eos_id: &mut Option<u32>,
    add_bos: &mut bool,
    add_eos: &mut bool,
) {
    let kind = node.get("type").and_then(JsonValue::as_str).unwrap_or("");
    match kind {
        "Sequence" => {
            if let Some(items) = node.get("processors").and_then(JsonValue::as_array) {
                for item in items {
                    inspect_post_processor(item, special_ids, bos_id, eos_id, add_bos, add_eos);
                }
            }
        }
        "TemplateProcessing" => {
            if let Some(specs) = node.get("special_tokens").and_then(JsonValue::as_object) {
                for (name, obj) in specs {
                    if let Some(ids) = obj.get("ids").and_then(JsonValue::as_array) {
                        for idv in ids {
                            if let Some(id) = idv.as_u64() {
                                let id_u32 = id as u32;
                                special_ids.insert(id_u32);
                                let lower = name.to_ascii_lowercase();
                                if (lower.contains("bos") || lower.contains("begin") || name == "<s>")
                                    && bos_id.is_none()
                                {
                                    *bos_id = Some(id_u32);
                                }
                                if (lower.contains("eos")
                                    || lower.contains("end")
                                    || lower.contains("eot")
                                    || name == "</s>")
                                    && eos_id.is_none()
                                {
                                    *eos_id = Some(id_u32);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(single) = node.get("single").and_then(JsonValue::as_array) {
                let mut seen_seq = false;
                for step in single {
                    if step.get("Sequence").is_some() {
                        seen_seq = true;
                    } else if step.get("SpecialToken").is_some() {
                        if !seen_seq {
                            *add_bos = true;
                        } else {
                            *add_eos = true;
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn has_byte_level_node(node: &JsonValue) -> bool {
    match node.get("type").and_then(JsonValue::as_str) {
        Some("ByteLevel") => true,
        Some("Sequence") => node
            .get("decoders")
            .and_then(JsonValue::as_array)
            .map(|arr| arr.iter().any(has_byte_level_node))
            .unwrap_or(false),
        _ => false,
    }
}

fn split_with_pattern(
    input: &str,
    pattern: &SplitPattern,
    behavior: &SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) {
    let spans: Vec<(usize, usize)> = match pattern {
        SplitPattern::Literal(lit) if !lit.is_empty() => {
            input.match_indices(lit).map(|(s, m)| (s, s + m.len())).collect()
        }
        SplitPattern::Literal(_) => Vec::new(),
        SplitPattern::Regex(rx) => find_regex_spans(input, rx),
    };

    if spans.is_empty() {
        if !input.is_empty() && !invert {
            out.push(input.to_owned());
        }
        return;
    }

    if invert {
        for (s, e) in spans {
            if e > s {
                out.push(input[s..e].to_owned());
            }
        }
        return;
    }

    let mut tokens: Vec<(bool, &str)> = Vec::new();
    let mut cursor = 0usize;
    for (s, e) in spans {
        if s > cursor {
            tokens.push((false, &input[cursor..s]));
        }
        if e > s {
            tokens.push((true, &input[s..e]));
        }
        cursor = e;
    }
    if cursor < input.len() {
        tokens.push((false, &input[cursor..]));
    }

    match behavior {
        SplitBehavior::Isolated => {
            for (_, tok) in tokens {
                if !tok.is_empty() {
                    out.push(tok.to_owned());
                }
            }
        }
        SplitBehavior::Removed => {
            for (is_match, tok) in tokens {
                if !is_match && !tok.is_empty() {
                    out.push(tok.to_owned());
                }
            }
        }
        SplitBehavior::Contiguous => {
            let mut acc = String::new();
            let mut prev_was_match = false;
            for (is_match, tok) in tokens {
                if is_match {
                    if !prev_was_match && !acc.is_empty() {
                        out.push(std::mem::take(&mut acc));
                    }
                    acc.push_str(tok);
                    prev_was_match = true;
                } else {
                    if prev_was_match && !acc.is_empty() {
                        out.push(std::mem::take(&mut acc));
                    }
                    if !tok.is_empty() {
                        out.push(tok.to_owned());
                    }
                    prev_was_match = false;
                }
            }
            if !acc.is_empty() {
                out.push(acc);
            }
        }
        SplitBehavior::MergedWithPrevious => {
            let mut acc = String::new();
            for (is_match, tok) in tokens {
                if is_match {
                    acc.push_str(tok);
                } else {
                    if !acc.is_empty() {
                        out.push(std::mem::take(&mut acc));
                    }
                    acc.push_str(tok);
                }
            }
            if !acc.is_empty() {
                out.push(acc);
            }
        }
        SplitBehavior::MergedWithNext => {
            let mut pending = String::new();
            for (is_match, tok) in tokens {
                if is_match {
                    pending.push_str(tok);
                } else {
                    pending.push_str(tok);
                    out.push(std::mem::take(&mut pending));
                }
            }
            if !pending.is_empty() {
                out.push(pending);
            }
        }
    }
}

fn split_digits(input: &str, individual_digits: bool, out: &mut Vec<String>) {
    let mut start = 0usize;
    let mut cur_is_digit = None;
    for (idx, ch) in input.char_indices() {
        let is_d = ch.is_ascii_digit();
        match cur_is_digit {
            None => {
                start = idx;
                cur_is_digit = Some(is_d);
            }
            Some(_) if is_d && individual_digits => {
                if idx > start {
                    out.push(input[start..idx].to_owned());
                }
                start = idx;
                cur_is_digit = Some(true);
            }
            Some(prev_d) if prev_d != is_d => {
                if idx > start {
                    out.push(input[start..idx].to_owned());
                }
                start = idx;
                cur_is_digit = Some(is_d);
            }
            _ => {}
        }
    }
    if start < input.len() {
        out.push(input[start..].to_owned());
    }
}

fn split_on_metaspace(input: &str, replacement: char, out: &mut Vec<String>) {
    let mut start = 0usize;
    for (idx, ch) in input.char_indices() {
        if ch == replacement && idx > start {
            out.push(input[start..idx].to_owned());
            start = idx;
        }
    }
    if start < input.len() {
        out.push(input[start..].to_owned());
    }
}

fn split_regex(input: &str, kind: &RegexKind, out: &mut Vec<String>) {
    for (s, e) in find_regex_spans(input, kind) {
        if e > s {
            out.push(input[s..e].to_owned());
        }
    }
}

fn find_regex_spans(s: &str, kind: &RegexKind) -> Vec<(usize, usize)> {
    match kind {
        RegexKind::Gpt2 => scan_gpt2_spans(s),
        RegexKind::Qwen2 => scan_cl100k_spans(s, 1),
        RegexKind::Llama3 => scan_cl100k_spans(s, 3),
        RegexKind::WordsOnly => scan_word_spans(s),
        RegexKind::Whitespace => scan_whitespace_spans(s),
    }
}

/// Hand-written GPT-2 BPE regex scanner:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn scan_gpt2_spans(s: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < s.len() {
        let tail = &s[i..];
        if let Some(clen) = match_contraction_ci(tail, false) {
            spans.push((i, i + clen));
            i += clen;
            continue;
        }
        let ch = tail.chars().next().unwrap_or('\0');
        let rest_after_first = &tail[ch.len_utf8()..];
        let after_opt_space = if ch == ' ' { Some(rest_after_first) } else { None };

        if ch.is_alphabetic() {
            let end = i + take_while_len(tail, char::is_alphabetic);
            spans.push((i, end));
            i = end;
        } else if let Some(after) = after_opt_space
            && after.chars().next().is_some_and(char::is_alphabetic)
        {
            let end = i + 1 + take_while_len(after, char::is_alphabetic);
            spans.push((i, end));
            i = end;
        } else if ch.is_numeric() {
            let end = i + take_while_len(tail, char::is_numeric);
            spans.push((i, end));
            i = end;
        } else if let Some(after) = after_opt_space
            && after.chars().next().is_some_and(char::is_numeric)
        {
            let end = i + 1 + take_while_len(after, char::is_numeric);
            spans.push((i, end));
            i = end;
        } else if !ch.is_whitespace() {
            let end = i + take_while_len(tail, |c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric());
            spans.push((i, end));
            i = end;
        } else if let Some(after) = after_opt_space
            && after
                .chars()
                .next()
                .is_some_and(|c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric())
        {
            let end = i + 1 + take_while_len(after, |c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric());
            spans.push((i, end));
            i = end;
        } else {
            // `\s+(?!\S)|\s+`: if run of whitespace ends before a non-whitespace char and has len > 1, leave last ws char for next span.
            let ws_len = take_while_len(tail, char::is_whitespace);
            let next_after_ws = &tail[ws_len..];
            let adj_len = if !next_after_ws.is_empty() && tail[..ws_len].chars().count() > 1 {
                let last_ch = tail[..ws_len].chars().next_back().unwrap_or(' ');
                ws_len - last_ch.len_utf8()
            } else {
                ws_len
            };
            spans.push((i, i + adj_len));
            i += adj_len;
        }
    }
    spans
}

/// Hand-written CL100K / Qwen2 (`max_digits = 1`) & Llama-3 (`max_digits = 3`) scanner:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max_digits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn scan_cl100k_spans(s: &str, max_digits: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < s.len() {
        let tail = &s[i..];
        if let Some(clen) = match_contraction_ci(tail, true) {
            spans.push((i, i + clen));
            i += clen;
            continue;
        }
        let ch = tail.chars().next().unwrap_or('\0');
        let ch_len = ch.len_utf8();
        let after_ch = &tail[ch_len..];

        // `[^\r\n\p{L}\p{N}]?\p{L}+`
        if ch.is_alphabetic() {
            let end = i + take_while_len(tail, char::is_alphabetic);
            spans.push((i, end));
            i = end;
            continue;
        }
        if ch != '\r'
            && ch != '\n'
            && !ch.is_numeric()
            && after_ch.chars().next().is_some_and(char::is_alphabetic)
        {
            let end = i + ch_len + take_while_len(after_ch, char::is_alphabetic);
            spans.push((i, end));
            i = end;
            continue;
        }

        // `\p{N}{1,max_digits}`
        if ch.is_numeric() {
            let end = i + take_n_while_len(tail, max_digits, char::is_numeric);
            spans.push((i, end));
            i = end;
            continue;
        }

        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
            let mut len = take_while_len(tail, |c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric());
            len += take_while_len(&tail[len..], |c| c == '\r' || c == '\n');
            spans.push((i, i + len));
            i += len;
            continue;
        }
        if ch == ' '
            && after_ch
                .chars()
                .next()
                .is_some_and(|c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric())
        {
            let mut len = 1 + take_while_len(after_ch, |c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric());
            len += take_while_len(&tail[len..], |c| c == '\r' || c == '\n');
            spans.push((i, i + len));
            i += len;
            continue;
        }

        // `\s*[\r\n]+|\s+(?!\S)|\s+`
        let ws_len = take_while_len(tail, char::is_whitespace);
        let ws_slice = &tail[..ws_len];
        if let Some(last_nl) = ws_slice.rfind(['\r', '\n']) {
            let end_nl = last_nl + 1;
            spans.push((i, i + end_nl));
            i += end_nl;
        } else {
            let next_after_ws = &tail[ws_len..];
            let adj_len = if !next_after_ws.is_empty() && ws_slice.chars().count() > 1 {
                let last_ch = ws_slice.chars().next_back().unwrap_or(' ');
                ws_len - last_ch.len_utf8()
            } else {
                ws_len
            };
            spans.push((i, i + adj_len));
            i += adj_len;
        }
    }
    spans
}

fn scan_word_spans(s: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < s.len() {
        let tail = &s[i..];
        let ch = tail.chars().next().unwrap_or('\0');
        if ch.is_alphanumeric() || ch == '_' {
            let len = take_while_len(tail, |c| c.is_alphanumeric() || c == '_');
            spans.push((i, i + len));
            i += len;
        } else {
            i += ch.len_utf8();
        }
    }
    spans
}

fn scan_whitespace_spans(s: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < s.len() {
        let tail = &s[i..];
        let ch = tail.chars().next().unwrap_or('\0');
        if ch.is_whitespace() {
            let len = take_while_len(tail, char::is_whitespace);
            spans.push((i, i + len));
            i += len;
        } else {
            i += ch.len_utf8();
        }
    }
    spans
}

fn match_contraction_ci(s: &str, case_insensitive: bool) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    let check2 = |a: &str, b: &str| {
        if case_insensitive {
            a.eq_ignore_ascii_case(b)
        } else {
            a == b
        }
    };
    if s.len() >= 3 {
        let tri = &s[..3];
        if check2(tri, "'re") || check2(tri, "'ve") || check2(tri, "'ll") {
            return Some(3);
        }
    }
    if s.len() >= 2 {
        let bi = &s[..2];
        if check2(bi, "'s") || check2(bi, "'t") || check2(bi, "'m") || check2(bi, "'d") {
            return Some(2);
        }
    }
    None
}

fn take_while_len(s: &str, mut pred: impl FnMut(char) -> bool) -> usize {
    let mut len = 0usize;
    for ch in s.chars() {
        if !pred(ch) {
            break;
        }
        len += ch.len_utf8();
    }
    len
}

fn take_n_while_len(s: &str, max_chars: usize, mut pred: impl FnMut(char) -> bool) -> usize {
    let mut len = 0usize;
    for (count, ch) in s.chars().enumerate() {
        if count >= max_chars || !pred(ch) {
            break;
        }
        len += ch.len_utf8();
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;
    use hc4rs::io::gguf::GgufWriter;

    #[test]
    fn gguf_gpt2_bpe_roundtrip() {
        let mut path = std::env::temp_dir();
        path.push("hc4x_llm_tok_gpt2.gguf");
        let vocab = [
            "<|endoftext|>",
            "H",
            "e",
            "l",
            "o",
            "\u{0120}",
            "w",
            "r",
            "d",
            "He",
            "ll",
            "Hello",
            "\u{0120}w",
            "or",
            "ld",
            "\u{0120}world",
        ];
        let merges = ["H e", "l l", "He ll", "Hello", "\u{0120} w", "o r", "l d", "\u{0120}w or"];
        let mut writer = GgufWriter::new();
        writer.set_metadata("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
        writer.set_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vocab.iter().map(|s| GgufValue::String((*s).into())).collect()),
        );
        writer.set_metadata(
            "tokenizer.ggml.merges",
            GgufValue::Array(merges.iter().map(|s| GgufValue::String((*s).into())).collect()),
        );
        writer.set_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
        writer.set_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(0));
        writer.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let ids = tok.encode("Hello world", false);
        assert_eq!(tok.decode(&ids, false), "Hello world");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn gguf_llama_sentencepiece_roundtrip_and_byte_fallback() {
        let mut path = std::env::temp_dir();
        path.push("hc4x_llm_tok_spm.gguf");
        let vocab = [
            "<unk>", "<s>", "</s>", "\u{2581}", "h", "i", "\u{2581}h", "\u{2581}hi", "<0xF0>", "<0x9F>",
            "<0x98>", "<0x80>",
        ];
        let scores = [0.0f32, 0.0, 0.0, -1.0, -5.0, -5.0, -2.0, -0.5, -10.0, -10.0, -10.0, -10.0];
        let types = [2u32, 3, 3, 1, 1, 1, 1, 1, 6, 6, 6, 6];
        let mut writer = GgufWriter::new();
        writer.set_metadata("tokenizer.ggml.model", GgufValue::String("llama".into()));
        writer.set_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vocab.iter().map(|s| GgufValue::String((*s).into())).collect()),
        );
        writer.set_metadata(
            "tokenizer.ggml.scores",
            GgufValue::Array(scores.iter().map(|&f| GgufValue::F32(f)).collect()),
        );
        writer.set_metadata(
            "tokenizer.ggml.token_type",
            GgufValue::Array(types.iter().map(|&t| GgufValue::U32(t)).collect()),
        );
        writer.set_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
        writer.set_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(2));
        writer.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let ids = tok.encode("hi\u{1F600}", true);
        assert_eq!(ids.first(), Some(&1));
        assert_eq!(tok.decode(&ids, true), " hi\u{1F600}");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn hf_json_special_only_and_stream_decoder_split_utf8() {
        let json = r#"{
            "added_tokens": [
                {"id": 0, "content": "<|im_start|>", "special": true},
                {"id": 1, "content": "<|im_end|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Digits", "individual_digits": true},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}
                ]
            },
            "model": {
                "vocab": {
                    "<|im_start|>": 0,
                    "<|im_end|>": 1,
                    "<s>": 2,
                    "\u00f0": 3,
                    "\u0141": 4,
                    "\u013c": 5,
                    "\u0122": 6,
                    "4": 7,
                    "2": 8
                },
                "merges": []
            }
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        // Plain "<s>" in vocab without special=true MUST NOT become BOS.
        assert_ne!(tok.bos_token_id, Some(2));
        assert_eq!(tok.eos_token_id, Some(1));

        // Digits split "42" -> "4", "2"
        assert_eq!(tok.encode("42", false), vec![7, 8]);

        // Split multi-byte UTF-8 emoji U+1F680 across ByteLevel token boundaries via StreamDecoder.
        let mut sd = StreamDecoder::new();
        assert_eq!(sd.push(&tok, 3, true), "");
        assert_eq!(sd.push(&tok, 4, true), "");
        assert_eq!(sd.push(&tok, 5, true), "");
        assert_eq!(sd.push(&tok, 6, true), "\u{1F680}");
        assert_eq!(sd.flush(), "");
    }
}
