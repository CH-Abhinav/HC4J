//! Zero-dependency HuggingFace Hub resolver and local model cache backed by OS-native `curl`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use hc4rs::{Hc4jError, Hc4jResult};
use hc4x_llm::JsonValue;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfSpec {
    pub owner: String,
    pub repo: String,
    pub filename: Option<String>,
}

/// Parses `hf://owner/repo[:file.gguf]` or `owner/repo[:file.gguf]` into [`HfSpec`].
pub fn parse_hf_spec(target: &str) -> Option<HfSpec> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return None;
    }

    let explicit_hf = trimmed.starts_with("hf://");
    let body = if explicit_hf {
        &trimmed[5..]
    } else {
        // Avoid treating Unix/Windows filesystem paths as owner/repo specs.
        if trimmed.starts_with('/')
            || trimmed.starts_with('.')
            || trimmed.contains('\\')
            || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':')
        {
            return None;
        }
        trimmed
    };

    let (repo_part, filename) = match body.split_once(':') {
        Some((r, f)) => {
            if f.trim().is_empty() {
                return None;
            }
            (r, Some(f.trim().to_owned()))
        }
        None => (body, None),
    };

    let mut segments = repo_part.split('/');
    let owner = segments.next()?.trim();
    let repo = segments.next()?.trim();
    if owner.is_empty() || repo.is_empty() || segments.next().is_some() {
        return None;
    }

    Some(HfSpec {
        owner: owner.to_owned(),
        repo: repo.to_owned(),
        filename,
    })
}

/// Ranks GGUF filenames by quality/efficiency (`Q4_K_M > q4_k_m > Q4_0 > Q8_0 > first .gguf`).
pub fn select_preferred_gguf_file(files: &[String]) -> Option<String> {
    let ggufs: Vec<&String> = files
        .iter()
        .filter(|f| f.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    if ggufs.is_empty() {
        return None;
    }
    if let Some(f) = ggufs.iter().find(|f| f.contains("Q4_K_M")) {
        return Some((*f).clone());
    }
    if let Some(f) = ggufs.iter().find(|f| f.to_ascii_lowercase().contains("q4_k_m")) {
        return Some((*f).clone());
    }
    if let Some(f) = ggufs.iter().find(|f| f.to_ascii_lowercase().contains("q4_0")) {
        return Some((*f).clone());
    }
    if let Some(f) = ggufs.iter().find(|f| f.to_ascii_lowercase().contains("q8_0")) {
        return Some((*f).clone());
    }
    Some(ggufs[0].clone())
}

/// Returns root model cache directory (`$HC4X_CACHE_DIR/models`, `%LOCALAPPDATA%\hc4x\models`, or `~/.cache/hc4x/models`).
pub fn cache_models_dir() -> PathBuf {
    if let Ok(custom) = env::var("HC4X_CACHE_DIR")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom).join("models");
    }
    #[cfg(windows)]
    if let Ok(local) = env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return PathBuf::from(local).join("hc4x").join("models");
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("hc4x").join("models");
    }
    if let Ok(home) = env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".cache").join("hc4x").join("models");
    }
    env::temp_dir().join("hc4x").join("models")
}

/// Resolves either a local path or a HuggingFace repo/file spec to a local GGUF file or Safetensors directory.
pub fn resolve_model_target(target: &str) -> Result<PathBuf, String> {
    let p = Path::new(target);
    if p.exists() {
        return Ok(p.to_path_buf());
    }

    let spec = parse_hf_spec(target).ok_or_else(|| {
        format!("model path '{target}' does not exist locally and is not a valid hf://owner/repo[:file] specifier")
    })?;

    let repo_dir = cache_models_dir().join(format!("{}--{}", spec.owner, spec.repo));
    fs::create_dir_all(&repo_dir)
        .map_err(|e| format!("failed to create cache directory {}: {e}", repo_dir.display()))?;

    if let Some(ref filename) = spec.filename {
        let local_file = repo_dir.join(filename);
        if !local_file.exists() {
            download_hf_file(&spec.owner, &spec.repo, filename, &local_file)?;
        }
        return Ok(local_file);
    }

    // Query repo siblings list via HF API.
    let siblings = fetch_hf_repo_files(&spec.owner, &spec.repo)?;
    if let Some(gguf_name) = select_preferred_gguf_file(&siblings) {
        let local_file = repo_dir.join(&gguf_name);
        if !local_file.exists() {
            download_hf_file(&spec.owner, &spec.repo, &gguf_name, &local_file)?;
        }
        return Ok(local_file);
    }

    // Fallback: HuggingFace Safetensors directory (single or sharded).
    let has_config = siblings.iter().any(|s| s == "config.json");
    let has_tokenizer = siblings.iter().any(|s| s == "tokenizer.json");
    if !has_config || !has_tokenizer {
        return Err(format!(
            "HuggingFace repository {}/{} has neither .gguf files nor config.json + tokenizer.json",
            spec.owner, spec.repo
        ));
    }

    for meta_file in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        if siblings.iter().any(|s| s == meta_file) {
            let dst = repo_dir.join(meta_file);
            if !dst.exists() {
                download_hf_file(&spec.owner, &spec.repo, meta_file, &dst)?;
            }
        }
    }

    if siblings.iter().any(|s| s == "model.safetensors.index.json") {
        let idx_dst = repo_dir.join("model.safetensors.index.json");
        if !idx_dst.exists() {
            download_hf_file(&spec.owner, &spec.repo, "model.safetensors.index.json", &idx_dst)?;
        }
        let idx_raw = fs::read_to_string(&idx_dst)
            .map_err(|e| format!("failed reading index JSON: {e}"))?;
        let idx_json = JsonValue::parse(&idx_raw)
            .map_err(|e| format!("invalid model.safetensors.index.json: {e}"))?;
        let weight_map = idx_json
            .get("weight_map")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "model.safetensors.index.json missing weight_map".to_owned())?;
        let mut shards: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        shards.sort();
        shards.dedup();
        for shard in shards {
            let dst = repo_dir.join(&shard);
            if !dst.exists() {
                download_hf_file(&spec.owner, &spec.repo, &shard, &dst)?;
            }
        }
    } else if siblings.iter().any(|s| s == "model.safetensors") {
        let dst = repo_dir.join("model.safetensors");
        if !dst.exists() {
            download_hf_file(&spec.owner, &spec.repo, "model.safetensors", &dst)?;
        }
    } else {
        let first_st = siblings
            .iter()
            .find(|s| s.ends_with(".safetensors"))
            .ok_or_else(|| format!("{}/{} has no .safetensors weight file", spec.owner, spec.repo))?;
        let dst = repo_dir.join(first_st);
        if !dst.exists() {
            download_hf_file(&spec.owner, &spec.repo, first_st, &dst)?;
        }
    }

    Ok(repo_dir)
}

fn curl_bin() -> &'static str {
    if cfg!(windows) { "curl.exe" } else { "curl" }
}

fn fetch_hf_repo_files(owner: &str, repo: &str) -> Result<Vec<String>, String> {
    let url = format!("https://huggingface.co/api/models/{owner}/{repo}");
    let mut cmd = Command::new(curl_bin());
    cmd.args(["-fsSL", "--retry", "2", &url]);
    if let Ok(tok) = env::var("HF_TOKEN")
        && !tok.trim().is_empty()
    {
        cmd.args(["-H", &format!("Authorization: Bearer {}", tok.trim())]);
    }
    let output = cmd.output().map_err(|e| {
        format!(
            "failed to invoke `{}` for HuggingFace API lookup ({e}). Ensure curl is installed and on PATH.",
            curl_bin()
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "HuggingFace API request failed for {owner}/{repo} ({}): {}",
            output.status,
            stderr.trim()
        ));
    }
    let body = String::from_utf8_lossy(&output.stdout);
    let json = JsonValue::parse(&body)
        .map_err(|e| format!("failed to parse HuggingFace API response JSON: {e}"))?;
    let siblings = json
        .get("siblings")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("HuggingFace API response for {owner}/{repo} missing `siblings` array"))?;
    let mut out = Vec::with_capacity(siblings.len());
    for item in siblings {
        if let Some(name) = item.get("rfilename").and_then(JsonValue::as_str) {
            out.push(name.to_owned());
        }
    }
    Ok(out)
}

fn build_download_args(part: &str, url: &str, token: Option<&str>, resume: bool) -> Vec<String> {
    let mut args = vec!["-fL".to_owned()];
    if resume {
        args.push("-C".to_owned());
        args.push("-".to_owned());
    }
    args.extend([
        "--progress-bar".to_owned(),
        "-o".to_owned(),
        part.to_owned(),
        url.to_owned(),
    ]);
    if let Some(tok) = token.map(str::trim).filter(|t| !t.is_empty()) {
        args.push("-H".to_owned());
        args.push(format!("Authorization: Bearer {tok}"));
    }
    args
}

fn run_curl_download(args: &[String]) -> Result<std::process::Output, String> {
    Command::new(curl_bin())
        .args(args)
        .output()
        .map_err(|e| format!("failed invoking `{}`: {e}", curl_bin()))
}

fn download_hf_file(owner: &str, repo: &str, filename: &str, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating parent directory {}: {e}", parent.display()))?;
    }
    let url = format!("https://huggingface.co/{owner}/{repo}/resolve/main/{filename}");
    let part = dst.with_extension("part");
    let had_part = part.exists();
    eprintln!(
        "[hc4x] {} {url} -> {}",
        if had_part { "resuming" } else { "downloading" },
        dst.display()
    );

    let token = env::var("HF_TOKEN").ok();
    let part_str = part.to_string_lossy().into_owned();
    let resume_args = build_download_args(&part_str, &url, token.as_deref(), true);
    let output = run_curl_download(&resume_args)?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let resume_conflict = had_part
            && (stderr.contains("416")
                || stderr.contains("byte range")
                || output.status.code() == Some(33));
        if resume_conflict {
            eprintln!("[hc4x] resume rejected ({}); restarting from byte 0", stderr.trim());
            let _ = fs::remove_file(&part);
            let fresh_args = build_download_args(&part_str, &url, token.as_deref(), false);
            let retry = run_curl_download(&fresh_args)?;
            if !retry.status.success() {
                let retry_err = String::from_utf8_lossy(&retry.stderr);
                return Err(format!(
                    "download failed for {url} ({}): {}",
                    retry.status,
                    retry_err.trim()
                ));
            }
        } else {
            return Err(format!(
                "download failed for {url} ({}): {}",
                output.status,
                stderr.trim()
            ));
        }
    }

    fs::rename(&part, dst).map_err(|e| {
        let _ = fs::remove_file(&part);
        format!("failed moving {} -> {}: {e}", part.display(), dst.display())
    })?;
    Ok(())
}

/// Converts string errors cleanly into [`Hc4jError::InvalidParam`] when interfacing with `hc4rs`.
pub fn to_hc4j_err(err: &str) -> Hc4jResult<()> {
    let _ = err;
    Err(Hc4jError::InvalidParam("HuggingFace model resolution failed"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_specs_cleanly() {
        assert_eq!(
            parse_hf_spec("hf://Qwen/Qwen3-4B-GGUF"),
            Some(HfSpec {
                owner: "Qwen".into(),
                repo: "Qwen3-4B-GGUF".into(),
                filename: None,
            })
        );
        assert_eq!(
            parse_hf_spec("hf://org/repo:model-Q4_K_M.gguf"),
            Some(HfSpec {
                owner: "org".into(),
                repo: "repo".into(),
                filename: Some("model-Q4_K_M.gguf".into()),
            })
        );
        assert_eq!(
            parse_hf_spec("Qwen/Qwen2.5-0.5B-Instruct"),
            Some(HfSpec {
                owner: "Qwen".into(),
                repo: "Qwen2.5-0.5B-Instruct".into(),
                filename: None,
            })
        );
        assert_eq!(parse_hf_spec("./local/dir"), None);
        assert_eq!(parse_hf_spec("C:\\models\\qwen"), None);
        assert_eq!(parse_hf_spec("/abs/path/model.gguf"), None);
        assert_eq!(parse_hf_spec("single_name.gguf"), None);
    }

    #[test]
    fn ranks_preferred_gguf_variants() {
        let files = vec![
            "model-f16.gguf".to_owned(),
            "model-Q8_0.gguf".to_owned(),
            "model-Q4_0.gguf".to_owned(),
            "model-Q4_K_M.gguf".to_owned(),
        ];
        assert_eq!(
            select_preferred_gguf_file(&files),
            Some("model-Q4_K_M.gguf".to_owned())
        );

        let lower = vec!["a-Q8_0.gguf".into(), "b-q4_k_m.gguf".into()];
        assert_eq!(select_preferred_gguf_file(&lower), Some("b-q4_k_m.gguf".into()));

        let fallback_q40 = vec!["a-Q8_0.gguf".into(), "b-Q4_0.gguf".into()];
        assert_eq!(select_preferred_gguf_file(&fallback_q40), Some("b-Q4_0.gguf".into()));

        let only_q8 = vec!["README.md".into(), "weights-Q8_0.gguf".into()];
        assert_eq!(select_preferred_gguf_file(&only_q8), Some("weights-Q8_0.gguf".into()));

        let no_gguf = vec!["config.json".into(), "model.safetensors".into()];
        assert_eq!(select_preferred_gguf_file(&no_gguf), None);
    }

    #[test]
    fn curl_download_args_include_resume_flag() {
        let resume_args = build_download_args("out.part", "https://example.com/m.gguf", Some("tok"), true);
        assert!(resume_args.windows(2).any(|w| w == ["-C", "-"]));
        assert!(resume_args.windows(2).any(|w| w == ["-H", "Authorization: Bearer tok"]));

        let fresh_args = build_download_args("out.part", "https://example.com/m.gguf", None, false);
        assert!(!fresh_args.iter().any(|a| a == "-C"));
    }
}
