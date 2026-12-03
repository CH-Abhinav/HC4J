//! Chat prompt formatting across ChatML (Qwen2.5/Qwen3/SmolLM2), Llama-3, Gemma, Mistral, and Raw.

use crate::config::ModelArch;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ChatTemplate {
    ChatMl,
    Llama3,
    Gemma,
    Mistral,
    Raw,
}

impl ChatTemplate {
    /// Detects the appropriate chat template from architecture and optional Jinja template string.
    pub fn detect(arch: ModelArch, template_hint: Option<&str>) -> Self {
        if let Some(hint) = template_hint {
            if hint.contains("<|im_start|>") {
                return Self::ChatMl;
            }
            if hint.contains("<|start_header_id|>") {
                return Self::Llama3;
            }
            if hint.contains("<start_of_turn>") {
                return Self::Gemma;
            }
            if hint.contains("[INST]") {
                return Self::Mistral;
            }
        }
        match arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 => Self::ChatMl,
            ModelArch::Llama => Self::Llama3,
            ModelArch::Gemma => Self::Gemma,
            ModelArch::Mistral => Self::Mistral,
        }
    }

    /// Formats `messages` into a prompt string, optionally appending the assistant generation turn prefix.
    pub fn format(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
        let mut out = String::new();
        match self {
            Self::ChatMl => {
                for m in messages {
                    let role = match m.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>\n");
                }
                if add_generation_prompt {
                    out.push_str("<|im_start|>assistant\n");
                }
            }
            Self::Llama3 => {
                for m in messages {
                    let role = match m.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    out.push_str("<|start_header_id|>");
                    out.push_str(role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(&m.content);
                    out.push_str("<|eot_id|>");
                }
                if add_generation_prompt {
                    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            }
            Self::Gemma => {
                let mut system_prefix = String::new();
                for m in messages {
                    match m.role {
                        ChatRole::System => {
                            if !system_prefix.is_empty() {
                                system_prefix.push('\n');
                            }
                            system_prefix.push_str(&m.content);
                        }
                        ChatRole::User => {
                            out.push_str("<start_of_turn>user\n");
                            if !system_prefix.is_empty() {
                                out.push_str(&system_prefix);
                                out.push_str("\n\n");
                                system_prefix.clear();
                            }
                            out.push_str(&m.content);
                            out.push_str("<end_of_turn>\n");
                        }
                        ChatRole::Assistant => {
                            out.push_str("<start_of_turn>model\n");
                            out.push_str(&m.content);
                            out.push_str("<end_of_turn>\n");
                        }
                    }
                }
                if add_generation_prompt {
                    out.push_str("<start_of_turn>model\n");
                }
            }
            Self::Mistral => {
                let mut system_prefix = String::new();
                for m in messages {
                    match m.role {
                        ChatRole::System => {
                            if !system_prefix.is_empty() {
                                system_prefix.push('\n');
                            }
                            system_prefix.push_str(&m.content);
                        }
                        ChatRole::User => {
                            out.push_str("[INST] ");
                            if !system_prefix.is_empty() {
                                out.push_str(&system_prefix);
                                out.push_str("\n\n");
                                system_prefix.clear();
                            }
                            out.push_str(&m.content);
                            out.push_str(" [/INST]");
                        }
                        ChatRole::Assistant => {
                            out.push_str(&m.content);
                            out.push_str("</s>");
                        }
                    }
                }
            }
            Self::Raw => {
                for m in messages {
                    out.push_str(&m.content);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_all_five_chat_templates() {
        let msgs = [
            ChatMessage::system("Be concise."),
            ChatMessage::user("Hi"),
        ];
        assert_eq!(
            ChatTemplate::ChatMl.format(&msgs, true),
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            ChatTemplate::Llama3.format(&msgs, true),
            "<|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(
            ChatTemplate::Gemma.format(&msgs, true),
            "<start_of_turn>user\nBe concise.\n\nHi<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(
            ChatTemplate::Mistral.format(&msgs, true),
            "[INST] Be concise.\n\nHi [/INST]"
        );
        assert_eq!(ChatTemplate::Raw.format(&msgs, true), "Be concise.Hi");
    }
}
