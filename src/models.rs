//! Verified download of the OCR and CLIP graphs.
//!
//! Files land in the model directory. A file whose SHA-256 already matches is
//! left alone, so a second launch does not touch the network.

use anyhow::{anyhow, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub struct ModelFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
}

pub const FILES: &[ModelFile] = &[
    ModelFile {
        name: "det.onnx",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
        sha256: "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    },
    ModelFile {
        name: "rec.onnx",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx",
        sha256: "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8",
    },
    ModelFile {
        name: "cls.onnx",
        url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        sha256: "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    },
    ModelFile {
        name: "dict.txt",
        url: "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/ppocrv5_en_dict.txt",
        sha256: "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6",
    },
    ModelFile {
        name: "vocab.json",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/vocab.json",
        sha256: "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    },
    ModelFile {
        name: "merges.txt",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/merges.txt",
        sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    },
    ModelFile {
        name: "vision.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx",
        sha256: "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    },
    ModelFile {
        name: "text.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_quantized.onnx",
        sha256: "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    },
];

const CLIP_B32: &[ModelFile] = &[
    ModelFile {
        name: "vocab.json",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/vocab.json",
        sha256: "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    },
    ModelFile {
        name: "merges.txt",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/merges.txt",
        sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    },
    ModelFile {
        name: "vision.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx",
        sha256: "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    },
    ModelFile {
        name: "text.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_quantized.onnx",
        sha256: "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    },
];

const CLIP_B16: &[ModelFile] = &[
    ModelFile {
        name: "vocab.json",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch16/resolve/main/vocab.json",
        sha256: "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    },
    ModelFile {
        name: "merges.txt",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch16/resolve/main/merges.txt",
        sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    },
    ModelFile {
        name: "vision.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch16/resolve/main/onnx/vision_model_quantized.onnx",
        sha256: "44eece4fe5fe4e0359a88268a327adf758633a1aade3917690b952bef1501f96",
    },
    ModelFile {
        name: "text.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-base-patch16/resolve/main/onnx/text_model_quantized.onnx",
        sha256: "9106b51e6c663a56b99182ec617c2b3d53577b037e7e24a7717eb78048a0c97a",
    },
];

pub struct EmbedModel {
    pub id: &'static str,
    pub label: &'static str,
    pub detail: &'static str,
    /// Side length when the ONNX graph does not record one.
    pub image_side: u32,
    pub family: EmbedFamily,
    /// First-run semantic search floor. Later slider moves are kept per model.
    pub strictness: f32,
    /// First-run text-detector long side.
    pub det_side: u32,
    files: &'static [ModelFile],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedFamily {
    /// OpenAI CLIP: byte-level BPE, 77 tokens, CLIP image normalization.
    Clip,
    /// SigLIP 2: Gemma tokenizer, 64 tokens, image values scaled around one half.
    Siglip,
}

/// Embedding models the app can download and run. They share the CLIP
/// preprocessing already in the program. A different id is a different
/// vector space, so the saved embeddings are rebuilt on a switch.
const CLIP_L14: &[ModelFile] = &[
    ModelFile {
        name: "vocab.json",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/main/vocab.json",
        sha256: "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    },
    ModelFile {
        name: "merges.txt",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/main/merges.txt",
        sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    },
    ModelFile {
        name: "vision.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/main/onnx/vision_model_quantized.onnx",
        sha256: "9a658de8944a2001719beabf6c5030cfe7b3dc80e85983f69fc648d6b4d7ec0f",
    },
    ModelFile {
        name: "text.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/main/onnx/text_model_quantized.onnx",
        sha256: "6d31c7a212681c3918d78193b6b4f98c70fe540577f9a0a57fe7ba8c7439244c",
    },
];

const CLIP_L14_336: &[ModelFile] = &[
    ModelFile {
        name: "vocab.json",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/main/vocab.json",
        sha256: "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    },
    ModelFile {
        name: "merges.txt",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/main/merges.txt",
        sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    },
    ModelFile {
        name: "vision.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/main/onnx/vision_model_quantized.onnx",
        sha256: "ee6c57374a9450be119b3c9f8768ff52ea27bfa521482b0eedeaa90b59a2ba9b",
    },
    ModelFile {
        name: "text.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/main/onnx/text_model_quantized.onnx",
        sha256: "e15106084b59672f1c39a2d5db13eeb7669be5ebf6ad6f7c4f91f717339cdcf1",
    },
];

const SIGLIP2: &[ModelFile] = &[
    ModelFile {
        name: "tokenizer.json",
        url: "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main/tokenizer.json",
        sha256: "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    },
    ModelFile {
        name: "vision.onnx",
        url: "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main/onnx/vision_model_quantized.onnx",
        sha256: "5f2b401c1a4fc095702a5d45348e17ad46c4f87064085365b43c6e8eaa5c0070",
    },
    ModelFile {
        name: "text.onnx",
        url: "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main/onnx/text_model_quantized.onnx",
        sha256: "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
    },
];

pub const EMBED_MODELS: &[EmbedModel] = &[
    EmbedModel {
        id: "clip-vit-b32",
        label: "CLIP ViT-B/32",
        detail: "Fastest. 224 pixels, 512 numbers. About 150 MB.",
        image_side: 224,
        family: EmbedFamily::Clip,
        strictness: 0.185,
        det_side: 960,
        files: CLIP_B32,
    },
    EmbedModel {
        id: "clip-vit-b16",
        label: "CLIP ViT-B/16",
        detail: "Finer patches. 224 pixels, 512 numbers. About 150 MB.",
        image_side: 224,
        family: EmbedFamily::Clip,
        strictness: 0.200,
        det_side: 960,
        files: CLIP_B16,
    },
    EmbedModel {
        id: "clip-vit-l14",
        label: "CLIP ViT-L/14",
        detail: "Larger model. 224 pixels, 768 numbers. About 430 MB.",
        image_side: 224,
        family: EmbedFamily::Clip,
        strictness: 0.220,
        det_side: 1280,
        files: CLIP_L14,
    },
    EmbedModel {
        id: "clip-vit-l14-336",
        label: "CLIP ViT-L/14 336",
        detail: "Largest input. 336 pixels, 768 numbers. About 430 MB.",
        image_side: 336,
        family: EmbedFamily::Clip,
        strictness: 0.240,
        det_side: 1440,
        files: CLIP_L14_336,
    },
    EmbedModel {
        id: "siglip2-base",
        label: "SigLIP 2 base",
        detail: "Scores a phrase against one photo. 224 pixels, 768 numbers. About 400 MB.",
        image_side: 224,
        family: EmbedFamily::Siglip,
        strictness: 0.080,
        det_side: 960,
        files: SIGLIP2,
    },
];

const DEFAULT_EMBED: &str = "clip-vit-b32";

pub fn embed_spec(id: &str) -> Option<&'static EmbedModel> {
    EMBED_MODELS.iter().find(|model| model.id == id)
}

pub fn embed_choice(root: &Path) -> String {
    let path = root.join("embedding-model");
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let id = text.trim();
    if embed_spec(id).is_some() {
        id.to_string()
    } else {
        DEFAULT_EMBED.to_string()
    }
}

pub fn set_embed_choice(root: &Path, id: &str) -> Result<()> {
    if embed_spec(id).is_none() {
        return Err(anyhow!("unknown embedding model {id}"));
    }
    std::fs::create_dir_all(root)?;
    std::fs::write(root.join("embedding-model"), format!("{id}\n"))?;
    Ok(())
}

/// ViT-B/32 stays in the model root so an existing install keeps working.
/// Every other model has its own directory.
pub fn embed_dir(root: &Path, id: &str) -> PathBuf {
    if id == DEFAULT_EMBED {
        root.to_path_buf()
    } else {
        root.join(id)
    }
}

pub struct EmbedTuning {
    pub strictness: f32,
    pub det_side: u32,
}

fn tuning_path(root: &Path, id: &str) -> PathBuf {
    root.join("embed-tuning").join(id)
}

/// Saved slider values for this model, or the first-run defaults when none are saved.
pub fn embed_tuning(root: &Path, id: &str) -> EmbedTuning {
    let fallback = embed_spec(id)
        .map(|model| EmbedTuning {
            strictness: model.strictness,
            det_side: model.det_side,
        })
        .unwrap_or(EmbedTuning {
            strictness: 0.185,
            det_side: 960,
        });
    let Ok(text) = std::fs::read_to_string(tuning_path(root, id)) else {
        return fallback;
    };
    let mut parts = text.split_whitespace();
    let Some(strictness) = parts.next().and_then(|part| part.parse::<f32>().ok()) else {
        return fallback;
    };
    let Some(det_side) = parts.next().and_then(|part| part.parse::<u32>().ok()) else {
        return fallback;
    };
    EmbedTuning {
        strictness: strictness.clamp(0.050, 0.400),
        det_side: det_side.clamp(640, 1600),
    }
}

/// Drop every saved slider value so each model uses its first-run defaults again.
pub fn reset_embed_tuning(root: &Path) -> Result<()> {
    let dir = root.join("embed-tuning");
    if dir.is_dir() {
        std::fs::remove_dir_all(dir)?;
    }
    Ok(())
}

pub fn save_embed_tuning(root: &Path, id: &str, strictness: f32, det_side: u32) -> Result<()> {
    if embed_spec(id).is_none() {
        return Err(anyhow!("unknown embedding model {id}"));
    }
    let dir = root.join("embed-tuning");
    std::fs::create_dir_all(&dir)?;
    let strictness = strictness.clamp(0.050, 0.400);
    let det_side = det_side.clamp(640, 1600);
    std::fs::write(tuning_path(root, id), format!("{strictness:.3} {det_side}\n"))?;
    Ok(())
}

pub fn embed_installed(root: &Path, id: &str) -> bool {
    let Some(spec) = embed_spec(id) else {
        return false;
    };
    let dir = embed_dir(root, id);
    spec.files.iter().all(|file| dir.join(file.name).is_file())
}

pub fn fetch_embed(root: &Path, id: &str, mut note: impl FnMut(&str)) -> Result<()> {
    let spec = embed_spec(id).ok_or_else(|| anyhow!("unknown embedding model {id}"))?;
    let dir = embed_dir(root, id);
    std::fs::create_dir_all(&dir)?;
    for file in spec.files {
        let dest = dir.join(file.name);
        if dest.is_file() && hash_of(&dest).ok().as_deref() == Some(file.sha256) {
            note(&format!("{} already matches", file.name));
            continue;
        }
        note(&format!("downloading {} ({})", file.name, spec.label));
        download(&dest, file)?;
        note(&format!("verified {}", file.name));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct ModelStatus {
    pub ocr: bool,
    pub clip: bool,
    pub cls: bool,
    pub missing: Vec<String>,
}

pub fn status(dir: &Path) -> ModelStatus {
    let has = |name: &str| dir.join(name).is_file();
    let ocr = has("det.onnx") && has("rec.onnx");
    let clip = has("vision.onnx") && has("text.onnx") && has("vocab.json") && has("merges.txt");
    let cls = has("cls.onnx");
    let mut missing = Vec::new();
    for file in FILES {
        if file.name == "dict.txt" || file.name == "cls.onnx" {
            continue;
        }
        if !has(file.name) {
            missing.push(file.name.to_string());
        }
    }
    ModelStatus { ocr, clip, cls, missing }
}

pub fn fetch(dir: &Path, mut note: impl FnMut(&str)) -> Result<ModelStatus> {
    std::fs::create_dir_all(dir)?;
    for file in FILES {
        let dest = dir.join(file.name);
        if dest.is_file() && hash_of(&dest).ok().as_deref() == Some(file.sha256) {
            note(&format!("{} already matches", file.name));
            continue;
        }
        note(&format!("downloading {}", file.name));
        download(&dest, file)?;
        note(&format!("verified {}", file.name));
    }
    Ok(status(dir))
}

fn download(dest: &Path, file: &ModelFile) -> Result<()> {
    let partial = partial_path(dest);
    // A quiet socket fails. Bytes that keep arriving do not, so a large
    // graph can finish on a slow link.
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(120))
        .build();
    let response = agent
        .get(file.url)
        .call()
        .map_err(|err| anyhow!("GET {}: {err}", file.url))?;
    let mut reader = response.into_reader();
    let mut out = File::create(&partial)?;
    std::io::copy(&mut reader, &mut out)?;
    out.sync_all()?;
    drop(out);
    let got = hash_of(&partial)?;
    if got != file.sha256 {
        let _ = std::fs::remove_file(&partial);
        return Err(anyhow!(
            "{} hash mismatch: got {got}, expected {}",
            file.name,
            file.sha256
        ));
    }
    std::fs::rename(&partial, dest)?;
    Ok(())
}

fn partial_path(dest: &Path) -> PathBuf {
    let name = dest.file_name().unwrap_or_default().to_string_lossy();
    dest.with_file_name(format!("{name}.partial"))
}

pub fn hash_of(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn file_sig(path: &Path) -> String {
    match std::fs::metadata(path) {
        Ok(meta) => format!("{}:{}", meta.len(), crate::imageutil::mtime_ns(&meta)),
        Err(_) => "missing".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "semantix-models-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn a_missing_choice_is_vit_b32_in_the_model_root() {
        let dir = scratch();
        assert_eq!(embed_choice(&dir), "clip-vit-b32");
        assert_eq!(embed_dir(&dir, "clip-vit-b32"), dir);
        assert!(!embed_installed(&dir, "clip-vit-b32"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_saved_choice_points_at_that_models_directory() {
        let dir = scratch();
        set_embed_choice(&dir, "clip-vit-b16").unwrap();
        assert_eq!(embed_choice(&dir), "clip-vit-b16");
        assert_eq!(embed_dir(&dir, "clip-vit-b16"), dir.join("clip-vit-b16"));
        assert!(set_embed_choice(&dir, "not-a-model").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_first_run_uses_the_model_default_until_a_slider_is_saved() {
        let dir = scratch();
        let first = embed_tuning(&dir, "siglip2-base");
        assert!((first.strictness - 0.080).abs() < 0.001);
        assert_eq!(first.det_side, 960);
        save_embed_tuning(&dir, "siglip2-base", 0.120, 1280).unwrap();
        let saved = embed_tuning(&dir, "siglip2-base");
        assert!((saved.strictness - 0.120).abs() < 0.001);
        assert_eq!(saved.det_side, 1280);
        let clip = embed_tuning(&dir, "clip-vit-b32");
        assert!((clip.strictness - 0.185).abs() < 0.001);
        reset_embed_tuning(&dir).unwrap();
        let again = embed_tuning(&dir, "siglip2-base");
        assert!((again.strictness - 0.080).abs() < 0.001);
        assert_eq!(again.det_side, 960);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
