//! Folder scan, per-file OCR and embeddings, and the background worker.
//!
//! The worker thread is the only writer and the only place ONNX sessions run.
//! Search requests are handled between files so the window stays responsive.

use crate::clip::Clip;
use crate::config::{self, Config};
use crate::db::{Library, ScanFile};
use crate::embed::{group_slots, Store};
use crate::imageutil::{self, Decoded};
use crate::models;
use crate::ocr::Ocr;
use crate::runtime;
use ort::environment::Environment;
use crate::search::{self, Hit, Mode};
use crate::video;
use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use walkdir::WalkDir;

#[derive(Clone, Debug)]
pub struct Progress {
    pub done: u32,
    pub total: u32,
    pub path: String,
    pub paused: bool,
    /// This file's CLIP vector was stored on this step.
    pub embedded: bool,
    /// Text was stored for this photo on this step.
    pub recognized: bool,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub root_id: i64,
    pub pending: Vec<i64>,
    pub scanned: usize,
}

#[derive(Clone, Debug)]
pub struct ReadyInfo {
    pub data_dir: PathBuf,
    pub model_dir: PathBuf,
    pub db_path: PathBuf,
    pub notes: Vec<String>,
    pub ocr: bool,
    pub clip: bool,
    pub runtime: String,
    pub cuda: bool,
    pub embed_model: String,
    pub strictness: f32,
    pub det_side: u32,
}

pub struct Engine {
    cfg: Config,
    db: Library,
    env: Option<Environment>,
    ocr: Option<Ocr>,
    clip: Option<Clip>,
    store: Option<Store>,
    notes: Vec<String>,
    ocr_stamp: String,
    clip_stamp: String,
    embed_id: String,
    /// SigLIP 2 vectors for one folder. The CLIP library file is untouched.
    trial: Option<SiglipTrial>,
    /// A failed CUDA session must not be followed by another session in-process.
    frozen: bool,
}

struct SiglipTrial {
    clip: Clip,
    store: Store,
    folder: String,
}

impl Engine {
    pub fn open(cfg: Config) -> Result<Self> {
        cfg.ensure_dirs()?;
        let db = Library::open(&cfg.db_path())?;
        let embed_id = models::embed_choice(&cfg.model_dir);
        let tuning = models::embed_tuning(&cfg.model_dir, &embed_id);
        let mut engine = Self {
            cfg,
            db,
            env: None,
            ocr: None,
            clip: None,
            store: None,
            notes: Vec::new(),
            ocr_stamp: String::new(),
            clip_stamp: String::new(),
            embed_id,
            trial: None,
            frozen: false,
        };
        engine.cfg.det_limit = tuning.det_side;
        engine.load_models();
        Ok(engine)
    }

    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    pub fn ready_info(&self) -> ReadyInfo {
        ReadyInfo {
            data_dir: self.cfg.data_dir.clone(),
            model_dir: self.cfg.model_dir.clone(),
            db_path: self.cfg.db_path(),
            notes: self.notes.clone(),
            ocr: self.ocr.is_some(),
            clip: self.clip.is_some(),
            runtime: runtime::runtime_label(),
            cuda: self.cfg.cuda,
            embed_model: self.embed_id.clone(),
            strictness: models::embed_tuning(&self.cfg.model_dir, &self.embed_id).strictness,
            det_side: self.cfg.det_limit,
        }
    }

    pub fn begin(&mut self, folder: &Path) -> Result<Job> {
        if !folder.is_dir() {
            return Err(anyhow!("not a folder: {}", folder.display()));
        }
        let folder = folder.canonicalize().unwrap_or_else(|_| folder.to_path_buf());
        let root_id = self.db.add_root(&folder.to_string_lossy())?;
        let mut files = Vec::new();
        let mut videos = Vec::new();
        let frames_root = std::fs::canonicalize(self.cfg.frames_dir()).unwrap_or_else(|_| self.cfg.frames_dir());
        let thumb_root = std::fs::canonicalize(self.cfg.thumb_dir()).unwrap_or_else(|_| self.cfg.thumb_dir());
        let walker = WalkDir::new(&folder).follow_links(false).into_iter().filter_entry(|entry| {
            if entry.depth() != 0 && entry.file_name().to_string_lossy().starts_with('.') {
                return false;
            }
            let path = entry.path();
            !path.starts_with(&frames_root) && !path.starts_with(&thumb_root)
        });
        for entry in walker {
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_file() {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            if imageutil::is_image(entry.path()) {
                let rel = entry.path().strip_prefix(&folder).unwrap_or(entry.path());
                files.push(ScanFile {
                    path: entry.path().to_string_lossy().into_owned(),
                    rel: rel.to_string_lossy().into_owned(),
                    size: i64::try_from(meta.len()).unwrap_or(i64::MAX),
                    mtime_ns: imageutil::mtime_ns(&meta),
                });
            } else if video::is_video(entry.path()) {
                videos.push((entry.path().to_path_buf(), meta.len(), imageutil::mtime_ns(&meta)));
            }
        }
        if !videos.is_empty() {
            let mut sampled = 0usize;
            let mut missing_ffmpeg = false;
            for (path, size, mtime_ns) in videos {
                match video::cached_frames(&path, &folder, &frames_root, size, mtime_ns) {
                    Ok(frames) => {
                        sampled += frames.len();
                        files.extend(frames);
                    }
                    Err(err) if err.to_string() == video::FFMPEG_MISSING => missing_ffmpeg = true,
                    Err(err) => self.note(format!("{}: {err}", path.display())),
                }
            }
            if missing_ffmpeg {
                self.note("ffmpeg is not usable. Videos were not sampled.");
            }
            if sampled > 0 {
                self.note(format!("sampled {sampled} video frames"));
            }
        }
        let scanned = files.len();
        self.db.rescan(root_id, &files)?;
        if self.ocr.is_some() {
            self.db.invalidate_ocr(&self.ocr_stamp)?;
        }
        if self.clip.is_some() {
            self.db.invalidate_embed(&self.clip_stamp)?;
        }
        let pending = self.db.pending(Some(root_id), self.ocr.is_some(), self.clip.is_some())?;
        Ok(Job { root_id, pending, scanned })
    }

    /// Decode, store the preview, and embed. Text recognition stays for Index.
    pub fn preview_one(&mut self, id: i64) -> Result<String> {
        let row = self.db.get(id)?;
        let path = row.path.clone();
        if row.thumb.as_deref().is_some_and(|thumb| !thumb.is_empty()) && row.width.is_some() {
            if row.embed_status != "done" {
                let thumb = row.thumb.unwrap_or_default();
                let file = self.cfg.data_dir.join("thumbs").join(thumb);
                if let Some(rgb) = imageutil::stored_thumb(&file, 384) {
                    self.embed_rgb(id, &rgb)?;
                }
            }
            return Ok(path);
        }
        match prepare_preview(Path::new(&path)) {
            Prepared::Unread(reason) => self.db.skip_preview(id, reason)?,
            Prepared::Failed(err) => self.db.mark_failed(id, &err)?,
            Prepared::Ready { hash, decoded } => {
                if let Err(err) = self.write_thumb(id, &hash, &decoded) {
                    self.db.mark_failed(id, &err.to_string())?;
                    return Ok(path);
                }
                self.embed_rgb(id, &decoded.rgb)?;
            }
        }
        Ok(path)
    }

    /// Store a CLIP vector for `id`. `Ok(true)` means a vector is saved.
    fn embed_rgb(&mut self, id: i64, rgb: &image::RgbImage) -> Result<bool> {
        if self.clip.is_none() || self.store.is_none() {
            return Ok(false);
        }
        if self.db.get(id)?.embed_status == "done" {
            return Ok(true);
        }
        let stamp = self.clip_stamp.clone();
        match self.clip.as_mut().unwrap().image(rgb) {
            Ok(vector) => {
                if let Some(store) = self.store.as_mut() {
                    store.put(id, &vector)?;
                }
                self.db.set_embed_done(id, &stamp)?;
                Ok(true)
            }
            Err(err) => {
                self.db.set_embed_error(id, &err.to_string())?;
                Ok(false)
            }
        }
    }

    pub fn index_one(&mut self, id: i64) -> Result<String> {
        let row = self.db.get(id)?;
        let path = row.path.clone();
        let bytes = match imageutil::read_photo(Path::new(&path), PREVIEW_WAIT_SECS) {
            imageutil::PhotoRead::Bytes(bytes) => bytes,
            imageutil::PhotoRead::RemoteFailed => {
                self.db.skip_preview(id, "pCloud did not return the file")?;
                return Ok(path);
            }
            imageutil::PhotoRead::Unread => {
                self.db.skip_preview(id, "unread after 45s")?;
                return Ok(path);
            }
        };
        let hash = blake3::hash(&bytes).to_hex().to_string();
        if let Some(old) = self.db.absent_hash(&hash, id)? {
            self.adopt(id, &old)?;
        }
        let row = self.db.get(id)?;
        let need_meta = row.hash.as_deref() != Some(hash.as_str()) || row.width.is_none();
        let need_ocr = self.ocr.is_some() && row.ocr_status != "done";
        let need_embed = self.clip.is_some() && self.store.is_some() && row.embed_status != "done";
        if !need_meta && !need_ocr && !need_embed {
            return Ok(path);
        }
        let mut decoded = match imageutil::decode(&bytes) {
            Ok(decoded) => decoded,
            Err(err) => {
                let message = err.to_string();
                if need_meta {
                    self.db.mark_failed(id, &message)?;
                } else {
                    if need_ocr {
                        self.db.set_ocr_error(id, &message)?;
                    }
                    if need_embed {
                        self.db.set_embed_error(id, &message)?;
                    }
                }
                return Ok(path);
            }
        };
        if let Some(note) = video::source_note(Path::new(&path)) {
            decoded.exif_json = merge_exif(&decoded.exif_json, &note);
        }
        if need_meta {
            if let Err(err) = self.write_thumb(id, &hash, &decoded) {
                self.db.mark_failed(id, &err.to_string())?;
                return Ok(path);
            }
        }
        if need_ocr {
            let stamp = self.ocr_stamp.clone();
            match self.ocr.as_mut().unwrap().read(&decoded.rgb) {
                Ok(text) => self.db.set_ocr(id, &text, &stamp)?,
                Err(err) => self.db.set_ocr_error(id, &err.to_string())?,
            }
        }
        if need_embed {
            let stamp = self.clip_stamp.clone();
            match self.clip.as_mut().unwrap().image(&decoded.rgb) {
                Ok(vector) => {
                    if let Some(store) = self.store.as_mut() {
                        store.put(id, &vector)?;
                    }
                    self.db.set_embed_done(id, &stamp)?;
                }
                Err(err) => self.db.set_embed_error(id, &err.to_string())?,
            }
        }
        Ok(path)
    }

    pub fn finish_root(&mut self, root_id: i64) -> Result<()> {
        let absent = self.db.absent_ids(root_id)?;
        for id in absent {
            self.forget_file(id)?;
        }
        Ok(())
    }

    pub fn index_folder(&mut self, folder: &Path) -> Result<()> {
        let noted = self.notes.len();
        let job = self.begin(folder)?;
        for note in self.notes.iter().skip(noted) {
            eprintln!("{note}");
        }
        let total = job.pending.len();
        eprintln!("scanned {} images, {total} to update", job.scanned);
        for (index, id) in job.pending.iter().enumerate() {
            let path = self.index_one(*id)?;
            eprintln!("[{}/{}] {path}", index + 1, total);
        }
        self.finish_root(job.root_id)?;
        Ok(())
    }

    pub fn search_text(&self, query: &str, limit: usize) -> Result<Vec<Hit>> {
        let rows = self.db.search_fts(&search::fts_query(query), limit)?;
        Ok(rows.into_iter().map(hit_from_text).collect())
    }

    pub fn search_semantic(&mut self, query: &str, limit: usize) -> Result<Vec<Hit>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let vector = {
            let clip = self.clip.as_mut().ok_or_else(|| anyhow!("CLIP is not loaded"))?;
            clip.text(query)?
        };
        if let Some(folder) = self.trial_folder() {
            return self.compare_trial(query, &vector, &folder, limit);
        }
        self.neighbors(&vector, limit, None)
    }

    pub fn search_hybrid(&mut self, query: &str, limit: usize) -> Result<Vec<Hit>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let literal = self.search_text(query, 100)?;
        let semantic = match self.search_semantic(query, 100) {
            Ok(hits) => hits,
            Err(err) if self.clip.is_none() => {
                let _ = err;
                Vec::new()
            }
            Err(err) => return Err(err),
        };
        if semantic.is_empty() {
            return Ok(literal.into_iter().take(limit).collect());
        }
        let mut fused = search::fuse(&literal, &semantic);
        fused.truncate(limit);
        Ok(fused)
    }

    pub fn similar_path(&mut self, path: &Path, limit: usize) -> Result<Vec<Hit>> {
        let bytes = std::fs::read(path).map_err(|err| anyhow!("reading {}: {err}", path.display()))?;
        let decoded = imageutil::decode(&bytes)?;
        let vector = {
            let clip = self.clip.as_mut().ok_or_else(|| anyhow!("CLIP is not loaded"))?;
            clip.image(&decoded.rgb)?
        };
        let exclude = self.lookup_path(path);
        self.neighbors(&vector, limit, exclude)
    }

    pub fn similar_id(&mut self, id: i64, limit: usize) -> Result<Vec<Hit>> {
        let row = self.db.get(id)?;
        let mut hits = self.similar_path(Path::new(&row.path), limit + 1)?;
        hits.retain(|hit| hit.id != id);
        hits.truncate(limit);
        Ok(hits)
    }

    pub fn fetch_models(&mut self) -> Result<Vec<String>> {
        let mut messages = Vec::new();
        let dir = self.cfg.model_dir.clone();
        models::fetch(&dir, |msg| messages.push(msg.to_string()))?;
        let before = self.notes.len();
        if self.frozen {
            self.note("Models are on disk. Restart the app to load them.");
        } else {
            self.load_models();
        }
        messages.extend(self.notes[before..].iter().cloned());
        Ok(messages)
    }

    pub fn retry_errors(&mut self) -> Result<usize> {
        self.db.retry_errors()
    }

    pub fn set_det_limit(&mut self, limit: u32) {
        self.cfg.det_limit = limit.clamp(32, 4096);
        if let Some(ocr) = self.ocr.as_mut() {
            ocr.set_det_limit(self.cfg.det_limit);
        }
    }

    pub fn set_cuda(&mut self, cuda: bool) -> Result<()> {
        if cuda == self.cfg.cuda {
            return Ok(());
        }
        if !cuda {
            self.cfg.cuda = false;
            self.note("CPU mode starts on the next launch. This process keeps its current sessions.");
            return Ok(());
        }
        if self.frozen {
            self.note("Restart the app before switching to CUDA.");
            return Ok(());
        }
        if self.env.is_none() {
            self.cfg.cuda = true;
            self.load_models();
            return Ok(());
        }
        self.frozen = true;
        runtime::preload_cuda();
        let env = self.env.clone().expect("env checked");
        let dir = self.cfg.model_dir.clone();
        let status = models::status(&dir);
        let ocr = if status.ocr {
            match Ocr::load(&env, &dir, true, self.cfg.det_limit) {
                Ok(ocr) => Some(ocr),
                Err(err) => {
                    self.note(format!("CUDA OCR failed: {err}. Kept the current sessions. Restart to change device."));
                    return Ok(());
                }
            }
        } else {
            None
        };
        let clip = if models::embed_installed(&dir, &self.embed_id) {
            let embed_dir = models::embed_dir(&dir, &self.embed_id);
            match self.load_clip(&env, &self.embed_id, &embed_dir, true) {
                Ok(clip) => Some(clip),
                Err(err) => {
                    self.note(format!("CUDA CLIP failed: {err}. Kept the current sessions. Restart to change device."));
                    return Ok(());
                }
            }
        } else {
            None
        };
        if let Some(ocr) = ocr {
            self.ocr_stamp = Ocr::stamp(&dir);
            self.db.invalidate_ocr(&self.ocr_stamp)?;
            self.ocr = Some(ocr);
        }
        if let Some(clip) = clip {
            self.attach_store(clip)?;
        }
        self.cfg.cuda = true;
        self.frozen = false;
        self.note("Switched inference to CUDA.");
        Ok(())
    }

    pub fn remove_root(&mut self, id: i64) -> Result<()> {
        let ids = self.db.file_ids_for_root(id)?;
        for file_id in ids {
            self.forget_file(file_id)?;
        }
        self.db.delete_root(id)?;
        Ok(())
    }

    pub fn duplicates(&self, threshold: f32, limit_groups: usize) -> Result<Vec<Hit>> {
        let threshold = if threshold.is_finite() {
            threshold.clamp(0.0, 1.0)
        } else {
            0.95
        };
        let groups = self
            .store
            .as_ref()
            .ok_or_else(|| anyhow!("CLIP is not loaded"))?
            .groups(threshold);
        let mut hits = Vec::new();
        let mut shown = 0usize;
        for group in groups {
            if limit_groups == 0 || shown >= limit_groups {
                break;
            }
            let mut members = Vec::new();
            for id in group.ids {
                let Ok(row) = self.db.get(id) else { continue };
                if row.present {
                    members.push(row);
                }
            }
            if members.len() < 2 {
                continue;
            }
            shown += 1;
            let snippet = format!("group {shown} · {:.3}", group.score);
            for row in members {
                hits.push(Hit {
                    id: row.id,
                    path: row.path,
                    rel: row.rel,
                    thumb: row.thumb,
                    snippet: snippet.clone(),
                    score: group.score,
                    semantic: true,
                    width: row.width,
                    height: row.height,
                });
            }
        }
        Ok(hits)
    }

    pub fn save_search(&mut self, name: &str, mode: Mode, query: &str) -> Result<()> {
        self.db.save_search(name, mode.key(), query)
    }

    pub fn delete_saved_search(&mut self, id: i64) -> Result<()> {
        self.db.delete_saved_search(id)
    }

    pub fn add_to_collection(&mut self, name: &str, file_ids: &[i64]) -> Result<i64> {
        self.db.add_to_collection(name, file_ids)
    }

    pub fn add_paths_to_collection(&mut self, name: &str, paths: &[PathBuf]) -> Result<i64> {
        let mut ids = Vec::with_capacity(paths.len());
        for path in paths {
            let id = self
                .lookup_path(path)
                .ok_or_else(|| anyhow!("not indexed: {}", path.display()))?;
            ids.push(id);
        }
        self.db.add_to_collection(name, &ids)
    }

    pub fn delete_collection(&mut self, id: i64) -> Result<()> {
        self.db.delete_collection(id)
    }

    pub fn remove_from_collection(&mut self, collection_id: i64, file_id: i64) -> Result<usize> {
        self.db.remove_from_collection(collection_id, file_id)
    }

    pub fn remove_paths_from_collection(&mut self, name: &str, paths: &[PathBuf]) -> Result<i64> {
        let id = self
            .db
            .collection_id(name)?
            .ok_or_else(|| anyhow!("no collection named {name}"))?;
        for path in paths {
            let file_id = self
                .lookup_path(path)
                .ok_or_else(|| anyhow!("not indexed: {}", path.display()))?;
            self.db.remove_from_collection(id, file_id)?;
        }
        Ok(id)
    }

    pub fn collection_id(&self, name: &str) -> Result<Option<i64>> {
        self.db.collection_id(name)
    }

    pub fn collection_items(&self, id: i64) -> Result<Vec<crate::db::Item>> {
        self.db.collection_items(id)
    }

    pub fn shelf(&self) -> Result<Shelf> {
        Ok(Shelf {
            searches: self.db.saved_searches()?,
            collections: self.db.collections()?,
        })
    }

    pub fn roots(&self) -> Result<Vec<(i64, String)>> {
        self.db.roots()
    }

    fn forget_file(&mut self, id: i64) -> Result<()> {
        let path = self.db.get(id).ok().map(|row| PathBuf::from(row.path));
        if let Some(store) = self.store.as_mut() {
            store.clear(id)?;
        }
        self.db.delete_file(id)?;
        if let Some(path) = path {
            video::remove_cached_frame(&self.cfg.data_dir, &path);
        }
        Ok(())
    }

    fn write_thumb(&mut self, id: i64, hash: &str, decoded: &Decoded) -> Result<()> {
        let prefix = &hash[..2.min(hash.len())];
        let rel = format!("{prefix}/{hash}.jpg");
        let dest = self.cfg.thumb_dir().join(prefix).join(format!("{hash}.jpg"));
        if !dest.is_file() {
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let thumb = imageutil::fit(&decoded.rgb, 384);
            let bytes = imageutil::encode_jpeg(&thumb, 82)?;
            std::fs::write(&dest, bytes)?;
        }
        self.db.set_decoded(
            id,
            hash,
            decoded.rgb.width() as i64,
            decoded.rgb.height() as i64,
            &decoded.exif_json,
            &rel,
        )?;
        Ok(())
    }

    fn adopt(&mut self, id: i64, old: &crate::db::FileRow) -> Result<()> {
        if let (Some(hash), Some(width), Some(height)) = (&old.hash, old.width, old.height) {
            let thumb = old.thumb.clone().unwrap_or_default();
            let exif = old.exif_json.clone().unwrap_or_else(|| "{\"orientation\":1}".into());
            self.db.set_decoded(id, hash, width, height, &exif, &thumb)?;
        }
        if old.ocr_status == "done" {
            if let Some(body) = self.db.ocr_body(old.id)? {
                let model = old.ocr_model.clone().unwrap_or_default();
                self.db.set_ocr(id, &body, &model)?;
            }
        }
        let mut copied = false;
        if old.embed_status == "done" {
            if let Some(store) = self.store.as_mut() {
                copied = store.copy_slot(old.id, id)?;
                if copied {
                    store.clear(old.id)?;
                }
            }
        }
        if copied {
            let model = old.embed_model.clone().unwrap_or_default();
            self.db.set_embed_done(id, &model)?;
        }
        self.db.delete_file(old.id)?;
        Ok(())
    }

    fn neighbors(&mut self, vector: &[f32], limit: usize, exclude: Option<i64>) -> Result<Vec<Hit>> {
        let ranked = {
            let store = self.store.as_ref().ok_or_else(|| anyhow!("embedding store is not open"))?;
            store.search(vector, limit.max(1), exclude)
        };
        let mut hits = Vec::new();
        for (id, score) in ranked {
            let Ok(row) = self.db.get(id) else { continue };
            if !row.present {
                continue;
            }
            let snippet = self
                .db
                .ocr_body(id)?
                .unwrap_or_default()
                .chars()
                .take(120)
                .collect::<String>();
            hits.push(Hit {
                id,
                path: row.path,
                rel: row.rel,
                thumb: row.thumb,
                snippet,
                score,
                semantic: true,
                width: row.width,
                height: row.height,
            });
        }
        Ok(hits)
    }

    fn lookup_path(&self, path: &Path) -> Option<i64> {
        if let Ok(Some(id)) = self.db.id_by_path(&path.to_string_lossy()) {
            return Some(id);
        }
        let canonical = path.canonicalize().ok()?;
        self.db.id_by_path(&canonical.to_string_lossy()).ok().flatten()
    }

    fn attach_store(&mut self, clip: Clip) -> Result<()> {
        let dim = clip.dim();
        self.keep_legacy_embeddings();
        let store = Store::open(&self.cfg.embed_path_for(&self.embed_id), dim)?;
        let rebuilt = store.rebuilt;
        self.clip_stamp = Clip::stamp(&models::embed_dir(&self.cfg.model_dir, &self.embed_id));
        self.clip = Some(clip);
        self.store = Some(store);
        if rebuilt {
            self.db.reset_embed_status()?;
        } else {
            let ids = self.store.as_ref().map(|store| store.filled_ids()).unwrap_or_default();
            self.db.adopt_embed_ids(&ids, &self.clip_stamp)?;
        }
        Ok(())
    }

    /// The first per-model file takes the vectors written before models were split.
    /// A dimension change used to leave the previous vectors in `embeddings.bin.bak`.
    /// Those are the original CLIP ViT-B/32 library.
    fn keep_legacy_embeddings(&self) {
        let dest = self.cfg.embed_path_for(&self.embed_id);
        let legacy = self.cfg.embed_path();
        if legacy.is_file() && !dest.exists() {
            let _ = std::fs::rename(&legacy, &dest);
        }
        let b32 = self.cfg.embed_path_for("clip-vit-b32");
        let bak = self.cfg.data_dir.join("embeddings.bin.bak");
        if !b32.exists() && embedding_dim(&bak) == Some(512) {
            let _ = std::fs::rename(&bak, &b32);
        }
    }

    fn load_models(&mut self) {
        if self.frozen {
            self.note("ONNX sessions were left unchanged after a CUDA error. Restart the app to switch devices.");
            return;
        }
        let status = models::status(&self.cfg.model_dir);
        if !status.ocr && !status.clip {
            self.note("OCR and CLIP models are not installed. Use Download models, or run `semantix fetch-models`.");
            return;
        }
        let env = match self.env.clone() {
            Some(env) => env,
            None => match runtime::environment(self.cfg.cuda) {
                Ok(env) => {
                    if let Some(note) = runtime::acquired_note() {
                        self.note(note);
                    }
                    env
                }
                Err(err) => {
                    self.frozen = true;
                    self.note(format!(
                        "ONNX Runtime failed to load ({err}). Indexing can store files without OCR or embeddings."
                    ));
                    return;
                }
            },
        };
        self.env = Some(env.clone());
        if status.ocr && self.ocr.is_none() {
            match Ocr::load(&env, &self.cfg.model_dir, self.cfg.cuda, self.cfg.det_limit) {
                Ok(ocr) => {
                    self.ocr_stamp = Ocr::stamp(&self.cfg.model_dir);
                    let _ = self.db.invalidate_ocr(&self.ocr_stamp);
                    self.ocr = Some(ocr);
                }
                Err(err) => {
                    self.note(format!("OCR model failed to load: {err}"));
                    if self.cfg.cuda {
                        self.frozen = true;
                        self.note("CUDA was requested. This process will not open a replacement CPU session. Restart without --cuda.");
                        return;
                    }
                }
            }
        } else if !status.ocr {
            self.note("OCR models are missing (det.onnx and rec.onnx). Text search stays empty until they are downloaded.");
        }
        if self.frozen {
            return;
        }
        let embed_dir = self.chosen_embed_dir();
        if models::embed_installed(&self.cfg.model_dir, &self.embed_id) && self.clip.is_none() {
            match self.load_clip(&env, &self.embed_id, &embed_dir, self.cfg.cuda) {
                Ok(clip) => {
                    if let Err(err) = self.attach_store(clip) {
                        self.note(format!("embedding store: {err}"));
                    }
                }
                Err(err) => {
                    self.note(format!("CLIP model failed to load: {err}"));
                    if self.cfg.cuda {
                        self.frozen = true;
                        self.note("CUDA was requested. Restart without --cuda. This process will not open a replacement CPU session.");
                    }
                }
            }
        } else if self.clip.is_none() {
            self.note(format!(
                "The {} files are missing. Choose it under Embedding model to download them.",
                models::embed_spec(&self.embed_id).map(|model| model.label).unwrap_or("embedding model")
            ));
        }
        if status.ocr && !status.cls {
            self.note("Angle classifier is absent. Recognition continues without 180-degree correction.");
        }
        self.note(format!("ONNX Runtime: {}", runtime::runtime_label()));
    }

    fn load_clip(&self, env: &ort::environment::Environment, id: &str, dir: &Path, cuda: bool) -> Result<Clip> {
        let spec = models::embed_spec(id);
        let side = spec.map(|model| model.image_side).unwrap_or(224);
        let family = spec.map(|model| model.family).unwrap_or(models::EmbedFamily::Clip);
        Clip::load_family(env, dir, cuda, side, family)
    }

    fn chosen_embed_dir(&mut self) -> PathBuf {
        if !models::embed_installed(&self.cfg.model_dir, &self.embed_id)
            && self.embed_id != "clip-vit-b32"
            && models::embed_installed(&self.cfg.model_dir, "clip-vit-b32")
        {
            let label = models::embed_spec(&self.embed_id)
                .map(|model| model.label)
                .unwrap_or("That model");
            self.note(format!("{label} is not on disk. Staying on CLIP ViT-B/32."));
            self.embed_id = "clip-vit-b32".to_string();
        }
        models::embed_dir(&self.cfg.model_dir, &self.embed_id)
    }

    /// Load `id` and drop the saved vectors. Returns whether the model changed.
    pub fn switch_embed_model(&mut self, id: &str) -> Result<bool> {
        let spec = models::embed_spec(id).ok_or_else(|| anyhow!("unknown embedding model {id}"))?;
        if !models::embed_installed(&self.cfg.model_dir, id) {
            return Err(anyhow!("{} is not downloaded", spec.label));
        }
        if self.embed_id == id && self.clip.is_some() {
            self.note(format!("Already using {}.", spec.label));
            return Ok(false);
        }
        if self.frozen {
            self.note("Restart the app before switching embedding models.");
            return Ok(false);
        }
        let env = match self.env.clone() {
            Some(env) => env,
            None => {
                let env = runtime::environment(self.cfg.cuda)?;
                self.env = Some(env.clone());
                env
            }
        };
        let dir = models::embed_dir(&self.cfg.model_dir, id);
        let clip = self.load_clip(&env, id, &dir, self.cfg.cuda)?;
        self.clip = None;
        self.store = None;
        models::set_embed_choice(&self.cfg.model_dir, id)?;
        self.embed_id = id.to_string();
        let tuning = models::embed_tuning(&self.cfg.model_dir, id);
        self.set_det_limit(tuning.det_side);
        self.attach_store(clip)?;
        let kept = self.store.as_ref().map(|store| store.filled_ids().len()).unwrap_or(0);
        self.note(format!(
            "Using {}. {kept} embeddings for this model were kept. Other models stay on disk. Match strictness {:.3}, text detector long side {}.",
            spec.label, tuning.strictness, tuning.det_side
        ));
        Ok(true)
    }

    fn trial_folder(&self) -> Option<String> {
        if let Some(trial) = &self.trial {
            if !trial.folder.is_empty() {
                return Some(trial.folder.clone());
            }
        }
        let text = std::fs::read_to_string(self.cfg.data_dir.join("siglip2-folder.txt")).ok()?;
        let folder = text.trim();
        if folder.is_empty() {
            None
        } else {
            Some(folder.to_string())
        }
    }

    fn ensure_siglip(&mut self) -> Result<()> {
        if self.trial.is_some() {
            return Ok(());
        }
        if self.frozen {
            return Err(anyhow!("Restart the app before loading SigLIP 2."));
        }
        let id = "siglip2-base";
        if !models::embed_installed(&self.cfg.model_dir, id) {
            return Err(anyhow!("SigLIP 2 is not downloaded"));
        }
        let env = match self.env.clone() {
            Some(env) => env,
            None => {
                let env = runtime::environment(self.cfg.cuda)?;
                self.env = Some(env.clone());
                env
            }
        };
        let dir = models::embed_dir(&self.cfg.model_dir, id);
        let clip = self.load_clip(&env, id, &dir, self.cfg.cuda)?;
        let store = Store::open(&self.cfg.data_dir.join("embeddings-siglip2.bin"), clip.dim())?;
        let folder = std::fs::read_to_string(self.cfg.data_dir.join("siglip2-folder.txt")).unwrap_or_default();
        self.trial = Some(SiglipTrial {
            clip,
            store,
            folder: folder.trim().to_string(),
        });
        Ok(())
    }

    fn labeled_hits(&self, ranked: &[(i64, f32)], limit: usize, label: &str) -> Result<Vec<Hit>> {
        let mut hits = Vec::new();
        for (id, score) in ranked.iter().take(limit) {
            let Ok(row) = self.db.get(*id) else { continue };
            if !row.present {
                continue;
            }
            let body = self.db.ocr_body(*id)?.unwrap_or_default();
            let body: String = body.chars().take(80).collect();
            let snippet = if body.is_empty() {
                label.to_string()
            } else {
                format!("{label} · {body}")
            };
            hits.push(Hit {
                id: *id,
                path: row.path,
                rel: row.rel,
                thumb: row.thumb,
                snippet,
                score: *score,
                semantic: true,
                width: row.width,
                height: row.height,
            });
        }
        Ok(hits)
    }

    fn compare_trial(&mut self, query: &str, clip_vector: &[f32], folder: &str, limit: usize) -> Result<Vec<Hit>> {
        self.ensure_siglip()?;
        let ids = self.db.ids_under(folder)?;
        let clip_ranked = self
            .store
            .as_ref()
            .map(|store| store.score_ids(clip_vector, &ids))
            .unwrap_or_default();
        let siglip_query = {
            let trial = self.trial.as_mut().ok_or_else(|| anyhow!("SigLIP 2 is not loaded"))?;
            trial.clip.text(query)?
        };
        let siglip_ranked = self
            .trial
            .as_ref()
            .ok_or_else(|| anyhow!("SigLIP 2 is not loaded"))?
            .store
            .score_ids(&siglip_query, &ids);
        let mut hits = self.labeled_hits(&clip_ranked, limit, "CLIP")?;
        hits.extend(self.labeled_hits(&siglip_ranked, limit, "SigLIP 2")?);
        Ok(hits)
    }

    /// Embed `folder` with SigLIP 2. The CLIP library file is not touched.
    pub fn try_siglip_folder(&mut self, folder: &Path) -> Result<()> {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (ev_tx, ev_rx) = mpsc::channel();
        thread::spawn(move || {
            while let Ok(event) = ev_rx.recv() {
                match event {
                    Event::Note(message) | Event::Error(message) => eprintln!("{message}"),
                    Event::Progress(progress) => {
                        eprintln!("{}/{} {}", progress.done, progress.total, progress.path);
                    }
                    _ => {}
                }
            }
        });
        let pause = AtomicBool::new(false);
        let cancel = AtomicBool::new(false);
        let mut deferred = std::collections::VecDeque::new();
        let result = trial_siglip(self, folder, &cmd_rx, &ev_tx, &pause, &cancel, &mut deferred);
        drop(cmd_tx);
        result
    }

    fn note(&mut self, message: impl Into<String>) {
        let message = message.into();
        if !self.notes.iter().any(|existing| existing == &message) {
            self.notes.push(message);
        }
    }
}

fn hit_from_text(row: crate::db::TextHit) -> Hit {
    Hit {
        id: row.id,
        path: row.path,
        rel: row.rel,
        thumb: row.thumb,
        snippet: row.snippet,
        score: row.score,
        semantic: false,
        width: row.width,
        height: row.height,
    }
}

pub enum Cmd {
    IndexPath(PathBuf),
    IndexAll,
    RemoveRoot(i64),
    Semantic { gen: u64, query: String, mode: Mode },
    Similar { gen: u64, path: PathBuf },
    SimilarId { gen: u64, id: i64 },
    Duplicates { gen: u64, threshold: f32, limit: usize },
    SaveSearch { name: String, mode: Mode, query: String },
    DeleteSearch(i64),
    SaveCollection { name: String, ids: Vec<i64> },
    DeleteCollection(i64),
    RemoveFromCollection { collection: i64, file: i64 },
    BuildPreviews,
    FetchModels,
    UseEmbedModel(String),
    /// Embed one folder with SigLIP 2 without replacing the CLIP library.
    TrialSiglip(std::path::PathBuf),
    RetryErrors,
    SetDetLimit(u32),
    RememberTuning { strictness: f32, det_side: u32 },
    ResetEmbedTuning,
    SetCuda(bool),
    Shutdown,
}

#[derive(Clone, Debug)]
pub struct Shelf {
    pub searches: Vec<crate::db::SavedSearch>,
    pub collections: Vec<crate::db::Collection>,
}

pub enum Event {
    Ready(ReadyInfo),
    Progress(Progress),
    Hits { gen: u64, hits: Vec<Hit> },
    Note(String),
    Error(String),
    Idle,
    Roots(Vec<(i64, String)>),
    Shelf(Shelf),
    Tuning { strictness: f32, det_side: u32 },
}

pub struct Handle {
    tx: Sender<Cmd>,
    rx: Receiver<Event>,
    pause: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Handle {
    pub fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn try_recv(&self) -> Option<Event> {
        self.rx.try_recv().ok()
    }

    pub fn set_paused(&self, paused: bool) {
        self.pause.store(paused, Ordering::Relaxed);
    }

    pub fn paused(&self) -> bool {
        self.pause.load(Ordering::Relaxed)
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        let _ = self.tx.send(Cmd::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub fn spawn(cfg: Config) -> Handle {
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let (ev_tx, ev_rx) = mpsc::channel();
    let pause = Arc::new(AtomicBool::new(false));
    let cancel = Arc::new(AtomicBool::new(false));
    let pause_worker = pause.clone();
    let cancel_worker = cancel.clone();
    let thread = thread::spawn(move || worker(cfg, cmd_rx, ev_tx, pause_worker, cancel_worker));
    Handle {
        tx: cmd_tx,
        rx: ev_rx,
        pause,
        cancel,
        thread: Some(thread),
    }
}

fn worker(cfg: Config, rx: Receiver<Cmd>, ev: Sender<Event>, pause: Arc<AtomicBool>, cancel: Arc<AtomicBool>) {
    config::lower_priority();
    let mut engine = match Engine::open(cfg) {
        Ok(engine) => engine,
        Err(err) => {
            let _ = ev.send(Event::Error(format!("{err:#}")));
            return;
        }
    };
    let _ = ev.send(Event::Ready(engine.ready_info()));
    let _ = send_roots(&engine, &ev);
    send_shelf(&engine, &ev);
    let mut deferred = std::collections::VecDeque::new();
    loop {
        let cmd = if let Some(cmd) = deferred.pop_front() {
            cmd
        } else {
            match rx.recv() {
                Ok(cmd) => cmd,
                Err(_) => break,
            }
        };
        if matches!(cmd, Cmd::Shutdown) {
            break;
        }
        dispatch(&mut engine, cmd, &rx, &ev, &pause, &cancel, &mut deferred);
    }
}

fn dispatch(
    engine: &mut Engine,
    cmd: Cmd,
    rx: &Receiver<Cmd>,
    ev: &Sender<Event>,
    pause: &AtomicBool,
    cancel: &AtomicBool,
    deferred: &mut std::collections::VecDeque<Cmd>,
) {
    match cmd {
        Cmd::Shutdown => {}
        Cmd::BuildPreviews => {
            cancel.store(false, Ordering::Relaxed);
            if let Err(err) = preview_controlled(engine, rx, ev, pause, cancel, deferred) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            if !cancel.load(Ordering::Relaxed) {
                if let Err(err) = recognize_pending(engine, rx, ev, pause, cancel, deferred) {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
            }
            let _ = ev.send(Event::Idle);
            send_shelf(engine, ev);
        }
        Cmd::IndexPath(path) => {
            cancel.store(false, Ordering::Relaxed);
            if let Err(err) = index_controlled(engine, std::slice::from_ref(&path), rx, ev, pause, cancel, deferred) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            let _ = ev.send(Event::Idle);
            let _ = send_roots(engine, ev);
            send_shelf(engine, ev);
        }
        Cmd::RetryErrors => {
            match engine.retry_errors() {
                Ok(count) => {
                    let _ = ev.send(Event::Note(format!(
                        "trying {count} failed files again, previews only. Saved embeddings stay."
                    )));
                }
                Err(err) => {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                    let _ = ev.send(Event::Idle);
                    send_shelf(engine, ev);
                    return;
                }
            }
            cancel.store(false, Ordering::Relaxed);
            if let Err(err) = preview_controlled(engine, rx, ev, pause, cancel, deferred) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            let _ = ev.send(Event::Idle);
            send_shelf(engine, ev);
        }
        Cmd::IndexAll => {
            cancel.store(false, Ordering::Relaxed);
            let roots = engine.roots().unwrap_or_default();
            let paths: Vec<PathBuf> = roots.into_iter().map(|(_, path)| PathBuf::from(path)).collect();
            if let Err(err) = index_controlled(engine, &paths, rx, ev, pause, cancel, deferred) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            let _ = ev.send(Event::Idle);
            let _ = send_roots(engine, ev);
            send_shelf(engine, ev);
        }
        Cmd::Semantic { gen, query, mode } => match run_search(engine, mode, &query, 100) {
            Ok(hits) => {
                let _ = ev.send(Event::Hits { gen, hits });
            }
            Err(err) => {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
        },
        Cmd::Similar { gen, path } => match engine.similar_path(&path, 48) {
            Ok(hits) => {
                let _ = ev.send(Event::Hits { gen, hits });
            }
            Err(err) => {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
        },
        Cmd::SimilarId { gen, id } => match engine.similar_id(id, 48) {
            Ok(hits) => {
                let _ = ev.send(Event::Hits { gen, hits });
            }
            Err(err) => {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
        },
        Cmd::Duplicates { gen, threshold, limit } => {
            match duplicates_yielding(engine, threshold, limit, rx, ev, cancel, deferred) {
                Ok(Some(hits)) => {
                    let _ = ev.send(Event::Hits { gen, hits });
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
            }
        }
        Cmd::SaveSearch { name, mode, query } => {
            if let Err(err) = engine.save_search(&name, mode, &query) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            send_shelf(engine, ev);
        }
        Cmd::DeleteSearch(id) => {
            if let Err(err) = engine.delete_saved_search(id) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            send_shelf(engine, ev);
        }
        Cmd::SaveCollection { name, ids } => {
            if let Err(err) = engine.add_to_collection(&name, &ids) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            send_shelf(engine, ev);
        }
        Cmd::DeleteCollection(id) => {
            if let Err(err) = engine.delete_collection(id) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            send_shelf(engine, ev);
        }
        Cmd::RemoveFromCollection { collection, file } => {
            if let Err(err) = engine.remove_from_collection(collection, file) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            send_shelf(engine, ev);
        }
        Cmd::UseEmbedModel(id) => {
            let root = engine.cfg.model_dir.clone();
            let mut failed = models::embed_spec(&id).is_none();
            if failed {
                let _ = ev.send(Event::Error(format!("unknown embedding model {id}")));
            } else if !models::embed_installed(&root, &id) {
                if let Err(err) = models::fetch_embed(&root, &id, |msg| {
                    let _ = ev.send(Event::Note(msg.to_string()));
                }) {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                    failed = true;
                }
            }
            if failed {
                let _ = ev.send(Event::Idle);
            } else {
                match engine.switch_embed_model(&id) {
                    Ok(true) => {
                        let _ = ev.send(Event::Ready(engine.ready_info()));
                    }
                    Ok(false) => {
                        let _ = ev.send(Event::Idle);
                    }
                    Err(err) => {
                        let _ = ev.send(Event::Error(format!("{err:#}")));
                        let _ = ev.send(Event::Idle);
                    }
                }
            }
        }
        Cmd::TrialSiglip(folder) => {
            match trial_siglip(engine, &folder, rx, ev, pause, cancel, deferred) {
                Ok(()) => {}
                Err(err) => {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
            }
            let _ = ev.send(Event::Idle);
            send_shelf(engine, ev);
        }
        Cmd::FetchModels => {
            match engine.fetch_models() {
                Ok(messages) => {
                    for message in messages {
                        let _ = ev.send(Event::Note(message));
                    }
                }
                Err(err) => {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
            }
            let _ = ev.send(Event::Ready(engine.ready_info()));
            let _ = ev.send(Event::Idle);
            send_shelf(engine, ev);
        }
        Cmd::SetDetLimit(limit) => engine.set_det_limit(limit),
        Cmd::RememberTuning { strictness, det_side } => {
            if let Err(err) = models::save_embed_tuning(&engine.cfg.model_dir, &engine.embed_id, strictness, det_side)
            {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
        }
        Cmd::ResetEmbedTuning => {
            if let Err(err) = models::reset_embed_tuning(&engine.cfg.model_dir) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            } else {
                let tuning = models::embed_tuning(&engine.cfg.model_dir, &engine.embed_id);
                engine.set_det_limit(tuning.det_side);
                let _ = ev.send(Event::Tuning {
                    strictness: tuning.strictness,
                    det_side: tuning.det_side,
                });
                let _ = ev.send(Event::Note(
                    "Match strictness and the text detector are back to each model's defaults.".into(),
                ));
            }
        }
        Cmd::SetCuda(cuda) => {
            if let Err(err) = engine.set_cuda(cuda) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            let _ = ev.send(Event::Ready(engine.ready_info()));
        }
        Cmd::RemoveRoot(id) => {
            if let Err(err) = engine.remove_root(id) {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            let _ = send_roots(engine, ev);
            let _ = ev.send(Event::Idle);
            send_shelf(engine, ev);
        }
    }
}

const PREVIEW_WAIT_SECS: u64 = 45;

/// Several photos at once. pCloud is slow to start a file, so each read is
/// allowed to sit before it is skipped. Capped at 8 so the mount is not flooded.
fn preview_workers(jobs: usize) -> usize {
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let n = cpus.clamp(4, 8);
    n.min(jobs.max(1))
}

enum Prepared {
    Unread(&'static str),
    Failed(String),
    Ready { hash: String, decoded: Decoded },
}

fn prepare_preview(path: &Path) -> Prepared {
    let bytes = match imageutil::read_photo(path, PREVIEW_WAIT_SECS) {
        imageutil::PhotoRead::Bytes(bytes) => bytes,
        imageutil::PhotoRead::RemoteFailed => return Prepared::Unread("pCloud did not return the file"),
        imageutil::PhotoRead::Unread => return Prepared::Unread("unread after 45s"),
    };
    let hash = blake3::hash(&bytes).to_hex().to_string();
    match imageutil::decode(&bytes) {
        Ok(decoded) => Prepared::Ready { hash, decoded },
        Err(err) => Prepared::Failed(err.to_string()),
    }
}

fn preview_controlled(
    engine: &mut Engine,
    rx: &Receiver<Cmd>,
    ev: &Sender<Event>,
    pause: &AtomicBool,
    cancel: &AtomicBool,
    deferred: &mut std::collections::VecDeque<Cmd>,
) -> Result<()> {
    // Earlier skips were 8-second cuts while 12 reads ran at once. Try those again.
    let _ = engine.db.clear_preview_reason("could not read the file");
    let _ = engine.db.clear_preview_reason("read timed out");
    let _ = engine.db.clear_preview_reason("unread after 45s");
    let have_thumb = engine.db.thumbs_needing_embed()?;
    for (id, thumb) in have_thumb {
        let path = engine.cfg.data_dir.join("thumbs").join(&thumb);
        if let Some(rgb) = imageutil::stored_thumb(&path, 384) {
            let _ = engine.embed_rgb(id, &rgb);
        }
    }
    send_shelf(engine, ev);
    let ids = engine.db.missing_previews()?;
    let present = engine.db.stats()?.images.max(0) as u32;
    let remaining = ids.len() as u32;
    if remaining == 0 {
        send_shelf(engine, ev);
        return Ok(());
    }
    let already = present.saturating_sub(remaining);
    let mut jobs = Vec::with_capacity(ids.len());
    for id in ids {
        let row = engine.db.get(id)?;
        if row.thumb.as_deref().is_some_and(|thumb| !thumb.is_empty()) && row.width.is_some() {
            continue;
        }
        jobs.push((id, row.path));
    }
    let readers = preview_workers(jobs.len());
    let _ = ev.send(Event::Note(format!(
        "downloading photos from pCloud and embedding them, {readers} at a time, continuing at {already} of {present}. Saved embeddings are kept."
    )));
    let mut finished = 0u32;
    let stop = AtomicBool::new(false);
    let stop = &stop;
    thread::scope(|scope| {
        let (done_tx, done_rx) = mpsc::channel();
        let n = readers;
        let chunks: Vec<Vec<(i64, String)>> = (0..n)
            .map(|worker| jobs.iter().skip(worker).step_by(n).cloned().collect())
            .collect();
        for chunk in chunks {
            let done_tx = done_tx.clone();
            scope.spawn(move || {
                for (id, path) in chunk {
                    while pause.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) && !stop.load(Ordering::Relaxed)
                    {
                        thread::sleep(Duration::from_millis(40));
                    }
                    if cancel.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let prepared = prepare_preview(Path::new(&path));
                    if done_tx.send((id, path, prepared)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(done_tx);
        while let Ok((id, path, prepared)) = done_rx.recv() {
            let mut embedded = false;
            let saved = match prepared {
                Prepared::Unread(reason) => engine.db.skip_preview(id, reason),
                Prepared::Failed(err) => engine.db.mark_failed(id, &err),
                Prepared::Ready { hash, decoded } => match engine.write_thumb(id, &hash, &decoded) {
                    Ok(()) => match engine.embed_rgb(id, &decoded.rgb) {
                        Ok(done) => {
                            embedded = done;
                            Ok(())
                        }
                        Err(err) => Err(err),
                    },
                    Err(err) => engine.db.mark_failed(id, &err.to_string()),
                },
            };
            if let Err(err) = saved {
                let _ = ev.send(Event::Error(format!("{err:#}")));
            }
            finished += 1;
            if finished % 10 == 0 {
                send_shelf(engine, ev);
            }
            let _ = ev.send(Event::Progress(Progress {
                done: already + finished,
                total: present,
                path,
                paused: pause.load(Ordering::Relaxed),
                embedded,
                recognized: false,
            }));
            drain_interactive(engine, rx, ev, cancel, deferred);
            if cancel.load(Ordering::Relaxed)
                || deferred.iter().any(|cmd| {
                    matches!(cmd, Cmd::IndexPath(_) | Cmd::IndexAll | Cmd::Shutdown | Cmd::UseEmbedModel(_))
                })
            {
                stop.store(true, Ordering::Relaxed);
            }
        }
    });
    Ok(())
}

fn index_controlled(
    engine: &mut Engine,
    folders: &[PathBuf],
    rx: &Receiver<Cmd>,
    ev: &Sender<Event>,
    pause: &AtomicBool,
    cancel: &AtomicBool,
    deferred: &mut std::collections::VecDeque<Cmd>,
) -> Result<()> {
    for folder in folders {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let noted = engine.notes().len();
        let job = engine.begin(folder)?;
        for note in engine.notes().iter().skip(noted) {
            let _ = ev.send(Event::Note(note.clone()));
        }
        let total = job.pending.len() as u32;
        let root_id = job.root_id;
        for (index, id) in job.pending.into_iter().enumerate() {
            while pause.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
                drain_interactive(engine, rx, ev, cancel, deferred);
                thread::sleep(Duration::from_millis(40));
            }
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            drain_interactive(engine, rx, ev, cancel, deferred);
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let path = engine.index_one(id)?;
            let row = engine.db.get(id).ok();
            let embedded = row.as_ref().map(|row| row.embed_status == "done").unwrap_or(false);
            let recognized = row.as_ref().map(|row| row.ocr_status == "done").unwrap_or(false);
            let _ = ev.send(Event::Progress(Progress {
                done: index as u32 + 1,
                total,
                path,
                paused: false,
                embedded,
                recognized,
            }));
        }
        if !cancel.load(Ordering::Relaxed) {
            engine.finish_root(root_id)?;
        }
    }
    Ok(())
}

/// OCR for photos already in the library. Does not walk the folders again.
fn recognize_pending(
    engine: &mut Engine,
    rx: &Receiver<Cmd>,
    ev: &Sender<Event>,
    pause: &AtomicBool,
    cancel: &AtomicBool,
    deferred: &mut std::collections::VecDeque<Cmd>,
) -> Result<()> {
    if engine.ocr.is_none() {
        return Ok(());
    }
    let ids = engine.db.pending(None, true, false)?;
    let total = ids.len() as u32;
    if total == 0 {
        return Ok(());
    }
    let _ = ev.send(Event::Note(format!(
        "reading text in {total} photos. Saved embeddings are kept."
    )));
    for (index, id) in ids.into_iter().enumerate() {
        while pause.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
            drain_interactive(engine, rx, ev, cancel, deferred);
            thread::sleep(Duration::from_millis(40));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        drain_interactive(engine, rx, ev, cancel, deferred);
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let path = engine.index_one(id)?;
        let row = engine.db.get(id).ok();
        let recognized = row.as_ref().map(|row| row.ocr_status == "done").unwrap_or(false);
        let _ = ev.send(Event::Progress(Progress {
            done: index as u32 + 1,
            total,
            path,
            paused: false,
            embedded: false,
            recognized,
        }));
    }
    Ok(())
}

/// Compare embeddings, but let a search through between photos. A newer
/// duplicate request replaces this one instead of waiting behind it.
fn duplicates_yielding(
    engine: &mut Engine,
    threshold: f32,
    limit_groups: usize,
    rx: &Receiver<Cmd>,
    ev: &Sender<Event>,
    cancel: &AtomicBool,
    deferred: &mut std::collections::VecDeque<Cmd>,
) -> Result<Option<Vec<Hit>>> {
    let threshold = if threshold.is_finite() {
        threshold.clamp(0.0, 1.0)
    } else {
        0.95
    };
    let slots = engine
        .store
        .as_ref()
        .ok_or_else(|| anyhow!("CLIP is not loaded"))?
        .occupied();
    let preempted = |deferred: &std::collections::VecDeque<Cmd>| {
        cancel.load(Ordering::Relaxed)
            || deferred.iter().any(|cmd| {
                matches!(
                    cmd,
                    Cmd::Duplicates { .. }
                        | Cmd::Shutdown
                        | Cmd::IndexPath(_)
                        | Cmd::IndexAll
                        | Cmd::UseEmbedModel(_)
                        | Cmd::TrialSiglip(_)
                )
            })
    };
    let Some(groups) = group_slots(&slots, threshold, |_| {
        drain_interactive(engine, rx, ev, cancel, deferred);
        !preempted(deferred)
    }) else {
        return Ok(None);
    };
    if preempted(deferred) {
        return Ok(None);
    }
    let mut hits = Vec::new();
    let mut shown = 0usize;
    for group in groups {
        if limit_groups == 0 || shown >= limit_groups {
            break;
        }
        let mut members = Vec::new();
        for id in group.ids {
            let Ok(row) = engine.db.get(id) else { continue };
            if row.present {
                members.push(row);
            }
        }
        if members.len() < 2 {
            continue;
        }
        shown += 1;
        let snippet = format!("group {shown} · {:.3}", group.score);
        for row in members {
            hits.push(Hit {
                id: row.id,
                path: row.path,
                rel: row.rel,
                thumb: row.thumb,
                snippet: snippet.clone(),
                score: group.score,
                semantic: true,
                width: row.width,
                height: row.height,
            });
        }
    }
    Ok(Some(hits))
}

fn embedding_dim(path: &Path) -> Option<u32> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut bytes = [0u8; 16];
    std::io::Read::read_exact(&mut file, &mut bytes).ok()?;
    if &bytes[0..4] != b"SEMX" {
        return None;
    }
    Some(u32::from_le_bytes(bytes[8..12].try_into().ok()?))
}

fn trial_siglip(
    engine: &mut Engine,
    folder: &std::path::Path,
    rx: &Receiver<Cmd>,
    ev: &Sender<Event>,
    pause: &AtomicBool,
    cancel: &AtomicBool,
    deferred: &mut std::collections::VecDeque<Cmd>,
) -> Result<()> {
    let folder = folder.to_string_lossy().trim_end_matches('/').to_string();
    let root = engine.cfg.model_dir.clone();
    if !models::embed_installed(&root, "siglip2-base") {
        models::fetch_embed(&root, "siglip2-base", |msg| {
            let _ = ev.send(Event::Note(msg.to_string()));
        })?;
    }
    engine.ensure_siglip()?;
    if let Some(trial) = engine.trial.as_mut() {
        trial.folder = folder.clone();
    }
    std::fs::write(engine.cfg.data_dir.join("siglip2-folder.txt"), format!("{folder}\n"))?;
    let ids = engine.db.ids_under(&folder)?;
    if ids.is_empty() {
        engine.note("That folder has no indexed photos. Browse it first. CLIP embeddings were not changed.");
        return Ok(());
    }
    let _ = ev.send(Event::Note(format!(
        "Trying SigLIP 2 on {} photos in {folder}. CLIP embeddings stay.",
        ids.len()
    )));
    let total = ids.len() as u32;
    let mut finished = 0u32;
    for (index, id) in ids.iter().copied().enumerate() {
        while pause.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
            drain_interactive(engine, rx, ev, cancel, deferred);
            thread::sleep(Duration::from_millis(40));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        drain_interactive(engine, rx, ev, cancel, deferred);
        if deferred.iter().any(|cmd| matches!(cmd, Cmd::Shutdown | Cmd::TrialSiglip(_))) {
            return Ok(());
        }
        let already = engine.trial.as_ref().map(|trial| trial.store.contains(id)).unwrap_or(false);
        let path = engine.db.get(id)?.path;
        if !already {
            match imageutil::read_photo(std::path::Path::new(&path), PREVIEW_WAIT_SECS) {
                imageutil::PhotoRead::Bytes(bytes) => match imageutil::decode(&bytes) {
                    Ok(decoded) => {
                        let vector = {
                            let trial = engine.trial.as_mut().ok_or_else(|| anyhow!("SigLIP 2 is not loaded"))?;
                            trial.clip.image(&decoded.rgb)?
                        };
                        engine
                            .trial
                            .as_mut()
                            .ok_or_else(|| anyhow!("SigLIP 2 is not loaded"))?
                            .store
                            .put(id, &vector)?;
                        finished += 1;
                    }
                    Err(err) => engine.note(format!("{path}: {err}")),
                },
                imageutil::PhotoRead::Unread | imageutil::PhotoRead::RemoteFailed => {
                    engine.note(format!("{path} was not read for the SigLIP 2 trial"));
                }
            }
        }
        let _ = ev.send(Event::Progress(Progress {
            done: index as u32 + 1,
            total,
            path,
            paused: false,
            embedded: false,
            recognized: false,
        }));
    }
    engine.note(format!(
        "SigLIP 2 embedded {finished} new photos. A semantic search lists CLIP and SigLIP 2 for this folder. The main library was not changed."
    ));
    Ok(())
}

fn drain_interactive(
    engine: &mut Engine,
    rx: &Receiver<Cmd>,
    ev: &Sender<Event>,
    cancel: &AtomicBool,
    deferred: &mut std::collections::VecDeque<Cmd>,
) {
    loop {
        match rx.try_recv() {
            Ok(Cmd::Shutdown) => {
                cancel.store(true, Ordering::Relaxed);
                deferred.push_back(Cmd::Shutdown);
                break;
            }
            Ok(Cmd::Semantic { gen, query, mode }) => match run_search(engine, mode, &query, 100) {
                Ok(hits) => {
                    let _ = ev.send(Event::Hits { gen, hits });
                }
                Err(err) => {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
            },
            Ok(Cmd::Similar { gen, path }) => match engine.similar_path(&path, 48) {
                Ok(hits) => {
                    let _ = ev.send(Event::Hits { gen, hits });
                }
                Err(err) => {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
            },
            Ok(Cmd::SimilarId { gen, id }) => match engine.similar_id(id, 48) {
                Ok(hits) => {
                    let _ = ev.send(Event::Hits { gen, hits });
                }
                Err(err) => {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
            },
            Ok(cmd @ Cmd::Duplicates { .. }) => deferred.push_back(cmd),
            Ok(Cmd::SaveSearch { name, mode, query }) => {
                if let Err(err) = engine.save_search(&name, mode, &query) {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
                send_shelf(engine, ev);
            }
            Ok(Cmd::DeleteSearch(id)) => {
                if let Err(err) = engine.delete_saved_search(id) {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
                send_shelf(engine, ev);
            }
            Ok(Cmd::SaveCollection { name, ids }) => {
                if let Err(err) = engine.add_to_collection(&name, &ids) {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
                send_shelf(engine, ev);
            }
            Ok(Cmd::DeleteCollection(id)) => {
                if let Err(err) = engine.delete_collection(id) {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
                send_shelf(engine, ev);
            }
            Ok(Cmd::RemoveFromCollection { collection, file }) => {
                if let Err(err) = engine.remove_from_collection(collection, file) {
                    let _ = ev.send(Event::Error(format!("{err:#}")));
                }
                send_shelf(engine, ev);
            }
            Ok(other) => deferred.push_back(other),
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => {
                cancel.store(true, Ordering::Relaxed);
                break;
            }
        }
    }
}

fn run_search(engine: &mut Engine, mode: Mode, query: &str, limit: usize) -> Result<Vec<Hit>> {
    match mode {
        Mode::Text => engine.search_text(query, limit),
        Mode::Semantic => engine.search_semantic(query, limit),
        Mode::Hybrid => engine.search_hybrid(query, limit),
    }
}

fn send_roots(engine: &Engine, ev: &Sender<Event>) -> Result<()> {
    ev.send(Event::Roots(engine.roots()?)).map_err(|err| anyhow!("{err}"))?;
    Ok(())
}

fn send_shelf(engine: &Engine, ev: &Sender<Event>) {
    match engine.shelf() {
        Ok(shelf) => {
            let _ = ev.send(Event::Shelf(shelf));
        }
        Err(err) => {
            let _ = ev.send(Event::Error(format!("{err:#}")));
        }
    }
}

fn merge_exif(exif_json: &str, note: &str) -> String {
    let Ok(extra) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(note) else {
        return exif_json.to_string();
    };
    let mut base = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(exif_json).unwrap_or_default();
    for (key, value) in extra {
        base.insert(key, value);
    }
    serde_json::Value::Object(base).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_readers_use_half_the_cpus_up_to_twelve() {
        assert_eq!(preview_workers(0), 1);
        assert!((4..=8).contains(&preview_workers(10_000)));
    }

    fn live_models() -> Option<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(dir) = std::env::var_os("SEMANTIX_MODELS") {
            dirs.push(PathBuf::from(dir));
        }
        dirs.push(PathBuf::from("/tmp/semantix-models"));
        dirs.into_iter().find(|dir| dir.join("det.onnx").is_file() && dir.join("text.onnx").is_file())
    }

    fn render_receipt(path: &Path) -> bool {
        let script = r#"
from PIL import Image, ImageDraw, ImageFont
import sys
img = Image.new("RGB", (1200, 480), "white")
draw = ImageDraw.Draw(img)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 72)
draw.text((60, 70), "RECEIPT 1042", fill=(0, 0, 0), font=font)
draw.text((60, 230), "ALICE CHEN", fill=(0, 0, 0), font=font)
img.save(sys.argv[1])
"#;
        if std::process::Command::new("python3")
            .arg("-c")
            .arg(script)
            .arg(path)
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
        {
            return true;
        }
        let Some(path_str) = path.to_str() else { return false };
        std::process::Command::new("convert")
            .args([
                "-size",
                "1200x480",
                "xc:white",
                "-font",
                "DejaVu-Sans",
                "-pointsize",
                "72",
                "-fill",
                "black",
                "-annotate",
                "+60+150",
                "RECEIPT 1042",
                "-annotate",
                "+60+300",
                "ALICE CHEN",
                path_str,
            ])
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    #[test]
    fn live_receipt_ocr_and_clip_text() {
        let Some(models) = live_models() else {
            eprintln!("skipping live model test: models not found");
            return;
        };
        if runtime::runtime_lib_dir().is_none() {
            eprintln!("skipping live model test: ONNX Runtime not found");
            return;
        }
        let data = crate::db::scratch_dir("live");
        let photos = data.join("photos");
        std::fs::create_dir_all(&photos).unwrap();
        let cfg = Config::resolve(Some(data.join("library")), Some(models), false);
        let mut engine = Engine::open(cfg).unwrap();
        assert!(engine.ocr.is_some(), "OCR failed to load: {:?}", engine.notes);
        assert!(engine.clip.is_some(), "CLIP failed to load: {:?}", engine.notes);

        let dog = engine.clip.as_mut().unwrap().text("a photo of a dog").unwrap();
        let city = engine.clip.as_mut().unwrap().text("skyscraper").unwrap();
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm(&dog) - 1.0).abs() < 1e-3, "{}", norm(&dog));
        assert!((norm(&city) - 1.0).abs() < 1e-3, "{}", norm(&city));
        let cosine = dog.iter().zip(&city).map(|(a, b)| a * b).sum::<f32>();
        assert!(cosine < 0.95, "embeddings did not differ: {cosine}");

        let receipt = photos.join("receipt.png");
        if !render_receipt(&receipt) {
            eprintln!("skipping OCR assertion: could not render a receipt");
            let _ = std::fs::remove_dir_all(&data);
            return;
        }
        let job = engine.begin(&photos).unwrap();
        assert!(!job.pending.is_empty());
        for id in &job.pending {
            engine.index_one(*id).unwrap();
        }
        engine.finish_root(job.root_id).unwrap();
        let hits = engine.search_text("1042", 10).unwrap();
        if hits.is_empty() {
            let items = engine.db.gallery(10).unwrap();
            for item in &items {
                eprintln!("ocr {:?} {:?}", item.path, engine.db.ocr_body(item.id).unwrap());
            }
            panic!("expected an OCR hit for 1042");
        }
        let named = engine.search_text("Alice", 10).unwrap();
        assert!(!named.is_empty(), "expected an OCR hit for Alice");
        let again = engine.begin(&photos).unwrap();
        assert!(again.pending.is_empty(), "second index should not redo OCR");

        let renamed = photos.join("renamed.png");
        std::fs::rename(&receipt, &renamed).unwrap();
        let moved = engine.begin(&photos).unwrap();
        for id in &moved.pending {
            engine.index_one(*id).unwrap();
        }
        engine.finish_root(moved.root_id).unwrap();
        let hits = engine.search_text("1042", 10).unwrap();
        assert!(hits.iter().any(|hit| hit.path.ends_with("renamed.png")), "{hits:?}");
        let _ = std::fs::remove_dir_all(&data);
    }
}
