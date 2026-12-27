//! Disc track one is conventionally data. Prefer explicit track numbers;
//! otherwise use the ordered loose audio files in the mounted media folder.
use super::*;
use std::thread::JoinHandle;

fn resolve(dir: &Path, id: i32) -> Option<PathBuf> {
    if !(1..=99).contains(&id) {
        return None;
    }
    for extension in ["mp3", "wav"] {
        let path = dir.join(format!("track{id:02}.{extension}"));
        if path.is_file() {
            return Some(path);
        }
    }
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
                ext.eq_ignore_ascii_case("mp3") || ext.eq_ignore_ascii_case("wav")
            }) && !p.file_stem().is_some_and(|s| {
                s.to_string_lossy()
                    .to_ascii_lowercase()
                    .starts_with("track")
            })
        })
        .collect();
    files.sort_unstable();
    files.into_iter().nth(usize::try_from(id - 2).ok()?)
}

#[derive(Default)]
pub(super) struct Tracks {
    wanted: Option<i32>,
    loading: Option<(i32, JoinHandle<Result<StaticSoundData, String>>)>,
}

impl Drop for Tracks {
    fn drop(&mut self) {
        // A worker must never execute code from an unloaded gamelib.
        if let Some((_, job)) = self.loading.take() {
            let _ = job.join();
        }
    }
}

impl Sound {
    pub fn track(&mut self, id: i32) {
        self.playing.retain(|p| p.owner != Owner::Track);
        self.tracks.wanted = (1..=99).contains(&id).then_some(id);
    }

    pub(super) fn tick_track(&mut self) {
        if let Some((_, job)) = &self.tracks.loading {
            if !job.is_finished() {
                return;
            }
            let (id, job) = self.tracks.loading.take().unwrap();
            let result = job.join();
            if self.tracks.wanted == Some(id) {
                self.tracks.wanted = None;
                match result {
                    Ok(Ok(data)) => {
                        if let Some(p) = self
                            .mixer
                            .as_mut()
                            .and_then(|m| m.play(Owner::Track, data, 1., 1., None, Vec3::ZERO))
                        {
                            self.playing.push(p);
                        }
                    }
                    Ok(Err(e)) => log::warn!("[gold/sound] track {id}: {e}"),
                    Err(_) => log::warn!("[gold/sound] track {id}: decoder failed"),
                }
            }
        }
        let Some(id) = self.tracks.wanted else { return };
        let dir = self.sound_dir.with_file_name("media");
        let job = std::thread::Builder::new()
            .name("gold-track".into())
            .spawn(move || {
                let path =
                    resolve(&dir, id).ok_or_else(|| format!("missing under {}", dir.display()))?;
                StaticSoundData::from_file(path).map_err(|e| e.to_string())
            });
        match job {
            Ok(job) => self.tracks.loading = Some((id, job)),
            Err(e) => {
                self.tracks.wanted = None;
                log::warn!("[gold/sound] cannot start decoder: {e}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numbered_tracks_override_loose_files_and_stop_is_not_a_filename() {
        let dir = std::env::temp_dir().join(format!("gold-tracks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["track03.wav", "a.mp3", "b.mp3", "intro.avi"] {
            std::fs::write(dir.join(file), []).unwrap();
        }
        assert_eq!(resolve(&dir, 2), Some(dir.join("a.mp3")));
        assert_eq!(resolve(&dir, 3), Some(dir.join("track03.wav")));
        assert!(resolve(&dir, -1).is_none());
        assert!(resolve(&dir, 4).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
