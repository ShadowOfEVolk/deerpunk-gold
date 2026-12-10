//! Gameplay metadata of sequences (`mstudioseqdesc_t.activity/actweight`).
//!
//! The main parser ([`crate::StudioSequence`]) keeps what playback needs
//! (label, fps, looping, frames) but does not read the seqdesc's activity
//! fields — the server's activity-based sequence selection uses those (legacy
//! `util/animation.rs::lookup_activity`). This file is an additive read-only
//! reader straight from the `.mdl` bytes, layout as in the main parser's
//! `mod offsets` (proven on standfan.mdl and a whole gamedir corpus).

/// Metadata of one sequence (order as `mstudioseqdesc_t` in the file, same
/// index as `crate::StudioSequence` and `StudioAnim.sequence`).
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceMeta {
    /// `mstudioseqdesc_t.label` (truncated at NUL).
    pub label: String,
    /// Frames per second.
    pub fps: f32,
    /// `mstudioseqdesc_t.flags & STUDIO_LOOPING (1)`.
    pub looping: bool,
    /// `mstudioseqdesc_t.numframes`.
    pub frames: u32,
    /// GoldSrc activity id (the legacy server's `Activity`; 0 = unset).
    pub activity: i32,
    /// Activity selection weight (legacy `lookup_activity`, random by weight).
    pub actweight: i32,
}

// seqdesc fields the main parser does not read (stride 176, little-endian i32):
// label[32] @0, fps @32, flags @36, activity @40, actweight @44, …
const SEQ_ACTIVITY: usize = 40;
const SEQ_ACT_WEIGHT: usize = 44;

/// Read the gameplay metadata of every sequence from a `.mdl` image. Errors
/// are human-readable strings (like [`crate::load`]).
pub fn read_sequence_meta(bytes: &[u8]) -> Result<Vec<SequenceMeta>, String> {
    let u32_at = |off: usize, what: &str| -> Result<u32, String> {
        let raw: [u8; 4] = bytes
            .get(off..off + 4)
            .ok_or_else(|| format!("sequence meta: {what} at {off} overflows the file"))?
            .try_into()
            .expect("4-byte slice");
        Ok(u32::from_le_bytes(raw))
    };
    let i32_at =
        |span: &[u8], off: usize| i32::from_le_bytes(span[off..off + 4].try_into().unwrap());

    let num_seq = u32_at(crate::HDR_NUM_SEQ, "numseq")? as usize;
    let seq_index = u32_at(crate::HDR_SEQ_INDEX, "seqindex")? as usize;
    let mut out = Vec::with_capacity(num_seq);
    for s in 0..num_seq {
        let desc = seq_index + s * crate::SEQDESC_SIZE;
        let span = bytes.get(desc..desc + crate::SEQDESC_SIZE).ok_or_else(|| {
            format!("sequence meta: sequence {s} desc at {desc} overflows the file")
        })?;
        let label = String::from_utf8_lossy(&span[crate::SEQ_LABEL..crate::SEQ_LABEL + 32])
            .split('\0')
            .next()
            .unwrap_or_default()
            .to_owned();
        let fps = f32::from_le_bytes(span[crate::SEQ_FPS..crate::SEQ_FPS + 4].try_into().unwrap());
        let flags = u32::from_le_bytes(
            span[crate::SEQ_FLAGS..crate::SEQ_FLAGS + 4]
                .try_into()
                .unwrap(),
        );
        let frames = i32_at(span, crate::SEQ_NUM_FRAMES).max(0) as u32;
        out.push(SequenceMeta {
            label,
            fps,
            looping: flags & crate::STUDIO_LOOPING != 0,
            frames,
            activity: i32_at(span, SEQ_ACTIVITY),
            actweight: i32_at(span, SEQ_ACT_WEIGHT),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `player/nikita.mdl` under `$GOLD_GAMEDIR`; `None` when unset.
    fn player_meta() -> Option<Vec<SequenceMeta>> {
        let gamedir = std::env::var("GOLD_GAMEDIR").ok()?;
        let path = std::path::Path::new(&gamedir).join("models/player/nikita.mdl");
        let bytes = std::fs::read(&path).expect("read player.mdl");
        Some(read_sequence_meta(&bytes).expect("player.mdl parses"))
    }

    #[test]
    fn player_model_activities_match_legacy_enum() {
        let Some(meta) = player_meta() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        assert_eq!(meta.len(), 77);
        // Names + activity by the legacy GoldSrc numbering (verified against a
        // seqdesc dump).
        let find = |label: &str| {
            meta.iter()
                .position(|m| m.label.eq_ignore_ascii_case(label))
                .expect("sequence present")
        };
        let idle = &meta[find("idle")];
        assert_eq!(idle.activity, 1); // ACT_IDLE
        assert!(idle.looping);
        let run = &meta[find("run")];
        assert_eq!(run.activity, 0, "bare run/walk are untagged in this model");
        assert_eq!(meta[find("jump")].activity, 7); // ACT_HOP
        assert_eq!(meta[find("long_jump")].activity, 8); // ACT_LEAP
        assert_eq!(meta[find("die_simple")].activity, 36); // ACT_DIESIMPLE
        assert!(!meta[find("die_simple")].looping);
        assert_eq!(meta[find("crouch_idle")].activity, 18); // ACT_CROUCHIDLE
        assert_eq!(meta[find("crawl")].activity, 17); // ACT_CROUCH
        assert_eq!(meta[find("2handshoot")].activity, 28); // ACT_RANGE_ATTACK1
                                                           // This model has no ACT_FALL (9) sequence — legacy fallback → 0.
        assert!(meta.iter().all(|m| m.activity != 9));
    }

    #[test]
    fn actweights_match_legacy_table() {
        let Some(meta) = player_meta() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let by_label = |label: &str| {
            meta.iter()
                .find(|m| m.label.eq_ignore_ascii_case(label))
                .expect("sequence present")
        };
        // Three ACT_IDLE sequences with weights 2/1/4 — max-weight pick → deep_idle.
        assert_eq!(by_label("look_idle").actweight, 2);
        assert_eq!(by_label("idle").actweight, 1);
        assert_eq!(by_label("deep_idle").actweight, 4);
        assert_eq!(by_label("die_backwards1").actweight, 4);
        assert_eq!(by_label("die_backwards").actweight, 1);
        // Untagged sequences (bare run/walk, overlays) — weight 0.
        assert_eq!(by_label("walk").actweight, 0);
        assert_eq!(by_label("ref_aim_python").actweight, 0);
    }

    #[test]
    fn truncated_file_errors_cleanly() {
        assert!(read_sequence_meta(&[]).is_err());
        let bytes = vec![0u8; crate::HEADER_SIZE];
        // numseq = 0 @164 — an empty list is valid.
        assert!(read_sequence_meta(&bytes).is_ok());
    }
}
