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
const SEQ_NUM_EVENTS: usize = 48;
const SEQ_EVENT_INDEX: usize = 52;
const SEQ_BB_MIN: usize = 96;
const SEQ_BB_MAX: usize = 108;
const EVENT_SIZE: usize = 76;
const EVENT_OPTIONS: usize = 12;

/// Conservative bounds for animated and static instances, from the compiler's
/// model-space `bbmin`/`bbmax` over all sequences.
/// Seek straight to the descriptor table: no animation, geometry or texture decode.
/// Missing, truncated or invalid bounds cannot be used for culling.
pub fn read_sequence_bounds(
    mut reader: impl std::io::Read + std::io::Seek,
) -> Option<([f32; 3], [f32; 3])> {
    let mut header = [0; crate::HEADER_SIZE];
    reader.read_exact(&mut header).ok()?;
    let rd = crate::Rd {
        data: &header,
        label: "MDL bounds",
    };
    if &header[..4] != b"IDST" || rd.u32(4).ok()? != 10 {
        return None;
    }
    let count = rd.u32(crate::HDR_NUM_SEQ).ok()?;
    let start = rd.u32(crate::HDR_SEQ_INDEX).ok()?;
    if count == 0 || (start as usize) < crate::HEADER_SIZE {
        return None;
    }
    reader
        .seek(std::io::SeekFrom::Start(u64::from(start)))
        .ok()?;
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut desc = [0; crate::SEQDESC_SIZE];
    for _ in 0..count {
        reader.read_exact(&mut desc).ok()?;
        let lo = crate::f32x3(&desc[SEQ_BB_MIN..SEQ_BB_MIN + 12]);
        let hi = crate::f32x3(&desc[SEQ_BB_MAX..SEQ_BB_MAX + 12]);
        for i in 0..3 {
            if !lo[i].is_finite() || !hi[i].is_finite() || lo[i] > hi[i] {
                return None;
            }
            min[i] = min[i].min(lo[i]);
            max[i] = max[i].max(hi[i]);
        }
    }
    if min == max {
        return None;
    }
    // One model may be instantiated in either local frame; visibility
    // bounds are cached by path and must cover both.
    let a = crate::StaticBasis::ForwardY.transform(min);
    let b = crate::StaticBasis::ForwardY.transform(max);
    for i in 0..3 {
        min[i] = min[i].min(a[i]).min(b[i]);
        max[i] = max[i].max(a[i]).max(b[i]);
    }
    Some((min, max))
}

/// Read the first event whose NUL-terminated options exactly equal `tag`.
/// Returns (event seconds, clip duration seconds) for a non-looping sequence.
pub fn read_sequence_event(bytes: &[u8], sequence: usize, tag: &str) -> Result<(f32, f32), String> {
    let clip = read_sequence_events(bytes, sequence)?;
    if clip.looping {
        return Err(format!("sequence event: sequence {sequence} loops"));
    }
    let marker = clip
        .events
        .iter()
        .find(|event| event.tag == tag)
        .ok_or_else(|| format!("sequence event: tag {tag:?} not found in sequence {sequence}"))?;
    Ok((
        marker.frame as f32 / clip.fps,
        (clip.frames - 1) as f32 / clip.fps,
    ))
}

/// A studio marker. Numeric events need not have an options string.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceEvent {
    pub frame: u32,
    pub id: i32,
    pub tag: String,
}

/// Every event of one sequence, in frame order, plus the timing the server
/// needs to fire them (`read_sequence_event`'s cousin without a tag filter and
/// also for looping sequences).
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceEvents {
    pub fps: f32,
    /// Raw frame count, including the duplicate end pose of a loop.
    pub frames: u32,
    pub looping: bool,
    /// Sorted by `frame` (file order is not guaranteed sorted).
    pub events: Vec<SequenceEvent>,
}

/// Read every anim event of one sequence from a `.mdl` image.
pub fn read_sequence_events(bytes: &[u8], sequence: usize) -> Result<SequenceEvents, String> {
    let word = |span: &[u8], offset: usize| {
        u32::from_le_bytes(span[offset..offset + 4].try_into().expect("4-byte word"))
    };
    let table = |offset: u32, count: u32, stride: usize| {
        let start = usize::try_from(i32::try_from(offset).ok()?).ok()?;
        let count = usize::try_from(i32::try_from(count).ok()?).ok()?;
        bytes.get(start..start.checked_add(count.checked_mul(stride)?)?)
    };
    let header = bytes
        .get(..crate::HEADER_SIZE)
        .ok_or_else(|| "sequence events: truncated header".to_owned())?;
    let sequences = table(
        word(header, crate::HDR_SEQ_INDEX),
        word(header, crate::HDR_NUM_SEQ),
        crate::SEQDESC_SIZE,
    )
    .ok_or_else(|| "sequence events: invalid sequence table".to_owned())?;
    let desc = sequences
        .chunks_exact(crate::SEQDESC_SIZE)
        .nth(sequence)
        .ok_or_else(|| format!("sequence events: sequence {sequence} out of range"))?;
    let frames = word(desc, crate::SEQ_NUM_FRAMES) as i32;
    let fps = crate::playback_fps(f32::from_bits(word(desc, crate::SEQ_FPS)), frames as u32);
    if frames <= 0 || !fps.is_finite() || fps <= 0.0 || !((frames - 1) as f32 / fps).is_finite() {
        return Err(format!(
            "sequence events: invalid timing for sequence {sequence}"
        ));
    }
    let looping = word(desc, crate::SEQ_FLAGS) & crate::STUDIO_LOOPING != 0;
    let events = table(
        word(desc, SEQ_EVENT_INDEX),
        word(desc, SEQ_NUM_EVENTS),
        EVENT_SIZE,
    )
    .ok_or_else(|| format!("sequence events: invalid event table for sequence {sequence}"))?;
    let mut out = Vec::new();
    for event in events.chunks_exact(EVENT_SIZE) {
        let options = &event[EVENT_OPTIONS..];
        let end = options.iter().position(|&byte| byte == 0).ok_or_else(|| {
            format!("sequence events: unterminated options in sequence {sequence}")
        })?;
        let frame = word(event, 0) as i32;
        if !(0..frames).contains(&frame) {
            return Err(format!("sequence events: event frame {frame} out of range"));
        }
        out.push(SequenceEvent {
            frame: frame as u32,
            id: word(event, 4) as i32,
            tag: String::from_utf8_lossy(&options[..end]).into_owned(),
        });
    }
    out.sort_by_key(|event| event.frame);
    Ok(SequenceEvents {
        fps,
        frames: frames as u32,
        looping,
        events: out,
    })
}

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
            fps: crate::playback_fps(fps, frames),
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

    const EVENT_DESC: usize = crate::HEADER_SIZE + crate::SEQDESC_SIZE;
    const EVENT_TABLE: usize = EVENT_DESC + crate::SEQDESC_SIZE;

    fn put_word(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn event_model() -> [u8; EVENT_TABLE + 2 * EVENT_SIZE] {
        let mut bytes = [0; EVENT_TABLE + 2 * EVENT_SIZE];
        for (offset, value) in [
            (crate::HDR_NUM_SEQ, 2),
            (crate::HDR_SEQ_INDEX, crate::HEADER_SIZE as u32),
            (EVENT_DESC + crate::SEQ_FPS, 8.0f32.to_bits()),
            (EVENT_DESC + crate::SEQ_NUM_FRAMES, 9),
            (EVENT_DESC + SEQ_NUM_EVENTS, 2),
            (EVENT_DESC + SEQ_EVENT_INDEX, EVENT_TABLE as u32),
            (EVENT_TABLE + EVENT_SIZE, 3),
            (EVENT_TABLE + 4, 1004),
            (EVENT_TABLE + EVENT_SIZE + 4, 2),
        ] {
            put_word(&mut bytes, offset, value);
        }
        let first_options = EVENT_TABLE + EVENT_OPTIONS;
        bytes[first_options..first_options + 6].copy_from_slice(b"impact");
        let second_options = first_options + EVENT_SIZE;
        bytes[second_options..second_options + 8].copy_from_slice(b"hit\0junk");
        bytes
    }

    #[test]
    fn sequence_bounds_cover_every_clip_and_reject_truncation() {
        let mut bytes = event_model();
        bytes[..4].copy_from_slice(b"IDST");
        put_word(&mut bytes, 4, 10);
        put_word(
            &mut bytes,
            crate::HEADER_SIZE + SEQ_BB_MIN,
            (-5.0f32).to_bits(),
        );
        put_word(&mut bytes, EVENT_DESC + SEQ_BB_MAX + 8, 32.0f32.to_bits());
        assert_eq!(
            read_sequence_bounds(std::io::Cursor::new(&bytes)),
            Some(([-5.0, -5.0, 0.0], [0.0, 0.0, 32.0]))
        );
        assert!(read_sequence_bounds(std::io::Cursor::new(&bytes[..EVENT_TABLE - 1])).is_none());
    }

    #[test]
    fn sequence_event_reads_exact_options_and_timing() {
        let bytes = event_model();
        assert_eq!(read_sequence_event(&bytes, 1, "hit"), Ok((0.375, 1.0)));
        assert!(read_sequence_event(&bytes, 1, "hi")
            .unwrap_err()
            .contains("not found"));
    }

    #[test]
    fn sequence_event_rejects_bad_tables_and_fields() {
        let bytes = event_model();
        assert!(read_sequence_event(&[], 0, "hit").is_err());
        assert!(read_sequence_event(&bytes[..EVENT_TABLE - 1], 1, "hit").is_err());
        assert!(read_sequence_event(&bytes[..bytes.len() - 1], 1, "hit").is_err());
        assert!(read_sequence_event(&bytes, usize::MAX, "hit").is_err());
        for (offset, value) in [
            (crate::HDR_SEQ_INDEX, u32::MAX),
            (crate::HDR_NUM_SEQ, u32::MAX),
            (EVENT_DESC + SEQ_NUM_EVENTS, u32::MAX),
            (EVENT_DESC + SEQ_EVENT_INDEX, u32::MAX),
            (EVENT_DESC + crate::SEQ_FPS, f32::NAN.to_bits()),
            (EVENT_DESC + crate::SEQ_FPS, 0),
            (EVENT_DESC + crate::SEQ_FPS, 1),
            (EVENT_DESC + crate::SEQ_NUM_FRAMES, 0),
            (EVENT_DESC + crate::SEQ_FLAGS, crate::STUDIO_LOOPING),
            (EVENT_TABLE + EVENT_SIZE, 9),
            (EVENT_TABLE + EVENT_SIZE, u32::MAX),
        ] {
            let mut malformed = bytes;
            put_word(&mut malformed, offset, value);
            assert!(
                read_sequence_event(&malformed, 1, "hit").is_err(),
                "{offset}: {value}"
            );
        }
        let mut malformed = bytes;
        malformed[EVENT_TABLE + EVENT_SIZE + EVENT_OPTIONS..].fill(b'x');
        assert!(read_sequence_event(&malformed, 1, "hit")
            .unwrap_err()
            .contains("unterminated options"));
    }

    #[test]
    fn sequence_events_reads_and_sorts() {
        let bytes = event_model();
        let events = read_sequence_events(&bytes, 1).unwrap();
        assert_eq!(events.fps, 8.0);
        assert_eq!(events.frames, 9);
        assert!(!events.looping);
        assert_eq!(
            events.events,
            [
                SequenceEvent {
                    frame: 0,
                    id: 1004,
                    tag: "impact".into()
                },
                SequenceEvent {
                    frame: 3,
                    id: 2,
                    tag: "hit".into()
                },
            ]
        );
        let mut reversed = bytes;
        put_word(&mut reversed, EVENT_TABLE, 7);
        assert_eq!(
            read_sequence_events(&reversed, 1).unwrap().events[0].tag,
            "hit"
        );
        assert!(read_sequence_events(&bytes, 0).is_err());
        assert!(read_sequence_events(&[], 0).is_err());
        assert!(read_sequence_events(&bytes, usize::MAX).is_err());
        for (offset, value) in [
            (crate::HDR_SEQ_INDEX, u32::MAX),
            (crate::HDR_NUM_SEQ, u32::MAX),
            (EVENT_DESC + SEQ_NUM_EVENTS, u32::MAX),
            (EVENT_DESC + SEQ_EVENT_INDEX, u32::MAX),
            (EVENT_DESC + crate::SEQ_FPS, f32::NAN.to_bits()),
            (EVENT_DESC + crate::SEQ_FPS, 0),
            (EVENT_DESC + crate::SEQ_FPS, 1),
            (EVENT_DESC + crate::SEQ_NUM_FRAMES, 0),
            (EVENT_TABLE + EVENT_SIZE, 9),
            (EVENT_TABLE + EVENT_SIZE, u32::MAX),
        ] {
            let mut malformed = bytes;
            put_word(&mut malformed, offset, value);
            assert!(
                read_sequence_events(&malformed, 1).is_err(),
                "{offset}: {value}"
            );
        }
        let mut unterminated = bytes;
        unterminated[EVENT_TABLE + EVENT_SIZE + EVENT_OPTIONS..].fill(b'x');
        assert!(read_sequence_events(&unterminated, 1)
            .unwrap_err()
            .contains("unterminated options"));
    }

    #[test]
    fn sequence_events_loops_and_empty() {
        let mut bytes = event_model();
        put_word(
            &mut bytes,
            EVENT_DESC + crate::SEQ_FLAGS,
            crate::STUDIO_LOOPING,
        );
        put_word(&mut bytes, EVENT_DESC + SEQ_NUM_EVENTS, 0);
        let events = read_sequence_events(&bytes, 1).unwrap();
        assert!(events.looping);
        assert!(events.events.is_empty());
    }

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
