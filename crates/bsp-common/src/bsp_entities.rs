//! GoldSrc BSP entities lump → key/value blocks.

use std::collections::HashMap;

/// One entity block from the entities lump (`{ "key" "value" ... }`).
pub type EntityKv = HashMap<String, String>;

/// Parse `"key" "value"` pairs inside `{ ... }` blocks from the entities lump.
pub fn parse_entity_blocks(entities: &str) -> Vec<EntityKv> {
    let mut out = Vec::new();
    let mut rest = entities;
    let mut block = None;
    let mut key = None;
    // Braces delimit entities only outside quotes. Masked texture names
    // (notably infodecal's "{shot1") start with a literal opening brace.
    while let Some(i) = rest.find(['{', '}', '"', '/']) {
        let token = rest.as_bytes()[i];
        rest = &rest[i + 1..];
        match token {
            b'/' if rest.starts_with('/') => {
                rest = rest.split_once('\n').map_or("", |(_, tail)| tail);
            }
            b'{' => {
                block = Some(EntityKv::new());
                key = None;
            }
            b'}' => {
                if let Some(kv) = block.take().filter(|kv| !kv.is_empty()) {
                    out.push(kv);
                }
            }
            b'"' => {
                let Some((value, tail)) = rest.split_once('"') else {
                    break;
                };
                rest = tail;
                if let Some(kv) = &mut block {
                    match key.take() {
                        Some("") => {}
                        Some(k) => {
                            kv.insert(k.to_owned(), value.to_owned());
                        }
                        None => key = Some(value),
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Parse `"x y z"` space-separated floats.
pub fn parse_vec3_str(s: &str) -> Option<[f32; 3]> {
    let mut it = s.split_whitespace();
    let x: f32 = it.next()?.parse().ok()?;
    let y: f32 = it.next()?.parse().ok()?;
    let z: f32 = it.next()?.parse().ok()?;
    Some([x, y, z])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_braces_keep_the_decal_and_following_entity_indices() {
        let rows = parse_entity_blocks(
            r#"
            // { "classname" "disabled" }
            { "texture" "{SHOT1" "classname" "infodecal" "origin" "0 1 2" }
            { "message" "a } { b" "classname" "env_message" }
        "#,
        );
        assert_eq!(rows[0]["texture"], "{SHOT1");
        assert_eq!(rows[0]["origin"], "0 1 2");
        assert_eq!(rows[1]["message"], "a } { b");
    }

    #[test]
    fn parse_two_entities() {
        let raw = r#"
{
"classname" "worldspawn"
"wad" "a.wad;b.wad"
}
{
"classname" "info_player_start"
"origin" "16 32 48"
"angles" "0 90 0"
}
"#;
        let blocks = parse_entity_blocks(raw);
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks[0].get("classname").map(String::as_str),
            Some("worldspawn")
        );
        assert_eq!(
            blocks[1].get("origin").map(String::as_str),
            Some("16 32 48")
        );
        assert_eq!(parse_vec3_str("16 32 48"), Some([16.0, 32.0, 48.0]));
    }
}
