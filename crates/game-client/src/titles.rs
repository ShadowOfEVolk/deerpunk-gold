//! Game text is data, never a source of RML tags or Lua code.
use deerpunk_engine_sdk::EngineApi;
use gold_bsp_common::EntityKv;
use std::{collections::HashMap, fmt::Write, path::Path};

#[derive(Clone, Copy)]
struct Style {
    x: f32,
    y: f32,
    rgb: [u8; 3],
    fade_in: f32,
    hold: f32,
    fade_out: f32,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            x: -1.,
            y: -1.,
            rgb: [255; 3],
            fade_in: 0.,
            hold: 3.,
            fade_out: 0.,
        }
    }
}

#[derive(Default)]
pub struct Titles {
    captions: HashMap<String, (Style, String)>,
    active: Option<(Style, f32, u8)>,
}

impl Titles {
    pub fn load(root: &Path, entities: &[EntityKv]) -> Self {
        let keys: HashMap<_, _> = entities
            .iter()
            .filter_map(|e| {
                if e.get("classname")? != "env_message" {
                    return None;
                }
                Some((e.get("message")?.as_str(), e.get("targetname")?))
            })
            .collect();
        let mut titles = Self::default();
        if keys.is_empty() {
            return titles;
        }
        let Ok(bytes) = std::fs::read(root.join("titles.txt")) else {
            return titles;
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut lines = text.lines().map(str::trim);
        let mut style = Style::default();
        let mut key = "";
        while let Some(line) = lines.next() {
            let mut words = line.split_whitespace();
            let Some(token) = words.next() else { continue };
            let mut number = || {
                words
                    .next()
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.)
            };
            match token {
                "$position" => {
                    style.x = number();
                    style.y = number();
                }
                "$color" => style.rgb = std::array::from_fn(|_| number().clamp(0., 255.) as u8),
                "$fadein" => style.fade_in = number().max(0.),
                "$holdtime" => style.hold = number().max(0.),
                "$fadeout" => style.fade_out = number().max(0.),
                "{" => {
                    let body = lines.by_ref().take_while(|s| *s != "}");
                    if let Some(&target) = keys.get(key) {
                        let mut escaped = String::new();
                        for line in body {
                            if !escaped.is_empty() {
                                escaped.push_str("\\010");
                            }
                            for b in line
                                .replace('&', "&amp;")
                                .replace('<', "&lt;")
                                .replace('>', "&gt;")
                                .bytes()
                            {
                                let _ = write!(escaped, "\\{b:03}");
                            }
                        }
                        titles.captions.insert(target.clone(), (style, escaped));
                    } else {
                        body.for_each(drop);
                    }
                }
                _ if !token.starts_with(['$', '/']) => key = token,
                _ => {}
            }
        }
        titles
    }

    pub fn fire(&mut self, api: &EngineApi, name: &str) {
        let Some(&(s, ref body)) = self.captions.get(name) else {
            return;
        };
        let (x, width, align) = if s.x < 0. {
            (0., 100., "center")
        } else {
            (s.x * 100., (1. - s.x) * 100., "left")
        };
        let y = if s.y < 0. { 47. } else { s.y * 100. };
        let [r, g, b] = s.rgb;
        let cmd = format!(
            "caption.inner_rml='{body}'; local s=caption.style; s.left='{x}%'; \
             s.top='{y}%'; s.width='{width}%'; s['text-align']='{align}'; \
             s.color='rgb({r},{g},{b})'; s.opacity='0'"
        );
        if let Err(e) = api.ui.lua_eval(&cmd).and_then(|_| api.ui.show("titles")) {
            log::warn!("[ride] {e}");
            return;
        }
        self.active = Some((s, 0., 0));
    }

    pub fn tick(&mut self, api: &EngineApi, dt: f32) {
        let Some((s, t, last)) = &mut self.active else {
            return;
        };
        *t += dt;
        let left = s.fade_in + s.hold + s.fade_out - *t;
        if left <= 0. {
            let _ = api.ui.hide("titles");
            self.active = None;
            return;
        }
        let alpha = (*t / s.fade_in.max(0.001))
            .min(left / s.fade_out.max(0.001))
            .min(1.);
        let step = (alpha * 60.) as u8;
        if step != *last {
            *last = step;
            let _ = api.ui.lua_eval(&format!("caption.style.opacity='{alpha}'"));
        }
    }
}
