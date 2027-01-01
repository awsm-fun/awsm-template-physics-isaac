//! Main thread — owns the DOM (built with Dominator) and orchestrates the two
//! workers.
//!
//! Flow:
//! 1. Build the canvas + HUD, transfer the canvas to an `OffscreenCanvas`, and
//!    spawn the **render** worker (a Rust thread sharing this wasm module +
//!    memory). It loads the bundle and resolves the scene's sim instances.
//! 2. Spawn the **pose** worker (`web/workers/pose-worker.js`) and tell it its
//!    source: replay the captures (default) or `?stream=ws://…`.
//! 3. When the render worker reports `SceneReady { instances }`, allocate the
//!    `SharedArrayBuffer` pose block sized for exactly those robots, and hand
//!    it to both workers. From then on poses flow pose worker → render worker
//!    through shared memory only; main relays resize and the pose worker's
//!    status line, and owns the orbit camera: once per frame, if it moved,
//!    main posts its state to the render worker (see `crate::camera`).
//!
//! Settings (bottom right: the render resolution and the anti-aliasing),
//! Advanced graphics (opened from there) and the Stats panel are
//! awsm-renderer-kit's panels: `SettingsPanel`, `GraphicsPanel` and
//! `StatsPanel` here, the kit's messages to and from the render worker (see
//! [`WorkerLink`] and `crate::stats`).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use dominator::{clone, html};
use futures_signals::signal::Mutable;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::js_sys;
use web_sys::{HtmlCanvasElement, HtmlElement, MessageEvent, Worker, WorkerOptions, WorkerType};

use awsm_renderer_settings::fullscreen::{self, FullscreenHooks};
use awsm_renderer_settings::{
    probe_gpu, AaMode, AutoTuneHooks, Drawing, GraphicsHooks, GraphicsPanel, SettingsConfig,
    SettingsHooks, SettingsOptions, SettingsPanel, SettingsStore, SettingsToWorker, SettingsUi,
    TuneSummary,
};
use awsm_renderer_stats::{
    StatRow, StatsCollector, StatsHooks, StatsPanel, StatsToPage, StatsToWorker, GPU,
};

use crate::about::{About, Tab};
use crate::bootstrap::spawn_shared_worker_transfer;
use crate::camera::{CameraMsg, OrbitCamera};
use crate::protocol::{pose_block_bytes, RenderMsg};
use crate::stats as app_stats;

/// Every `localStorage` key this app writes starts with this (the CDN origin is
/// shared with other experiments).
const STORAGE_PREFIX: &str = "awsm_isaac_";

/// Build + mount the DOM, then start the worker pipeline.
pub fn start() -> Result<(), JsValue> {
    let status = Mutable::new("booting…".to_string());
    let source = Mutable::new(String::new());
    let errors = Mutable::new(String::new());

    let app = html!("div", {
        .child(html!("canvas" => HtmlCanvasElement, {
            .class("canvas")
            .after_inserted(clone!(status, source, errors => move |canvas| {
                wasm_bindgen_futures::spawn_local(async move {
                    if let Err(e) = setup(canvas, status.clone(), source, errors).await {
                        status.set(format!("setup error: {e:?}"));
                        tracing::error!("main thread setup: {e:?}");
                    }
                });
            }))
        }))
        .child(html!("div", {
            .class("hud")
            .text("physics-isaac — Isaac Sim robots in awsm-renderer\ndrag: orbit · wheel: zoom · F: fullscreen\nrobots: Franka Panda (Apache-2.0) · ANYmal-D (BSD-3, © ANYbotics AG) — see ASSET-LICENSES.md\n")
            .child(html!("div", {
                .text_signal(source.signal_cloned())
            }))
            .child(html!("span", {
                .text_signal(status.signal_cloned())
            }))
            .child(html!("div", {
                .class("hud-error")
                .text_signal(errors.signal_cloned())
            }))
        }))
    });

    dominator::append_dom(&dominator::body(), app);
    Ok(())
}

/// Whether the renderer draws forward, until somebody says otherwise in
/// Advanced graphics (in the Settings). Forward is good at few lights and
/// little that covers each other, but has no temporal anti-aliasing and no
/// reflections of the scene. Measure both there when your scene has grown.
const DRAW_FORWARD: bool = true;

/// The app's name, for the report of Advanced graphics.
const TITLE: &str = "Isaac robots";

/// This app's Settings: Off, SMAA and MSAA 4× (the default), and by the
/// visibility buffer also TAA, the default there on a desktop. A software GPU
/// starts with Off. The resolution policy is the shared one
/// (awsm-renderer-settings).
fn settings_config(drawing: Drawing) -> SettingsConfig {
    let mut config = SettingsConfig::default();
    config.defaults.coarse = AaMode::Msaa;
    drawing.settings(config)
}

/// The Settings modal's words and look: this template's close button and
/// hint.
fn settings_ui() -> SettingsUi {
    SettingsUi {
        close_class: "settings-close".into(),
        hint: Some("Lower the resolution if your framerate is low.".into()),
        ..SettingsUi::default()
    }
}

async fn setup(
    canvas: HtmlCanvasElement,
    status: Mutable<String>,
    source: Mutable<String>,
    errors: Mutable<String>,
) -> Result<(), JsValue> {
    let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    let document = window
        .document()
        .ok_or_else(|| JsValue::from_str("no document"))?;
    let body = dominator::body();
    // Take keyboard focus (the modals close on Escape). The page is
    // usually embedded in an iframe on awsm.fun; a click on the canvas focuses
    // it too, since no pointer handler here cancels the press.
    let _ = window.focus();
    // `?reset` forgets the stored settings (the resolution, the
    // anti-aliasing, Advanced graphics, the Stats panel and its groups), so
    // the page boots with the defaults. Before anything reads one.
    let store = SettingsStore::new(STORAGE_PREFIX);
    if store.reset_if_asked() {
        loading_log("?reset — stored settings cleared, booting with defaults");
    }
    let stream_url = query(&window, "stream");
    let stream = stream_url.is_some();
    // The kit's messages to the render worker; held until it listens.
    let link = Rc::new(WorkerLink::default());

    // Advanced graphics (awsm-renderer-settings), opened from the Settings: how
    // the renderer draws, a switch per effect, and what each costs. What the
    // Settings, the auto-tuner and the Stats panel send to the render worker
    // goes through it, so that it can keep them quiet while it measures.
    let graphics = GraphicsPanel::new(
        &body,
        store.clone(),
        TITLE,
        Drawing::of_page(&store, DRAW_FORWARD),
        GraphicsHooks {
            post: Box::new(clone!(link => move |message| link.post(message))),
            freeze: None,
        },
    );

    // The Stats chip + panel (awsm-renderer-stats), fed by the render worker.
    // Its `what do these mean?` opens About on the Stats tab. Mounted between
    // the Stats and Settings buttons so the Tab order runs left to right.
    let about = About::new();
    let stats_panel: web_sys::HtmlElement = document.create_element("div")?.unchecked_into();
    stats_panel.set_class_name("stats");
    let stats_button: web_sys::HtmlElement = document.create_element("button")?.unchecked_into();
    stats_button.set_class_name("stats-btn");
    stats_button.set_attribute("type", "button")?;
    stats_button.set_text_content(Some("Stats"));
    body.append_child(&stats_panel)?;
    body.append_child(&stats_button)?;
    let stats = StatsPanel::mount(
        STORAGE_PREFIX,
        &stats_panel,
        Some(&stats_button),
        StatsHooks {
            post: Box::new(
                clone!(graphics => move |message: &StatsToWorker| graphics.post(message)),
            ),
            on_help: Some(Box::new(clone!(about => move || about.open(Tab::Stats)))),
            page_part: app_stats::PAGE_PART.to_string(),
            app_sections: None,
            // What is being drawn, under the GPU's passes.
            section_rows: Some(Box::new(clone!(graphics => move |id, _| {
                let rows = if id == GPU { graphics.rows() } else { Vec::new() };
                rows.into_iter().map(|(label, value)| StatRow::new(label, value)).collect()
            }))),
            shown: None,
        },
    );
    // "starting…" in every group until the render worker reports.
    stats.handle(&StatsToPage::Stats(
        StatsCollector::new(app_stats::config(stream)).placeholder(),
    ));
    about.install();

    // Bottom right: the Fullscreen button, then Settings and its modal
    // (awsm-renderer-settings).
    let corner = document.create_element("div")?;
    corner.set_class_name("corner-btns");
    let fullscreen = fullscreen_button()?;
    corner.append_child(&fullscreen)?;
    let settings_button = document.create_element("button")?;
    settings_button.set_class_name("settings-btn");
    settings_button.set_attribute("type", "button")?;
    settings_button.set_text_content(Some("Settings"));
    corner.append_child(&settings_button)?;
    body.append_child(&corner)?;
    let settings_root = document.create_element("div")?;
    body.append_child(&settings_root)?;
    // A software GPU starts at a lower resolution and without anti-aliasing,
    // so the adapter is asked first (a separate, lightweight request).
    let gpu = probe_gpu().await;
    tracing::info!(
        "gpu: fallback adapter {}, largest 2D texture {}",
        gpu.is_fallback,
        gpu.max_texture_dim
    );
    let settings = SettingsPanel::new(
        &settings_root,
        &canvas,
        store,
        &SettingsOptions::new(&settings_config(graphics.drawing()), Some(gpu)),
        settings_ui(),
        loading_log,
    );

    // Backing store at the chosen render resolution (a stored Settings choice,
    // else native capped at a pixel budget). Must be sized BEFORE the
    // transfer.
    let (width, height) = settings.backing();
    canvas.set_width(width);
    canvas.set_height(height);
    let offscreen = canvas.transfer_control_to_offscreen()?;

    let base = page_base(&window);
    let app_base = app_base(&window);

    // ── Pose worker (plain JS module worker) ────────────────────────────────
    loading_log("spawning pose worker…");
    let opts = WorkerOptions::new();
    opts.set_type(WorkerType::Module);
    let ab = app_base.trim_end_matches('/');
    let pose = Worker::new_with_options(&format!("{ab}/workers/pose-worker.js"), &opts)?;
    let on_pose_msg =
        Closure::<dyn FnMut(MessageEvent)>::new(clone!(errors, source => move |e: MessageEvent| {
            let data = e.data();
            let field = |k: &str| {
                js_sys::Reflect::get(&data, &JsValue::from_str(k))
                    .ok()
                    .and_then(|v| v.as_string())
                    .unwrap_or_default()
            };
            match field("kind").as_str() {
                "progress" => loading_log(&field("message")),
                // The pose worker owns the "what is driving the robots" line — it
                // is the only side that knows (and it changes: a stream connects,
                // drops, reconnects).
                "source" => source.set(field("message")),
                // Errors get their own line: the status and source lines keep
                // changing, and a robot that is NOT driven must stay visible.
                "error" => {
                    let m = field("message");
                    loading_log(&format!("POSE SOURCE ERROR: {m}"));
                    errors.replace_with(|all| {
                        if all.is_empty() { m } else { format!("{all}\n{m}") }
                    });
                }
                _ => {}
            }
        }));
    pose.set_onmessage(Some(on_pose_msg.as_ref().unchecked_ref()));
    on_pose_msg.forget();
    let init = js_sys::Object::new();
    set(&init, "kind", &JsValue::from_str("init"));
    set(
        &init,
        "captures_base",
        &JsValue::from_str(&format!("{}/captures", base.trim_end_matches('/'))),
    );
    if let Some(url) = &stream_url {
        set(&init, "stream", &JsValue::from_str(url));
    }
    pose.post_message(&init)?;

    // ── Render worker ───────────────────────────────────────────────────────
    let payload = js_sys::Object::new();
    set(&payload, "canvas", &offscreen);
    set(&payload, "origin", &JsValue::from_str(&base));
    set(&payload, "app_base", &JsValue::from_str(&app_base));
    // The renderer is built with the chosen mode (and the stats label follows
    // the pose source).
    set(&payload, "aa", &JsValue::from_str(settings.aa().id()));
    // How it draws can't be changed once it runs, so that is in there, too.
    set(
        &payload,
        "drawing",
        &JsValue::from_str(graphics.drawing().query()),
    );
    set(&payload, "stream", &JsValue::from_bool(stream));
    let transfer = js_sys::Array::new();
    transfer.push(&offscreen);

    let render_cell: Rc<RefCell<Option<Worker>>> = Rc::new(RefCell::new(None));
    let started = Rc::new(Cell::new(false));
    let on_render_msg = Closure::<dyn FnMut(MessageEvent)>::new(clone!(
        status, render_cell, started, pose, stats, settings, graphics, link => move |e: MessageEvent| {
            let data = e.data();
            // The kit's messages first: the compile overlay, Advanced
            // graphics' answers, the Stats report (which also feeds the
            // resolution auto-tuner).
            if settings.handle_js(&data) || graphics.handle_js(&data) {
                return;
            }
            if stats.handle_js(&data) {
                feed_tuner(&settings, &stats, &graphics);
                return;
            }
            match serde_wasm_bindgen::from_value::<RenderMsg>(data) {
                Ok(RenderMsg::Progress { message }) => loading_log(&message),
                Ok(RenderMsg::SceneReady { instances }) => {
                    if started.replace(true) {
                        return;
                    }
                    // The worker listens from now on: send it what the panels
                    // said meanwhile (which Stats groups are open, the
                    // canvas size, a Settings change).
                    if let Some(render) = render_cell.borrow().as_ref() {
                        link.listening(render.clone());
                    }
                    let geoms: Vec<usize> = instances.iter().map(|i| i.geoms).collect();
                    loading_log(&format!(
                        "scene ready — {} robot(s): {}",
                        instances.len(),
                        instances.iter().map(|i| format!("{} ({} geoms)", i.model, i.geoms)).collect::<Vec<_>>().join(", ")
                    ));
                    // Sized for exactly the scene's robots, in its instance
                    // order — the layout both workers agree on.
                    let sab = js_sys::SharedArrayBuffer::new(pose_block_bytes(&geoms) as u32);
                    let start = js_sys::Object::new();
                    set(&start, "kind", &JsValue::from_str("start"));
                    set(&start, "sab", &sab);
                    set(&start, "instances", &serde_wasm_bindgen::to_value(&instances).unwrap_or(JsValue::NULL));
                    let _ = pose.post_message(&start);
                    if let Some(render) = render_cell.borrow().as_ref() {
                        let block = js_sys::Object::new();
                        set(&block, "kind", &JsValue::from_str("pose-block"));
                        set(&block, "sab", &sab);
                        let _ = render.post_message(&block);
                    }
                }
                Ok(RenderMsg::Ready) => {
                    loading_log("first frames rendered — ready");
                    loading_done();
                    // The scene is on screen: if this load applied the
                    // reduced touch / software-GPU defaults, say so; the
                    // resolution auto-tuner's warm-up starts.
                    settings.ready();
                    settings.tune_ready();
                    graphics.ready();
                    status.set("running — drag orbits, wheel zooms".into());
                }
                // Every later frame would be silently blank. Say so on the page.
                Ok(RenderMsg::GpuLost { reason }) => {
                    graphics.lost(); // what was switched there may be why
                    let message =
                        format!("the GPU was lost ({reason}): reload the page to start again");
                    loading_log(&format!("ERROR: {message}"));
                    status.set(format!("render error: {message}"));
                }
                Ok(RenderMsg::Error { message }) => {
                    loading_log(&format!("ERROR: {message}"));
                    status.set(format!("render error: {message}"));
                }
                Err(_) => { /* not a RenderMsg (init-error blob) — ignore */ }
            }
        }
    ));

    loading_log("spawning render worker…");
    let render = spawn_shared_worker_transfer(
        "render",
        &payload,
        &transfer,
        on_render_msg.as_ref().unchecked_ref(),
    )?;
    on_render_msg.forget();
    *render_cell.borrow_mut() = Some(render.clone());
    graphics.started(&settings);

    // Layout changes and the Settings modal → `resize` / `anti-alias`; the
    // auto-tuner (below) → `resize` / `taa-scale`; Advanced graphics →
    // `graphics` / `measure`.
    settings.start(
        &canvas,
        SettingsHooks {
            on_resize: Box::new(clone!(graphics => move |width, height| {
                graphics.post(&SettingsToWorker::Resize { width, height });
            })),
            on_anti_alias: Box::new(clone!(graphics => move |mode| {
                graphics.post(&SettingsToWorker::AntiAlias { mode });
            })),
            open_button: Some(settings_button),
            extra_rows: vec![graphics.settings_row()],
        },
    );
    // The kit's resolution auto-tuner: from the stats reports (`feed_tuner`)
    // it moves the canvas scale (through `on_resize` above) and, under TAA,
    // TAA's internal render scale (`taa-scale`, applied by the render
    // worker). A user's own resolution choice is never moved.
    // With `on_advice` / `on_struggling` left `None`, the kit shows its own
    // banner (styled as `.tune-banner` in index.html) when it runs out of
    // levers or frames are missed at a resolution the user chose;
    // `settings.set_tune_banner(None)` after this call silences it.
    settings.auto_tune(AutoTuneHooks {
        post_taa_scale: Box::new(move |scale| {
            graphics.post(&SettingsToWorker::TaaScale { scale });
        }),
        log: Some(Box::new(|line: &str| tracing::info!("[tune] {line}"))),
        on_advice: None,
        on_struggling: None,
    });
    install_pointer(&canvas, render, stats)?;

    status.set("loading scene…".into());
    Ok(())
}

/// Pointer-drag orbits, wheel zooms. The camera lives here, clamps and all;
/// each main-thread frame in which it changed, its state goes to the render
/// worker stamped with that frame's time (see `crate::camera` for why it is
/// once per frame and not once per event).
fn install_pointer(
    canvas: &HtmlCanvasElement,
    render: Worker,
    stats: StatsPanel,
) -> Result<(), JsValue> {
    let camera = Rc::new(RefCell::new(OrbitCamera::default()));
    let dirty = Rc::new(Cell::new(false));
    let dragging = Rc::new(Cell::new(false));
    let last: Rc<Cell<(f32, f32)>> = Rc::new(Cell::new((0.0, 0.0)));

    let down = Closure::<dyn FnMut(web_sys::PointerEvent)>::new(
        clone!(dragging, last => move |e: web_sys::PointerEvent| {
            dragging.set(true);
            last.set((e.client_x() as f32, e.client_y() as f32));
        }),
    );
    canvas.add_event_listener_with_callback("pointerdown", down.as_ref().unchecked_ref())?;
    down.forget();

    let up = Closure::<dyn FnMut(web_sys::PointerEvent)>::new(
        clone!(dragging => move |_e: web_sys::PointerEvent| {
            dragging.set(false);
        }),
    );
    canvas.add_event_listener_with_callback("pointerup", up.as_ref().unchecked_ref())?;
    canvas.add_event_listener_with_callback("pointercancel", up.as_ref().unchecked_ref())?;
    up.forget();

    let mv = Closure::<dyn FnMut(web_sys::PointerEvent)>::new(
        clone!(dragging, last, camera, dirty => move |e: web_sys::PointerEvent| {
            if !dragging.get() {
                return;
            }
            let (lx, ly) = last.get();
            let (x, y) = (e.client_x() as f32, e.client_y() as f32);
            last.set((x, y));
            camera.borrow_mut().orbit(x - lx, y - ly);
            dirty.set(true);
        }),
    );
    canvas.add_event_listener_with_callback("pointermove", mv.as_ref().unchecked_ref())?;
    mv.forget();

    let wheel = Closure::<dyn FnMut(web_sys::WheelEvent)>::new(
        clone!(camera, dirty => move |e: web_sys::WheelEvent| {
            e.prevent_default();
            camera.borrow_mut().zoom(e.delta_y() as f32);
            dirty.set(true);
        }),
    );
    canvas.add_event_listener_with_callback("wheel", wheel.as_ref().unchecked_ref())?;
    wheel.forget();

    // The per-frame post. rAF timestamps are relative to this thread's time
    // origin; the render worker compares them with its own frame times, so
    // both are made absolute.
    let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    let performance = window.performance();
    let time_origin = performance.as_ref().map_or(0.0, |p| p.time_origin());
    type Cb = Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>>;
    let cb: Cb = Rc::new(RefCell::new(None));
    let again = cb.clone();
    *cb.borrow_mut() = Some(Closure::new(move |t: f64| {
        // This is the page's per-frame work (the Stats panel's page group).
        let t0 = performance.as_ref().map_or(0.0, |p| p.now());
        {
            if dirty.replace(false) {
                let cam = camera.borrow();
                let msg = CameraMsg::Pose {
                    t_ms: time_origin + t,
                    yaw: cam.yaw,
                    pitch: cam.pitch,
                    radius: cam.radius,
                };
                if let Ok(v) = serde_wasm_bindgen::to_value(&msg) {
                    let _ = render.post_message(&v);
                }
            }
        }
        let t1 = performance.as_ref().map_or(0.0, |p| p.now());
        stats.page_frame(t1 - t0, None, true);
        if let (Some(w), Some(f)) = (web_sys::window(), again.borrow().as_ref()) {
            let _ = w.request_animation_frame(f.as_ref().unchecked_ref());
        }
    }));
    if let Some(f) = cb.borrow().as_ref() {
        window.request_animation_frame(f.as_ref().unchecked_ref())?;
    }
    std::mem::forget(cb);
    Ok(())
}

/// The kit's messages from the panels to the render worker, by way of Advanced
/// graphics. The worker listens only once its scene is loaded (`SceneReady`);
/// until then they wait here (which Stats groups are open, the canvas size, a
/// Settings change), and the page's once-a-second samples are dropped.
#[derive(Default)]
struct WorkerLink {
    worker: RefCell<Option<Worker>>,
    waiting: RefCell<Vec<JsValue>>,
}

impl WorkerLink {
    fn post(&self, message: &JsValue) {
        if let Some(worker) = self.worker.borrow().as_ref() {
            let _ = worker.post_message(message);
        } else if !matches!(
            StatsToWorker::from_js(message),
            Some(Ok(StatsToWorker::StatsPage { .. }))
        ) {
            self.waiting.borrow_mut().push(message.clone());
        }
    }

    /// The render worker listens from now on: send what waited.
    fn listening(&self, worker: Worker) {
        for message in self.waiting.take() {
            let _ = worker.post_message(&message);
        }
        *self.worker.borrow_mut() = Some(worker);
    }
}

/// A stats report from the render worker feeds the resolution auto-tuner
/// (reports still showing a `status` have no figures yet). `may_raise` is
/// always true: this page has no rounds or menus to wait for (0.1.8's
/// behaviour; `tune_in(summary, None, None)` would wait for 3 s without input).
fn feed_tuner(settings: &SettingsPanel, stats: &StatsPanel, graphics: &GraphicsPanel) {
    if let Some(report) = stats.last_report().filter(|r| r.status.is_none()) {
        let gpu = Some(report.gpu.headline.as_str());
        graphics.stats(gpu, report.summary.fps);
        if graphics.is_measuring() {
            return; // another picture than the one to tune
        }
        let s = report.summary;
        settings.tune(
            TuneSummary {
                gpu_ms: s.gpu_ms,
                fps: s.fps,
                refresh_ms: s.refresh_ms,
            },
            true,
        );
    }
}

/// Append a line to the `#loading-log` panel (the pre-Ready progress feed).
pub fn loading_log(message: &str) {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let Some(log) = document.get_element_by_id("loading-log") else {
        // Loading screen already dismissed — dev-console only.
        tracing::info!("{message}");
        return;
    };
    if let Ok(div) = document.create_element("div") {
        div.set_text_content(Some(message));
        let _ = log.append_child(&div);
    }
    tracing::info!("loading: {message}");
}

/// Fade out + disable the loading overlay (first frames are on screen).
fn loading_done() {
    if let Some(el) = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.get_element_by_id("loading"))
    {
        let _ = el.class_list().add_1("done");
    }
}

/// Paint a fatal boot error onto the loading screen (no renderer will come up).
pub fn fatal(message: &str) {
    loading_log(message);
    if let Some(el) = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.get_element_by_id("loading-log"))
    {
        let _ = el.set_attribute("style", "color:#ff6a5e");
    }
}

fn set(obj: &js_sys::Object, key: &str, value: &JsValue) {
    let _ = js_sys::Reflect::set(obj, &JsValue::from_str(key), value);
}

/// A query-string parameter of the page, if present and non-empty.
fn query(window: &web_sys::Window, key: &str) -> Option<String> {
    let search = window.location().search().ok()?;
    let params = web_sys::UrlSearchParams::new_with_str(&search).ok()?;
    params.get(key).filter(|v| !v.is_empty())
}

/// The *media* base URL: `?media=` query param → compile-time `MEDIA_BASE`
/// (set by `task dev` to the side media server) → the page's own directory.
fn page_base(window: &web_sys::Window) -> String {
    if let Some(media) = query(window, "media") {
        return media.trim_end_matches('/').to_string();
    }
    if let Some(base) = option_env!("MEDIA_BASE") {
        return base.trim_end_matches('/').to_string();
    }
    app_base(window)
}

/// The *app* base URL: the directory this page is served from (where Trunk laid
/// down `workers/` + `vendor/`). Survives subpath deploys.
fn app_base(window: &web_sys::Window) -> String {
    let location = window.location();
    let origin = location.origin().unwrap_or_default();
    let path = location.pathname().unwrap_or_default();
    let dir = match path.rfind('/') {
        Some(idx) => &path[..idx],
        None => "",
    };
    format!("{origin}{dir}")
}

/// The bottom-right Fullscreen button, beside Settings. The kit
/// (`awsm_renderer_settings::fullscreen`) makes it (and F) toggle the
/// browser's real fullscreen of the whole page, keeps its `aria-pressed` in
/// step (index.html swaps the icon on it) and hides it where the page cannot
/// go fullscreen. The canvas follows the screen through the settings' canvas
/// observer.
fn fullscreen_button() -> Result<HtmlElement, JsValue> {
    let document = web_sys::window()
        .and_then(|window| window.document())
        .ok_or_else(|| JsValue::from_str("no document"))?;
    let button: HtmlElement = document
        .create_element("button")?
        .dyn_into()
        .map_err(JsValue::from)?;
    button.set_class_name("fullscreen-btn");
    button.set_attribute("type", "button")?;
    button.set_attribute("aria-label", "Fullscreen")?;
    button.set_attribute("title", "Fullscreen (F)")?;
    button.set_inner_html(FULLSCREEN_ICONS);
    fullscreen::install(Some(&button), FullscreenHooks::default());
    Ok(button)
}

/// Brackets out (enter) and in (leave); index.html shows one by `aria-pressed`.
const FULLSCREEN_ICONS: &str = concat!(
    r#"<svg class="fs-enter" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6"/></svg>"#,
    r#"<svg class="fs-leave" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3v6H3M21 9h-6V3M15 21v-6h6M3 15h6v6"/></svg>"#,
);
