"""VesselGard defense demo: upload an X-ray angiography frame and see what Studies 1, 2 and 3
(and their ensemble) mark as stenosis, at the operating points chosen on valset.

On a laptop :  python app.py   (or the START_DEMO script)
On Kaggle: notebook 50 starts it and prints a public link.

Research prototype trained on ARCADE. Not a medical device; not for clinical use.
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")     # no usage reports: the demo works offline
import argparse  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)      # library deprecation notes only confuse the presenter
warnings.filterwarnings("ignore", category=UserWarning)
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import engine as eng  # noqa: E402

GRADIO_VERSION = "6.33.0"
VIEWS = ["Masks (what each model reports)", "Probability maps", "Agreement of the 3 studies"]
START = "Pick an example on the left, or drop your own frame (PNG or JPG). The results appear here."
HEADER = """# VesselGard · coronary stenosis finder (ARCADE X-ray angiography)
The same network (nnU-Net v2, ResEnc M) was trained three times. Only the input changes:
**Study 1** the raw frame · **Study 2** the enhanced frame · **Study 3** both. The **ensemble** averages the three.
**Orange** = what a model marks as stenosis · **blue outline** = the expert annotation (dataset frames only)."""

# ---------------------------------------------------------------- look and feel (display only)
# A dark "reading-room" workstation layout, modelled on open-source radiology viewers:
# OHIF Viewer (study panel left, black image viewport in the centre, tools/measurements right; its own palette:
# primary.light #5acce6, primary.active #348cfd, primary.dark #090c29, secondary.dark #041c4a, common.bright #e1e1e1,
# github.com/OHIF/Viewers platform/ui/tailwind.config.js) and Horos/OsiriX-style PACS viewers (corner text on black).
# Only system fonts are used, so the page stays identical offline.
SANS = ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "ui-sans-serif", "system-ui", "sans-serif"]
MONO = ["JetBrains Mono", "Cascadia Mono", "Consolas", "Menlo", "ui-monospace", "monospace"]
FORCE_DARK = "() => { document.body.classList.add('dark'); }"

TOPBAR = """
<div class="vg-topbar">
  <div class="vg-brand">
    <div class="vg-logo" aria-hidden="true">
      <svg viewBox="0 0 32 32" width="30" height="30"><circle cx="16" cy="16" r="14.5" fill="none" stroke="#5acce6"
        stroke-width="1.6"/><path d="M5 18c4 0 5-6 9-6s4 8 8 8 4-5 5-5" fill="none" stroke="#f47230" stroke-width="2.2"
        stroke-linecap="round"/></svg>
    </div>
    <div>
      <div class="vg-title">VesselGard <span>XA Viewer</span></div>
      <div class="vg-subtitle">AI coronary stenosis finder · X-ray angiography (ARCADE)</div>
    </div>
  </div>
  <div class="vg-chips">
    <span class="vg-chip">Modality <b>XA</b></span>
    <span class="vg-chip">Region <b>Coronary</b></span>
    <span class="vg-chip">Network <b>nnU-Net v2 · ResEnc M</b></span>
    <span class="vg-ruo">Research use only · not for diagnosis</span>
  </div>
</div>
<div class="vg-studybar">
  Same network trained three times, only the input changes:
  <b>Study 1</b> raw frame · <b>Study 2</b> enhanced frame · <b>Study 3</b> both · <b>Ensemble</b> = average of the three.
</div>
"""

VIEWPORT_BAR = """
<div class="vg-vpbar">
  <span class="vg-vpbar-title">Viewport</span>
  <span class="vg-legend"><i class="vg-sw vg-sw-ai"></i>AI finding (stenosis)</span>
  <span class="vg-legend"><i class="vg-sw vg-sw-gt"></i>Expert annotation (dataset frames)</span>
  <span class="vg-vpbar-hint">Click a tile to enlarge it</span>
</div>
"""

FOOTER = """
<div class="vg-footer">VesselGard · research prototype trained on the ARCADE dataset · not a medical device, not for
clinical use · operating points chosen on valset only, testset frames stay sealed until their final evaluation is
logged.</div>
"""


def panel_title(text, hint=""):
    return f'<div class="vg-ptitle"><span>{text}</span>' + (f"<em>{hint}</em>" if hint else "") + "</div>"


CSS = """
:root, .dark {
  --vg-bg: #05070f; --vg-panel: #090c29; --vg-panel-2: #041c4a; --vg-line: #1d2a5a;
  --vg-accent: #5acce6; --vg-active: #348cfd; --vg-text: #e1e1e1; --vg-muted: #a19fad;
  --vg-ai: #f47230; --vg-gt: #257de0; --vg-ruo: #e5484d;
}
body, gradio-app, .gradio-container { background: var(--vg-bg) !important; }
.gradio-container { max-width: 100% !important; padding: 0 14px 10px !important; color: var(--vg-text); }
footer { opacity: .45; }

/* top bar ------------------------------------------------------------- */
.vg-topbar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
  margin: 0 -14px; padding: 10px 18px; background: linear-gradient(180deg, #0b1a42 0%, var(--vg-panel) 100%);
  border-bottom: 1px solid var(--vg-line); }
.vg-brand { display: flex; align-items: center; gap: 12px; }
.vg-logo { display: flex; }
.vg-title { font-size: 19px; font-weight: 700; letter-spacing: .3px; color: #fff; line-height: 1.1; }
.vg-title span { color: var(--vg-accent); font-weight: 500; }
.vg-subtitle { font-size: 12px; color: var(--vg-muted); margin-top: 2px; }
.vg-chips { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.vg-chip { font-size: 11px; color: var(--vg-muted); border: 1px solid var(--vg-line); background: var(--vg-panel-2);
  border-radius: 4px; padding: 3px 8px; text-transform: uppercase; letter-spacing: .4px; }
.vg-chip b { color: var(--vg-text); font-weight: 600; margin-left: 3px; }
.vg-ruo { font-size: 11px; font-weight: 700; color: #fff; background: rgba(229,72,77,.18);
  border: 1px solid var(--vg-ruo); border-radius: 4px; padding: 3px 8px; text-transform: uppercase; letter-spacing: .4px; }
.vg-studybar { margin: 0 -14px 10px; padding: 6px 18px; font-size: 12.5px; color: var(--vg-muted);
  background: #070a1f; border-bottom: 1px solid var(--vg-line); }
.vg-studybar b { color: var(--vg-text); }

/* panels -------------------------------------------------------------- */
#vg-workspace { gap: 10px !important; align-items: stretch; }
.vg-panel { background: var(--vg-panel) !important; border: 1px solid var(--vg-line) !important;
  border-radius: 6px !important; padding: 0 10px 10px !important; }
.vg-viewcol { background: #000 !important; border: 1px solid var(--vg-line) !important; border-radius: 6px !important;
  padding: 0 8px 8px !important; }
.vg-ptitle { display: flex; justify-content: space-between; align-items: baseline; margin: 0 -10px 4px;
  padding: 8px 12px; border-bottom: 1px solid var(--vg-line); background: var(--vg-panel-2);
  border-radius: 6px 6px 0 0; }
.vg-ptitle span { font-size: 11.5px; font-weight: 700; color: var(--vg-accent); text-transform: uppercase;
  letter-spacing: 1px; }
.vg-ptitle em { font-style: normal; font-size: 11px; color: var(--vg-muted); }
.vg-ptitle.vg-sub { margin-top: 8px; border-radius: 0; border-top: 1px solid var(--vg-line); }
.vg-panel .block, .vg-panel .form { background: transparent !important; border-color: var(--vg-line) !important; }
.vg-panel [data-testid="block-info"], .vg-viewcol [data-testid="block-info"] {
  color: var(--vg-muted) !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: .6px; }

/* image drop zone looks like an empty viewport */
#vg-input { background: #000 !important; border: 1px dashed #2d3c78 !important; border-radius: 4px !important; }
#vg-input img { background: #000; }

/* examples = series thumbnails */
#vg-examples { margin-top: 6px; }
#vg-examples button, #vg-examples .gallery-item { background: #000 !important; border: 1px solid var(--vg-line) !important;
  border-radius: 3px !important; }
#vg-examples button:hover, #vg-examples .gallery-item:hover { border-color: var(--vg-accent) !important; }

/* viewport ------------------------------------------------------------ */
.vg-vpbar { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; margin: 0 -8px 6px; padding: 7px 12px;
  background: #050505; border-bottom: 1px solid #1a1a1a; border-radius: 6px 6px 0 0; font-size: 12px;
  color: var(--vg-muted); }
.vg-vpbar-title { font-size: 11.5px; font-weight: 700; color: var(--vg-accent); text-transform: uppercase;
  letter-spacing: 1px; }
.vg-vpbar-hint { margin-left: auto; font-size: 11px; opacity: .8; }
.vg-legend { display: inline-flex; align-items: center; gap: 6px; }
.vg-sw { display: inline-block; width: 13px; height: 13px; border-radius: 2px; }
.vg-sw-ai { background: rgba(244,114,48,.6); border: 1.5px solid #a6400e; }
.vg-sw-gt { background: transparent; border: 2px solid var(--vg-gt); }
#vg-status { font-family: VG_MONO; font-size: 12.5px; color: #cfd6e4; background: #050505;
  border: 1px solid #1a1a1a; border-left: 3px solid var(--vg-accent); border-radius: 3px; padding: 8px 12px !important; }
#vg-status strong { color: #fff; }
#vg-status code { color: var(--vg-accent); background: transparent; }
#vg-gallery, #vg-gallery > div, #vg-gallery .grid-wrap, #vg-gallery .grid-container { background: #000 !important;
  border: none !important; }
#vg-gallery button, #vg-gallery .thumbnail-item { background: #000 !important; border: 1px solid #262626 !important;
  border-radius: 2px !important; }
#vg-gallery button:hover, #vg-gallery .thumbnail-item:hover { border-color: var(--vg-active) !important; }
#vg-gallery .caption-label, #vg-gallery .caption { font-family: VG_MONO !important; font-size: 11.5px !important;
  color: #f2e7a6 !important; background: rgba(0,0,0,.72) !important; border-radius: 2px !important;
  text-shadow: 0 0 2px #000; }
#vg-table { margin-top: 2px; }
#vg-table table { font-family: VG_MONO; font-size: 12px; }
#vg-table th { background: var(--vg-panel-2) !important; color: var(--vg-accent) !important; text-transform: uppercase;
  font-size: 10.5px !important; letter-spacing: .5px; }
#vg-table td { background: #04060f !important; color: var(--vg-text) !important; }

/* controls ------------------------------------------------------------ */
#vg-run { font-weight: 700 !important; letter-spacing: .6px; text-transform: uppercase;
  background: linear-gradient(180deg, #348cfd 0%, #0944b3 100%) !important; border: 1px solid #5acce6 !important;
  color: #fff !important; box-shadow: 0 0 0 1px rgba(90,204,230,.15), 0 4px 14px rgba(52,140,253,.25); }
#vg-run:hover { filter: brightness(1.12); }
#vg-models label, #vg-view label { background: #060a24 !important; border: 1px solid var(--vg-line) !important;
  border-radius: 4px !important; }
#vg-models label.selected, #vg-view label.selected { border-color: var(--vg-accent) !important;
  background: rgba(90,204,230,.08) !important; }
.vg-about, .vg-adv { background: var(--vg-panel) !important; border: 1px solid var(--vg-line) !important; }
.vg-about table { font-size: 12.5px; }
.vg-footer { margin-top: 10px; padding: 8px 4px; font-size: 11px; color: #6f6c7c; text-align: center;
  border-top: 1px solid var(--vg-line); }
""".replace("VG_MONO", ", ".join(f'"{f}"' if " " in f else f for f in MONO))


def make_theme():
    import gradio as gr

    t = gr.themes.Base(primary_hue=gr.themes.colors.sky, secondary_hue=gr.themes.colors.blue,
                       neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_sm,
                       text_size=gr.themes.sizes.text_sm, font=SANS, font_mono=MONO)
    # same values in light and dark mode, so the page is dark even if the browser asks for light
    pal = dict(body_background_fill="#05070f", body_text_color="#e1e1e1", body_text_color_subdued="#a19fad",
               background_fill_primary="#090c29", background_fill_secondary="#041c4a",
               block_background_fill="#090c29", block_border_color="#1d2a5a", block_label_background_fill="#041c4a",
               block_label_text_color="#a19fad", block_title_text_color="#a19fad", border_color_primary="#1d2a5a",
               border_color_accent="#5acce6", color_accent="#5acce6", color_accent_soft="#0b1a42",
               input_background_fill="#060a24", input_border_color="#1d2a5a", input_border_color_focus="#5acce6",
               checkbox_background_color="#060a24", checkbox_background_color_selected="#348cfd",
               checkbox_border_color="#3a3f99", checkbox_border_color_selected="#5acce6",
               checkbox_label_background_fill="#060a24", checkbox_label_background_fill_selected="#0b1a42",
               checkbox_label_text_color="#e1e1e1", checkbox_label_text_color_selected="#ffffff",
               slider_color="#5acce6", button_primary_background_fill="#348cfd",
               button_primary_background_fill_hover="#5acce6", button_primary_text_color="#ffffff",
               button_secondary_background_fill="#041c4a", button_secondary_text_color="#e1e1e1",
               table_even_background_fill="#04060f", table_odd_background_fill="#070b1c",
               table_border_color="#1d2a5a", link_text_color="#5acce6", code_background_fill="#041c4a",
               accordion_text_color="#e1e1e1", panel_background_fill="#090c29", panel_border_color="#1d2a5a")
    for k, v in list(pal.items()):
        pal[k + "_dark"] = v
    try:
        return t.set(**pal)
    except TypeError:                           # a name this gradio version does not know: keep the base theme
        return t


def status_markdown(E, fr, out, keys):
    lines = [E.split_note(fr, unlocked=fr.get("split") == "testset" and bool(out["results"]))]
    if out["gt_inst"] is not None:
        n = len(out["gt_inst"])
        lines.append(f"The expert annotated **{n} lesion{'s' if n != 1 else ''}** on this frame.")
    if out["blocked"]:
        names = ", ".join(eng.NAME[k] for k in out["blocked"])
        if len(out["blocked"]) == len(keys):
            lines.append("**This frame is in the sealed testset.** The demo shows testset frames only after the final "
                         "evaluation is logged (notebook 40 for the studies, notebook 21 for the ensemble), so nothing "
                         "was computed. Use a valset example or a new frame.")
        else:
            lines.append(f"Not shown for this testset frame: {names} (their final testset evaluation is not logged yet).")
    lines += fr.get("notes", [])
    if fr.get("also"):
        lines.append("The same pixels are also in: " + ", ".join(fr["also"]) + ".")
    if out["computed"]:
        lines.append(f"Computed {', '.join(eng.NAME[s] for s in out['computed'])} in {out['seconds']:.1f} s on "
                     f"{E.device.type.upper()} (test-time mirroring {'on' if E.use_mirroring else 'off'}).")
    elif out["results"]:
        lines.append("Results from the cache (this frame was already computed).")
    if out["results"]:
        lines.append(E.operating_note(out))
    return "\n\n".join(lines)


def build_ui(E, examples=()):
    import gradio as gr

    choices = [eng.label(k) for k in E.available()]
    with warnings.catch_warnings():             # Gradio 6 moved theme/css to launch(); it still honours them here
        warnings.simplefilter("ignore")
        blocks = gr.Blocks(title="VesselGard XA Viewer", analytics_enabled=False, theme=make_theme(), css=CSS,
                           js=FORCE_DARK)
    with blocks as demo:
        gr.HTML(TOPBAR)
        with gr.Row(equal_height=False, elem_id="vg-workspace"):
            # ---- left: study browser (load a frame) ----
            with gr.Column(scale=3, min_width=270, elem_classes="vg-panel"):
                gr.HTML(panel_title("Study browser", "load a frame"))
                image = gr.Image(type="filepath", image_mode=None, format="png", sources=["upload", "clipboard"],
                                 label="Angiography frame (drop PNG / JPG)", height=270, elem_id="vg-input")
                if examples:
                    gr.HTML(panel_title("Series", "valset examples").replace("vg-ptitle", "vg-ptitle vg-sub"))
                    gr.Examples(examples=[[str(p)] for p in examples], inputs=[image], examples_per_page=8,
                                label="Valset examples (random sample, seed 42, not chosen by results)",
                                elem_id="vg-examples")
            # ---- centre: image viewport + measurements ----
            with gr.Column(scale=8, min_width=480, elem_classes="vg-viewcol"):
                gr.HTML(VIEWPORT_BAR)
                status = gr.Markdown(START, elem_id="vg-status")
                gallery = gr.Gallery(label="Results", columns=3, height="auto", object_fit="contain", format="png",
                                     preview=False, show_label=False, elem_id="vg-gallery")
                gr.HTML(panel_title("Measurements", "per model").replace("vg-ptitle", "vg-ptitle vg-sub"))
                table = gr.Dataframe(label="Per model", interactive=False, wrap=True, elem_id="vg-table")
            # ---- right: AI tools ----
            with gr.Column(scale=3, min_width=290, elem_classes="vg-panel"):
                gr.HTML(panel_title("AI analysis", "models and display"))
                models = gr.CheckboxGroup(choices, value=choices, label="Models", elem_id="vg-models")
                view = gr.Radio(VIEWS, value=VIEWS[0], label="Show", elem_id="vg-view")
                with gr.Row():
                    show_gt = gr.Checkbox(True, label="Expert outline")
                    zoom = gr.Checkbox(False, label="Zoom on the findings")
                run = gr.Button("Find stenoses", variant="primary", elem_id="vg-run")
                with gr.Accordion("Advanced: try another threshold", open=False, elem_classes="vg-adv"):
                    use_cal = gr.Checkbox(True, label="Use the thresholds chosen on valset (recommended)")
                    thr = gr.Slider(0.05, 0.95, value=0.5, step=0.01, label="Threshold (when the box above is off)")
                    min_area = gr.Slider(0, 200, value=0, step=5, label="Smallest lesion kept, in pixels")
        with gr.Accordion("About the models", open=False, elem_classes="vg-about"):
            gr.Markdown(E.about_markdown())
        gr.HTML(FOOTER)

        def analyse(path, chosen, view_name, gt_on, zoom_on, cal_on, t, a, progress=gr.Progress()):
            if not path:
                return START, [], None
            try:
                keys = [eng.key_from_label(c) for c in (chosen or [])]
                fr = E.frame_from_file(path)
                if not keys:
                    return "Tick at least one model.", E.panels(fr, {"gt": None, "results": {}}), None
                out = E.run(fr, keys, use_calibration=cal_on, threshold=t, min_area=a, progress=progress)
                tab = E.table(out) if out["results"] else None
                return status_markdown(E, fr, out, keys), E.panels(fr, out, view_name, gt_on, zoom_on), tab
            except Exception as e:                                    # show the problem on the page, keep running
                traceback.print_exc()
                return f"**Error:** {e}", [], None

        args = dict(fn=analyse, inputs=[image, models, view, show_gt, zoom, use_cal, thr, min_area],
                    outputs=[status, gallery, table], concurrency_limit=1, concurrency_id="predict")
        run.click(**args)
        image.change(**args)                    # a new frame (upload or example) runs at once
        for c in (models, view, show_gt, zoom, use_cal):
            c.change(**args)                    # display options re-use the cached probabilities
        for s in (thr, min_area):
            s.release(**args)
    return demo


def selfcheck(E, ref_npz=None, n_enh=4):
    """Prints PASS/WARN lines. Bundle: same results as on Kaggle? Same enhancement as the stored images?"""
    ok = True
    rows = E.example_rows(n_enh)
    if rows:
        enh = E.check_enhancement(rows)
        if len(enh):
            same = bool(enh.identical.all())
            ok &= same
            print(f"SELF-CHECK {'PASS' if same else 'WARN'} enhancement: {int(enh.identical.sum())}/{len(enh)} stored "
                  f"enhanced frames reproduced exactly" + ("" if same else
                  " (dataset frames use the stored images, so only NEW uploads can differ slightly)"))
    if ref_npz and Path(ref_npz).exists():
        ref = E.check_reference(ref_npz)
        if len(ref):
            good = bool((ref.mean_abs_diff <= 0.005).all() and (ref.mask_agreement_dice >= 0.95).all())
            ok &= good
            print(f"SELF-CHECK {'PASS' if good else 'WARN'} predictions vs Kaggle on {ref.frame.iloc[0]}: "
                  + "; ".join(f"Study {r.study}: mean diff {r.mean_abs_diff:.4f}, mask agreement {r.mask_agreement_dice:.3f}"
                              for r in ref.itertuples()))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="VesselGard defense demo (research prototype, not for clinical use)")
    ap.add_argument("--models", default=str(HERE / "models"),
                    help="folder that contains the Dataset501/502/503 model folders (an nnUNet_results folder)")
    ap.add_argument("--calibration", default=str(HERE / "config" / "calibration_stage1.json"), help="notebook 20 output")
    ap.add_argument("--ensemble-calibration", default=str(HERE / "config" / "stage2_ensemble_calibration.json"),
                    help="notebook 21 output (optional)")
    ap.add_argument("--data", default=str(HERE / "data"), help="arcade_vesselgard folder, or the bundle's data folder")
    ap.add_argument("--access-log", nargs="*", default=[str(HERE / "config" / "testset_access_log.jsonl")],
                    help="testset_access_log.jsonl files (testset frames unlock after the final evaluation)")
    ap.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    ap.add_argument("--checkpoint", default="auto", help="auto = checkpoint_final.pth, else checkpoint_latest.pth")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--no-mirroring", action="store_true", help="faster on CPU, but not how the thresholds were chosen")
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public *.gradio.live link (needs internet)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--selfcheck", action="store_true", help="run the self-check and exit")
    a = ap.parse_args(argv)

    print("Loading the models (about 1 minute on a laptop)...")
    E = eng.DemoEngine(a.models, calibration=a.calibration, ensemble_calibration=a.ensemble_calibration,
                       data_root=a.data if Path(a.data).exists() else None, access_logs=a.access_log,
                       trainer=a.trainer, checkpoint=a.checkpoint, device=a.device, use_mirroring=not a.no_mirroring)
    ok = selfcheck(E, HERE / "config" / "selfcheck_reference.npz")
    if a.selfcheck:
        sys.exit(0 if ok else 1)
    ex = [E.data_root / r["raw_path"] for r in E.example_rows(a.examples)] if E.data_root else []
    demo = build_ui(E, ex)
    demo.queue(default_concurrency_limit=1)
    print(f"\nOpen http://{a.host}:{a.port} in your browser if it does not open by itself. Stop: close this window.\n")
    demo.launch(server_name=a.host, server_port=a.port, share=a.share, inbrowser=not a.no_browser, show_error=True,
                allowed_paths=[str(E.data_root)] if E.data_root else None)


if __name__ == "__main__":
    main()
