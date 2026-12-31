"""Minimalist local Gradio 6 web UI for FriendLLMV42."""

from __future__ import annotations

import argparse
import html
import inspect
import threading
from typing import List, Optional, Tuple

import gradio as gr

from model_runtime import (
    DEFAULT_CHECKPOINT_PATH,
    FriendChatSession,
    GenerationResult,
    load_checkpoint_bundle,
)

CUSTOM_CSS = """
:root {
    --bg: #f6f7f8;
    --surface: #ffffff;
    --border: #d4d8de;
    --text: #16181d;
    --muted: #5a616d;
    --accent: #1f2937;
    --pos: #1f6f43;
    --neg: #9b2c2c;
    --bar-bg: #e5e8ed;
    --bar-fill: #334155;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
    :root {
        --bg: #0f1115;
        --surface: #161920;
        --border: #2a2f3a;
        --text: #e6e8ec;
        --muted: #939aa6;
        --accent: #cbd5e1;
        --pos: #4ade80;
        --neg: #f87171;
        --bar-bg: #232833;
        --bar-fill: #94a3b8;
    }
}
.gradio-container {
    background: var(--bg) !important;
    color: var(--text) !important;
}
.app-header {
    padding: 12px 16px;
    border-radius: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
    margin-bottom: 8px;
}
.app-header h1 {
    margin: 0 0 2px 0;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--text);
}
.app-header p {
    margin: 0;
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--muted);
}
.emo-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px;
    color: var(--text);
}
.emo-section-title {
    font-family: var(--mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin: 0 0 8px 0;
    font-weight: 600;
}
.telemetry-row {
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--text);
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    padding-bottom: 8px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--border);
}
.aff-row {
    margin-bottom: 6px;
}
.aff-label {
    display: flex;
    justify-content: space-between;
    font-family: var(--mono);
    font-size: 0.76rem;
    margin-bottom: 2px;
    color: var(--text);
}
.aff-track {
    position: relative;
    height: 6px;
    border-radius: 2px;
    background: var(--bar-bg);
    overflow: hidden;
}
.aff-fill {
    height: 100%;
    background: var(--bar-fill);
}
.aff-center-line {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: var(--muted);
    opacity: 0.7;
}
.emo-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px 10px;
}
.emo-mini {
    font-family: var(--mono);
    font-size: 0.71rem;
    color: var(--muted);
}
.emo-mini-head {
    display: flex;
    justify-content: space-between;
}
.emo-mini-track {
    height: 4px;
    border-radius: 1px;
    background: var(--bar-bg);
    overflow: hidden;
    margin-top: 2px;
}
.emo-mini-fill {
    height: 100%;
    background: var(--bar-fill);
}
.cand-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 8px 10px;
    margin-bottom: 6px;
    font-size: 0.82rem;
    color: var(--text);
}
.cand-card.winner {
    border-color: var(--pos);
    border-width: 1.5px;
}
.cand-meta {
    font-family: var(--mono);
    font-size: 0.71rem;
    color: var(--muted);
    margin-top: 3px;
}
"""


def _valence_bar_html(val: float) -> str:
    clamped = max(-1.0, min(1.0, val))
    pct = abs(clamped) * 50.0
    if clamped >= 0:
        left = 50.0
        color = "var(--pos)"
    else:
        left = 50.0 - pct
        color = "var(--neg)"
    return (
        '<div class="aff-row">'
        f'<div class="aff-label"><span>valence</span><span>{val:+.3f}</span></div>'
        '<div class="aff-track">'
        '<div class="aff-center-line"></div>'
        f'<div class="aff-fill" style="position:absolute;left:{left:.1f}%;width:{pct:.1f}%;background:{color};"></div>'
        '</div></div>'
    )


def _unit_bar_html(name: str, val: float) -> str:
    pct = max(0.0, min(100.0, val * 100.0))
    return (
        '<div class="aff-row">'
        f'<div class="aff-label"><span>{html.escape(name)}</span><span>{val:.3f}</span></div>'
        '<div class="aff-track">'
        f'<div class="aff-fill" style="width:{pct:.1f}%;"></div>'
        '</div></div>'
    )


def render_emotion_sidebar(
    affect_names: List[str],
    emo_27_names: List[str],
    res: Optional[GenerationResult] = None,
    user_name: Optional[str] = None,
) -> str:
    if res is None:
        return (
            '<div class="emo-panel">'
            '<div class="emo-section-title">Layer-4 Emotion &amp; Affect Telemetry</div>'
            '<p style="font-family:var(--mono);font-size:0.76rem;color:var(--muted);margin:0;">'
            'Awaiting input. Probe uses neutral [bond:4] context at the [friend] token (index -2).'
            '</p></div>'
        )

    parts = ['<div class="emo-panel">']
    parts.append('<div class="emo-section-title">Telemetry</div>')
    parts.append('<div class="telemetry-row">')
    parts.append(f'<span>{html.escape(res.device)}</span>')
    parts.append(f'<span>{res.elapsed_sec:.2f}s</span>')
    parts.append(f'<span>{res.tokens_per_sec:.1f} tok/s</span>')
    parts.append(f'<span>N={res.num_candidates}</span>')
    parts.append(f'<span>prompt={res.prompt_len}</span>')
    parts.append(f'<span>film={"on" if res.film_enabled else "off"}</span>')
    parts.append(f'<span>src={html.escape(res.source)}</span>')
    parts.append(f'<span>name={html.escape(user_name or "-")}</span>')
    parts.append("</div>")

    parts.append('<div class="emo-section-title">Affect (7-dim)</div>')
    for name in affect_names:
        val = res.affect.get(name, 0.0)
        if name == "valence":
            parts.append(_valence_bar_html(val))
        else:
            parts.append(_unit_bar_html(name, val))

    sorted_27 = sorted(
        [(n, res.emotions_27.get(n, 0.0)) for n in emo_27_names],
        key=lambda kv: kv[1],
        reverse=True,
    )
    parts.append('<div class="emo-section-title" style="margin-top:10px;">Emotions (27-dim)</div>')
    parts.append('<div class="emo-grid">')
    for name, val in sorted_27:
        pct = max(0.0, min(100.0, val * 100.0))
        parts.append(
            '<div class="emo-mini">'
            f'<div class="emo-mini-head"><span>{html.escape(name)}</span><span>{val:.2f}</span></div>'
            f'<div class="emo-mini-track"><div class="emo-mini-fill" style="width:{pct:.1f}%;"></div></div>'
            '</div>'
        )
    parts.append("</div></div>")
    return "".join(parts)


def render_candidates_html(res: Optional[GenerationResult]) -> str:
    if res is None:
        return (
            '<div class="emo-panel" style="font-family:var(--mono);font-size:0.76rem;color:var(--muted);">'
            'No candidates yet.'
            '</div>'
        )
    parts = ['<div class="emo-panel">']
    for i, c in enumerate(res.candidates):
        is_best = c is res.best_candidate
        cls = "cand-card winner" if is_best else "cand-card"
        badge = "BEST" if is_best else f"C{i + 1}"
        pen_str = (
            ", ".join(f"{k}:{v:+.2f}" for k, v in c.penalties.items())
            if c.penalties
            else "none"
        )
        parts.append(
            f'<div class="{cls}">'
            f'<div><code>[{badge}]</code> {html.escape(c.text or "(empty)")}</div>'
            f'<div class="cand-meta">'
            f'score={c.total_score:+.3f} lp={c.mean_logprob:+.3f} '
            f't={c.temperature:.2f} stop={html.escape(c.stop_reason)} '
            f'adj=({html.escape(pen_str)})'
            f'</div></div>'
        )
    parts.append("</div>")
    return "".join(parts)


def build_app(
    checkpoint_path: str = str(DEFAULT_CHECKPOINT_PATH),
    device: Optional[str] = None,
) -> Tuple[gr.Blocks, dict]:
    model, tokenizer, meta = load_checkpoint_bundle(checkpoint_path, device=device)
    session = FriendChatSession(model=model, tokenizer=tokenizer, meta=meta)
    lock = threading.Lock()
    default_n = session.default_best_of_n
    device_label = f"{session.device.type} ({'fp16' if str(session.dtype).endswith('16') else 'fp32'})"
    param_m = meta["param_count"] / 1e6

    def respond(
        user_message: str,
        chat_history: List[dict],
        gender: str,
        bond: int,
        gap: str,
        best_of_n: int,
        temperature: float,
        film_enabled: bool,
    ):
        msg = (user_message or "").strip()
        if not msg:
            return (
                "",
                chat_history or [],
                render_emotion_sidebar(
                    session.affect_7_names,
                    session.jsonl_27,
                    None,
                    user_name=session.memory.user_name,
                ),
                render_candidates_html(None),
            )
        with lock:
            res = session.reply(
                msg,
                gender=gender,
                bond=int(bond),
                gap=gap,
                best_of_n=int(best_of_n),
                temperature=float(temperature),
                film_enabled=bool(film_enabled),
            )
            name_now = session.memory.user_name
        updated_history = list(chat_history or [])
        updated_history.append({"role": "user", "content": msg})
        updated_history.append({"role": "assistant", "content": res.reply})
        return (
            "",
            updated_history,
            render_emotion_sidebar(session.affect_7_names, session.jsonl_27, res, user_name=name_now),
            render_candidates_html(res),
        )

    def clear_chat():
        with lock:
            session.reset()
        return (
            "",
            [],
            render_emotion_sidebar(session.affect_7_names, session.jsonl_27, None, user_name=None),
            render_candidates_html(None),
        )

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": "FriendLLMV42 Local Console"}
    launch_style_kwargs = {}
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    else:
        launch_style_kwargs["css"] = CUSTOM_CSS
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Monochrome()
    else:
        launch_style_kwargs["theme"] = gr.themes.Monochrome()

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f"""
            <div class="app-header">
              <h1>FriendLLMV42</h1>
              <p>params={param_m:.2f}M | vocab={meta['cfg']['vocab_size']} | layers={meta['cfg']['n_layers']} | d={meta['cfg']['d_model']} | device={html.escape(device_label)}</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=7):
                chatbot = gr.Chatbot(label="Transcript", height=420)
                with gr.Row():
                    msg_box = gr.Textbox(
                        label="Message",
                        placeholder="Enter English or Hinglish message...",
                        scale=5,
                        show_label=False,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Reset", variant="secondary", scale=1)

                with gr.Row():
                    gender_radio = gr.Radio(
                        choices=["female", "male", "any"],
                        value="male",
                        label="Gender",
                        scale=2,
                    )
                    bond_slider = gr.Slider(
                        minimum=1, maximum=5, value=4, step=1, label="Bond", scale=2
                    )
                    gap_dropdown = gr.Dropdown(
                        choices=["now", "mins", "hrs", "days"],
                        value="now",
                        label="Gap",
                        scale=1,
                    )

                with gr.Row():
                    bon_slider = gr.Slider(
                        minimum=1, maximum=8, value=min(8, default_n), step=1, label="Best-of-N", scale=2
                    )
                    temp_slider = gr.Slider(
                        minimum=0.2, maximum=1.2, value=0.62, step=0.02, label="Center Temp", scale=2
                    )
                    film_toggle = gr.Checkbox(
                        value=True, label="Layer-4 FiLM", scale=1
                    )

                with gr.Accordion("Candidate Scores", open=False):
                    candidates_html = gr.HTML(value=render_candidates_html(None))

            with gr.Column(scale=4):
                emotion_html = gr.HTML(
                    value=render_emotion_sidebar(session.affect_7_names, session.jsonl_27, None)
                )

        gr.Examples(
            examples=[
                ["tu abhi kya kar raha hai?"],
                ["yaar aaj ka din bahut bakwaas gaya, bilkul mood off hai"],
                ["mera naam anshul h"],
                ["mera naam kya hai?"],
                ["OMG I finally got the job!! Best day ever!"],
                ["ok bye"],
            ],
            inputs=[msg_box],
            label="Test Inputs",
        )

        inputs = [
            msg_box,
            chatbot,
            gender_radio,
            bond_slider,
            gap_dropdown,
            bon_slider,
            temp_slider,
            film_toggle,
        ]
        outputs = [msg_box, chatbot, emotion_html, candidates_html]
        send_btn.click(respond, inputs=inputs, outputs=outputs)
        msg_box.submit(respond, inputs=inputs, outputs=outputs)
        clear_btn.click(clear_chat, inputs=[], outputs=outputs)

    return demo, launch_style_kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch FriendLLMV42 local Gradio UI.")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo, launch_style_kwargs = build_app(checkpoint_path=args.checkpoint, device=args.device)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=False,
        **launch_style_kwargs,
    )


if __name__ == "__main__":
    main()
