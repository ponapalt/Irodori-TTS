"""Pure request-shaping helpers for the yuupro UI (gradio_app_yuupro.py).

``build_request_kwargs`` builds the exact keyword arguments forwarded to
``irodori_tts.inference_runtime.SamplingRequest``. Both tabs (voice clone / voice design) and the
"試聴" (preview) button go through it, so their request shapes cannot diverge.

Deliberately free of torch/gradio imports so it is unit-testable without the full inference stack.
"""

from __future__ import annotations

# 1 回の生成で出せる最長の音声（秒）。リリース版モデルの学習クリップ長と同じ。
MAX_GENERATION_SECONDS = 60.0

SPEAKER_CONFLICT_MESSAGE = (
    "声の説明文（Voice caption）は参照音声・スピーカー埋め込みと同時に使えません。"
    "どちらか一方を選んでください。"
)


def _clean(value: str | None) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def build_request_kwargs(
    *,
    text: str,
    voice_caption: str | None = None,
    style_caption: str | None = None,
    ref_wavs: list[str] | None = None,
    ref_embed: str | None = None,
    cfg_scale_text: float = 3.0,
    cfg_scale_speaker: float = 5.0,
    cfg_scale_voice: float = 3.0,
    cfg_scale_style: float = 5.0,
    cfg_scale_tag: float = 5.0,
    num_steps: int | None = None,
    seed: int | None = None,
    num_candidates: int = 1,
    seconds: float | None = None,
    duration_scale: float = 1.0,
    max_seconds: float | None = None,
    t_schedule_mode: str = "linear",
    sway_coeff: float = -1.0,
    speaker_kv_scale: float | None = None,
    lora_adapter: str | None = None,
) -> dict:
    """Build the SamplingRequest kwargs for one generation.

    The voice comes from at most one source: reference audio (``ref_wavs``), a speaker embedding
    (``ref_embed``) or a Voice caption. Combining them is rejected here with a Japanese message,
    before the runtime would reject it. Without any of them the voice is not constrained.

    ``max_seconds`` is raised to ``seconds`` when a manual length is longer, and both are bounded by
    ``MAX_GENERATION_SECONDS``.
    """
    voice = _clean(voice_caption)
    style = _clean(style_caption)
    refs = [str(r) for r in (ref_wavs or []) if r and str(r).strip()]
    embed = _clean(ref_embed)
    if refs and embed is not None:
        raise ValueError("参照音声とスピーカー埋め込みは同時に使用できません")
    if voice is not None and (refs or embed is not None):
        raise ValueError(SPEAKER_CONFLICT_MESSAGE)

    manual = float(seconds) if seconds and float(seconds) > 0 else None
    if manual is not None and manual > MAX_GENERATION_SECONDS:
        raise ValueError(
            f"指定長さは最大{MAX_GENERATION_SECONDS:.0f}秒です（1回の生成の上限）。"
            "長い文章は文ごとに分けて生成してください。"
        )
    limit = float(max_seconds) if max_seconds else MAX_GENERATION_SECONDS
    if manual is not None:
        limit = max(limit, manual)
    uses_speaker = bool(refs) or embed is not None

    return {
        "text": text,
        "voice_caption": voice,
        "style_caption": style,
        "ref_wavs": refs or None,
        "ref_embed": embed,
        "ref_normalize_db": -16.0,
        "ref_ensure_max": True,
        "num_candidates": int(num_candidates),
        "decode_mode": "sequential",
        "seconds": manual,
        "duration_scale": float(duration_scale),
        "max_seconds": min(limit, MAX_GENERATION_SECONDS),
        "num_steps": None if num_steps is None else int(num_steps),
        "seed": seed,
        "cfg_guidance_mode": "independent",
        "cfg_scale_text": float(cfg_scale_text),
        "cfg_scale_speaker": float(cfg_scale_speaker) if uses_speaker else 0.0,
        "cfg_scale_voice": float(cfg_scale_voice),
        "cfg_scale_style": float(cfg_scale_style),
        "cfg_scale_tag": float(cfg_scale_tag),
        "t_schedule_mode": str(t_schedule_mode),
        "sway_coeff": float(sway_coeff),
        "speaker_kv_scale": speaker_kv_scale if uses_speaker else None,
        "lora_adapter": _clean(lora_adapter),
        "trim_tail": True,
    }
