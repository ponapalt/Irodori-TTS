"""Pure request-shaping helpers for the yuupro UI (gradio_app_yuupro.py).

``build_request_kwargs`` builds the exact keyword arguments forwarded to
``irodori_tts.inference_runtime.SamplingRequest``. Both tabs (voice clone / voice design) and the
"試聴" (preview) button go through it, so their request shapes cannot diverge.

Deliberately free of torch/gradio imports so it is unit-testable without the full inference stack.
"""

from __future__ import annotations

# 1 回の生成で出せる最長の音声（秒）。リリース版モデルの学習クリップ長と同じ。
MAX_GENERATION_SECONDS = 60.0

GUIDANCE_MODES = ("independent", "alternating")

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
    continuation_wav: str | None = None,
    original_text: str | None = None,
    cfg_guidance_mode: str = "independent",
    cfg_min_t: float = 0.5,
    cfg_max_t: float = 1.0,
    cfg_min_t_voice: float = 0.7,
    cfg_min_t_style: float = 0.7,
    cfg_min_t_tag: float = 0.7,
    truncation_factor: float | None = None,
    rescale_k: float | None = None,
    rescale_sigma: float | None = None,
) -> dict:
    """Build the SamplingRequest kwargs for one generation.

    The voice comes from at most one source: reference audio (``ref_wavs``), a speaker embedding
    (``ref_embed``) or a Voice caption. Combining them is rejected here with a Japanese message,
    before the runtime would reject it. Without any of them the voice is not constrained.

    ``max_seconds`` is raised to ``seconds`` when a manual length is longer, and both are bounded by
    ``MAX_GENERATION_SECONDS``.

    A continuation is the preceding audio (``continuation_wav``) with its transcript
    (``original_text``); one without the other is rejected. The guidance fields after
    ``lora_adapter`` default to those of ``SamplingRequest`` (tests pin that), a blank
    ``truncation_factor`` / ``rescale_*`` leaves the feature off.
    """
    voice = _clean(voice_caption)
    style = _clean(style_caption)
    refs = [str(r) for r in (ref_wavs or []) if r and str(r).strip()]
    embed = _clean(ref_embed)
    if refs and embed is not None:
        raise ValueError("参照音声とスピーカー埋め込みは同時に使用できません")
    if voice is not None and (refs or embed is not None):
        raise ValueError(SPEAKER_CONFLICT_MESSAGE)

    cont_wav = _clean(continuation_wav)
    cont_text = _clean(original_text)
    if (cont_wav is None) != (cont_text is None):
        raise ValueError("続き生成には、前の音声とその音声の文章の両方が必要です。")
    mode = str(cfg_guidance_mode).strip().lower()
    if mode not in GUIDANCE_MODES:
        raise ValueError(f"条件反映方式は {' / '.join(GUIDANCE_MODES)} のどちらかです。")
    for name, value in (
        ("条件反映の開始", cfg_min_t),
        ("条件反映の終了", cfg_max_t),
        ("Voice反映の開始", cfg_min_t_voice),
        ("Style反映の開始", cfg_min_t_style),
        ("タグ反映の開始", cfg_min_t_tag),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name}は0〜1で指定してください。")
    for name, value in (
        ("ノイズの打ち切り係数", truncation_factor),
        ("再スケーリング係数", rescale_k),
        ("再スケーリングの強さ", rescale_sigma),
    ):
        if value is not None and float(value) <= 0:
            raise ValueError(f"{name}は0より大きい値にしてください（空欄=使わない）。")
    if (rescale_k is None) != (rescale_sigma is None):
        raise ValueError(
            "再スケーリング係数と再スケーリングの強さは、両方入力するか両方空欄にしてください。"
        )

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
        "continuation_wav": cont_wav,
        "original_text": cont_text,
        "cfg_guidance_mode": mode,
        "cfg_min_t": float(cfg_min_t),
        "cfg_max_t": float(cfg_max_t),
        "cfg_min_t_voice": float(cfg_min_t_voice),
        "cfg_min_t_style": float(cfg_min_t_style),
        "cfg_min_t_tag": float(cfg_min_t_tag),
        "truncation_factor": None if truncation_factor is None else float(truncation_factor),
        "rescale_k": None if rescale_k is None else float(rescale_k),
        "rescale_sigma": None if rescale_sigma is None else float(rescale_sigma),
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
