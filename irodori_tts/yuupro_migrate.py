"""v2.x（v4.1 系エンジン）が保存した「前回入力」を v3.0（v5 専用）の形へ変換する。

v5 で入力欄の構成が変わった（caption が Voice caption / Style caption に分かれた、絵文字が
タグになった、1回の生成が最大60秒になった、など）ため、旧版が保存した yuupro_previous_input.json の
値をそのまま戻すと、存在しない欄・範囲外の値・廃止された絵文字が混ざる。ここで新しい欄へ
引き継げるものは引き継ぎ、引き継げないものは捨てる。

変換済みのデータには ``SCHEMA_KEY`` を入れる。もう一度通しても結果は変わらない。

標準ライブラリと legacy_emoji のみに依存する（torch/gradio 非依存）。
"""

from __future__ import annotations

import re
from typing import Any

from .legacy_emoji import convert_emoji_to_tags

SCHEMA_KEY = "_schema"
SCHEMA_VERSION = 3

# 旧版のトーンプリセット／カスタムが caption の先頭に付けていた定型句。
# v5 の Style caption は話し方だけを書くので取り除く（声の質は参照音声か Voice caption が担う）。
_LEGACY_CAPTION_PREFIX = re.compile(
    r"^参照音声の話者の声質(?:と声色)?を(?:ある程度)?保(?:ったまま|ちながら|ちつつ)、"
)

# 旧キー → 新キー。同じキーで値だけ引き継ぐものは COPIED_KEYS。
RENAMED_KEYS = {
    "b_cap": "b_style",
    "v_cap": "v_style",
    "b_cfg_c": "b_cfg_style",
    "v_cfg_c": "v_cfg_style",
}
COPIED_KEYS = (
    "dict_enabled",
    "b_text",
    "b_speed",
    "b_cfg_t",
    "b_cfg_s",
    "b_save",
    "b_candidates",
    "b_steps",
    "b_max_seconds",
    "b_seconds",
    "b_dur_scale",
    "b_seed",
    "b_t_schedule",
    "b_sway_coeff",
    "b_speaker_kv",
    "v_text",
    "v_speed",
    "v_cfg_t",
    "v_save",
    "v_candidates",
    "v_steps",
    "v_seed",
    "v_t_schedule",
    "v_sway_coeff",
)
# 旧版で「説明文の効き具合」の初期値だった値。触っていない設定とみなし、新しい初期値（5）に任せる。
_OLD_DEFAULT_CAPTION_CFG = 4.0
# 生成長の上限（秒）。v5 は1回の生成が最大60秒。
MAX_SECONDS = 60


def strip_legacy_caption_prefix(caption: str) -> str:
    return _LEGACY_CAPTION_PREFIX.sub("", caption or "", count=1)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def migrate_previous_input(saved: Any) -> tuple[dict, list[str]]:
    """旧形式の前回入力を新形式に変換し、(変換後のデータ, 変換内容のメモ) を返す。

    ``saved`` が既に新形式ならそのまま返す（メモは空）。dict でなければ空の新形式を返す。
    """
    if not isinstance(saved, dict):
        return {SCHEMA_KEY: SCHEMA_VERSION}, []
    if saved.get(SCHEMA_KEY) == SCHEMA_VERSION:
        return dict(saved), []

    notes: list[str] = []
    result: dict[str, Any] = {SCHEMA_KEY: SCHEMA_VERSION}

    for key in COPIED_KEYS:
        if key in saved:
            result[key] = saved[key]
    for old, new in RENAMED_KEYS.items():
        if old in saved:
            result[new] = saved[old]

    # 説明文: 旧版の定型句を取り除く。
    for key in ("b_style", "v_style"):
        if isinstance(result.get(key), str):
            result[key] = strip_legacy_caption_prefix(result[key])

    # 説明文の効き具合: 旧初期値のままなら新しい初期値に任せる。
    for key in ("b_cfg_style", "v_cfg_style"):
        value = _as_float(result.get(key))
        if value is None or value == _OLD_DEFAULT_CAPTION_CFG:
            result.pop(key, None)

    # 絵文字 → タグ。
    for key in ("b_text", "v_text"):
        if isinstance(result.get(key), str):
            conversion = convert_emoji_to_tags(result[key])
            if conversion.changed:
                result[key] = conversion.text
                notes.append(f"{key}: {conversion.describe()}")

    # MeanFlow モデルで使っていたステップ数（4）は、v5-Small（標準40）では少なすぎるので引き継がない。
    model = saved.get("m_model")
    if isinstance(model, str) and "MF" in model:
        for key in ("b_steps", "v_steps"):
            if result.pop(key, None) is not None:
                notes.append(f"{key}: MeanFlow 用のステップ数は引き継ぎませんでした")

    # 生成長は最大60秒。
    for key in ("b_max_seconds", "b_seconds"):
        value = _as_float(result.get(key))
        if value is not None and value > MAX_SECONDS:
            result[key] = MAX_SECONDS
            notes.append(f"{key}: {value:g}秒 → {MAX_SECONDS}秒（v5 の上限）")

    return result, notes
