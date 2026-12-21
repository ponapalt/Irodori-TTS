#!/usr/bin/env python3
# ruff: noqa: E402, I001
"""
Irodori-TTS ゆうぷろカスタム V3.0.0 - ローカル版（Irodori-TTS v5-Small 専用）
Based on: IrodoriTTS_YuuproCustom_V2.0.0.ipynb
Original: ゆうぷろ (https://www.youtube.com/@yuupro) with Antigravity
Adapted for local use (no Google Drive)
"""

import argparse
import functools
import gc
import json
import os
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import traceback
from collections import OrderedDict
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
os.chdir(str(REPO_DIR))

import gradio as gr
import torch
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from gradio_app import SCOPED_TAGS, TAG_HELPER_CSS, load_tag_suggestions, tag_autocomplete_head
from irodori_tts.inference_runtime import (
    RuntimeKey, SamplingRequest,
    clear_cached_runtime, default_runtime_device, download_hf_checkpoint,
    get_cached_runtime, list_available_runtime_precisions, save_wav,
)
from irodori_tts.legacy_emoji import convert_emoji_to_tags
from irodori_tts.tone_custom import EMOTION_CHOICES, build_custom_caption
from irodori_tts.tone_library import ToneLibraryStore, search_presets
from irodori_tts.tone_presets import CATEGORIES, category_label
from irodori_tts.tone_presets import get_preset as get_tone_preset
from irodori_tts.tone_request import MAX_GENERATION_SECONDS, build_request_kwargs
from irodori_tts import yuupro_options as opts
from irodori_tts import yuupro_text

# --- ローカル設定 ---
# OUTPUT_DIR は既定の保存先。保存先やファイル名は「オプション設定」タブで変更できる（yuupro_options）。
OUTPUT_DIR = str(opts.DEFAULT_EXPORT_DIR)
REF_DIR = str(REPO_DIR / "ref_audio_presets")
DICT_FILE = str(REPO_DIR / "dictionary.txt")
TONE_LIBRARY_FILE = str(REPO_DIR / "tone_library.json")
TONE_LIBRARY = ToneLibraryStore(TONE_LIBRARY_FILE)

for _d in [OUTPUT_DIR, REF_DIR, str(opts.TEMP_DIR)]:
    Path(_d).mkdir(parents=True, exist_ok=True)

APP_TITLE = "Irodori-TTS ゆうぷろカスタム V3.0.0"
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"

# --- モデル ---
# このアプリは Irodori-TTS v5-Small 専用。v5 は実行エンジンが v4 以前と互換ではないため、
# 旧世代のチェックポイントは読み込めない。クローン（参照音声）とボイスデザイン（Voice caption）は
# 1モデルに統合されているので、タブを切り替えてもモデルの載せ替えは発生しない。
MODEL_REPO = "Aratako/Irodori-TTS-v5-Small"
MODEL_NAME = "Irodori-TTS v5-Small"
MODEL_PRECISION = "fp32"
MODEL_NOTE = (
    "**Irodori-TTS v5-Small（fp32・ダウンロード約4.7GB）** — 声は「参照音声（クローン）」か"
    "「声の説明文 Voice caption（ボイスデザイン）」のどちらか一方で決めます（同時には使えません）。"
    "話し方は「スタイル説明文 Style caption」と、テキスト中の**タグ**（`[calm, measured narration]` や"
    " `<soft>…</soft>`）で指定します。"
    "<br>※タグを1つも書かないテキストは棒読み気味になりやすいので、先頭に感情・話し方のタグを入れるのがおすすめです。"
)

# 一度に生成する候補数の上限。候補はバッチで同時生成されるため VRAM 使用量が候補数に比例して増える。
MAX_CANDIDATES = 8

# 現在ランタイムに載っているか。切替検知ではなく「解放ボタンの案内」にだけ使う。
_model_loaded = False

# 各タブのスライダーのラベル（標準値は SamplingRequest の既定値）
CFG_TEXT_LABEL = "テキストの効き具合 標準=3"
CFG_SPEAKER_LABEL = "参照音声（声）の効き具合 標準=5"
CFG_VOICE_LABEL = "声の説明文の効き具合 標準=3"
CFG_STYLE_LABEL = "スタイル説明文の効き具合 標準=5"
CFG_TAG_LABEL = "タグの効き具合 標準=5"
SPEAKER_KV_LABEL = "🧲 話者の似せ具合の強調（speaker_kv_scale）1.0=無効"
RF_STEPS = 40


# ffmpeg の確認
_FFMPEG_AVAILABLE = sp.run(
    ["ffmpeg", "-version"], capture_output=True
).returncode == 0
if not _FFMPEG_AVAILABLE:
    print("[warning] ffmpeg が見つかりません。話速コントロールは無効になります。")
    print("          https://ffmpeg.org/download.html からインストールしてPATHに追加してください。")


# --- タグパレット ---
# v5 では絵文字の代わりに、テキスト中のタグで話し方・効果音を指定する。
# 範囲タグ <name>…</name> は選択範囲を囲み、自由形式タグ [...] はカーソル位置へ挿入する。
# 語句は docs/tags.csv の頻出表記（tier 1〜2）から選んでいる。
SCOPED_TAG_LABELS = {
    "soft": "やさしく小声",
    "whisper": "ささやき",
    "slow": "ゆっくり",
    "fast": "早口",
    "forceful": "力強く",
    "emphasis": "強調",
    "stress": "強いアクセント",
}
TAG_GROUPS = [
    ("感情・話し方", [
        ("楽しげ", "cheerful"), ("喜び", "joyful"), ("優しい", "gentle"), ("からかう", "teasing"),
        ("怒り", "angry"), ("驚き", "surprised"), ("心配", "worried"), ("照れ", "shy"),
        ("慌てる", "flustered"), ("ためらい", "hesitant"), ("震え声", "trembling"), ("泣き声", "crying"),
        ("眠そう", "sleepy"), ("得意げ", "smug"), ("懇願", "pleading"), ("安堵", "relieved"),
        ("真剣", "serious"), ("囁き", "whispering"), ("朗読", "calm narrative tone"),
    ]),
    ("息・効果音", [
        ("吐息", "soft exhale"), ("息を吸う", "soft inhalation"), ("ため息", "breathy sigh"),
        ("息をのむ", "sharp gasp"), ("息切れ", "panting"), ("笑い", "soft breathy giggle"),
        ("含み笑い", "breathy chuckle"), ("咳", "coughing"), ("あくび", "yawning"),
        ("舌打ち", "irritated tongue click"), ("リップ音", "lip smack"), ("唾を飲む", "audible swallow"),
    ]),
    ("間", [("間", "pause"), ("短い間", "brief pause"), ("長い間", "long pause")]),
]


def _insert_js(open_tag, close_tag, elem_id):
    """テキスト欄の選択範囲を open/close で囲む（選択が無ければカーソル位置へ空の組を挿入する）。"""
    return f"""
    (value) => {{
        const [open, close] = {json.dumps([open_tag, close_tag])};
        const box = document.querySelector("#{elem_id} textarea");
        const text = box ? box.value : (value ?? "");
        const start = box ? box.selectionStart : text.length;
        const end = box ? box.selectionEnd : text.length;
        const selected = text.slice(start, end);
        const caret = start + open.length + selected.length + (selected ? close.length : 0);
        if (box) setTimeout(() => {{ box.focus(); box.setSelectionRange(caret, caret); }}, 50);
        return text.slice(0, start) + open + selected + close + text.slice(end);
    }}
    """


# --- 声の説明文（Voice caption）プリセット（ボイスデザインタブ用） ---
# Voice caption は「誰が話すか」（性別・年齢の印象、高さ、響き、質感）だけを書く。
# 感情や話速は Style caption（声のトーン・感情プリセット）の担当。
VOICE_CAPTION_PRESETS = OrderedDict([
    ("（プリセットを選択）", ""),
    ("─── 👩 女性 ───", None),
    ("🌸 明るく澄んだ若い女性", "明るく澄んだ響きを持つ、高めの若い女性の声。濁りのない、なめらかでクリアな質感。"),
    ("🎀 落ち着いた大人の女性", "落ち着いた低めの大人の女性の声。温かみのある響きで、なめらかな質感。"),
    ("🎙️ 透明感のあるナレーター女性", "透明感のある中音域の大人の女性の声。明瞭で安定した響きを持ち、なめらかで息の少ない質感。"),
    ("🍃 息づかいのあるささやき声の女性", "中高音の若い女性の声。柔らかくエアリーな響きで、息の混じった軽い質感。"),
    ("👧 幼さの残る少女", "高い音域の、幼さの残る少女の声。軽やかで明るい響きと、やわらかい質感。"),
    ("─── 👨 男性 ───", None),
    ("🧑 爽やかな青年", "中低音域の若い男性の声。温かく芯のある響きで、なめらかでクリアな質感。"),
    ("🎙️ 低音の大人の男性", "低めの音域を持つ成人男性の声。響きは重厚で温かみがあり、かすかな掠れが混じっている。"),
    ("👴 渋い中年男性", "低く深みのある中年男性の声。胸に響く重厚な響きと、少し枯れたざらつきのある質感。"),
    ("👦 元気な少年", "中高音域の少年の声。明るく張りのある響きで、すっきりとした質感。"),
    ("🪑 穏やかな年配の声", "年配の穏やかな声。やや低めで、柔らかくかすれた温かい響き。"),
])

# --- 声のトーン・感情プリセット（ボイスデザインタブ用） ---
# プリセット本体（ID/表示名/カテゴリ/caption/説明文/推奨話速 等）は
# irodori_tts/tone_presets.py に一元管理されている。ここでは表示用の
# ヘルパーのみを定義する。
_CATEGORY_LABEL_TO_ID = {label: cat_id for cat_id, label in CATEGORIES.items()}
_ALL_CATEGORIES_LABEL = "すべて"

# ==========================================
# ユーティリティ関数
# ==========================================

def _resolve_precision():
    """既定の精度が現在のデバイスで使えなければ fp32 にする。"""
    if MODEL_PRECISION in list_available_runtime_precisions(default_runtime_device()):
        return MODEL_PRECISION
    return "fp32"


def _make_key(ckpt, precision):
    d = default_runtime_device()
    return RuntimeKey(
        checkpoint=ckpt, model_device=d, codec_repo=CODEC_REPO,
        model_precision=precision, codec_device=d, codec_precision="fp32",
    )


# 生成ボタン押下後の待ち時間の内訳。出力欄のステータスに「n/3 工程」と説明文で表示する。
# Gradio の StatusTracker は割合（index/length か progress）が無いと説明文を描画しないため、
# 工程番号を渡している。
_STAGE_DOWNLOAD, _STAGE_LOAD, _STAGE_GENERATE = range(3)
_STAGE_COUNT = 3


def _report_stage(progress, stage, desc):
    progress((stage, _STAGE_COUNT), desc=desc, unit=" 工程")


def _is_hf_file_cached(repo_id, filename):
    """HF キャッシュにファイルがあるか（通信なし）。待機理由の表示の出し分けにだけ使う。

    repo_id は "owner/repo/subfolder" 形式も受け付け、サブフォルダ内の filename を調べる。
    """
    parts = repo_id.split("/")
    if len(parts) > 2:
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:] + [filename])
    try:
        return isinstance(try_to_load_from_cache(repo_id=repo_id, filename=filename), str)
    except Exception:
        return False


def _ensure_model(progress):
    """v5-Small のチェックポイントを取得してランタイムを用意する。

    download_hf_checkpoint は model.safetensors に加えて同梱の tokenizer/ も取得する。
    初回のダウンロード（codec はランタイム構築時に取得される）や読み込みは数十秒〜十数分
    かかるため、その間に何を待っているのかをトーストと出力欄のステータスで知らせる。
    """
    global _model_loaded
    codec_cached = _is_hf_file_cached(CODEC_REPO, "weights.pth")

    if not _is_hf_file_cached(MODEL_REPO, "model.safetensors"):
        gr.Info(
            f"初回のみ「{MODEL_NAME}」のダウンロードが必要です。"
            "回線速度によっては数分〜十数分かかります（進捗はコンソールに表示されます）。",
            duration=30,
        )
        _report_stage(progress, _STAGE_DOWNLOAD, "⏬ モデルをダウンロード中…（初回のみ）")
        print(f"[model] {MODEL_REPO} ダウンロード中...", flush=True)
    ckpt = download_hf_checkpoint(MODEL_REPO)

    if not _model_loaded:
        desc = "📦 モデルを読み込み中…"
        if not codec_cached:
            desc += "（初回は音声コーデックのダウンロードを含む）"
        _report_stage(progress, _STAGE_LOAD, desc)
    precision = _resolve_precision()
    runtime, reloaded = get_cached_runtime(_make_key(ckpt, precision))
    _model_loaded = True
    if reloaded:
        print(f"[model] {MODEL_REPO} ({precision}) ロード完了", flush=True)
    return runtime


def apply_speed(path, rate):
    """話速を変更したファイルのパスと、変換に成功したか（変換不要なら True）を返す。"""
    if abs(rate - 1.0) < 0.01 or not _FFMPEG_AVAILABLE:
        return path, True
    out = path.replace(".wav", "_speed.wav")
    proc = sp.run(
        ["ffmpeg", "-y", "-i", path, "-filter:a", f"atempo={rate}", out],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0 or not os.path.exists(out):
        print(f"[warning] 話速の変更に失敗しました: {proc.stderr.strip()[-500:]}", flush=True)
        return path, False
    return out, True


def _with_tail_silence(audio, sample_rate, silence, speed):
    """音声の末尾に無音を足す。話速変更（atempo）の後にちょうど silence 秒になるよう、変更前は speed 倍の長さにする。"""
    if silence <= 0:
        return audio
    applied = speed if _FFMPEG_AVAILABLE and abs(speed - 1.0) >= 0.01 else 1.0
    return torch.nn.functional.pad(audio, (0, round(silence * applied * sample_rate)))


def _save_candidates(result, prefix, do_save, speed, text, silence=0.0):
    """全候補を内部領域（temp_outputs）に作って話速を適用し、(表示用パスのリスト, 保存結果の文言リスト) を返す。

    do_save が真なら「オプション設定」の保存先・ファイル名で書き出す（yuupro_options.publish_candidates）。
    表示用パスは保存名と同じ名前の内部コピーで、ダウンロード時の名前にもなる。
    """
    opts.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    multi = len(result.audios) > 1
    paths = []
    speed_failed = False
    for i, audio in enumerate(result.audios, start=1):
        name = f"{prefix}_{stamp}_{i:02d}.wav" if multi else f"{prefix}_{stamp}.wav"
        audio = _with_tail_silence(audio.float(), result.sample_rate, silence, speed)
        raw = str(save_wav(opts.TEMP_DIR / name, audio, result.sample_rate))
        path, ok = apply_speed(raw, speed)
        if path != raw:
            Path(raw).unlink(missing_ok=True)
        speed_failed |= not ok
        paths.append(path)
    if speed_failed:
        gr.Warning("話速の変更に失敗したため、元の速度の音声を出力しました（詳細はコンソール）")
    return opts.publish_candidates(paths, text, prefix, do_save)


def _save_note(do_save, notes):
    """生成情報の末尾に付ける保存先の案内。"""
    if not do_save:
        return ""
    return "".join(f"\n📁 {note}" for note in notes)


def _candidate_outputs(paths):
    """生成音声・候補切替・候補パス State・ダウンロードボタンへの出力。候補切替は2本以上のときだけ表示する。"""
    choices = [(f"候補{i + 1}", i) for i in range(len(paths))]
    return (
        paths[0], gr.update(choices=choices, value=0, visible=len(paths) > 1), paths,
        gr.update(value=paths[0], visible=True),
    )


def _on_candidate_select(index, paths):
    if index is None or not paths or not 0 <= int(index) < len(paths):
        return gr.update(), gr.update()
    return paths[int(index)], gr.update(value=paths[int(index)], visible=True)


def _speed_info(speed):
    if abs(speed - 1.0) < 0.01:
        return ""
    return f" | 話速: {speed:.1f}x" + ("" if _FFMPEG_AVAILABLE else " (ffmpeg未検出のため無効)")


def unload_model():
    global _model_loaded
    if not _model_loaded:
        gr.Info("読み込まれているモデルはありません")
        return
    print(f"[model] {MODEL_REPO} → アンロード中...", flush=True)
    clear_cached_runtime()
    _model_loaded = False
    gr.Info("モデルをメモリから解放しました。次回の生成時に再読み込みします。")


parse_dict = yuupro_text.parse_dictionary


def apply_dict(text, dict_text, enabled=True):
    """読み辞書を適用する。タグ（[...] と <...>）の中身は置換しない。"""
    return yuupro_text.apply_dictionary(text, parse_dict(dict_text) if enabled else {})


def preview_dict(text, dict_text, enabled):
    """生成で実際に読まれる文章（読み辞書の適用と、旧絵文字のタグ変換を済ませたもの）。"""
    _original, processed, _emoji_note = _prepare_text(text or "", dict_text, enabled)
    return gr.update(value=processed, visible=True)


def save_dict_to_file(dict_text):
    with open(DICT_FILE, "w", encoding="utf-8") as f:
        f.write(dict_text or "")
    return f"✅ 辞書を保存しました: {DICT_FILE}"


def load_dict_file():
    """保存済みの辞書テキスト。ページを開くたびに読み直す（GUI での編集は即ファイルへ保存されるため）。"""
    try:
        with open(DICT_FILE, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


# --- 読み辞書の GUI 編集 ---
# 辞書の実体は従来どおり「変換前=変換後」の1行1エントリのテキスト（dictionary.txt）。
# GUI の操作は該当行だけを書き換え、コメント行など辞書として解釈されない行は残す。

def dict_view(dict_text):
    """一覧表と、編集・削除する登録の選択肢。"""
    entries = parse_dict(dict_text)
    return [[k, v] for k, v in entries.items()], gr.update(choices=list(entries), value=None)


def _dict_line_key(line):
    key, sep, _ = line.partition("=")
    return key.strip() if sep else None


def dict_upsert(dict_text, word, reading):
    word, reading = (word or "").strip(), (reading or "").strip()
    if not word or not reading:
        raise ValueError("「表記」と「読み方」の両方を入力してください。")
    if len(word) > 100 or len(reading) > 200 or "\n" in word or "\n" in reading:
        raise ValueError("1行で入力してください。表記は100文字、読み方は200文字までです。")
    if "=" in word:
        raise ValueError("表記に「=」は使えません。")
    lines, out, replaced = (dict_text or "").split("\n"), [], False
    for line in lines:
        if _dict_line_key(line) == word:
            if not replaced:
                out.append(f"{word}={reading}")
                replaced = True
            continue
        out.append(line)
    if not replaced:
        while out and not out[-1].strip():
            out.pop()
        out.append(f"{word}={reading}")
    message = "読み方を更新しました。" if replaced else "読み方を登録しました。"
    return "\n".join(out), message


def dict_remove(dict_text, word):
    if not word:
        raise ValueError("削除する登録を一覧から選んでください。")
    out = [line for line in (dict_text or "").split("\n") if _dict_line_key(line) != word]
    return "\n".join(out), "選んだ登録を削除しました。"


def _dict_rejected(exc):
    # gr.Error だと複数の出力欄がすべて「エラー」表示になるため、ステータス欄に出すだけにする
    return (gr.skip(), gr.skip(), gr.skip(), f"⚠️ {exc}", gr.skip(), gr.skip())


def dict_save_entry(dict_text, word, reading):
    try:
        new_text, message = dict_upsert(dict_text, word, reading)
    except ValueError as exc:
        return _dict_rejected(exc)
    save_dict_to_file(new_text)
    return (new_text, *dict_view(new_text), f"✅ {message}", "", "")


def dict_delete_entry(dict_text, word):
    try:
        new_text, message = dict_remove(dict_text, word)
    except ValueError as exc:
        return _dict_rejected(exc)
    save_dict_to_file(new_text)
    return (new_text, *dict_view(new_text), f"✅ {message}", "", "")


def dict_choose(dict_text, word):
    return word or "", parse_dict(dict_text).get(word, "")


# --- 参照音声プリセット ---

def list_ref_presets():
    Path(REF_DIR).mkdir(parents=True, exist_ok=True)
    return ["（選択なし）"] + sorted([f.stem for f in Path(REF_DIR).glob("*.wav")])


def save_ref_preset(audio_path, name):
    if not audio_path or not name or not name.strip():
        return gr.update(), "⚠️ 音声とプリセット名を入力してください"
    dst = Path(REF_DIR) / f"{name.strip()}.wav"
    shutil.copy2(audio_path, dst)
    return gr.update(choices=list_ref_presets()), f"✅ '{name.strip()}' を保存しました"


def delete_ref_preset(name):
    if not name or name == "（選択なし）":
        return gr.update(), "⚠️ 削除するプリセットを選択してください"
    p = Path(REF_DIR) / f"{name}.wav"
    if p.exists():
        p.unlink()
    return gr.update(choices=list_ref_presets(), value="（選択なし）"), f"✅ '{name}' を削除しました"


def load_ref_preset(name):
    if not name or name == "（選択なし）":
        return None
    p = Path(REF_DIR) / f"{name}.wav"
    return str(p) if p.exists() else None


def _refresh_ref_dropdowns(*current_values):
    # 保存・削除後に、全タブの参照音声プリセットのドロップダウンの選択肢を最新化する。
    choices = list_ref_presets()
    return tuple(
        gr.update(choices=choices, value=v if v in choices else "（選択なし）")
        for v in current_values
    )


def _build_ref_preset_accordion(ref_audio):
    """参照音声プリセットの管理 UI（使用・保存・削除）を組み立てる。

    戻り値は (保存済みプリセットのドロップダウン, (保存イベント, 削除イベント))。
    各イベントの後に全タブのドロップダウンを最新化する処理は呼び出し側でつなぐ。
    """
    with gr.Accordion("📋 参照音声プリセット", open=True):
        with gr.Row():
            ref_dd = gr.Dropdown(
                choices=list_ref_presets(), value="（選択なし）",
                label="保存済みプリセット", scale=3,
            )
            ref_load = gr.Button("📂 使用", size="sm", scale=1)
        with gr.Row():
            ref_name = gr.Textbox(
                label="新規プリセット名", placeholder="名前を入力...", scale=3,
            )
            ref_save = gr.Button("💾 保存", size="sm", scale=1)
            ref_del = gr.Button("🗑️ 削除", size="sm", scale=1)
        ref_msg = gr.Textbox(label="ステータス", interactive=False)
        ref_load.click(load_ref_preset, [ref_dd], [ref_audio])
        save_evt = ref_save.click(save_ref_preset, [ref_audio, ref_name], [ref_dd, ref_msg])
        del_evt = ref_del.click(delete_ref_preset, [ref_dd], [ref_dd, ref_msg])
    return ref_dd, (save_evt, del_evt)


# --- 声のトーン・感情プリセット ブラウザ ---

def _preset_label(preset):
    return f"{preset.name} — {preset.description}"


def _tone_preset_choices(query, category_label_value, favorites_only):
    category_id = _CATEGORY_LABEL_TO_ID.get(category_label_value)
    if category_label_value == _ALL_CATEGORIES_LABEL:
        category_id = None
    results = search_presets(
        query=query,
        category=category_id,
        favorite_ids=set(TONE_LIBRARY.favorites()),
        favorites_only=favorites_only,
    )
    return [(_preset_label(p), p.id) for p in results]


def _on_tone_filter_change(query, category_label_value, favorites_only, current_id):
    choices = _tone_preset_choices(query, category_label_value, favorites_only)
    # 選択中のプリセットが絞り込み結果から外れても choices に残す。
    # 外すと Dropdown の値が choices 外になり、生成時に Gradio が入力を拒否する。
    # 値を切り替えると .change が走って caption を上書きしてしまうため、値は維持する。
    current = get_tone_preset(current_id) if current_id else None
    if current is not None and all(pid != current.id for _label, pid in choices):
        choices.insert(0, (_preset_label(current), current.id))
    return gr.update(choices=choices)


def _on_tone_recent_selected(recent_id, query, category_label_value, favorites_only):
    if not recent_id or get_tone_preset(recent_id) is None:
        return gr.update()
    update = _on_tone_filter_change(query, category_label_value, favorites_only, recent_id)
    update["value"] = recent_id
    return update


def _describe_tone_preset(preset_id):
    preset = get_tone_preset(preset_id)
    if preset is None:
        return "プリセットが選択されていません。"
    return (
        f"**🎯 現在選択中:** {preset.name}（{category_label(preset.category)}）\n\n"
        f"{preset.description}"
    )


def _recent_tone_choices():
    return [(get_tone_preset(pid).name, pid) for pid in TONE_LIBRARY.recent() if get_tone_preset(pid)]


def _on_tone_preset_selected(preset_id):
    preset = get_tone_preset(preset_id)
    if preset is None:
        # 選択が外れたときは、入力済みの説明文を消さない
        return gr.skip(), _describe_tone_preset(preset_id), gr.skip()
    TONE_LIBRARY.push_recent(preset_id)
    return preset.caption, _describe_tone_preset(preset_id), gr.update(choices=_recent_tone_choices())


def _on_tone_favorite_toggle(preset_id):
    """結果はトースト通知で返す（専用のステータス欄を置くと縦幅を常時占有するため）。"""
    if not preset_id:
        gr.Warning("プリセットを選択してください")
        return
    is_fav = TONE_LIBRARY.toggle_favorite(preset_id)
    preset = get_tone_preset(preset_id)
    name = preset.name if preset else preset_id
    if is_fav:
        gr.Info(f"⭐ 「{name}」をお気に入りに追加しました")
    else:
        gr.Info(f"☆ 「{name}」をお気に入りから解除しました")


def _on_tone_mode_change(mode):
    is_custom = str(mode).startswith("✏")
    return gr.update(visible=not is_custom), gr.update(visible=is_custom)


def _on_custom_axis_change(source, extra_text, emotion, brightness, pitch, speed, volume, intonation, breathiness, intensity):
    result = build_custom_caption(
        base_text=extra_text,
        emotion=emotion,
        brightness=brightness,
        pitch=pitch,
        speed=speed,
        volume=volume,
        intonation=intonation,
        breathiness=breathiness,
        intensity=intensity,
        last_changed=source,
    )
    warn_text = "\n".join(result.warnings)
    return result.caption, gr.update(value=warn_text, visible=bool(warn_text))


def _on_t_schedule_mode_change(mode: str) -> object:
    return gr.update(interactive=str(mode).strip().lower() == "sway")


def _parse_optional_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() in {"none", "null", "off", "disable", "disabled", "base"}:
        return None
    return text


def _coerce_gradio_file_path(value: object) -> "str | None":
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, dict):
        for key in ("path", "name"):
            candidate = value.get(key)
            if candidate is not None and str(candidate).strip():
                return str(candidate)
        return None
    candidate = getattr(value, "name", None)
    if candidate is not None and str(candidate).strip():
        return str(candidate)
    text = str(value).strip()
    return text or None


def _resolve_ref_paths(main_audio, extra_files):
    """メイン参照音声＋追加参照音声を、指定順のパスリストにまとめる。

    v5 は各クリップを個別にエンコードしてからこの順で連結する。
    """
    paths = []
    main = _coerce_gradio_file_path(main_audio)
    if main is not None:
        paths.append(main)
    if extra_files:
        values = extra_files if isinstance(extra_files, (list, tuple)) else [extra_files]
        for value in values:
            path = _coerce_gradio_file_path(value)
            if path is not None:
                paths.append(path)
    return paths


# ==========================================
# 音声生成関数
# ==========================================

def _is_network_error(exc):
    if isinstance(exc, (HfHubHTTPError, LocalEntryNotFoundError, ConnectionError, TimeoutError)):
        return True
    message = str(exc).lower()
    return any(word in message for word in ("connection", "timed out", "timeout", "offline"))


def _friendly_error_message(exc):
    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
        return (
            "GPUメモリが不足しました。生成候補数・最大生成時間・参照音声の長さを減らすか、"
            "GPUを使う他のアプリを閉じてから再度お試しください。"
        )
    if _is_network_error(exc):
        return "モデルのダウンロードまたは通信でエラーが発生しました。インターネット接続を確認して再度お試しください。"
    if isinstance(exc, FileNotFoundError):
        return f"ファイルが見つかりません: {exc.filename or exc}"
    if isinstance(exc, ValueError):
        return f"入力値に問題があります: {exc}"
    return f"生成中にエラーが発生しました（{type(exc).__name__}: {exc}）。詳細はコンソールを確認してください。"


def _friendly_errors(fn):
    """生成関数の例外を日本語の案内に変換して gr.Error で表示する。詳細はコンソールに出す。"""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except gr.Error:
            raise
        except Exception as exc:
            traceback.print_exc()
            if isinstance(exc, torch.OutOfMemoryError) and torch.cuda.is_available():
                # 失敗した生成の中間テンソルを解放し、続けて小さい設定で再試行できるようにする
                gc.collect()
                torch.cuda.empty_cache()
            raise gr.Error(_friendly_error_message(exc), duration=None) from exc
    return wrapper


def _parse_seed(seed_raw):
    """Seed 欄の文字列を整数にする。空欄・不正な値はランダム（None）。"""
    if seed_raw and str(seed_raw).strip():
        try:
            return int(str(seed_raw).strip())
        except ValueError:
            pass
    return None


def _prepare_text(text, dict_text, dict_enabled):
    """読み辞書を適用し、旧版の絵文字をタグへ変換する。(入力, 実際に読む文章, 絵文字変換の説明) を返す。"""
    original = text.strip()
    conversion = convert_emoji_to_tags(apply_dict(original, dict_text, dict_enabled))
    return original, conversion.text, conversion.describe()


def _runtime_warnings(result):
    """生成結果に付いた警告（warning:）。透かし無効は既定の動作なので出さない。"""
    watermark_off = os.environ.get("IRODORI_NO_WATERMARK", "").strip().lower() in ("1", "true", "yes")
    warnings = []
    for message in result.messages:
        if not message.startswith("warning:"):
            continue
        if watermark_off and "SilentCipher" in message:
            continue
        warnings.append(message[len("warning:"):].strip())
    return warnings


def _finish_generation(result, *, kind, original, processed, emoji_note, mode, icon, save_audio, speed,
                       extra="", silence=0.0, pieces=1, chained=True):
    """候補を保存し、出力欄（音声・候補切替・パス・ダウンロード・生成情報）への出力タプルを返す。"""
    paths, save_notes = _save_candidates(result, kind, save_audio, speed, original, silence)
    save_loc = "📁ローカル保存" if save_audio else "🗑️保存なし(一時表示)"
    info = (
        f"{icon} {MODEL_NAME}({mode}) | Seed: {result.used_seed} | "
        f"生成: {result.total_to_decode:.1f}秒 | {save_loc}"
    )
    if len(paths) > 1:
        info += f" | 候補: {len(paths)}本"
    if pieces > 1:
        info += f" | ✂️ {pieces}片に分割" + ("（続き生成でつなぎ済み）" if chained else "")
    if silence > 0:
        info += f" | 末尾無音: {silence:.1f}秒"
    info += extra + _speed_info(speed)
    if original != processed:
        info += f"\n📖 辞書適用後: {processed}"
    if emoji_note:
        info += f"\n🏷️ {emoji_note}"
    for warning in _runtime_warnings(result):
        gr.Warning(warning)
        info += f"\n⚠️ {warning}"
    info += _save_note(save_audio, save_notes)
    return (*_candidate_outputs(paths), info)


def _plan_pieces(runtime, kwargs, progress):
    """生成する文章の片のリスト。1回で収まる文章、指定長さ（seconds）のある生成は分割しない。"""
    if kwargs["seconds"] is not None:
        return [kwargs["text"]]

    def predict(piece):
        request = SamplingRequest(**{**kwargs, "text": piece, "num_candidates": 1})
        return runtime.predict_seconds(request)

    _report_stage(progress, _STAGE_GENERATE, "📏 文章の長さを確認中…")
    return yuupro_text.plan_pieces(kwargs["text"], predict, limit_seconds=kwargs["max_seconds"])


def _synthesize_pieces(runtime, kwargs, pieces, chain, progress):
    """片を順に生成して1本につなぐ。chain なら、前の片の音声と文章を次の片の続き生成の履歴にする。

    つなぐ候補は1本だけ（複数候補は片ごとの組み合わせが爆発するため）。
    """
    results = []
    with tempfile.TemporaryDirectory(dir=_ensure_temp_dir()) as workdir:
        previous = (kwargs["continuation_wav"], kwargs["original_text"])
        for index, piece in enumerate(pieces, start=1):
            _report_stage(progress, _STAGE_GENERATE, f"🎵 音声を生成中…（{index}/{len(pieces)} 片）")
            request = SamplingRequest(**{
                **kwargs, "text": piece, "num_candidates": 1,
                "continuation_wav": previous[0], "original_text": previous[1],
            })
            result = runtime.synthesize(request, log_fn=lambda m: print(m, flush=True))
            results.append(result)
            if chain:
                path = save_wav(Path(workdir) / f"piece_{index:03d}.wav", result.audio.float(), result.sample_rate)
                previous = (str(path), piece)
            else:
                previous = (None, None)
    # 片の間に無音は挟まない。続き生成でつないだ片は次の片の頭から自然に続き、文の切れ目の間は
    # 各片の末尾に残る無音に任せる（trim_tail が削るのは平らになった末尾だけ）。
    audio = torch.cat([r.audio.float() for r in results], dim=-1)
    messages = list(dict.fromkeys(m for r in results for m in r.messages))
    return replace(
        results[0], audio=audio, audios=[audio], messages=messages,
        total_to_decode=sum(r.total_to_decode for r in results),
    )


def _ensure_temp_dir():
    opts.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    return opts.TEMP_DIR


def _synthesize(progress, split=False, chain=True, **request_kwargs):
    """リクエストを組み立ててモデルを用意し、生成する。入力の組み合わせの誤りは先に日本語で知らせる。

    split なら、1回で収まらない長さの文章を分割して順に生成し、(結果, 片の数) を返す。
    """
    try:
        kwargs = build_request_kwargs(**request_kwargs)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    runtime = _ensure_model(progress)
    pieces = _plan_pieces(runtime, kwargs, progress) if split else [kwargs["text"]]
    if len(pieces) == 1:
        _report_stage(progress, _STAGE_GENERATE, "🎵 音声を生成中…")
        request = SamplingRequest(**kwargs)
        return runtime.synthesize(request, log_fn=lambda m: print(m, flush=True)), 1
    if kwargs["num_candidates"] > 1:
        gr.Info("長い文章を分割して生成するため、候補は1本だけ作ります。")
    return _synthesize_pieces(runtime, kwargs, pieces, chain, progress), len(pieces)


def _continuation_kwargs(cont_audio, cont_text, dict_text, dict_enabled):
    """続き生成の入力（前の音声とその文章）。片方だけの指定は build_request_kwargs が日本語で断る。"""
    path = _coerce_gradio_file_path(cont_audio)
    text = (cont_text or "").strip()
    if text:
        text = _prepare_text(text, dict_text, dict_enabled)[1]
    return {"continuation_wav": path, "original_text": text or None}


def _guidance_kwargs(guidance_mode, cfg_min_t, cfg_max_t, cfg_min_t_voice, cfg_min_t_style,
                     cfg_min_t_tag, truncation_factor, rescale_k, rescale_sigma):
    """「詳細なガイダンス」欄の値。空欄と 0 以下の数値は None（その機能を使わない）。"""
    def blank_is_none(value):
        if value is None or str(value).strip() == "":
            return None
        return float(value) if float(value) > 0 else None

    return {
        "cfg_guidance_mode": guidance_mode, "cfg_min_t": cfg_min_t, "cfg_max_t": cfg_max_t,
        "cfg_min_t_voice": cfg_min_t_voice, "cfg_min_t_style": cfg_min_t_style,
        "cfg_min_t_tag": cfg_min_t_tag,
        "truncation_factor": blank_is_none(truncation_factor),
        "rescale_k": blank_is_none(rescale_k), "rescale_sigma": blank_is_none(rescale_sigma),
    }


@_friendly_errors
def generate_clone(text, style_caption, ref_audio, extra_refs, speaker_embed_file, speaker_embed_path_text, num_steps, cfg_t, cfg_s, cfg_style, cfg_tag, seed_raw, speed, dict_text, dict_enabled, save_audio, num_candidates, max_seconds, specified_seconds, dur_scale, t_schedule_mode, sway_coeff, speaker_kv_scale, lora_adapter_raw, silence=0.0, split_long=True, chain_split=True, cont_audio=None, cont_text="", guidance_mode="independent", cfg_min_t=0.5, cfg_max_t=1.0, cfg_min_t_voice=0.7, cfg_min_t_style=0.7, cfg_min_t_tag=0.7, truncation_factor=None, rescale_k=None, rescale_sigma=None, progress=gr.Progress()):
    if not text or not text.strip():
        raise gr.Error("テキストを入力してください")
    original, processed, emoji_note = _prepare_text(text, dict_text, dict_enabled)
    refs = _resolve_ref_paths(ref_audio, extra_refs)
    speaker_embed = _coerce_gradio_file_path(speaker_embed_file)
    typed_embed = str(speaker_embed_path_text).strip() if speaker_embed_path_text else ""
    if speaker_embed is not None and typed_embed:
        raise gr.Error("スピーカー埋め込みはアップロードとパス指定のどちらか一方のみ使用できます")
    speaker_embed = speaker_embed or typed_embed or None
    # 1.0 はスケーリングなしと等価なので無効（None）として扱う
    kv_scale = float(speaker_kv_scale) if abs(float(speaker_kv_scale) - 1.0) >= 0.01 else None
    seconds = float(specified_seconds) if specified_seconds and float(specified_seconds) > 0 else None
    result, pieces = _synthesize(
        progress, split=split_long, chain=chain_split,
        text=processed, style_caption=style_caption, ref_wavs=refs, ref_embed=speaker_embed,
        cfg_scale_text=cfg_t, cfg_scale_speaker=cfg_s, cfg_scale_style=cfg_style, cfg_scale_tag=cfg_tag,
        num_steps=num_steps, seed=_parse_seed(seed_raw), num_candidates=num_candidates,
        seconds=seconds, duration_scale=dur_scale, max_seconds=max_seconds,
        t_schedule_mode=t_schedule_mode, sway_coeff=sway_coeff, speaker_kv_scale=kv_scale,
        lora_adapter=_parse_optional_str(lora_adapter_raw),
        **_continuation_kwargs(cont_audio, cont_text, dict_text, dict_enabled),
        **_guidance_kwargs(guidance_mode, cfg_min_t, cfg_max_t, cfg_min_t_voice, cfg_min_t_style,
                           cfg_min_t_tag, truncation_factor, rescale_k, rescale_sigma),
    )
    if speaker_embed is not None:
        mode = "埋め込みあり"
    elif len(refs) > 1:
        mode = f"参照{len(refs)}本"
    elif refs:
        mode = "参照あり"
    else:
        mode = "参照なし"
    if style_caption and style_caption.strip():
        mode += "/スタイル説明文あり"
    if _coerce_gradio_file_path(cont_audio):
        mode += "/続き生成"
    extra = ""
    if kv_scale is not None and (refs or speaker_embed is not None):
        extra += f" | 似せ具合の強調: {kv_scale:.1f}x"
    if seconds is not None:
        extra += f" | 指定長さ: {seconds:.1f}秒"
    elif abs(float(dur_scale) - 1.0) >= 0.01:
        extra += f" | 時間スケール: {float(dur_scale):.2f}x"
    return _finish_generation(
        result, kind="clone", original=original, processed=processed, emoji_note=emoji_note,
        mode=mode, icon="🎤", save_audio=save_audio, speed=speed, extra=extra,
        silence=float(silence or 0), pieces=pieces, chained=chain_split,
    )


@_friendly_errors
def generate_design(text, voice_caption, style_caption, num_steps, cfg_t, cfg_voice, cfg_style, cfg_tag, seed_raw, speed, dict_text, dict_enabled, save_audio, num_candidates, t_schedule_mode, sway_coeff, silence=0.0, split_long=True, chain_split=True, cont_audio=None, cont_text="", guidance_mode="independent", cfg_min_t=0.5, cfg_max_t=1.0, cfg_min_t_voice=0.7, cfg_min_t_style=0.7, cfg_min_t_tag=0.7, truncation_factor=None, rescale_k=None, rescale_sigma=None, progress=gr.Progress()):
    if not text or not text.strip():
        raise gr.Error("テキストを入力してください")
    original, processed, emoji_note = _prepare_text(text, dict_text, dict_enabled)
    result, pieces = _synthesize(
        progress, split=split_long, chain=chain_split,
        text=processed, voice_caption=voice_caption, style_caption=style_caption,
        cfg_scale_text=cfg_t, cfg_scale_voice=cfg_voice, cfg_scale_style=cfg_style, cfg_scale_tag=cfg_tag,
        num_steps=num_steps, seed=_parse_seed(seed_raw), num_candidates=num_candidates,
        t_schedule_mode=t_schedule_mode, sway_coeff=sway_coeff,
        **_continuation_kwargs(cont_audio, cont_text, dict_text, dict_enabled),
        **_guidance_kwargs(guidance_mode, cfg_min_t, cfg_max_t, cfg_min_t_voice, cfg_min_t_style,
                           cfg_min_t_tag, truncation_factor, rescale_k, rescale_sigma),
    )
    voice = "声の説明文あり" if voice_caption and voice_caption.strip() else "声の指定なし"
    style = "スタイル説明文あり" if style_caption and style_caption.strip() else "スタイル説明文なし"
    mode = f"{voice}/{style}" + ("/続き生成" if _coerce_gradio_file_path(cont_audio) else "")
    return _finish_generation(
        result, kind="design", original=original, processed=processed, emoji_note=emoji_note,
        mode=mode, icon="🎨", save_audio=save_audio, speed=speed,
        silence=float(silence or 0), pieces=pieces, chained=chain_split,
    )


# --- タグパレット ---

def create_tag_palette(text_comp, elem_id):
    """範囲タグ（選択範囲を囲む）と自由形式タグ（カーソル位置へ挿入）のボタン群。"""
    with gr.Accordion("🏷️ タグパレット（クリックでテキストに挿入）", open=False):
        gr.Markdown(
            "タグは読み上げられず、話し方や効果音を指定します。**範囲タグ**は選択した文字を囲みます"
            "（閉じタグが必須）。**自由形式タグ**はカーソル位置に入れます。"
            "テキスト欄で `[` や `<` を打つと候補も出ます。"
        )
        gr.Markdown("**範囲タグ**")
        with gr.Row():
            for name in SCOPED_TAGS:
                btn = gr.Button(f"<{name}> {SCOPED_TAG_LABELS.get(name, '')}", size="sm", min_width=70)
                btn.click(
                    fn=None, inputs=[text_comp], outputs=[text_comp],
                    js=_insert_js(f"<{name}>", f"</{name}>", elem_id),
                )
        for group, tags in TAG_GROUPS:
            gr.Markdown(f"**{group}**")
            with gr.Row():
                for label, tag in tags:
                    btn = gr.Button(label, size="sm", min_width=70)
                    btn.click(
                        fn=None, inputs=[text_comp], outputs=[text_comp],
                        js=_insert_js(f"[{tag}]", "", elem_id),
                    )


# ==========================================
# Gradio UI
# ==========================================

def _get_private_ips():
    ips = []
    try:
        _, _, addr_list = socket.gethostbyname_ex(socket.gethostname())
        for ip in addr_list:
            parts = ip.split('.')
            if len(parts) != 4:
                continue
            try:
                a, b = int(parts[0]), int(parts[1])
                if a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168):
                    ips.append(ip)
            except ValueError:
                pass
    except Exception:
        pass
    return ips


# 左カラム（入力・設定）が縦に長いため、右カラム（生成結果）を画面に貼り付けたまま
# スクロールできるようにする。max-height を付けないと、カラム自体がビューポートより
# 高くなったときに sticky が効かなくなる。
CUSTOM_CSS = """
/* Gradio 6 の .gradio-container は overflow:hidden を持っており、それ自体がスクロール
   ポートになるため、中の sticky 要素がビューポートではなくこのコンテナ基準になってしまう
   （＝コンテナは内容と同じ高さなので sticky が一切効かない）。横方向のクリップだけ
   overflow-x:clip で維持しつつ、縦を visible に戻して解除する。
   clip 未対応ブラウザは先行の overflow:visible にフォールバックする。 */
.gradio-container {
    overflow: visible !important;
    overflow-x: clip !important;
    overflow-y: visible !important;
}

/* Row の直下要素には Gradio が flex-wrap:wrap を付けるため、max-height で高さを
   打ち切ると溢れた部品が右側の新しい列へ折り返されて見えなくなる。nowrap にして
   縦方向のスクロールに収める。 */
#b_out_col, #v_out_col {
    position: sticky;
    top: 8px;
    align-self: flex-start;
    max-height: calc(100vh - 24px);
    overflow-y: auto;
    flex-wrap: nowrap !important;
}
@media (max-width: 768px) {
    #b_out_col, #v_out_col {
        position: static;
        max-height: none;
        overflow-y: visible;
    }
}
""" + TAG_HELPER_CSS


# テキスト欄のタグ候補（上流 gradio_app.py のオートコンプリート）を、2つのタブのテキスト欄で使う。
# 上流のスクリプトは1つの要素 ID だけを対象にしているため、セレクタを差し替える。
# 上流の書き方が変わって差し替えられないときは、候補表示なしで動かす。
_AUTOCOMPLETE_UPSTREAM_SELECTOR = '"#irodori-text textarea"'
TEXT_SELECTOR = '"#b_text textarea, #v_text textarea"'


def build_head():
    head = tag_autocomplete_head(load_tag_suggestions())
    if _AUTOCOMPLETE_UPSTREAM_SELECTOR not in head:
        print("[warning] タグ候補の表示を無効にしました（上流のスクリプトの形式が変わっています）", flush=True)
        return ""
    return head.replace(_AUTOCOMPLETE_UPSTREAM_SELECTOR, TEXT_SELECTOR)


CREDITS_MD = """
- 音声合成エンジン・Irodori-TTS v5-Small: [Aratako / Chihiro Arata](https://github.com/Aratako/Irodori-TTS)
  （MIT License・[モデルカードの License & Ethical Restrictions](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)）
- UI原作: ゆうぷろ (https://www.youtube.com/@yuupro)
- コード: MIT License

**禁止事項・注意**
- 本人の同意なしに声を複製して公開したり、なりすまし等に悪用したりしないでください。
- 人をだます目的での使用や、誤情報の拡散に使用しないでください。
- 参照音声や声の説明文を使わない場合でも、偶然実在の人物に似た音声になることがあります。
- 生成物の利用は利用者の責任で、適用される法令・モデルの利用条件に従ってください。
"""


def _build_style_panel(prefix):
    """スタイル説明文（Style caption）の入力。トーン・感情プリセット／カスタム調整／直接入力。

    2つのタブで共通に使う。戻り値は実際に送信されるスタイル説明文のテキストボックス。
    """
    mode = gr.Radio(
        ["🎭 プリセット", "✏️ カスタム"], value="🎭 プリセット",
        label="話し方（スタイル説明文）の設定モード",
    )
    with gr.Group(visible=True) as preset_panel:
        with gr.Row():
            preset = gr.Dropdown(
                choices=_tone_preset_choices("", _ALL_CATEGORIES_LABEL, False), value=None,
                label="🎭 声のトーン・感情プリセット（選ぶと下のスタイル説明文に入ります）", scale=3,
            )
            fav_btn = gr.Button("⭐ お気に入り登録/解除", scale=1)
        current = gr.Markdown(_describe_tone_preset(None))
        with gr.Accordion("🔍 検索・絞り込み・履歴", open=False):
            with gr.Row():
                search = gr.Textbox(
                    label="🔍 プリセット名で検索", placeholder="例: 明るい、ナレーション...", scale=2,
                )
                category = gr.Dropdown(
                    choices=[_ALL_CATEGORIES_LABEL] + list(CATEGORIES.values()),
                    value=_ALL_CATEGORIES_LABEL, label="📂 カテゴリで絞り込み", scale=2,
                )
                fav_only = gr.Checkbox(label="⭐ お気に入りのみ", value=False, scale=1)
            recent = gr.Dropdown(
                choices=_recent_tone_choices(), value=None,
                label="🕘 最近使ったプリセット（選択すると切り替え）",
            )

    with gr.Group(visible=False) as custom_panel:
        gr.Markdown("✏️ 調整項目から自動生成します。生成された文は下のスタイル説明文に入ります。")
        extra = gr.Textbox(
            label="自由記述（任意、下の調整結果に追記されます）", lines=2,
            placeholder="例: 語尾を伸ばして話す",
        )
        emotion = gr.Dropdown(
            choices=[(label, eid) for eid, label, _phrase, _pol in EMOTION_CHOICES],
            value="none", label="感情",
        )
        with gr.Accordion("🎛️ 詳細な調整軸", open=False):
            with gr.Row():
                brightness = gr.Slider(-1.0, 1.0, 0.0, step=0.05, label="明るさ（暗い ←→ 明るい）")
                pitch = gr.Slider(-1.0, 1.0, 0.0, step=0.05, label="声の高さ（低い ←→ 高い）")
            with gr.Row():
                speed = gr.Slider(-1.0, 1.0, 0.0, step=0.05, label="話速（遅い ←→ 速い）")
                volume = gr.Slider(-1.0, 1.0, 0.0, step=0.05, label="声量（小さい ←→ 大きい）")
            with gr.Row():
                intonation = gr.Slider(0.0, 1.0, 0.5, step=0.05, label="抑揚の強さ")
                breath = gr.Slider(0.0, 1.0, 0.3, step=0.05, label="息の多さ")
            intensity = gr.Slider(0.0, 1.0, 0.5, step=0.05, label="感情の強度")
        # 矛盾があるときだけ表示する（常時表示だと空枠が縦幅を食うため）
        custom_warn = gr.Textbox(label="⚠️ 矛盾警告", interactive=False, visible=False)

    style = gr.Textbox(
        label="🎨 スタイル説明文 Style caption（実際に送信される内容・空欄=指定なし）",
        lines=3, placeholder="どんな話し方か（感情・速さ・抑揚など）を書く。直接入力もできます。",
        info="声そのもの（年齢・性別・声の高さ・質感）ではなく、この発話の話し方を書きます。",
    )

    mode.change(_on_tone_mode_change, inputs=[mode], outputs=[preset_panel, custom_panel])
    for comp in (search, category, fav_only):
        comp.change(
            _on_tone_filter_change, inputs=[search, category, fav_only, preset], outputs=[preset],
        )
    preset.change(
        _on_tone_preset_selected, inputs=[preset], outputs=[style, current, recent],
    )
    recent.change(
        _on_tone_recent_selected, inputs=[recent, search, category, fav_only], outputs=[preset],
    )
    fav_btn.click(_on_tone_favorite_toggle, inputs=[preset])

    custom_inputs = [extra, emotion, brightness, pitch, speed, volume, intonation, breath, intensity]
    for comp, source in [
        (extra, "extra"), (emotion, "emotion"), (brightness, "brightness"), (pitch, "pitch"),
        (speed, "speed"), (volume, "volume"), (intonation, "intonation"), (breath, "breathiness"),
        (intensity, "intensity"),
    ]:
        comp.change(
            functools.partial(_on_custom_axis_change, source),
            inputs=custom_inputs, outputs=[style, custom_warn],
        )
    return style


# 「詳細なガイダンス」欄の既定値は SamplingRequest の既定値に合わせる（直書きして食い違わせない）
_REQUEST_DEFAULTS = {f.name: f.default for f in fields(SamplingRequest)}
# 末尾無音の上限（秒）
MAX_TAIL_SILENCE = 10.0


def _build_output_options():
    """生成後の仕上げ（末尾無音）と、長文の自動分割の設定。2つのタブで共通。"""
    silence = gr.Slider(
        0.0, MAX_TAIL_SILENCE, 0.0, step=0.1, label="🔇 末尾に足す無音（秒）",
        info="音声の最後に無音を足します。連結して使うときの間に。話速の変更後にこの長さになります。",
    )
    split = gr.Checkbox(
        label="✂️ 長い文章は自動で分割して生成し、1本につなぐ", value=True,
        info="1回で生成できる長さ（最大60秒）に収まらない文章だけを、句点などの切れ目で分けます。"
        "短い文章には何もしません。分割したときは候補が1本になります。",
    )
    chain = gr.Checkbox(
        label="🔗 分割した片は、前の片の続きとして生成する（つなぎ目が自然になります）", value=True,
        info="前の片の文章も入力に含まれるため、長すぎて失敗するときはオフにしてください。",
    )
    return silence, split, chain


def _build_continuation_panel():
    """続き生成の入力（前の音声とその文章）。戻り値は (欄を囲むアコーディオン, 音声, 文章)。"""
    with gr.Accordion("🔗 続き生成（前の音声の続きとして話す）", open=False) as accordion:
        gr.Markdown(
            "前の音声と、その音声で話している文章を入れると、声と話し方のトーンを引き継いで続きを話します。"
            "「テキスト」欄には、続きに話す文章だけを入れてください。"
            "前の音声は長いほど入力が重くなり、新しい音声との合計が1回の上限（60秒）を超える分は古い側から切り捨てます。"
        )
        audio = gr.Audio(label="前の音声", type="filepath")
        text = gr.Textbox(
            label="前の音声の文章（タグ・読み辞書もここに効きます）", lines=2,
            placeholder="前の音声で話している文章をそのまま入力...",
        )
    return accordion, audio, text


def _continue_from_result(audio, text):
    """生成結果を続き生成の元にして、テキスト欄を次の文章のために空にする。"""
    if not audio:
        gr.Warning("続きの元にする生成音声がありません。先に音声を生成してください。")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return audio, text or "", "", gr.update(open=True)


def _build_guidance_panel():
    """詳細なガイダンス（上級者向け）。戻り値は _guidance_kwargs の引数の順のコンポーネント。"""
    d = _REQUEST_DEFAULTS
    with gr.Accordion("🧪 詳細なガイダンス（上級者向け・標準のままで十分です）", open=False):
        mode = gr.Dropdown(
            ["independent", "alternating"], value=d["cfg_guidance_mode"], label="条件反映方式",
            info="independent=条件ごとに別々に反映（標準）／alternating=ステップごとに交互に反映",
        )
        with gr.Row():
            min_t = gr.Slider(0.0, 1.0, d["cfg_min_t"], step=0.05, label="条件反映の開始（flow time）")
            max_t = gr.Slider(0.0, 1.0, d["cfg_max_t"], step=0.05, label="条件反映の終了（flow time）")
        with gr.Row():
            min_t_voice = gr.Slider(0.0, 1.0, d["cfg_min_t_voice"], step=0.05, label="Voice反映の開始")
            min_t_style = gr.Slider(0.0, 1.0, d["cfg_min_t_style"], step=0.05, label="Style反映の開始")
            min_t_tag = gr.Slider(0.0, 1.0, d["cfg_min_t_tag"], step=0.05, label="タグ反映の開始")
        gr.Markdown(
            "flow time は 1 がノイズ、0 が音声です。反映の開始を下げるほど、その条件を生成の終盤まで効かせます。"
        )
        with gr.Row():
            truncation = gr.Number(
                value=None, minimum=0, maximum=10, label="ノイズの打ち切り係数（空欄か0=使わない）",
            )
            rescale_k = gr.Number(
                value=None, minimum=0, maximum=100, label="再スケーリング係数（空欄か0=使わない）",
            )
            rescale_sigma = gr.Number(
                value=None, minimum=0, maximum=100, label="再スケーリングの強さ（空欄か0=使わない）",
                info="係数と強さは、両方入力するか、両方を空欄（または0）にします。",
            )
    return [mode, min_t, max_t, min_t_voice, min_t_style, min_t_tag, truncation, rescale_k, rescale_sigma]


def _speed_slider(speed_label_suffix):
    return gr.Slider(0.5, 2.0, 1.0, step=0.1, label=f"🎚️ 話速{speed_label_suffix}")


def _cfg_slider(label, default):
    return gr.Slider(0.0, 10.0, default, step=0.1, label=label)


# 前回入力の復元で、数値欄に戻してよい範囲（範囲外の保存値は丸めて戻す）
RESTORE_RANGES = {
    "b_speed": (0.5, 2.0), "v_speed": (0.5, 2.0),
    "b_cfg_t": (0.0, 10.0), "b_cfg_s": (0.0, 10.0), "b_cfg_style": (0.0, 10.0), "b_cfg_tag": (0.0, 10.0),
    "v_cfg_t": (0.0, 10.0), "v_cfg_voice": (0.0, 10.0), "v_cfg_style": (0.0, 10.0), "v_cfg_tag": (0.0, 10.0),
    "b_candidates": (1, MAX_CANDIDATES), "v_candidates": (1, MAX_CANDIDATES),
    "b_steps": (1, 120), "v_steps": (1, 120),
    "b_max_seconds": (5, MAX_GENERATION_SECONDS), "b_seconds": (0, MAX_GENERATION_SECONDS),
    "b_dur_scale": (0.5, 1.5), "b_sway_coeff": (-1.0, 1.5), "v_sway_coeff": (-1.0, 1.5),
    "b_speaker_kv": (1.0, 3.0), "b_silence": (0.0, MAX_TAIL_SILENCE), "v_silence": (0.0, MAX_TAIL_SILENCE),
}


def build_ui():
    ffmpeg_status = "🎚️ 話速: 有効" if _FFMPEG_AVAILABLE else "🎚️ 話速: 無効(ffmpeg未検出)"
    speed_label_suffix = "" if _FFMPEG_AVAILABLE else " (ffmpeg未検出のため無効)"

    with gr.Blocks(title=f"{APP_TITLE} [ローカル版]") as app:
        gr.Markdown(f"# 🎙️ {APP_TITLE} [ローカル版]")
        gr.Markdown(
            f"🎤 ボイスクローン / 🎨 ボイスデザイン / 🏷️ タグ / "
            f"{ffmpeg_status} / 📖 辞書 / 📝 プリセット / 📁 ローカル保存モード"
        )

        with gr.Row():
            gr.Markdown(f"🧠 使用モデル: **{MODEL_NAME}**")
            m_unload = gr.Button("🧹 モデルをメモリから解放", size="sm", scale=1)
            gr.HTML(opts.VOLUME_HTML, min_width=220)
        gr.Markdown(MODEL_NOTE)

        with gr.Tabs():
            # ===== ボイスクローン =====
            with gr.Tab("🎤 ボイスクローン"):
                gr.Markdown("### 参照音声から声をクローンして音声生成")
                with gr.Row():
                    with gr.Column(scale=3):
                        b_text = gr.Textbox(
                            label="📝 テキスト（タグを使えます）", lines=4,
                            placeholder="音声にしたいテキストを入力... 例: [cheerful]おはようございます！",
                            elem_id="b_text",
                        )
                        create_tag_palette(b_text, "b_text")
                        b_dict_preview_btn = gr.Button("📖 辞書を反映した文章を確認", size="sm")
                        b_dict_preview = gr.Textbox(label="📖 読み上げに使う文章（確認用）", interactive=False, visible=False)
                        with gr.Tabs():
                            with gr.Tab("🎤 参照音声"):
                                b_ref = gr.Audio(label="参照音声（任意）", type="filepath")
                                b_extra_refs = gr.File(
                                    label="➕ 追加の参照音声（任意・複数可／上の参照音声の後ろに並べた順で連結）",
                                    type="filepath", file_count="multiple",
                                    file_types=["audio"], allow_reordering=True,
                                )
                                gr.Markdown(
                                    "💡 同じ話者のノイズの少ない短いクリップを複数並べると似やすくなります"
                                    "（合計30秒程度が目安・最大120秒）。参照音声には話し方の癖や録音環境も"
                                    "引き継がれます。参照音声を使うときは、声の説明文（Voice caption）は使えません。",
                                )
                            with gr.Tab("🧬 スピーカー埋め込み"):
                                with gr.Row():
                                    b_speaker_embed_file = gr.File(
                                        label="埋め込みファイル (.speaker.safetensors, 任意)",
                                        type="filepath", file_count="single", scale=1,
                                    )
                                    b_speaker_embed_path = gr.Textbox(
                                        label="埋め込みパス (.speaker.safetensors, 任意)",
                                        value="", scale=1,
                                    )
                        b_cont_panel, b_cont_audio, b_cont_text = _build_continuation_panel()
                        with gr.Group():
                            b_style = _build_style_panel("b")
                        b_speed = _speed_slider(speed_label_suffix)
                        b_silence, b_split, b_chain = _build_output_options()
                        b_cfg_t = _cfg_slider(CFG_TEXT_LABEL, 3.0)
                        b_cfg_style = _cfg_slider(CFG_STYLE_LABEL, 5.0)
                        b_cfg_tag = _cfg_slider(CFG_TAG_LABEL, 5.0)
                        b_save = gr.Checkbox(label="💾 生成音声をフォルダに自動保存する", value=True)
                        b_candidates = gr.Slider(
                            1, MAX_CANDIDATES, 1, step=1,
                            label="🎲 生成候補数（同時に生成して聞き比べ／増やすほどVRAMと時間を使います）",
                        )
                        with gr.Accordion("⚙️ パラメータ", open=False):
                            with gr.Row():
                                b_steps = gr.Slider(
                                    1, 120, RF_STEPS, step=1, label=f"Num Steps（標準={RF_STEPS}）",
                                )
                                b_cfg_s = _cfg_slider(CFG_SPEAKER_LABEL, 5.0)
                            b_max_seconds = gr.Slider(
                                5, MAX_GENERATION_SECONDS, MAX_GENERATION_SECONDS, step=5,
                                label="⏱️ 最大生成時間 (秒) ※上限。1回の生成は最大60秒です",
                            )
                            b_seconds = gr.Number(
                                value=0, minimum=0, maximum=MAX_GENERATION_SECONDS, step=0.5,
                                label="⏱️ 指定長さ (秒) ※0=自動（Duration Predictor が決める）",
                            )
                            b_dur_scale = gr.Slider(
                                0.5, 1.5, 1.0, step=0.01,
                                label="⏱️ 生成時間スケール（Duration予測の倍率）※指定長さ=0の場合のみ有効",
                            )
                            b_seed = gr.Textbox(label="Seed（空欄=ランダム）", value="")
                            with gr.Row():
                                b_t_schedule = gr.Dropdown(
                                    label="Time Schedule", choices=["linear", "sway"], value="linear",
                                )
                                b_sway_coeff = gr.Slider(
                                    label="Sway Coeff", minimum=-1.0, maximum=1.5, value=-1.0, step=0.1,
                                    interactive=False,
                                )
                            b_speaker_kv = gr.Slider(
                                1.0, 3.0, 1.0, step=0.1, label=SPEAKER_KV_LABEL,
                                info="参照音声／埋め込みの声に似にくいときに少しずつ上げてください（実験的・上げすぎると不自然になります）",
                            )
                            b_lora_adapter = gr.Textbox(label="LoRA Adapter Directory (optional)", value="")
                            b_guidance = _build_guidance_panel()
                    with gr.Column(scale=2, elem_id="b_out_col"):
                        b_btn = gr.Button("🎵 音声を生成", variant="primary", size="lg")
                        b_cand = gr.Radio([], label="🎲 候補を切り替え", visible=False)
                        b_paths = gr.State([])
                        b_out = gr.Audio(label="🔈 生成音声", type="filepath", elem_classes="yuupro-player")
                        b_dl = gr.DownloadButton(label="💾 WAVをダウンロード", visible=False)
                        b_cont_btn = gr.Button("🔗 この音声の続きを作る", size="sm")
                        b_ref_dd, b_ref_evts = _build_ref_preset_accordion(b_ref)
                        b_info = gr.Textbox(label="ℹ️ 生成情報", interactive=False, lines=3)

            # ===== ボイスデザイン =====
            with gr.Tab("🎨 ボイスデザイン"):
                gr.Markdown("### 説明文で声をデザインして音声生成")
                gr.Markdown(
                    "💡 声は「声の説明文（Voice caption）」で決め、話し方は「スタイル説明文（Style caption）」と"
                    "テキスト中のタグで決めます。声の説明文は参照音声と同時に使えないため、"
                    "このタブには参照音声の欄がありません（参照音声で声を決めたいときは「ボイスクローン」タブへ）。"
                    "<br>説明文では同じ声が毎回出るわけではありません。気に入った声が出たら、その音声を"
                    "参照音声として使うと、同じ声で続けられます。"
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        v_text = gr.Textbox(
                            label="📝 テキスト（タグを使えます）", lines=4,
                            placeholder="音声にしたいテキストを入力... 例: [calm, measured narration]その夜、町には雪が降りはじめた。",
                            elem_id="v_text",
                        )
                        create_tag_palette(v_text, "v_text")
                        v_dict_preview_btn = gr.Button("📖 辞書を反映した文章を確認", size="sm")
                        v_dict_preview = gr.Textbox(label="📖 読み上げに使う文章（確認用）", interactive=False, visible=False)

                        with gr.Group():
                            v_voice_preset = gr.Dropdown(
                                choices=list(VOICE_CAPTION_PRESETS.keys()), value="（プリセットを選択）",
                                label="👤 声の説明文プリセット",
                            )
                            v_voice = gr.Textbox(
                                label="👤 声の説明文 Voice caption（空欄=声の指定なし）", lines=2,
                                placeholder="例: 明るく澄んだ響きを持つ、高めの若い女性の声。",
                                info="誰が話すか（年齢・性別の印象、声の高さ、響き、質感）を書きます。感情や話速は下のスタイル説明文へ。",
                            )
                            v_voice_preset.change(
                                lambda p: gr.skip() if VOICE_CAPTION_PRESETS.get(p) is None else VOICE_CAPTION_PRESETS.get(p, ""),
                                inputs=[v_voice_preset], outputs=[v_voice],
                            )
                        v_cont_panel, v_cont_audio, v_cont_text = _build_continuation_panel()
                        with gr.Group():
                            v_style = _build_style_panel("v")

                        v_speed = _speed_slider(speed_label_suffix)
                        v_silence, v_split, v_chain = _build_output_options()
                        v_cfg_t = _cfg_slider(CFG_TEXT_LABEL, 3.0)
                        v_cfg_voice = _cfg_slider(CFG_VOICE_LABEL, 3.0)
                        v_cfg_style = _cfg_slider(CFG_STYLE_LABEL, 5.0)
                        v_cfg_tag = _cfg_slider(CFG_TAG_LABEL, 5.0)
                        v_save = gr.Checkbox(label="💾 生成音声をフォルダに自動保存する", value=True)
                        v_candidates = gr.Slider(
                            1, MAX_CANDIDATES, 1, step=1,
                            label="🎲 生成候補数（同時に生成して聞き比べ／増やすほどVRAMと時間を使います）",
                        )
                        with gr.Accordion("⚙️ パラメータ", open=False):
                            v_steps = gr.Slider(
                                1, 120, RF_STEPS, step=1, label=f"Num Steps（標準={RF_STEPS}）",
                            )
                            v_seed = gr.Textbox(label="Seed（空欄=ランダム）", value="")
                            with gr.Row():
                                v_t_schedule = gr.Dropdown(
                                    label="Time Schedule", choices=["linear", "sway"], value="linear",
                                )
                                v_sway_coeff = gr.Slider(
                                    label="Sway Coeff", minimum=-1.0, maximum=1.5, value=-1.0, step=0.1,
                                    interactive=False,
                                )
                            v_guidance = _build_guidance_panel()
                    with gr.Column(scale=2, elem_id="v_out_col"):
                        v_btn = gr.Button("🎵 音声を生成", variant="primary", size="lg")
                        v_cand = gr.Radio([], label="🎲 候補を切り替え", visible=False)
                        v_paths = gr.State([])
                        v_out = gr.Audio(label="🔈 生成音声", type="filepath", elem_classes="yuupro-player")
                        v_dl = gr.DownloadButton(label="💾 WAVをダウンロード", visible=False)
                        v_cont_btn = gr.Button("🔗 この音声の続きを作る", size="sm")
                        with gr.Accordion("🔊 試聴（同じ文章で比較生成）", open=False):
                            v_preview_btn = gr.Button("🔊 試聴（同じ文章で比較生成）", size="lg")
                            v_preview_cand = gr.Radio([], label="🎲 候補を切り替え（試聴）", visible=False)
                            v_preview_paths = gr.State([])
                            v_preview_out = gr.Audio(
                                label="🔊 試聴（比較用、上の結果は上書きされません）", type="filepath",
                                elem_classes="yuupro-player",
                            )
                            v_preview_dl = gr.DownloadButton(label="💾 WAVをダウンロード", visible=False)
                            v_preview_info = gr.Textbox(label="ℹ️ 試聴情報", interactive=False, lines=3)
                        v_info = gr.Textbox(label="ℹ️ 生成情報", interactive=False, lines=3)

            # ===== 読み辞書 =====
            with gr.Tab("📖 読み辞書"):
                gr.Markdown("### 📖 読み辞書")
                gr.Markdown(
                    "誤読する単語を登録 → 生成時に自動変換。下の欄に入力して「登録・更新」を押すと、そのまま辞書ファイルへ保存されます。<br>"
                    "※長い表記を優先して置換し、置換後の文字が別のエントリで再置換されることはありません。"
                    "短い表記は別の単語にも一致するため、各タブの「辞書を反映した文章を確認」で確かめてください。"
                )
                dict_enabled = gr.Checkbox(label="📖 読み辞書を使う", value=True)
                dict_word = gr.Textbox(label="表記", placeholder="例：Irodori", info="文章の中で置き換えたい文字です。大文字・小文字も区別します。")
                dict_reading = gr.Textbox(label="読み方", placeholder="例：いろどり", info="ひらがな・カタカナで読み方を書きます。")
                gr.Examples(
                    [["Irodori", "いろどり"], ["TTS", "てぃーてぃーえす"], ["日本橋", "にほんばし"]],
                    inputs=[dict_word, dict_reading], label="入力例（クリックで入力・登録ボタンで保存）",
                )
                dict_add_btn = gr.Button("登録・更新", variant="primary")
                dict_status = gr.Textbox(label="ステータス", interactive=False)
                dict_table = gr.Dataframe(
                    headers=["表記", "読み方"], datatype=["str", "str"], type="array",
                    interactive=False, label="登録済みの読み方",
                )
                dict_select = gr.Dropdown(
                    choices=[], label="編集・削除する登録",
                    info="選ぶと上の入力欄に表示します。同じ表記で登録すると読み方を更新します。表記を変えると別の登録になります。",
                )
                dict_remove_btn = gr.Button("🗑️ 選んだ登録を削除")
                with gr.Accordion("📝 テキストで直接編集（上級者向け）", open=False):
                    # 値はページを開くたびにファイルから読み直す（GUI での編集が即ファイルに反映されるため）
                    dict_input = gr.Textbox(
                        label="辞書エントリ（変換前=変換後・1行1エントリ）",
                        placeholder="例:\nIrodori=イロドリ\n彩音=あやね\nTTS=ティーティーエス",
                        lines=12, value=load_dict_file,
                    )
                    dict_save_btn = gr.Button("💾 辞書を保存（ローカルファイルに保存）", size="sm")
                gr.Markdown("💡 辞書はすべてのタブの音声生成に自動で適用されます")
                gr.Markdown(f"📁 保存先: `{DICT_FILE}`")

                _dict_outputs = [dict_input, dict_table, dict_select, dict_status, dict_word, dict_reading]
                dict_add_btn.click(dict_save_entry, [dict_input, dict_word, dict_reading], _dict_outputs, api_name=False)
                dict_remove_btn.click(dict_delete_entry, [dict_input, dict_select], _dict_outputs, api_name=False)
                dict_select.input(dict_choose, [dict_input, dict_select], [dict_word, dict_reading], api_name=False)
                dict_save_btn.click(save_dict_to_file, [dict_input], [dict_status], api_name=False).then(
                    lambda text: dict_view(text), [dict_input], [dict_table, dict_select], queue=False, api_name=False,
                )
                app.load(lambda: dict_view(load_dict_file()), outputs=[dict_table, dict_select], queue=False, show_progress="hidden")

            # ===== オプション設定 =====
            with gr.Tab("⚙️ オプション設定"):
                option_controls = opts.build_options_tab()

        b_t_schedule.change(
            _on_t_schedule_mode_change, inputs=[b_t_schedule], outputs=[b_sway_coeff]
        )
        v_t_schedule.change(
            _on_t_schedule_mode_change, inputs=[v_t_schedule], outputs=[v_sway_coeff]
        )

        # 生成とモデル解放は同じ concurrency_id で直列化する（生成中に解放されないように）。
        b_btn.click(
            generate_clone,
            [b_text, b_style, b_ref, b_extra_refs, b_speaker_embed_file, b_speaker_embed_path, b_steps, b_cfg_t, b_cfg_s, b_cfg_style, b_cfg_tag, b_seed, b_speed, dict_input, dict_enabled, b_save, b_candidates, b_max_seconds, b_seconds, b_dur_scale, b_t_schedule, b_sway_coeff, b_speaker_kv, b_lora_adapter, b_silence, b_split, b_chain, b_cont_audio, b_cont_text, *b_guidance],
            [b_out, b_cand, b_paths, b_dl, b_info],
            concurrency_id="synthesis",
        )
        _design_inputs = [v_text, v_voice, v_style, v_steps, v_cfg_t, v_cfg_voice, v_cfg_style, v_cfg_tag, v_seed, v_speed, dict_input, dict_enabled, v_save, v_candidates, v_t_schedule, v_sway_coeff, v_silence, v_split, v_chain, v_cont_audio, v_cont_text, *v_guidance]
        v_btn.click(
            generate_design, _design_inputs,
            [v_out, v_cand, v_paths, v_dl, v_info],
            concurrency_id="synthesis",
        )
        v_preview_btn.click(
            generate_design, _design_inputs,
            [v_preview_out, v_preview_cand, v_preview_paths, v_preview_dl, v_preview_info],
            concurrency_id="synthesis",
        )
        m_unload.click(unload_model, concurrency_id="synthesis")

        # 生成結果を続き生成の元にする（テキスト欄は次の文章のために空になる）
        for _btn, _audio, _text, _cont_audio, _cont_text, _panel in [
            (b_cont_btn, b_out, b_text, b_cont_audio, b_cont_text, b_cont_panel),
            (v_cont_btn, v_out, v_text, v_cont_audio, v_cont_text, v_cont_panel),
        ]:
            _btn.click(
                _continue_from_result, [_audio, _text], [_cont_audio, _cont_text, _text, _panel],
                queue=False, api_name=False,
            )

        for _cand, _paths, _out, _dl in [
            (b_cand, b_paths, b_out, b_dl), (v_cand, v_paths, v_out, v_dl),
            (v_preview_cand, v_preview_paths, v_preview_out, v_preview_dl),
        ]:
            _cand.input(_on_candidate_select, [_cand, _paths], [_out, _dl], queue=False)

        # --- 配色テーマ・再生音量（ページを開くたびに適用） ---
        app.load(fn=None, inputs=option_controls["theme"], outputs=None, js=opts.THEME_JS)
        app.load(fn=None, js=opts.VOLUME_JS)

        # --- 前回の入力の復元（オプション設定でONのとき） ---
        # 参照音声・スピーカー埋め込み・LoRA・プリセット/カスタムの選択状態は対象外。
        # トーン設定は変更でスタイル説明文を上書きするため、最終的に送信される説明文（*_style）だけを戻す。
        # 旧版（v2.x）の保存内容は、起動時に opts.migrate_saved_input() が新しいキーへ変換済み。
        _persist = {
            "dict_enabled": dict_enabled,
            "b_text": b_text, "b_style": b_style, "b_speed": b_speed, "b_cfg_t": b_cfg_t,
            "b_cfg_style": b_cfg_style, "b_cfg_tag": b_cfg_tag,
            "b_save": b_save, "b_candidates": b_candidates, "b_steps": b_steps, "b_cfg_s": b_cfg_s,
            "b_max_seconds": b_max_seconds, "b_seconds": b_seconds, "b_dur_scale": b_dur_scale,
            "b_seed": b_seed, "b_t_schedule": b_t_schedule, "b_sway_coeff": b_sway_coeff,
            "b_speaker_kv": b_speaker_kv, "b_silence": b_silence, "b_split": b_split, "b_chain": b_chain,
            "v_text": v_text, "v_voice": v_voice, "v_style": v_style, "v_speed": v_speed,
            "v_cfg_t": v_cfg_t, "v_cfg_voice": v_cfg_voice, "v_cfg_style": v_cfg_style,
            "v_cfg_tag": v_cfg_tag,
            "v_save": v_save, "v_candidates": v_candidates, "v_steps": v_steps,
            "v_seed": v_seed, "v_t_schedule": v_t_schedule, "v_sway_coeff": v_sway_coeff,
            "v_silence": v_silence, "v_split": v_split, "v_chain": v_chain,
        }
        opts.attach_input_memory(_persist)
        _persist_keys = list(_persist)
        _persist_allowed = {
            "b_t_schedule": {"linear", "sway"}, "v_t_schedule": {"linear", "sway"},
        }

        app.load(
            lambda: opts.restore_updates(_persist_keys, _persist_allowed, RESTORE_RANGES),
            outputs=list(_persist.values()),
            queue=False, show_progress="hidden", api_name=False,
        )

        # .input はユーザー操作時のみ発火するので、選択肢の再読み込みで参照音声が上書きされない
        _ref_dropdowns = [b_ref_dd]
        for _evt in b_ref_evts:
            _evt.then(_refresh_ref_dropdowns, _ref_dropdowns, _ref_dropdowns, queue=False)

        b_dict_preview_btn.click(preview_dict, [b_text, dict_input, dict_enabled], [b_dict_preview], queue=False)
        v_dict_preview_btn.click(preview_dict, [v_text, dict_input, dict_enabled], [v_dict_preview], queue=False)

        with gr.Accordion("📜 クレジット・利用条件", open=False):
            gr.Markdown(CREDITS_MD)

    return app


def main():
    parser = argparse.ArgumentParser(
        description=f"{APP_TITLE} [ローカル版]（{MODEL_NAME} 専用）"
    )
    parser.add_argument("--server-name", default="127.0.0.1", help="サーバーアドレス (デフォルト: 127.0.0.1)")
    parser.add_argument("--server-port", type=int, default=7860, help="ポート番号 (デフォルト: 7860)")
    parser.add_argument("--share", action="store_true", help="Gradio 共有リンクを有効化")
    parser.add_argument("--debug", action="store_true", help="デバッグモードを有効化")
    parser.add_argument("--watermark", action="store_true", help="silentcipher ウォーターマーク埋込を有効化（デフォルト: 無効）")
    args = parser.parse_args()

    if not args.watermark:
        os.environ["IRODORI_NO_WATERMARK"] = "1"

    print("=" * 60)
    print(f"🎙️ {APP_TITLE} [ローカル版]")
    print(f"   🧠 モデル     : {MODEL_NAME}")
    print(f"   📁 出力先     : {OUTPUT_DIR}（オプション設定で変更可）")
    print(f"   🎤 参照音声   : {REF_DIR}")
    print(f"   📖 辞書       : {DICT_FILE}")
    print(f"   🎚️ ffmpeg     : {'利用可能' if _FFMPEG_AVAILABLE else '未検出（話速無効）'}")
    print("=" * 60)
    _private_ips = _get_private_ips() if args.server_name == "0.0.0.0" else []
    print()
    print("=" * 60)
    print(f"  URL (ローカル) : http://127.0.0.1:{args.server_port}")
    for _ip in _private_ips:
        print(f"  URL (LAN)       : http://{_ip}:{args.server_port}")
    print("  終了 : Ctrl+C")
    if args.server_name == "0.0.0.0":
        print("  注意 : 全ネットワークインターフェースで受信中 (0.0.0.0)")
        print("         ファイアウォール設定を確認してください")
    print("=" * 60)
    print()

    opts.install_connection_reset_filter()
    # 旧版（v2.x）が保存した前回入力を、新しい入力欄の構成に合わせて引き継ぐ
    for note in opts.migrate_saved_input():
        print(f"[migrate] 前回入力を引き継ぎました — {note}", flush=True)
    app = build_ui()
    app.queue(default_concurrency_limit=1)
    app.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        debug=args.debug,
        inbrowser=opts.read_settings()["auto_browser"],
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        head=build_head(),
    )


if __name__ == "__main__":
    main()
