"""v4 以前の絵文字コントロールを v5 のタグへ変換する。

v5 では絵文字による制御が廃止され、代わりにテキスト中のタグ（``[calm, measured narration]`` や
``<soft>…</soft>``）を使う。保存済みの文章や、旧版で書いた原稿を貼り付けたときに絵文字が
そのまま残らないよう、対応するであろうタグへ置き換える。

絵文字は「その位置から後ろ」に効く指定だったので、置換先も同じ位置に置く自由形式タグ ``[...]``
にしている（範囲を閉じる必要がない）。語句は docs/tags.csv の頻出表記（tier 1〜2）を優先した。
対応するタグが無い絵文字（エコー・電話越し）は削除し、呼び出し側へ報告する。

標準ライブラリのみに依存する（torch/gradio 非依存）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_VS16 = "️"

# 旧パレットの絵文字 → (旧ラベル, 置換するタグの中身)。タグの中身が None のものは対応する語が無い。
LEGACY_EMOJI_TAGS: dict[str, tuple[str, str | None]] = {
    "👂": ("囁き", "whispering"),
    "😮‍💨": ("吐息", "soft exhale"),
    "⏸": ("間", "pause"),
    "🤭": ("笑い", "soft breathy giggle"),
    "🥵": ("喘ぎ", "breathless moan"),
    "📢": ("エコー", None),
    "😏": ("からかう", "teasing"),
    "🥺": ("震え声", "trembling"),
    "🌬": ("息切れ", "panting"),
    "😮": ("息をのむ", "sharp gasp"),
    "👅": ("舐める音", "wet mouth sounds"),
    "💋": ("リップノイズ", "lip smack"),
    "🫶": ("優しく", "tender"),
    "😭": ("泣き声", "crying"),
    "😱": ("悲鳴", "screaming"),
    "😪": ("眠そう", "sleepy"),
    "😴": ("寝言", "sleepy, mumbled"),
    "⏩": ("早口", "rushed"),
    "📞": ("電話越し", None),
    "🐢": ("ゆっくり", "slow and deliberate"),
    "🥤": ("飲み込む", "audible swallow"),
    "🤧": ("咳・鼻", "coughing"),
    "😒": ("舌打ち", "irritated tongue click"),
    "😰": ("慌てる", "flustered"),
    "😆": ("喜び", "joyful"),
    "💥": ("勢いよく", "forceful"),
    "😠": ("怒り", "angry"),
    "😲": ("驚き", "surprised"),
    "🥱": ("あくび", "yawning"),
    "😖": ("苦しげ", "pained"),
    "😟": ("心配", "worried"),
    "🫣": ("照れ", "shy"),
    "🙄": ("呆れ", "exasperated"),
    "😊": ("楽しげ", "cheerful"),
    "😎": ("得意げ", "smug"),
    "👌": ("相槌", "acknowledging"),
    "🙏": ("懇願", "pleading"),
    "🥴": ("酔う", "tipsy"),
    "🎵": ("鼻歌", "humming"),
    "🤐": ("口を塞ぐ", "muffled"),
    "😌": ("安堵", "relieved"),
    "🤔": ("疑問", "questioning"),
    "💪": ("力強く", "forceful"),
    "👃": ("嗅ぐ音", "sniffing"),
    "📖": ("朗読", "calm narrative tone"),
}

# 絵文字の異体字セレクタ（U+FE0F）の有無はテキストによって違うので、どちらにも一致させる。
_PATTERN = re.compile(
    "|".join(
        re.escape(key) + _VS16 + "?" for key in sorted(LEGACY_EMOJI_TAGS, key=len, reverse=True)
    )
)


@dataclass
class EmojiConversion:
    text: str
    # 変換した絵文字の説明（「😊→[cheerful]」の形）。表示用で、重複は除く。
    converted: list[str] = field(default_factory=list)
    # 対応するタグが無く削除した絵文字のラベル。
    dropped: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.converted or self.dropped)

    def describe(self) -> str:
        parts = []
        if self.converted:
            parts.append("絵文字をタグへ変換しました: " + "、".join(self.converted))
        if self.dropped:
            parts.append("対応するタグが無いため削除しました: " + "、".join(self.dropped))
        return " / ".join(parts)


def convert_emoji_to_tags(text: str | None) -> EmojiConversion:
    """``text`` の旧絵文字を v5 のタグに置き換える。絵文字が無ければ ``text`` をそのまま返す。"""
    source = text or ""
    converted: list[str] = []
    dropped: list[str] = []

    def replace(match: re.Match) -> str:
        key = match.group().replace(_VS16, "")
        label, tag = LEGACY_EMOJI_TAGS[key]
        if tag is None:
            if label not in dropped:
                dropped.append(label)
            return ""
        note = f"{match.group().replace(_VS16, '')}→[{tag}]"
        if note not in converted:
            converted.append(note)
        return f"[{tag}]"

    return EmojiConversion(_PATTERN.sub(replace, source), converted, dropped)
