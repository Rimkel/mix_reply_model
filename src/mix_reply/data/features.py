"""只用预览时可见的线索产生逐消息的十维特征。"""

from collections import Counter
import re
import unicodedata

FEATURE_NAMES = (
    "lang_en", "lang_ja", "lang_ko", "lang_zh_cn", "lang_und",
    "recency", "name_mentioned", "name_repeated", "channel_mentioned", "question_mark",
)
_LANGS = ("en", "ja", "ko", "zh-CN", "und")
_ALIASES = {
    "party": ("小队", "队伍", "组队频道"),
    "guild": ("公会", "公會"),
    "lobby": ("大厅", "大廳"),
    "team": ("团队", "团队频道", "队内"),
    "trade": ("交易频道", "交易区"),
    "world": ("世界频道", "世界服"),
}


def _normalize(text: str | None) -> str:
    return unicodedata.normalize("NFKC", text or "").strip().casefold()


def _mentioned(draft: str, name: str) -> bool:
    if not name:
        return False
    if not name.isascii():
        return name in draft
    # “Ann来吧”命中 Ann，“Joanna来吧”不命中。
    return bool(re.search(r"(?<![a-z0-9_])" + re.escape(name) + r"(?![a-z0-9_])", draft))


def message_features(row: dict) -> list[list[float]]:
    draft = _normalize(row["draft"]["text"])
    history = row["context"]
    names = [_normalize(msg.get("speaker_name")) for msg in history]
    counts = Counter(names)
    features = []
    for i, msg in enumerate(history):
        language = msg.get("language")
        if language not in _LANGS:
            language = "und"
        name = names[i]
        channel = _normalize(msg.get("channel"))
        channel_cue = _mentioned(draft, channel) or any(
            alias in draft for alias in _ALIASES.get(channel, ())
        )
        features.append([
            *(float(language == lang) for lang in _LANGS),
            1.0 / (len(history) - i),
            float(_mentioned(draft, name)),
            float(bool(name) and counts[name] > 1),
            float(channel_cue),
            float("?" in _normalize(msg["text"])),
        ])
    return features
