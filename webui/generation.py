"""Resolve trained LoRA triggers and keep reference hints subordinate to the target."""

import re
from pathlib import Path


def trained_triggers(history):
    """Match the output stem, including retrains. Never guess from a model's name."""
    known = {}
    for entry in history:
        config = entry.get("config")
        name = entry.get("output_name") or entry.get("project")
        if not isinstance(config, dict) or not isinstance(name, str) or not name:
            continue
        word = config.get("trigger_word")
        if isinstance(word, str):
            # Two old runs with no explicit output stem can be ambiguous.
            known.setdefault(name, set()).add(word.strip())
    return {name: next(iter(words)) for name, words in known.items() if len(words) == 1}


def trigger_for(identifier, known):
    source, _, filename = identifier.partition(":")
    if source != "output":
        return ""
    stem = Path(filename).stem
    return known.get(stem, known.get(re.sub(r"-\d{6}$", "", stem), ""))


def with_triggers(prompt, adapters, known):
    words = []
    for item in adapters:
        word = trigger_for(item.id, known) if item.trigger_word is None else item.trigger_word.strip()
        if (
            not word
            or not item.strength
            or re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", prompt, re.IGNORECASE)
        ):
            continue
        if word.casefold() not in {w.casefold() for w in words}:
            words.append(word)
    return ", ".join(filter(None, [*words, prompt]))


# Skip a reference category if the target already gives that instruction.
# Filter the returned phrases as well, since Qwen may mention unrequested details.
OVERRIDES = {
    "expression": r"\b(?:smil\w*|grin\w*|laugh\w*|crying|frown\w*|expression|mouth|serious|angry|sad|happy)\b|笑|表情|闭嘴|哭|生气",
    "clothing": r"\b(?:wear\w*|dress\w*|clothing|outfit|knitwear|sweater|cardigan|coat|shirt|blouse|skirt|jacket|uniform|hoodie|suit|scarf|gown|pants)\b|穿|服装|衣|裙|毛衫|外套|针织|制服",
    "background": r"\b(?:background|scene|forest|woods|indoors|outdoors|beach|street|park|city|mountains?|sky|garden|cafe|room|studio)\b|背景|场景|森林|树林|室内|室外|海边|街道|公园|雪地",
    "style": r"\b(?:anime|manga|illustration|watercolor|photograph\w*|photorealis\w*|painting|shading|style)\b|画风|动漫|日漫|插画|写实|摄影|水彩",
    "composition": r"\b(?:full[ -](?:length|body)|half[ -]body|close[ -]?up|wide shot|waist[ -]up)\b|全身|特写|半身|远景|近景",
    "angle": r"\b(?:eye[ -]level|(?:low|high)[ -]angle|overhead|aerial|from (?:above|below))\b|俯视|仰视|平视|俯拍|仰拍",
}
IDENTITY = r"\b(?:hair\w*|brunette|blond\w*|eyes?(?![ -]level)|iris\w*|eyelashes|skin|complexion|face shape|earrings?|choker|necklace|lipstick|makeup|age[ds]?|years?[ -]old)\b|头发|发色|眼睛|瞳色|肤色|脸型|年龄|耳环|项链"


def reference_aspects(aspects, prompt, priority):
    selected = list(dict.fromkeys(aspects))
    if not priority:
        return selected
    return [
        key for key in selected if key not in OVERRIDES or not re.search(OVERRIDES[key], prompt, re.IGNORECASE)
    ]


GEOMETRY = {
    "pose": r"\b(?:arms?|legs?|hands?|pose|posture|head|body|gestur\w*|feet|knees?|torso|shoulders?|lean\w*|stand\w*|kneel\w*|sit\w*|lying|turn\w*|facing|bend\w*|look\w*|gaze|walk\w*|run\w*|jump\w*|tilt\w*)\b",
    "composition": r"\b(?:shot|fram\w*|crop\w*|compos\w*|close[ -]?up|portrait|center\w*|centre\w*|foreground|left|right|upper|lower|middle|thirds|symmetr\w*|full[ -]body|bust)\b",
    "angle": r"\b(?:camera|angle|eye[ -]level|view\w*|perspective|tilt\w*|overhead|profile|three[ -]quarter\w*|above|below|frontal|backlit|aerial)\b",
}


def filter_caption(caption, selected, target=""):
    if caption.strip(" .").upper() == "NONE":
        return ""
    blocked = [IDENTITY, *(pattern for key, pattern in OVERRIDES.items() if key not in selected)]
    if re.search(r"\b(?:standing|sitting|seated|kneeling|lying)\b|站立|坐着|跪着|躺着", target, re.IGNORECASE):
        blocked.append(r"\b(?:standing|sitting|seated|kneeling|lying)\b")
    geometry_only = set(selected) <= GEOMETRY.keys()
    phrases = []
    for part in re.split(r"[,;。；，]|(?<=\.)\s+", caption):
        part = part.strip(" .")
        if not part or any(re.search(pattern, part, re.IGNORECASE) for pattern in blocked):
            continue
        if geometry_only and not any(re.search(GEOMETRY[key], part, re.IGNORECASE) for key in selected):
            continue
        phrases.append(part)
    return ", ".join(phrases)
