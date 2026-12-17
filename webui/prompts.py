"""Build training captions without overwriting the user's per-image text files."""

import re

from fastapi import HTTPException
from pydantic import BaseModel, Field


def tags(*parts):
    return [word.strip() for part in parts for word in re.split(r"[,，、\n]", part) if word.strip()]


def merge(*parts, omit=()):
    seen = {word.casefold() for word in omit}
    result = []
    for word in tags(*parts):
        if word.casefold() not in seen:
            seen.add(word.casefold())
            result.append(word)
    return ", ".join(result)


class PromptSettings(BaseModel):
    trigger_word: str = ""
    character_enabled: bool = False
    gender: str = ""
    age: str = ""
    character_type: str = ""
    face: str = ""
    mood: str = ""
    features: str = ""
    custom_prompt: str = ""
    fixed_traits: str = ""
    variable_traits: str = ""
    manual_prompt: str = ""
    sample_enabled: bool = False
    sample_scenes: str = ""
    sample_interval: int = Field(0, ge=0, le=200)
    sample_seed: int | None = Field(None, ge=0, le=4294967295)

    def global_caption(self):
        if not self.character_enabled:
            return ""
        if self.fixed_traits.strip() and not self.trigger_word.strip():
            raise HTTPException(400, "使用固定特征时请填写触发词")
        fixed = tags(self.fixed_traits)
        if {s.casefold() for s in fixed}.intersection(s.casefold() for s in tags(self.variable_traits)):
            raise HTTPException(400, "同一个特征请只选固定或可变其中一种")
        traits = self.manual_prompt.strip() or self.trait_description()
        return merge(self.trigger_word, merge(traits, self.variable_traits, omit=fixed))

    def trait_description(self):
        age = self.age.strip()
        if age.isdecimal():
            age += "岁"
        return merge(
            self.gender, age, self.character_type, self.face, self.mood, self.features, self.custom_prompt
        )

    def compose(self, images):
        if not self.character_enabled:
            return images
        common = self.global_caption()
        return [
            dict(im, caption=merge(common, merge(im["caption"], omit=tags(self.fixed_traits)))) for im in images
        ]

    def samples(self, plan, fallback):
        turbo = bool(plan["turbo_dit_path"])
        if not (self.sample_enabled or turbo):
            return []
        scenes = [s.strip() for s in self.sample_scenes.splitlines() if s.strip()] or [""]
        if len(scenes) > 6:
            raise HTTPException(400, "测试场景最多 6 行")
        if self.sample_interval > plan["epochs"]:
            raise HTTPException(400, "测试间隔不能超过训练总轮数")
        prefix = self.trigger_word.strip()
        seed = self.sample_seed if self.sample_seed is not None else plan["seed"]
        return [
            dict(
                prompt=merge(prefix, scene) or fallback,
                width=plan["res"],
                height=plan["res"],
                seed=seed,
                sample_steps=8 if turbo else 24,
                cfg_scale=1.0 if turbo else 5.5,
                **({} if turbo else {"negative_prompt": ""}),
            )
            for scene in scenes
        ]
