"""仅在本次 Musubi 子进程中适配本地分词器和逐张推理。"""

import json
import os
import random
import runpy
import sys
from contextlib import contextmanager
from copy import copy
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def local_tokenizer(source: Path):
    # 部分 AutoDL 公共模型使用新版 Transformers 的列表格式。训练环境
    # 需要 additional_special_tokens，不能修改只读公共模型文件。
    config = json.loads((source / "tokenizer_config.json").read_bytes())
    if not isinstance(config.get("extra_special_tokens"), list):
        yield source
        return
    config["additional_special_tokens"] = config.pop("extra_special_tokens")
    with TemporaryDirectory(prefix="krea-tokenizer-") as tmp:
        folder = Path(tmp)
        for filename in (
            "tokenizer.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
            "chat_template.json",
        ):
            path = source / filename
            if path.is_file():
                (folder / filename).symlink_to(path.resolve())
        (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
        yield folder


def sequential(generate, args, *models):
    """复用一次加载的模型，限制同时驻留在显卡上的图片数量。"""
    if args.seed is None:
        args.seed = random.randrange(2**32)
    single = copy(args)
    single.num_images = 1
    images = []
    for index in range(args.num_images):
        print(f"正在生成第 {index + 1}/{args.num_images} 张", flush=True)
        single.seed = args.seed + index
        images.extend(generate(single, *models))
    return images


def cache_prompt(encode):
    """A batch only changes the seed. Keep one set of text embeddings per job."""

    @lru_cache(maxsize=1)
    def cached(encoder, prompts, negatives, cfg, device):
        return encode(encoder, list(prompts), list(negatives), cfg, device)

    def reused(encoder, prompts, negatives, cfg, device):
        return cached(encoder, tuple(prompts), tuple(negatives), cfg, device)

    return reused


def main() -> None:
    from musubi_tuner.krea2 import krea2_utils

    tokenizer = Path(sys.argv.pop(1))
    stage = sys.argv.pop(1)
    with local_tokenizer(tokenizer) as folder:
        krea2_utils.load_krea2_text_encoder = partial(
            krea2_utils.load_krea2_text_encoder, tokenizer_repo=str(folder)
        )
        if stage == "describe":
            from reference import describe

            source, weights, aspects, strength = sys.argv[1:]
            caption = describe(source, folder, weights, aspects, int(strength))
            print("[KREA-CAPTION] " + caption, flush=True)
        elif stage == "generate":
            from musubi_tuner import krea2_generate_image as inference

            if os.environ.get("KREA_REFERENCE"):
                from reference import image_sampler

                inference.sample = image_sampler(
                    Path(os.environ["KREA_REFERENCE"]),
                    int(os.environ["KREA_STRENGTH"]),
                    os.getenv("KREA_SUBJECT_PRIORITY") == "1",
                )
            if os.environ.get("KREA_HIRES_SCALE"):
                from reference import hires_sampler

                inference.sample = hires_sampler(
                    inference.sample,
                    float(os.environ["KREA_HIRES_SCALE"]),
                    int(os.environ["KREA_HIRES_STEPS"]),
                    int(os.environ["KREA_HIRES_START_STEP"]),
                )
            inference.encode = cache_prompt(inference.encode)
            inference.generate = partial(sequential, inference.generate)
            inference.main()
        else:
            if stage == "train" and os.getenv("KREA_EPOCH_FLAG"):
                from epoch_control import enable_epoch_stop

                try:
                    from musubi_tuner.training.trainer_base import NetworkTrainer

                    enable_epoch_stop(NetworkTrainer, Path(os.environ["KREA_EPOCH_FLAG"]))
                except (ImportError, OSError, TypeError, AttributeError, NameError, SyntaxError) as exc:
                    print(f"[KREA] 当前训练器不支持按轮停止，继续常规训练 ({type(exc).__name__})", flush=True)
            module = {"cache": "krea2_cache_text_encoder_outputs", "train": "krea2_train_network"}[stage]
            runpy.run_module(f"musubi_tuner.{module}", run_name="__main__")


if __name__ == "__main__":
    main()
