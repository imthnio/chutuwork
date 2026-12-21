"""Offline, one-click prompt polishing for every image / video model.

The workbench runs on private GPU instances where no cloud LLM is guaranteed.
This module therefore keeps the optimizer deterministic and dependency-free:

* Krea 2 (Qwen3-VL text encoder): natural English / tag prompts with quality,
  line-art and lighting polish.
* Anima-Gem (Danbooru / Anima): English comma separated tags. Chinese prompts
  are translated through a bundled anime vocabulary, ``@artist`` tags are kept.
* MiniMax-H3: natural-language storyboards. Chinese stays Chinese and English
  stays English; missing camera / lighting / continuity / sound beats are added.

The vocabulary is intentionally explicit and editable: adding a new phrase is
one ``中文|english tag`` line in the tables below.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field


class OptimizePayload(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    target: Literal["krea", "gem", "h3"] = "krea"
    language: Literal["auto", "zh", "en"] = "auto"


def _table(block: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for raw in block.strip().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        zh, sep, en = line.partition("|")
        zh, en = zh.strip(), en.strip().lower()
        if sep and zh and en:
            table[zh] = en
    return table


# ---------------------------------------------------------------------------
# 二次元常用词表（中文 → Anima / Danbooru 英文标签）
# 值里可以用逗号写多个标签；颜色 + 服饰会自动合并成 white dress 之类。
# ---------------------------------------------------------------------------
WORDS = _table(
    r"""
# —— 人数 / 主体 ——
单人|solo
单人构图|solo focus
双人|2girls
两人|2girls
二人|2girls
三人|3girls
三人的|3girls
多人|multiple girls
群像|group
女孩|1girl
女生|1girl
少女|1girl
女子|1girl
女人|1girl
女性|1girl
小男孩|1boy
男孩|1boy
男生|1boy
少年|1boy
男子|1boy
男人|1boy
男性|1boy
女孩们|multiple girls
少女们|multiple girls
男孩们|multiple boys
少年们|multiple boys
人们|multiple people
一群女孩|multiple girls
一群少女|multiple girls
一个女孩|1girl
一位女孩|1girl
一名女孩|1girl
一个少女|1girl
一位少女|1girl
一名少女|1girl
一个男孩|1boy
一位男孩|1boy
一个少年|1boy
一位少年|1boy
一个女生|1girl
一个男生|1boy
一个女生|1girl
一个女孩|1girl
小女孩|little girl
小男孩|little boy
婴儿|baby
猫|cat
猫咪|cat
小猫|kitten
黑猫|black cat
白猫|white cat
橘猫|orange cat
狗|dog
狗狗|dog
小狗|puppy
狐狸|fox
狐耳|fox ears
狐狸耳朵|fox ears
狐尾|fox tail
狐狸尾巴|fox tail
猫耳|cat ears
猫耳朵|cat ears
猫尾|cat tail
猫尾巴|cat tail
兔耳|rabbit ears
兔耳娘|1girl, rabbit ears
女仆|maid
猫娘|cat girl
猫耳女仆|cat maid
精灵|elf
精灵耳|pointy ears
天使|angel
天使翅膀|angel wings
恶魔|demon
恶魔翅膀|demon wings
恶魔角|demon horns
机器人|robot
机甲|mecha
龙|dragon
龙娘|dragon girl
蝴蝶|butterfly
蝴蝶们|butterflies
鸟|bird
小鸟|bird
飞鸟|bird
鸽子|dove
# —— 头发 ——
# 基础颜色：与后面的服饰 / 道具名词相邻时会自动合并为 white dress、red ribbon 等 Danbooru 标签。
白色|white
黑色|black
红色|red
红色系|red
蓝色|blue
绿色|green
黄色|yellow
紫色|purple
粉色|pink
粉红色|pink
橙色|orange
棕色|brown
茶色|brown
灰色|grey
银色|silver
金色|gold
彩色|colorful
透明|transparent
银发|silver hair
银色头发|silver hair
银色长发|long silver hair
银色短发|short silver hair
银白色头发|silver hair
银白色长发|long silver hair
银白色短发|short silver hair
白发|white hair
白色长发|long white hair
白色短发|short white hair
金发|blonde hair
金色头发|blonde hair
金色长发|long blonde hair
金色短发|short blonde hair
金发碧眼|blonde hair, blue eyes
黑发|black hair
黑色头发|black hair
黑长直|long black hair
黑色长发|long black hair
黑发少女|1girl, black hair
棕发|brown hair
棕色头发|brown hair
茶色头发|brown hair
红发|red hair
红色头发|red hair
红发少女|1girl, red hair
粉发|pink hair
粉色头发|pink hair
蓝发|blue hair
蓝色头发|blue hair
紫发|purple hair
紫色头发|purple hair
绿发|green hair
绿色头发|green hair
橙发|orange hair
橙色头发|orange hair
灰发|grey hair
灰色头发|grey hair
彩色头发|multicolored hair
挑染|multicolored hair
渐变发色|gradient hair
长发|long hair
短发|short hair
中长发|medium hair
双马尾|twintails
单马尾|ponytail
马尾|ponytail
高马尾|high ponytail
侧马尾|side ponytail
丸子头|hair bun
双丸子头|double bun
麻花辫|braided hair
辫子|braid
卷发|curly hair
波浪卷发|wavy hair
直发|straight hair
齐刘海|blunt bangs
刘海|bangs
空气刘海|see-through bangs
呆毛|ahoge
长发飘飘|floating hair
头发随风飘动|floating hair
风中长发|floating hair
# —— 眼睛 / 脸部 ——
红瞳|red eyes
红色眼睛|red eyes
红眼|red eyes
红眸|red eyes
蓝瞳|blue eyes
蓝色眼睛|blue eyes
蓝眼|blue eyes
绿瞳|green eyes
绿色眼睛|green eyes
金瞳|yellow eyes
金色眼睛|yellow eyes
金眼|yellow eyes
紫瞳|purple eyes
紫色眼睛|purple eyes
紫眸|purple eyes
粉瞳|pink eyes
粉色眼睛|pink eyes
棕瞳|brown eyes
棕色眼睛|brown eyes
黑瞳|black eyes
黑色眼睛|black eyes
异色瞳|heterochromia
异瞳|heterochromia
红蓝异色瞳|heterochromia
猫眼|slit pupils
大眼睛|big eyes
长睫毛|long eyelashes
泪痣|mole under eye
虎牙|fangs
尖牙|fangs
雀斑|freckles
眼镜|glasses
红框眼镜|red-framed glasses
墨镜|sunglasses
眼罩|eyepatch
面具|mask
头纱|veil
# —— 表情 ——
微笑|smile
笑着|smiling
笑容|smile
笑|smile
开心|happy
高兴|happy
快乐|happy
愉快|happy
大笑|grin
露齿笑|grin
悲伤|sad
难过|sad
伤心|sad
哭泣|crying
哭|crying
流泪|teary eyes
泪眼|teary eyes
含泪|tears
生气|angry
愤怒|angry
恼怒|annoyed
惊讶|surprised
吃惊|surprised
害羞|blush
脸红|blush
羞涩|shy
面无表情|expressionless
冷静|calm
认真|serious
严肃|serious
俏皮|playful
吐舌|tongue out
吐舌头|tongue out
眨眼|wink
单眼眨眼|wink
皱眉|frown
嘟嘴|pout
张嘴|open mouth
张嘴微笑|smile, open mouth
闭眼|closed eyes
闭眼微笑|smile, closed eyes
眯眼|narrowed eyes
温柔|gentle
温柔微笑|gentle smile
自信|confident
自信的微笑|confident smile
坏笑|smirk
得意|smug
困倦|sleepy
打哈欠|yawn
疑惑|confused
担心|worried
紧张|nervous
害怕|scared
无表情|expressionless
# —— 动作 / 姿势 ——
站立|standing
站着|standing
站|standing
坐着|sitting
坐|sitting
跪着|kneeling
跪|kneeling
躺着|lying
躺|lying
趴着|lying on stomach
蹲着|squatting
蹲下|squatting
走路|walking
行走|walking
散步|walking
跑步|running
奔跑|running
跑|running
跳|jumping
跳跃|jumping
跳起|jumping
飞|flying
飞翔|flying
飞行|flying
漂浮|floating
漂浮在空中|floating in air
转身|turning around
回头|looking back
回头看|looking back
侧身|from side
侧脸|profile
回眸|looking back
看镜头|looking at viewer
看着镜头|looking at viewer
直视镜头|looking at viewer
看向远方|looking away
看向别处|looking away
低头|looking down
抬头|looking up
仰头|head tilted back
歪头|head tilt
摇头|head shake
点头|nodding
伸手|outstretched arm
伸出手|outstretched hand
伸手邀请|inviting
挥手|waving
打招呼|waving
拥抱|hug
抱着|hugging
牵手|handholding
手牵手|handholding
拿着|holding
手持|holding
握着|holding
抱着猫|holding cat
抱猫|holding cat, cat
抱着一只猫|holding cat
拿着书|holding book
看书|reading book
读书|reading book
拿着剑|holding sword
握剑|holding sword
拿着魔杖|holding wand
撑着伞|holding umbrella
打伞|holding umbrella
撑伞|holding umbrella
拿着雨伞|holding umbrella
拿着花|holding flower
拿着花束|holding bouquet
捧着花束|holding bouquet
端着咖啡|holding cup
拿着咖啡|holding cup
喝咖啡|drinking coffee
喝茶|drinking tea
吃东西|eating
吃蛋糕|eating cake
吃苹果|eating apple
弹吉他|playing guitar
弹钢琴|playing piano
唱歌|singing
跳舞|dancing
战斗|fighting
打斗|fighting
施法|casting spell
使用魔法|using magic
睡觉|sleeping
睡着|sleeping
入睡|sleeping
醒来|waking up
坐在椅子上|sitting on chair
坐在长椅上|sitting on bench
坐在窗边|sitting by window
站在窗边|standing by window
站在雪地里|standing in snow
站在花海中|standing in flower field
站在山顶|standing on mountain
站在海边|standing at beach
站在街上|standing on street
靠在墙上|leaning against wall
靠在窗边|leaning by window
躺在草地上|lying on grass
躺在沙滩上|lying on beach
躺在草地上看天空|lying on grass, looking at sky
奔跑的背影|running, from behind
骑自行车|riding bicycle
骑马|riding horse
读书的少女|1girl, reading book
拿着书的少女|1girl, holding book
撑伞的少女|1girl, holding umbrella
回头的少女|1girl, looking back
微笑的少女|1girl, smile
眨眼的少女|1girl, wink
祈祷|praying
祈祷的少女|1girl, praying
弹琴的少女|1girl, playing instrument
雨中漫步|walking in rain
撑着伞在雨中漫步|holding umbrella, walking in rain
在雨中行走|walking in rain
走在雪中|walking in snow
走在樱花树下|walking under cherry blossoms
在跳舞|dancing
在奔跑|running
在微笑|smiling
在看着你|looking at viewer
# —— 服装 / 配饰 ——
校服|school uniform
学生制服|school uniform
水手服|serafuku
和服|kimono
浴衣|yukata
汉服|hanfu
女仆装|maid outfit
女仆制服|maid outfit
连衣裙|dress
裙子|skirt
短裙|miniskirt
百褶裙|pleated skirt
长裙|long skirt
婚纱|wedding dress
礼服|formal dress
旗袍|china dress
外套|jacket
夹克|jacket
大衣|coat
风衣|trench coat
毛衣|sweater
针织衫|sweater
针织毛衣|sweater
卫衣|hoodie
衬衫|shirt
白衬衫|white shirt
短袖衬衫|short-sleeved shirt
T恤|t-shirt
围巾|scarf
红围巾|red scarf
红色围巾|red scarf
领带|necktie
领结|bowtie
蝴蝶结|ribbon
红色蝴蝶结|red ribbon
丝带|ribbon
手套|gloves
白色手套|white gloves
披风|cloak
斗篷|cloak
铠甲|armor
盔甲|armor
丝袜|thighhighs
过膝袜|thighhighs
黑色丝袜|black thighhighs
黑丝|black thighhighs
白丝|white thighhighs
白色丝袜|white thighhighs
长筒袜|thighhighs
短袜|socks
袜子|socks
靴子|boots
长靴|boots
高跟鞋|high heels
鞋子|shoes
皮鞋|leather shoes
运动鞋|sneakers
帽子|hat
宽檐帽|wide-brimmed hat
魔女帽|witch hat
巫师帽|witch hat
贝雷帽|beret
草帽|straw hat
猫耳帽|cat ear hat
发饰|hair ornament
发卡|hairclip
发带|hairband
头饰|hair ornament
耳环|earrings
项链|necklace
吊坠|pendant
手链|bracelet
戒指|ring
王冠|tiara
皇冠|crown
光环|halo
天使光环|halo
翅膀|wings
白色翅膀|white wings
黑色翅膀|black wings
耳机|headphones
头戴式耳机|headphones
耳朵上的耳机|headphones
围裙|apron
腰带|belt
背包|backpack
书包|school bag
手提包|handbag
挎包|shoulder bag
尾巴|tail
毛茸茸的尾巴|fluffy tail
# —— 场景 / 环境 ——
雪地|snow
雪景|snow, winter
雪|snow
下雪|snowing
飘雪|snowing
雪中|in snow
雪地里|in snow
雪花|snowflakes
冬天|winter
冬季|winter
寒冬|winter
春天|spring
春季|spring
春日|spring
夏天|summer
夏季|summer
夏日|summer
秋天|autumn
秋季|autumn
秋日|autumn
金秋|autumn
樱花|crocherry blossoms
樱花树|cherry blossoms, cherry tree
樱花瓣|cherry blossoms, falling petals
樱花飘落|cherry blossoms, falling petals
飘落的花瓣|falling petals
花瓣|petals
花海|flower field
花田|flower field
花园|garden
花|flower
花朵|flowers
花束|bouquet
森林|forest
树林|forest
丛林|jungle
竹子|bamboo
竹林|bamboo forest
山|mountain
山脉|mountains
群山|mountains
山顶|mountain top
山谷|valley
海边|beach
海滩|beach
沙滩|beach
海岸|coast
大海|ocean
海浪|waves
波浪|waves
湖|lake
湖边|lakeside
湖畔|lakeside
湖面|lake
河|river
河边|riverbank
河流|river
瀑布|waterfall
溪流|stream
草原|grassland
草地|grass
草坪|grass
原野|field
天空|sky
蓝天|blue sky
晴空|blue sky
白云|clouds
云|clouds
云海|sea of clouds
晚霞|sunset, clouds
朝霞|sunrise, clouds
星空|starry sky
繁星|stars
银河|milky way
星星|stars
星光|starlight
夜空|night sky
月亮|moon
明月|moon
满月|full moon
新月|crescent moon
月光|moonlight
太阳|sun
日落|sunset
黄昏|sunset
夕阳|sunset
日出|sunrise
朝阳|sunrise
黎明|dawn
清晨|morning
早晨|morning
早上|morning
白天|day
中午|noon
午后|afternoon
傍晚|evening
晚上|night
夜晚|night
夜景|night
深夜|night
午夜|midnight
城市|city
都市|city
城市夜景|city, night
街道|street
街景|street
街头|street
马路|street
小巷|alley
巷子|alley
车站|train station
火车站|train station
电车站|train station
月台|train platform
电车|train
列车|train
火车|train
教室|classroom
学校|school
校园|school
图书馆|library
咖啡馆|cafe
咖啡厅|cafe
咖啡店|cafe
餐厅|restaurant
卧室|bedroom
房间|room
屋子|room
客厅|living room
厨房|kitchen
浴室|bathroom
温泉|onsen
澡堂|bathhouse
神社|shrine
鸟居|torii
教堂|church
城堡|castle
宫殿|palace
废墟|ruins
屋顶|rooftop
天台|rooftop
阳台|balcony
走廊|corridor
楼梯|stairs
桥|bridge
桥上|on bridge
公园|park
游乐园|amusement park
摩天轮|ferris wheel
旋转木马|carousel
商店|store
商店街|shopping district
超市|supermarket
书店|bookstore
办公室|office
医院|hospital
实验室|laboratory
舞台|stage
宇宙|space
太空|space
星球|planet
外太空|outer space
水面|water
水下|underwater
水中|in water
倒影|reflection
水面倒影|water reflection
码头|dock
灯塔|lighthouse
风车|windmill
田野|field
稻田|rice field
麦田|wheat field
油菜花田|rapeseed field
室内|indoors
室内场景|indoors
屋里|indoors
室外|outdoors
户外|outdoors
窗外|outside window
窗边|by window
窗台|window sill
门口|doorway
桌前|at desk
书桌前|at desk
镜子|mirror
镜子前|in front of mirror
雨中|in rain
雨天|rain
下雨|rain
下雨天|rain
雨|rain
大雨|heavy rain
暴雨|heavy rain
毛毛雨|drizzle
雨后|after rain
雨滴|raindrops
雨声|sound of rain
雾|mist
薄雾|mist
雾气|mist
大雾|fog
风|wind
微风|breeze
大风|strong wind
风吹|wind
火焰|flame
火|fire
篝火|bonfire
烟|smoke
烟雾|smoke
蒸汽|steam
热气|steam
# —— 光线 / 色彩 / 画风 ——
阳光|sunlight
日光|sunlight
晴天|sunny day
晨光|morning light
晨曦|morning light
余晖|sunset glow
夕阳余晖|sunset glow
金色光芒|golden light
逆光|backlighting
侧光|sidelighting
顶光|top-down lighting
轮廓光|rim lighting
边缘光|rim lighting
柔光|soft lighting
柔和的光线|soft lighting
柔和光线|soft lighting
暖光|warm lighting
冷光|cool lighting
自然光|natural lighting
自然光线|natural lighting
室内光|indoor lighting
电影感|cinematic
电影感光影|cinematic lighting
电影级光影|cinematic lighting
戏剧性光影|dramatic lighting
光影层次|light and shadow
光影|lighting
丁达尔效应|light rays
光束|light rays
光柱|light rays
体积光|volumetric lighting
神光|god rays
阴影|shadow
影子|shadow
霓虹灯|neon lights
霓虹|neon lights
霓虹灯下|neon lights
发光|glowing
闪耀|sparkle
闪烁|sparkle
光斑|bokeh
散景|bokeh
镜头光晕|lens flare
暗色调|dark
明亮|bright
昏暗|dim lighting
暖色调|warm colors
冷色调|cool colors
色彩丰富|colorful
色彩鲜艳|vibrant colors
高对比度|high contrast
动漫|anime
二次元|anime
日漫|anime
日系|anime
日系插画|anime illustration
二次元插画|anime illustration
插画|illustration
动画风格|anime
水彩|watercolor
水彩画|watercolor
油画|oil painting
厚涂|impasto
赛璐璐|cel shading
赛璐璐上色|cel shading
平涂|flat color
像素画|pixel art
像素风|pixel art
素描|sketch
线稿|lineart
细线稿|delicate lineart
粗线条|thick outlines
写实|realistic
照片|photograph
摄影|photograph
真实感|photorealistic
半写实|semi-realistic
3D|3d
赛博朋克|cyberpunk
蒸汽朋克|steampunk
蒸汽波|vaporwave
复古|retro
复古风|retro
极简主义|minimalism
浮世绘|ukiyo-e
水墨|ink wash painting
水墨画|ink wash painting
国风|chinese style
古风|ancient chinese style
和风|japanese style
哥特风|gothic
奇幻|fantasy
魔法|magic
魔法阵|magic circle
魔法少女|magic girl
唯美|beautiful
梦幻|dreamy
可爱|cute
帅气|handsome
酷|cool
高冷|aloof
优雅|elegant
华丽|gorgeous
清新|fresh
治愈|healing
温馨|warm
浪漫|romantic
唯美梦幻|dreamy
# —— 画质 ——
杰作|masterpiece
名作|masterpiece
最佳画质|best quality
最高画质|best quality
高质量|high quality
高清|high resolution
高分辨率|high resolution
高细节|highly detailed
细节丰富|highly detailed
精细细节|intricate details
精美细节|beautiful detailed
8K|8k
4K|4k
壁纸|wallpaper
电脑壁纸|desktop wallpaper
# —— 构图 / 镜头 ——
特写|close-up
脸部特写|face focus
面部特写|face focus
半身|upper body
半身像|upper body
上半身|upper body
全身|full body
全身像|full body
全身照|full body
远景|wide shot
全景|panoramic
中景|medium shot
近景|close-up
肖像|portrait
肖像照|portrait
俯视|from above
俯拍|from above
高角度|from above
仰视|from below
仰拍|from below
低角度|from below
平视|eye level
正面|straight-on
正面视角|straight-on
侧面视角|from side
背面视角|from behind
背影|from behind
第一人称|first-person view
第一人称视角|first-person view
对称构图|symmetrical composition
居中构图|centered
广角|wide angle
广角镜头|wide angle
鱼眼镜头|fisheye
景深|depth of field
浅景深|shallow depth of field
背景虚化|blurry background
虚化背景|blurry background
背景模糊|blurry background
微距|macro
动态构图|dynamic composition
低机位|from below
过肩视角|over-the-shoulder view
荷兰角|dutch angle
倾斜构图|dutch angle
# —— 道具 / 元素 ——
雨伞|umbrella
伞|umbrella
书本|book
书|book
咖啡|coffee
咖啡杯|coffee cup
茶杯|teacup
蛋糕|cake
草莓蛋糕|strawberry cake
冰淇淋|ice cream
苹果|apple
手机|phone
智能手机|smartphone
剑|sword
长剑|sword
武士刀|katana
刀|katana
枪|gun
手枪|handgun
魔法杖|magic wand
魔杖|wand
权杖|staff
扫帚|broom
飞扫帚|riding broom
灯笼|lantern
红灯笼|red lantern
烟花|fireworks
烟火|fireworks
蜡烛|candle
烛光|candlelight
礼物|present
礼物盒|gift box
气球|balloon
气球束|balloons
纸飞机|paper airplane
风筝|kite
风铃|wind chimes
自行车|bicycle
单车|bicycle
汽车|car
小汽车|car
船|boat
小船|boat
帆船|sailboat
长椅|bench
椅子|chair
沙发|sofa
桌子|table
床|bed
枕头|pillow
窗帘|curtain
镜子? |mirror
钢琴|piano
吉他|guitar
小提琴|violin
耳机? |headphones
"""
)

# Delete typos that intentionally demonstrate tolerant tables? Keep only real keys.
WORDS.pop("镜子? ", None)
WORDS.pop("耳机? ", None)
WORDS["樱花"] = "cherry blossoms"

_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
for _word, _num in _CN_DIGITS.items():
    for _measure in ("个", "位", "名", "只"):
        for _noun, _en in (("女孩", "girl"), ("女生", "girl"), ("少女", "girl"), ("男孩", "boy"), ("男生", "boy"), ("少年", "boy")):
            WORDS[f"{_word}{_measure}{_noun}"] = f"{_num}{_en}" if _num == 1 else f"{_num}{_en}s"
        WORDS[f"{_word}{_measure}猫"] = "cat" if _num == 1 else "cats"
        WORDS[f"{_word}{_measure}小狗"] = "puppy" if _num == 1 else "puppies"

_DROP = {
    "的", "地", "得", "了", "着", "过", "在", "里", "中", "上", "下", "是", "有", "很", "非常", "十分",
    "而且", "并且", "同时", "然后", "正在", "一幅", "一张", "一个", "一种", "画面", "我是", "想要", "请",
    "画", "图画", "照片里", "图片里", "看起来", "显得", "感觉", "风格是", "有着", "拥有", "带", "带有",
}
_MAX_WORD = max(len(word) for word in (*WORDS, *_DROP))
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_WEIGHTED_ARTIST = re.compile(
    r"\(\s*@[A-Za-z0-9][A-Za-z0-9_'\-]*(?:[ \t]*\([^()\n]{0,40}\))?\s*:\s*[0-9]+(?:\.[0-9]+)?\s*\)"
)
_PLAIN_ARTIST = re.compile(r"(?<![A-Za-z0-9_@])@[A-Za-z0-9][A-Za-z0-9_'\-]*(?:[ \t]*\([^()\n]{0,40}\))?")
_COLOR_TAGS = {
    "white", "black", "red", "blue", "green", "yellow", "purple", "pink", "orange",
    "brown", "grey", "gray", "silver", "gold", "golden", "blonde", "cyan", "magenta",
}
_COLORABLE = {
    "dress", "skirt", "shirt", "coat", "jacket", "sweater", "hoodie", "ribbon", "scarf",
    "gloves", "boots", "hat", "beret", "witch hat", "maid outfit", "school uniform", "kimono",
    "yukata", "hanfu", "thighhighs", "socks", "shoes", "high heels", "necktie", "bowtie",
    "hairband", "hair ornament", "wings", "cat", "kitten", "dog", "puppy", "fox", "wolf",
    "rabbit", "umbrella", "flower", "flowers", "rose", "roses", "butterfly", "butterflies",
    "bow", "bikini", "swimsuit", "cape", "cloak", "armor", "halo", "lantern",
}


def has_cjk(text: str) -> bool:
    return bool(_CJK.search(text or ""))


def _dedupe(tokens: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        token = re.sub(r"\s+", " ", str(token)).strip(" ,，、;；\n\t")
        if not token:
            continue
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(token)
    return result


def _merge_colors(tokens: list[str]) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(tokens):
        word = tokens[index]
        lowered = word.casefold()
        if lowered in _COLOR_TAGS and index + 1 < len(tokens) and tokens[index + 1].casefold() in _COLORABLE:
            result.append(lowered + " " + tokens[index + 1].casefold())
            index += 2
            continue
        result.append(word)
        index += 1
    return result


def _ascii_tokens(segment: str, *, tags: bool) -> list[str]:
    """Normalize an English / punctuation segment without translating it."""
    out: list[str] = []
    for piece in re.split(r"[,，、;；。.!！?？\n\r\t]+", segment):
        piece = re.sub(r"\s+", " ", piece).strip()
        if not piece:
            continue
        if "@" in piece:
            # Keep @artist and optional ( … :weight ) syntax for artists.normalize_artists.
            out.append(piece.replace("_", " ") if not piece.lstrip("(").startswith("@") else piece)
            continue
        piece = piece.lower()
        if tags:
            piece = re.sub(r"^\(?\s*(?:a|an|the)\s+", "", piece)
            piece = re.sub(r"^1\s+girl$", "1girl", piece)
            piece = re.sub(r"^1\s+boy$", "1boy", piece)
        if piece:
            out.append(piece)
    return out


def _translate(text: str) -> tuple[list[str], list[str]]:
    """Return English tags/phrases and untranslated Chinese chunks."""
    # Protect (@artist:1.2) and @artist before punctuation splitting so decimal
    # weights and artist names survive untouched.
    protected: dict[str, str] = {}

    def protect(match: re.Match) -> str:
        key = f"zxqartist{len(protected)}qxz"
        protected[key] = match.group(0)
        return key

    text = _WEIGHTED_ARTIST.sub(protect, text)
    text = _PLAIN_ARTIST.sub(protect, text)
    tokens: list[str] = []
    unknown: list[str] = []
    index, length = 0, len(text)
    while index < length:
        char = text[index]
        if _CJK.match(char):
            matched = False
            for size in range(min(_MAX_WORD, length - index), 0, -1):
                word = text[index:index + size]
                if word in _DROP:
                    index += size
                    matched = True
                    break
                mapped = WORDS.get(word)
                if mapped is not None:
                    tokens.extend(part.strip() for part in mapped.split(",") if part.strip())
                    index += size
                    matched = True
                    break
            if matched:
                continue
            # Collect an unknown Chinese run up to the next recognizable word / punctuation.
            end = index + 1
            while end < length and _CJK.match(text[end]):
                if any(text[end:end + size] in WORDS or text[end:end + size] in _DROP
                       for size in range(1, min(_MAX_WORD, length - end) + 1)):
                    break
                end += 1
            chunk = text[index:end].strip()
            if chunk and chunk not in _DROP:
                unknown.append(chunk)
            index = end
        else:
            end = index
            while end < length and not _CJK.match(text[end]):
                end += 1
            segment = text[index:end]
            tokens.extend(_ascii_tokens(segment, tags=True))
            index = end
    tokens = [protected.get(token.casefold(), token) for token in tokens]
    return _merge_colors(tokens), unknown


# Krea 2 默认画风：精致现代日系二次元插画（轻盈通透、梦幻逆光、极细彩线、柔光溢散）。
# 这一段同时用于「一键优化」和 Krea 2 画风 LoRA 的默认提示词基线；可整体替换成自己的画风词。
KREA_DEFAULT_STYLE = (
    "refined modern japanese anime illustration, airy translucent dreamy atmosphere, "
    "ultra-fine colored lineart, delicate warm reddish-brown contour outlines, "
    "flat coloring blended with soft semi-thick painting, crisp shadow edges, smooth airbrush gradients, "
    "thin translucent paint layers, light delicate brushwork, "
    "strong dreamy backlighting, luminous glowing rim light, soft bloom, halation, subtle highlight glow, "
    "faint warm pink subsurface scattering along the shadow terminator, "
    "low-saturation pastel palette, restrained warm-cool contrast, muted cool grey-purple shadows, "
    "creamy warm golden lit highlights, shallow depth of field, atmospheric perspective, "
    "heavily blurred background, soft circular bokeh, faint floating light particles, "
    "cool hazy cinematic lighting, masterpiece, best quality, highly detailed"
)

# 用户明确写了这些非日系画风时，不再强塞上面的默认画风。
_KREA_EXPLICIT_OTHER_STYLES = re.compile(
    r"\b(?:photorealistic|photograph|realistic|semi[- ]?realistic|watercolor|oil painting|impasto|"
    r"pixel art|3d render|cyberpunk|steampunk|vaporwave|ink wash|ukiyo[- ]e|gothic|line ?art only|"
    r"monochrome|greyscale|grayscale|comic|western cartoon)\b|写实|真人|照片|摄影|水彩|油画|像素画|水墨|浮世绘|黑白",
    re.IGNORECASE,
)


def _krea(tokens: list[str], unknown: list[str], source_lang: str, original: str = "") -> str:
    if "ultra-fine colored lineart" in original.casefold():
        # 已经优化过：只做规范化和去重，保证反复点击幂等。
        return ", ".join(_dedupe(list(tokens) + (unknown if source_lang == "zh" else [])))
    parts = list(tokens)
    if source_lang == "zh" and unknown:
        parts += unknown
    # 用户已经在英文原文里写了完整画风/光影词时只做规范化，避免风格互相冲淡。
    explicit_style = bool(_KREA_EXPLICIT_OTHER_STYLES.search(original))
    has_style = explicit_style or any(token.casefold() in {
        "watercolor", "oil painting", "impasto", "sketch", "pixel art", "realistic", "photograph",
        "photorealistic", "semi-realistic", "3d", "cyberpunk", "steampunk", "vaporwave", "ink wash painting",
        "ukiyo-e", "flat color", "cel shading", "lineart", "chinese style", "ancient chinese style",
        "gothic", "anime illustration", "dreamy", "cinematic",
    } for token in tokens)
    if not has_style:
        parts.append(KREA_DEFAULT_STYLE)
    else:
        parts.extend(["masterpiece", "best quality", "highly detailed"])
    return ", ".join(_dedupe(parts))


def _gem(tokens: list[str], unknown: list[str]) -> str:
    parts = list(tokens)
    # Anima only reliably understands English tags; keep unknown words at the end
    # so the user can see what was not covered and append an English synonym.
    parts += unknown
    return ", ".join(_dedupe(parts))


_ZH_CAMERA = r"镜头|运镜|特写|近景|中景|远景|全景|广角|俯拍|仰拍|俯视|仰视|航拍|推近|推进|拉远|拉近|摇镜|移动镜头|跟拍|环绕|固定机位|慢动作|升格|转场|分镜|构图"
_ZH_LIGHT = r"光|灯|烛|霓虹|夕阳|日出|日落|朝阳|晨光|余晖|阴影|逆光|侧光|轮廓光|明亮|昏暗|曝光|反射|倒影|色调|色彩"
_ZH_SOUND = r"声|音|对白|台词|旁白|配音|音乐|旋律|歌|说话|开口|喊|笑出声|脚步|呼吸|心跳|风铃|雷"
_ZH_DIALOGUE = r"对白|台词|旁白|配音|说话|开口|喊道|说道|问道|回答|对话|独白|朗诵|唱歌|歌声"
_ZH_SUBTITLE = r"字幕|文字|水印|标题|LOGO|logo"
_ZH_CONSISTENCY = r"一致|连贯|流畅|自然过渡|不变形|不崩|保持一致"


def _h3_zh(text: str) -> str:
    core = re.sub(r"[ \t]+", " ", text).strip().strip("，,。；; ")
    additions: list[str] = []
    if not re.search(_ZH_CAMERA, core):
        additions.append("镜头运动平稳，景别与构图服务动作")
    if not re.search(_ZH_LIGHT, core):
        additions.append("光影层次清晰，主体受光自然")
    if not re.search(_ZH_CONSISTENCY, core):
        additions.append("角色外观与服饰全程一致，动作连贯流畅")
    if not re.search(_ZH_SOUND, core):
        additions.append("环境音与动作音效自然同步")
    if not re.search(_ZH_DIALOGUE, core) and not re.search(r"[“”\"].{1,80}[“”\"]", core):
        additions.append("无对白")
    if not re.search(_ZH_SUBTITLE, core):
        additions.append("无字幕、无水印")
    if not additions:
        return core if core.endswith(("。", "！", "？")) else core + "。"
    return core + "。" + "，".join(additions) + "。"


_EN_CAMERA = r"\b(?:camera|shot|close[- ]?up|wide|medium shot|pan|zoom|dolly|track(?:ing)?|orbit|aerial|angle|framing|focus pull|slow motion|transition|cut)\b"
_EN_LIGHT = r"\b(?:light|lighting|lit|sunlight|sunset|sunrise|glow|glowing|shadow|shadows|neon|candle|moonlight|backlit|backlight|rim light|color palette|tones?)\b"
_EN_SOUND = r"\b(?:sound|audio|music|melody|voice|voices|dialogue|dialog|speech|ambient|ambience|footsteps|breath|breathing|heartbeat|wind chimes|thunder|rain sound)\b"
_EN_DIALOGUE = r"\b(?:dialogue|dialog|speech|talking|speaks?|speaking|says?|saying|narrat\w*|voice[- ]?over|sings?|singing|whispers?|shouts?)\b"
_EN_SUBTITLE = r"\b(?:subtitles?|captions?|text|watermark|logo|title card)\b"
_EN_CONSISTENCY = r"\b(?:consistent|consistency|coherent|smooth(?:ly)?|natural motion|seamless|stable)\b"


def _h3_en(text: str) -> str:
    core = re.sub(r"\s+", " ", text).strip()
    core = core.rstrip(" .")
    additions: list[str] = []
    if not re.search(_EN_CAMERA, core, re.IGNORECASE):
        additions.append("The camera moves smoothly, with framing that supports the action.")
    if not re.search(_EN_LIGHT, core, re.IGNORECASE):
        additions.append("Clear cinematic lighting with natural highlights and depth.")
    if not re.search(_EN_CONSISTENCY, core, re.IGNORECASE):
        additions.append("Consistent character design and smooth, natural motion throughout.")
    if not re.search(_EN_SOUND, core, re.IGNORECASE):
        additions.append("Subtle ambient sound and synchronized action sound effects.")
    if not re.search(_EN_DIALOGUE, core, re.IGNORECASE) and '"' not in core and "“" not in core:
        additions.append("No dialogue.")
    if not re.search(_EN_SUBTITLE, core, re.IGNORECASE):
        additions.append("No subtitles or watermarks.")
    return core + "." + (" " + " ".join(additions) if additions else "")


def optimize_prompt(prompt: str, target: str = "krea", language: str = "auto") -> dict:
    raw = str(prompt or "").replace("\u3000", " ").replace("\r\n", "\n").strip()
    if not raw:
        raise ValueError("empty prompt")
    detected = "zh" if has_cjk(raw) else "en"
    if target not in {"krea", "gem", "h3"}:
        target = "krea"
    if target == "h3":
        # H3 takes natural-language storyboards in both Chinese and English.
        if detected == "zh":
            optimized = _h3_zh(raw)
            summary = "已按 MINIMAX-H3 优化中文分镜：保留原意，补全镜头、光影、角色一致性与声音提示。"
        else:
            optimized = _h3_en(raw)
            summary = "已按 MINIMAX-H3 优化英文分镜：保留原意，补全 camera, lighting, continuity 与声音提示。"
        if len(optimized) > 3000:
            optimized = raw if len(raw) <= 3000 else raw[:3000]
            summary += " 原文已接近 3000 字上限，为避免超限未追加额外提示。"
        return {"ok": True, "target": target, "target_label": "MINIMAX-H3", "source_language": detected,
                "output_language": detected, "optimized": optimized, "unknown": [], "summary": summary}

    tokens, unknown = _translate(raw)
    if target == "gem":
        if not tokens and unknown:
            # Nothing in the bundled vocabulary matched: keep the original text usable.
            optimized = ", ".join(_dedupe([raw, *unknown]))
        else:
            optimized = _gem(tokens, unknown)
        if detected == "zh":
            summary = "已转为 Anima-Gem 英文标签：中文已翻译为 Danbooru 风格标签并去重。"
        else:
            summary = "已按 Anima-Gem 规范英文标签：统一小写、去除冗余并保留 @画师标签。"
        label = "Anima-Gem"
    else:
        optimized = _krea(tokens, unknown, detected, raw)
        if detected == "zh":
            summary = "已转为 Krea 2 英文提示词：中文已翻译，并应用「精致现代日系二次元插画」默认画风（极细彩线、柔光溢散、梦幻逆光、低饱和冷暖对比）。"
        else:
            summary = "已按 Krea 2 优化英文提示词：规范格式，并应用默认的现代日系梦幻光影画风与画质词。"
        label = "Krea 2"
    if detected == "zh" and unknown:
        summary += " 有 " + str(len(unknown)) + " 处词表未收录，已原样保留在末尾，可自行替换为英文。"
    if len(optimized) > 4000:
        cut = optimized[:4000]
        comma = cut.rfind(", ")
        optimized = (cut[:comma] if comma > 3500 else cut).rstrip(" ,")
        summary += " 结果较长，已按 4000 字上限截断。"
    return {"ok": True, "target": target, "target_label": label, "source_language": detected,
            "output_language": "en" if tokens else detected, "optimized": optimized,
            "unknown": unknown, "summary": summary}
