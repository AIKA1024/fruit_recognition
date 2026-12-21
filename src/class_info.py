"""类别定义与展示信息（全项目唯一来源）。

文件夹名（也即模型输出的类别键）使用小写蛇形英文，避免中文路径在不同系统下的编码问题。
"""

CLASSES = [
    "apple_granny_smith",
    "lemon",
    "mandarine",
    "orange",
    "pear",
    "strawberry",
]

DISPLAY = {
    "apple_granny_smith": {"en": "Apple Granny Smith", "zh": "青苹果"},
    "lemon": {"en": "Lemon", "zh": "柠檬"},
    "mandarine": {"en": "Mandarine", "zh": "橘子"},
    "orange": {"en": "Orange", "zh": "橙子"},
    "pear": {"en": "Pear", "zh": "梨"},
    "strawberry": {"en": "Strawberry", "zh": "草莓"},
}

# 与 Fruit-360 原始标签（大小写/空格敏感）的对应关系
SOURCE_LABEL = {
    "apple_granny_smith": "Apple Granny Smith",
    "lemon": "Lemon",
    "mandarine": "Mandarine",
    "orange": "Orange",
    "pear": "Pear",
    "strawberry": "Strawberry",
}

assert set(CLASSES) == set(DISPLAY) == set(SOURCE_LABEL)
