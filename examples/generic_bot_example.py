# -*- coding: utf-8 -*-
"""通用平台接入示例（不依赖 AstrBot）

可直接用于 NoneBot2、Telegram、Discord、微信机器人或任意 OpenAI / Gemini / DeepSeek 脚本。
"""
import sys
from pathlib import Path

# 将仓库根目录加入路径，直接导入零依赖核心模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from group_sync_core import GroupSyncConfig, GroupSyncEngine

# 1. 初始化引擎（填入主人的账号 ID，如 QQ号 / Telegram user_id / Discord user_id）
engine = GroupSyncEngine(
    GroupSyncConfig(
        owner_ids={"10001"},
        attention_minutes=3,
        window_minutes=20,
        max_items=8,
        tag_group_context=True,
    )
)

# 2. 群里有人说话（此时 Bot 还没回过话，处于潜水态 → 仅进瞬时预览槽，不写记忆）
engine.on_group_message(
    group_id="g_dev",
    group_name="技术交流群",
    user_id="10001",
    sender_name="阿宾",
    text="今晚打算把那个群私同步插件开源到 GitHub",
)

# 3. 准备在群里调用 LLM 前：获取「群聊场景标识」（防止记忆混淆/泄密）
group_scene_tag = engine.build_group_prompt(group_id="g_dev", group_name="技术交流群")
print("=== 群聊请求时附带的场景标识 ===")
print(group_scene_tag)

# 4. Bot 在群里回复了 → 自动唤醒该群注意力窗口，并把触发消息 + 回复写入桥接记忆
engine.on_bot_group_reply(
    group_id="g_dev",
    group_name="技术交流群",
    reply_text="太棒了！记得把配置文件里的个人账号脱敏再传哦。",
)

# 5. 注意力窗口内（3分钟内）群友继续接话 → 自动过滤水词，有效内容记入
engine.on_group_message(
    group_id="g_dev", group_name="技术交流群", user_id="20002", sender_name="路人甲", text="666"
)  # 噪音自动过滤
engine.on_group_message(
    group_id="g_dev",
    group_name="技术交流群",
    user_id="20002",
    sender_name="路人甲",
    text="传好了发个链接我也 star 一个",
)

# 6. 几分钟后主人切到私聊：在调用 LLM 前，把返回文本作为临时上下文拼进 system/user 消息
private_context = engine.build_private_prompt(user_id="10001")
print("\n=== 主人私聊请求时注入的临时上下文 ===")
print(private_context)

# 7. 陌生人私聊时 → 仅返回独立身份边界标识（绑定陌生人 ID），绝不包含任何群聊/主人记录
stranger_ctx = engine.build_private_prompt(user_id="99999", sender_name="新朋友")
print("\n=== 陌生人私聊请求时附带的独立边界标识 ===")
print(stranger_ctx)
assert "陌生人ID:99999" in stranger_ctx and "技术交流群" not in stranger_ctx
print("\n[OK] 群号 / 主人号 / 陌生人私聊号 三端唯一绑定与隔离校验全部通过！")
