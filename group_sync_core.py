# -*- coding: utf-8 -*-
"""群聊 → 私聊实时记忆桥接核心引擎（零第三方依赖 · 全平台通用）

适用于任意聊天机器人平台（AstrBot / NoneBot2 / Koishi / Telegram / Discord /
WeChat / 自定义 OpenAI/Gemini/DeepSeek 脚本）。

核心机制：
1. 仿生「真人注意力窗口」：
   - 潜水态：Bot 在群里没回消息时，不写入同步记忆（每群仅保留 2 条瞬时预览槽）。
   - 唤醒态：Bot 冒泡回复后，拉入触发消息 + 自身回复，并开启 attention_minutes 分钟注意力窗口。
   - 退场态：超时未再回复自动切回潜水态，停止记录。
2. 强场景标识防记忆混乱：
   - 每条群聊记录带 `[群聊｜群名] [身份]` 显式标签；
   - 私聊注入块带 `【当前会话：私聊】` + `【以下来自群聊，非私聊】` 双重隔离头；
   - 群聊回复可选注入 `【当前会话：群聊｜群名】` 标识，防止 LLM 混淆群聊与私聊记忆或泄露私聊。
3. 严格单向：仅同步给白名单 owner_ids 的私聊，绝不反向将私聊注入群聊。
"""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

DEFAULT_NOISE_RE = re.compile(
    r"^[\s\.,!?。，！？~～\-_…哈呵嘿嘻草6嗯哦啊额喔噢呀嘛呢吧啦]+$",
    re.I,
)


@dataclass
class GroupSyncConfig:
    enabled: bool = True
    owner_ids: set[str] = field(default_factory=set)
    attention_minutes: int = 3
    window_minutes: int = 20
    max_items: int = 8
    min_length: int = 2
    filter_noise: bool = True
    tag_group_context: bool = True
    max_buffer_size: int = 48
    peek_window_sec: int = 90
    max_text_len: int = 200


class GroupSyncEngine:
    """零依赖、平台无关的群聊→私聊实时记忆桥接引擎。"""

    def __init__(self, config: GroupSyncConfig | None = None):
        self.config = config or GroupSyncConfig()
        # (timestamp, group_id, group_label, speaker_tag, text)
        self._memories: deque[tuple[float, str, str, str, str]] = deque(
            maxlen=max(16, int(self.config.max_buffer_size))
        )
        # {group_id: attention_expire_ts}
        self._attention_until: dict[str, float] = {}
        # {group_id: deque[(ts, group_label, speaker_tag, text)]}
        self._peek: dict[str, deque[tuple[float, str, str, str]]] = defaultdict(
            lambda: deque(maxlen=2)
        )

    def update_config(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if not hasattr(self.config, k):
                continue
            if k == "owner_ids":
                v = {str(x).strip() for x in (v or []) if str(x).strip()}
            setattr(self.config, k, v)

    def is_owner(self, user_id: str) -> bool:
        uid = str(user_id or "").strip()
        return bool(uid and uid in self.config.owner_ids)

    def is_noise(self, text: str) -> bool:
        t = (text or "").strip()
        min_len = max(1, int(self.config.min_length or 2))
        if len(t) < min_len:
            return True
        if self.config.filter_noise and DEFAULT_NOISE_RE.match(t):
            return True
        return False

    def in_attention(self, group_id: str, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        return ts < float(self._attention_until.get(str(group_id), 0.0))

    @staticmethod
    def format_group_label(group_id: str, group_name: str = "") -> str:
        """固定绑定不可变群号作为主标识，群名仅作括号辅助提示（改群名也不串台）。"""
        gid = str(group_id or "").strip()
        name = str(group_name or "").strip()[:14]
        if gid and name:
            return f"群聊｜群号:{gid}({name})"
        if gid:
            return f"群聊｜群号:{gid}"
        return f"群聊｜{name}" if name else "群聊"

    def format_speaker(self, user_id: str, sender_name: str = "") -> str:
        """固定绑定不可变账号 ID 作为主标识，昵称仅作括号辅助提示（改昵称也不乱身份）。"""
        uid = str(user_id or "").strip()
        nm = str(sender_name or "").strip()[:16]
        if self.is_owner(uid):
            return f"[主人｜ID:{uid}]" if uid else "[主人]"
        if uid and nm:
            return f"[群友｜ID:{uid}({nm})]"
        if uid:
            return f"[群友｜ID:{uid}]"
        return f"[群友:{nm}]" if nm else "[群友]"

    def _append_memory(
        self, group_id: str, group_label: str, speaker_tag: str, text: str, now: float
    ) -> None:
        clean = (text or "").strip()[: self.config.max_text_len]
        if not clean:
            return
        if self._memories:
            last_ts, last_g, _, last_sp, last_txt = self._memories[-1]
            if (
                last_g == group_id
                and last_sp == speaker_tag
                and last_txt == clean
                and (now - last_ts) < 15
            ):
                return
        self._memories.append((now, group_id, group_label, speaker_tag, clean))

    def _prune_memories(self, now: float | None = None) -> list[tuple[float, str, str, str, str]]:
        ts = time.time() if now is None else now
        win_sec = max(60, int(self.config.window_minutes or 20) * 60)
        cutoff = ts - win_sec
        while self._memories and self._memories[0][0] < cutoff:
            self._memories.popleft()
        return list(self._memories)

    # ── 1. 收到群消息时调用 ──
    def on_group_message(
        self,
        group_id: str,
        user_id: str,
        text: str,
        *,
        group_name: str = "",
        sender_name: str = "",
        now: float | None = None,
    ) -> bool:
        """处理一条群聊消息。返回 True 表示已记入同步记忆，False 表示过滤或仅进预览槽。"""
        if not self.config.enabled:
            return False
        if self.is_noise(text):
            return False
        ts = time.time() if now is None else now
        gid = str(group_id or "").strip()
        glabel = self.format_group_label(gid, group_name)
        speaker = self.format_speaker(user_id, sender_name)
        clean = text.strip()[: self.config.max_text_len]

        if self.in_attention(gid, ts):
            self._append_memory(gid, glabel, speaker, clean, ts)
            return True

        # 潜水态：仅入 2 条瞬时预览槽，不写记忆
        self._peek[gid].append((ts, glabel, speaker, clean))
        return False

    # ── 2. Bot 在群里发出回复时调用 ──
    def on_bot_group_reply(
        self,
        group_id: str,
        reply_text: str,
        *,
        group_name: str = "",
        trigger_user_id: str = "",
        trigger_sender_name: str = "",
        trigger_text: str = "",
        now: float | None = None,
    ) -> int:
        """Bot 在群里冒泡回复时调用。唤醒/续期该群注意力窗口，返回新续期秒数（0 表示未记录）。"""
        if not self.config.enabled:
            return 0
        reply = re.sub(r"&&[^&\s]{1,12}&&", "", str(reply_text or "")).strip()
        if not reply:
            return 0

        ts = time.time() if now is None else now
        gid = str(group_id or "").strip()
        glabel = self.format_group_label(gid, group_name)
        was_active = self.in_attention(gid, ts)

        attn_sec = max(60, int(self.config.attention_minutes or 3) * 60)
        self._attention_until[gid] = ts + attn_sec

        # 从潜水态被唤醒时，把近 peek_window_sec 秒内的触发消息拉入记忆
        if not was_active:
            peek_q = self._peek.get(gid)
            if peek_q:
                for p_ts, p_glabel, p_sp, p_txt in list(peek_q):
                    if (ts - p_ts) <= self.config.peek_window_sec:
                        self._append_memory(gid, p_glabel, p_sp, p_txt, p_ts)
                peek_q.clear()
            elif trigger_text and not self.is_noise(trigger_text):
                sp = self.format_speaker(trigger_user_id, trigger_sender_name)
                self._append_memory(gid, glabel, sp, trigger_text, ts)

        self._append_memory(gid, glabel, "[你(Bot)]", reply, ts)
        return attn_sec

    # ── 3. 私聊请求 LLM 前调用：按唯一账号 ID 区分主人私聊 / 陌生人私聊 ──
    def build_private_prompt(
        self,
        user_id: str,
        *,
        sender_name: str = "",
        now: float | None = None,
    ) -> str:
        """为私聊生成唯一身份场景标识：
        - 白名单主人：注入 `私聊｜主人ID:{uid}`，若有近期群聊记录则附带跨频道参考块；
        - 陌生人私聊：仅注入 `私聊｜陌生人ID:{uid}` 独立边界标识，绝不注入任何群聊或主人内容。
        """
        if not self.config.enabled:
            return ""
        uid = str(user_id or "").strip()
        if not uid:
            return ""

        # 陌生人私聊：唯一绑定陌生人账号 ID，严禁泄露任何群聊或主人信息
        if not self.is_owner(uid):
            if not self.config.tag_group_context:
                return ""
            nm = str(sender_name or "").strip()[:16]
            who = f"陌生人ID:{uid}({nm})" if nm else f"陌生人ID:{uid}"
            return (
                f"【当前会话标识：私聊｜{who}（非主人私聊，注意独立身份边界，切勿泄露主人的任何私聊或群聊内容）】"
            )

        # 主人私聊：唯一绑定主人账号 ID
        header = f"【当前会话标识：私聊｜主人ID:{uid}（仅你与主人，私密频道）】"
        items = self._prune_memories(now)
        if not items:
            return header if self.config.tag_group_context else ""

        max_n = max(1, int(self.config.max_items or 8))
        picked = items[-max_n:]
        lines = []
        for ts, _gid, glabel, speaker, txt in picked:
            hm = time.strftime("%H:%M", time.localtime(ts))
            lines.append(f"- [{hm}] [{glabel}] {speaker}：{txt}")

        return (
            header + "\n"
            "【跨频道参考｜以下为你刚才在群聊中参与过的实时片段，已按不可变群号与账号ID唯一绑定，均发生在群聊而非私聊；"
            "仅供自然衔接，请勿与私聊历史混淆，也绝不要在群聊中提及任何私聊内容】\n"
            + "\n".join(lines)
        )

    # ── 4. 群聊请求 LLM 前调用：生成群聊场景防混淆标识 ──
    def build_group_prompt(self, group_id: str, group_name: str = "") -> str:
        """为群聊生成轻量场景标识，固定绑定群号，防止与私聊记忆混淆或泄密。"""
        if not self.config.enabled or not self.config.tag_group_context:
            return ""
        glabel = self.format_group_label(group_id, group_name)
        return f"【当前会话标识：{glabel}（公开群聊，注意区分场景，切勿泄露任何私聊内容）】"
