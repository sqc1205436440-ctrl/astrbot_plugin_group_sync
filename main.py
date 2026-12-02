# -*- coding: utf-8 -*-
"""AstrBot 适配器：群聊 → 私聊实时记忆桥接

核心算法位于平台无关模块 `group_sync_core.py`（零第三方依赖），
本文件仅负责将 AstrBot 的事件钩子接到 `GroupSyncEngine`。
"""
from __future__ import annotations

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, register

try:
    from astrbot.core.agent.message import TextPart
except Exception:  # noqa: BLE001
    TextPart = None

try:
    from .group_sync_core import GroupSyncConfig, GroupSyncEngine
except ImportError:
    from group_sync_core import GroupSyncConfig, GroupSyncEngine


@register(
    "astrbot_plugin_group_sync",
    "sqc1205436440-ctrl",
    "群聊→私聊实时记忆桥接（真人注意力窗口 · 群号/主人号/陌生人号三端唯一绑定 · 核心全平台通用）",
    "1.2.2",
    "https://github.com/sqc1205436440-ctrl/astrbot_plugin_group_sync",
)
class GroupSyncPlugin(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context)
        self.config = config or {}
        self.engine = GroupSyncEngine(self._build_core_config())

    def _cfg(self, key: str, default=None):
        try:
            v = self.config.get(key, default)
        except Exception:  # noqa: BLE001
            v = default
        return default if v is None else v

    def _build_core_config(self) -> GroupSyncConfig:
        raw_owners = self._cfg("owner_ids", []) or []
        return GroupSyncConfig(
            enabled=bool(self._cfg("enabled", True)),
            owner_ids={str(x).strip() for x in raw_owners if str(x).strip()},
            attention_minutes=int(self._cfg("attention_minutes", 3) or 3),
            window_minutes=int(self._cfg("window_minutes", 20) or 20),
            max_items=int(self._cfg("max_items", 8) or 8),
            min_length=int(self._cfg("min_length", 2) or 2),
            filter_noise=bool(self._cfg("filter_noise", True)),
            tag_group_context=bool(self._cfg("tag_group_context", True)),
        )

    def _sync_runtime_config(self) -> None:
        """每次回调同步最新配置，支持 WebUI 热修改。"""
        cfg = self._build_core_config()
        self.engine.update_config(
            enabled=cfg.enabled,
            owner_ids=cfg.owner_ids,
            attention_minutes=cfg.attention_minutes,
            window_minutes=cfg.window_minutes,
            max_items=cfg.max_items,
            min_length=cfg.min_length,
            filter_noise=cfg.filter_noise,
            tag_group_context=cfg.tag_group_context,
        )

    @staticmethod
    def _is_group(event: AstrMessageEvent) -> bool:
        return "GroupMessage" in str(getattr(event, "unified_msg_origin", "") or "")

    @staticmethod
    def _is_private(event: AstrMessageEvent) -> bool:
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        return ("FriendMessage" in umo) or ("PrivateMessage" in umo)

    @staticmethod
    def _sender_id(event: AstrMessageEvent) -> str:
        try:
            return str(event.get_sender_id() or "").strip()
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _sender_name(event: AstrMessageEvent) -> str:
        try:
            return str(event.get_sender_name() or "").strip()
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _group_id(event: AstrMessageEvent) -> str:
        try:
            gid = str(event.get_group_id() or "").strip()
            if gid:
                return gid
        except Exception:  # noqa: BLE001
            pass
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        return umo.split("_")[-1] if "_" in umo else umo

    @staticmethod
    def _group_name(event: AstrMessageEvent) -> str:
        try:
            msg_obj = getattr(event, "message_obj", None)
            grp = getattr(msg_obj, "group", None)
            return str(getattr(grp, "group_name", "") or "").strip()
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _inject_temp_text(req: ProviderRequest, text: str) -> None:
        if not text or TextPart is None:
            return
        part = TextPart(text=text)
        mark = getattr(part, "mark_as_temp", None)
        if callable(mark):
            mark()
        req.extra_user_content_parts.append(part)

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def on_group_msg(self, event: AstrMessageEvent):
        self._sync_runtime_config()
        text = str(getattr(event, "message_str", "") or "").strip()
        gid = self._group_id(event)
        gname = self._group_name(event)
        uid = self._sender_id(event)
        sname = self._sender_name(event)
        recorded = self.engine.on_group_message(
            gid, uid, text, group_name=gname, sender_name=sname
        )
        if recorded:
            logger.debug("[group-sync] 注意力窗口内记录 group=%s(%s) uid=%s", gname or gid, gid, uid)

    @filter.on_llm_response()
    async def on_group_reply(self, event: AstrMessageEvent, resp: LLMResponse):
        self._sync_runtime_config()
        if not self._is_group(event):
            return
        reply = str(getattr(resp, "completion_text", "") or "").strip()
        gid = self._group_id(event)
        gname = self._group_name(event)
        attn_sec = self.engine.on_bot_group_reply(
            gid,
            reply,
            group_name=gname,
            trigger_user_id=self._sender_id(event),
            trigger_sender_name=self._sender_name(event),
            trigger_text=str(getattr(event, "message_str", "") or "").strip(),
        )
        if attn_sec > 0:
            logger.info("[group-sync] Bot 在 %s 冒泡回复，注意力窗口续期 %d 秒", gname or gid, attn_sec)

    @filter.on_llm_request()
    async def inject_scene_and_bridge(
        self, event: AstrMessageEvent, req: ProviderRequest
    ):
        self._sync_runtime_config()
        if not self.engine.config.enabled:
            return

        # 群聊场景：注入轻量「当前在群聊」标识，防止记忆混淆或把私聊泄到群里
        if self._is_group(event):
            g_tag = self.engine.build_group_prompt(
                self._group_id(event), self._group_name(event)
            )
            self._inject_temp_text(req, g_tag)
            return

        # 私聊场景：按唯一账号 ID 区分主人私聊（附带群聊桥接）与陌生人私聊（仅独立边界标识，绝不泄群聊/主人内容）
        if self._is_private(event):
            uid = self._sender_id(event)
            p_block = self.engine.build_private_prompt(
                uid, sender_name=self._sender_name(event)
            )
            if p_block:
                self._inject_temp_text(req, p_block)
                if self.engine.is_owner(uid):
                    logger.debug("[group-sync] 已为主人私聊(ID:%s)注入场景标识/近期群聊片段", uid)
                else:
                    logger.debug("[group-sync] 已为陌生人私聊(ID:%s)注入独立边界标识", uid)
