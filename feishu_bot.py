from __future__ import annotations

import json
import logging
import queue
import threading
from collections import deque
from pathlib import Path
from typing import Any

import lark_oapi as lark
from lark_oapi.api.im.v1 import (
    CreateImageRequest,
    CreateImageRequestBody,
    CreateMessageRequest,
    CreateMessageRequestBody,
    P2ImMessageReceiveV1,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)
from lark_oapi.event.callback.model.p2_card_action_trigger import (
    P2CardActionTrigger,
    P2CardActionTriggerResponse,
)

from agent import AgentReply, handle_card_action, handle_user_message
from config import FEISHU_APP_ID, FEISHU_APP_SECRET, LOGS_DIR
from memory_store import update_bot_state

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "bot.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("apple-notes-agent")

_seen_ids: deque[str] = deque(maxlen=500)
_seen_lock = threading.Lock()
_task_queue: queue.Queue[dict[str, Any]] = queue.Queue()
_api_client: lark.Client | None = None


def _get_api_client() -> lark.Client:
    global _api_client
    if _api_client is None:
        if not FEISHU_APP_ID or not FEISHU_APP_SECRET:
            raise RuntimeError("请先在 .env 中填写 FEISHU_APP_ID 和 FEISHU_APP_SECRET。")
        _api_client = (
            lark.Client.builder()
            .app_id(FEISHU_APP_ID)
            .app_secret(FEISHU_APP_SECRET)
            .log_level(lark.LogLevel.WARNING)
            .build()
        )
    return _api_client


def upload_image(image_path: str | Path) -> str | None:
    """Upload a local PNG/JPG chart to Feishu and return its image_key (requires im:resource permission)."""
    p = Path(image_path)
    if not p.exists():
        logger.warning("Image path does not exist: %s", p)
        return None
    client = _get_api_client()
    try:
        with p.open("rb") as f:
            req = (
                CreateImageRequest.builder()
                .request_body(
                    CreateImageRequestBody.builder()
                    .image_type("message")
                    .image(f)
                    .build()
                )
                .build()
            )
            resp = client.im.v1.image.create(req)
        if not resp.success():
            logger.warning(
                "Feishu image upload failed (code=%s msg=%s). Check im:resource permission.",
                resp.code,
                resp.msg,
            )
            return None
        return resp.data.image_key if resp.data else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Exception uploading image to Feishu: %s", exc)
        return None


def build_card_content(
    title: str,
    markdown_body: str,
    color: str = "blue",
    actions: list[dict[str, Any]] | None = None,
    image_key: str | None = None,
) -> str:
    """Build Feishu Interactive Card JSON (supports embedded image + markdown + interactive buttons)."""
    elements: list[dict[str, Any]] = []
    if image_key:
        elements.append(
            {
                "tag": "img",
                "img_key": image_key,
                "alt": {"tag": "plain_text", "content": title[:100]},
                "mode": "fit_horizontal",
                "preview": True,
            }
        )

    elements.append({"tag": "markdown", "content": markdown_body[:12000]})

    if actions:
        btn_elements: list[dict[str, Any]] = []
        for act in actions[:4]:
            raw_val = act.get("value") or {}
            flat_val = {str(k): str(v) for k, v in raw_val.items() if v is not None}
            btn_elements.append(
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": str(act.get("text", "操作"))[:40]},
                    "type": str(act.get("type", "default")),
                    "value": flat_val,
                }
            )
        if btn_elements:
            elements.append({"tag": "action", "actions": btn_elements})

    card = {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": color,
            "title": {"tag": "plain_text", "content": title[:100]},
        },
        "elements": elements,
    }
    return json.dumps(card, ensure_ascii=False)


def _prepare_card_payload(reply: AgentReply) -> str:
    image_key: str | None = None
    body = reply.body
    if reply.image_path:
        image_key = upload_image(reply.image_path)
        if not image_key:
            body += "\n\n> ⚠️ 图片上传未成功：请在飞书开放平台「权限管理」确认已开通 `im:resource`（上传图片权限）并重新发布版本。"
    return build_card_content(
        title=reply.title,
        markdown_body=body,
        color=reply.color,
        actions=reply.actions,
        image_key=image_key,
    )


def reply_card(
    message_id: str,
    title: str,
    markdown_body: str,
    color: str = "blue",
    actions: list[dict[str, Any]] | None = None,
    image_path: str | None = None,
) -> None:
    reply = AgentReply("card", title, markdown_body, color, actions=actions or [], image_path=image_path)
    reply_agent_reply(message_id, reply)


def reply_text(message_id: str, text: str) -> None:
    req = (
        ReplyMessageRequest.builder()
        .message_id(message_id)
        .request_body(
            ReplyMessageRequestBody.builder()
            .msg_type("text")
            .content(json.dumps({"text": text[:15000]}, ensure_ascii=False))
            .build()
        )
        .build()
    )
    resp = _get_api_client().im.v1.message.reply(req)
    if not resp.success():
        logger.error("Feishu text reply failed: code=%s msg=%s", resp.code, resp.msg)


def reply_agent_reply(message_id: str, reply: AgentReply) -> None:
    if reply.mode != "card":
        reply_text(message_id, reply.body)
        return
    client = _get_api_client()
    card_json = _prepare_card_payload(reply)
    req = (
        ReplyMessageRequest.builder()
        .message_id(message_id)
        .request_body(
            ReplyMessageRequestBody.builder()
            .msg_type("interactive")
            .content(card_json)
            .build()
        )
        .build()
    )
    resp = client.im.v1.message.reply(req)
    if not resp.success():
        logger.warning("Card reply failed (%s: %s), falling back to plain text", resp.code, resp.msg)
        reply_text(message_id, f"{reply.title}\n\n{reply.body}")


def send_message_reply(
    receive_id: str,
    reply: AgentReply,
    receive_id_type: str = "open_id",
) -> bool:
    """Send an AgentReply (card with optional image/buttons, or plain text) to a chat_id or open_id."""
    client = _get_api_client()
    if reply.mode == "card":
        msg_type = "interactive"
        content = _prepare_card_payload(reply)
    else:
        msg_type = "text"
        content = json.dumps({"text": reply.body[:15000]}, ensure_ascii=False)

    req = (
        CreateMessageRequest.builder()
        .receive_id_type(receive_id_type)
        .request_body(
            CreateMessageRequestBody.builder()
            .receive_id(receive_id)
            .msg_type(msg_type)
            .content(content)
            .build()
        )
        .build()
    )
    resp = client.im.v1.message.create(req)
    if not resp.success():
        logger.error(
            "Feishu send failed (%s=%s): code=%s msg=%s",
            receive_id_type,
            receive_id,
            resp.code,
            resp.msg,
        )
        return False
    return True


def send_dm_card(
    open_id: str,
    title: str,
    markdown_body: str,
    color: str = "orange",
    actions: list[dict[str, Any]] | None = None,
    image_path: str | None = None,
) -> bool:
    """Proactively push an interactive card (with optional buttons & image) to a user's Feishu DM."""
    reply = AgentReply("card", title, markdown_body, color, actions=actions or [], image_path=image_path)
    return send_message_reply(open_id, reply, receive_id_type="open_id")


def _worker_loop() -> None:
    while True:
        task = _task_queue.get()
        kind = task.get("kind", "message")
        try:
            if kind == "message":
                message_id = task["message_id"]
                chat_id = task["chat_id"]
                text = task["text"]
                logger.info("Handling query (chat=%s): %s", chat_id[:12], text[:80])
                reply = handle_user_message(text, chat_id=chat_id or "default")
                reply_agent_reply(message_id, reply)
            elif kind == "card_action":
                chat_id = task.get("chat_id") or ""
                open_id = task.get("open_id") or ""
                action_value = task["action_value"]
                logger.info(
                    "Handling card action=%s (chat=%s)",
                    action_value.get("action"),
                    (chat_id or open_id)[:12],
                )
                reply = handle_card_action(action_value, chat_id=chat_id or open_id or "default")
                if chat_id:
                    send_message_reply(chat_id, reply, receive_id_type="chat_id")
                elif open_id:
                    send_message_reply(open_id, reply, receive_id_type="open_id")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Worker failed task=%s", kind)
            if kind == "message" and task.get("message_id"):
                reply_text(task["message_id"], f"⚠️ 处理出错：{exc}")
            elif task.get("chat_id"):
                send_message_reply(
                    task["chat_id"],
                    AgentReply("chat", "", f"⚠️ 卡片操作处理出错：{exc}"),
                    receive_id_type="chat_id",
                )
        finally:
            _task_queue.task_done()


def _on_message_receive(data: P2ImMessageReceiveV1) -> None:
    event = data.event
    if not event or not event.message:
        return

    msg = event.message
    message_id = msg.message_id or ""
    chat_id = msg.chat_id or ""
    sender_open_id = ""
    if event.sender and event.sender.sender_id:
        sender_open_id = event.sender.sender_id.open_id or ""

    with _seen_lock:
        if message_id in _seen_ids:
            return
        _seen_ids.append(message_id)

    if sender_open_id or chat_id:
        logger.info("Incoming message from open_id=%s chat_id=%s", sender_open_id, chat_id)
        state_updates: dict[str, object] = {}
        if chat_id:
            state_updates["last_chat_id"] = chat_id
        if sender_open_id:
            state_updates["last_open_id"] = sender_open_id
        if state_updates:
            update_bot_state(state_updates)

    if msg.message_type != "text":
        reply_text(message_id, "目前请直接发文字提问，或发「回忆」「周报」「看热力图」「看记忆」「帮助」。")
        return

    try:
        content = json.loads(msg.content or "{}")
        text = content.get("text", "")
    except json.JSONDecodeError:
        text = ""

    text = text.replace("@_user_1", "").strip()
    if text:
        _task_queue.put({"kind": "message", "message_id": message_id, "chat_id": chat_id, "text": text})


def _on_card_action(data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
    """
    Handle Feishu interactive card button clicks via Long-Connection WebSocket.
    Always returns a Toast within <100ms (Feishu enforces a strict 3s callback timeout),
    and dispatches LLM/chart work to the background worker thread.
    """
    event = data.event
    if not event or not event.action:
        return P2CardActionTriggerResponse({"toast": {"type": "info", "content": "已收到"}})

    token = getattr(event, "token", "") or ""
    if token:
        with _seen_lock:
            if token in _seen_ids:
                return P2CardActionTriggerResponse({"toast": {"type": "info", "content": "正在处理中…"}})
            _seen_ids.append(token)

    raw_val = event.action.value
    if isinstance(raw_val, str):
        try:
            action_value = json.loads(raw_val)
        except json.JSONDecodeError:
            action_value = {}
    elif isinstance(raw_val, dict):
        action_value = raw_val
    else:
        action_value = {}

    open_id = event.operator.open_id if event.operator else ""
    chat_id = event.context.open_chat_id if event.context else ""
    if chat_id or open_id:
        updates: dict[str, object] = {}
        if chat_id:
            updates["last_chat_id"] = chat_id
        if open_id:
            updates["last_open_id"] = open_id
        update_bot_state(updates)

    act = str(action_value.get("action") or "").strip().lower()

    # Fast local-only action: write directly into user_memory.md (<20ms) and confirm via Toast
    if act == "remember":
        try:
            handle_card_action(action_value, chat_id=chat_id or open_id or "default")
            return P2CardActionTriggerResponse(
                {
                    "toast": {
                        "type": "success",
                        "content": "✅ 已沉淀进 Mac mini 长期记忆（发「看记忆」可查）",
                    }
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Remember card action failed")
            return P2CardActionTriggerResponse({"toast": {"type": "error", "content": f"写入失败：{exc}"}})

    toast_map = {
        "related": "✨ 正在跨时间翻找相关笔记…",
        "refresh_recall": "🎲 正在为你换一批历史碎片…",
        "stats": "📊 正在绘制极简统计热力图…",
        "reset_recall_config": "♻️ 正在恢复默认回忆策略…",
    }
    toast_msg = toast_map.get(act, "已收到，正在处理中…")

    _task_queue.put(
        {
            "kind": "card_action",
            "chat_id": chat_id,
            "open_id": open_id,
            "action_value": action_value,
        }
    )
    return P2CardActionTriggerResponse({"toast": {"type": "info", "content": toast_msg}})


def main() -> None:
    if not FEISHU_APP_ID or not FEISHU_APP_SECRET:
        raise RuntimeError("请先在 .env 中填写 FEISHU_APP_ID 和 FEISHU_APP_SECRET。")

    worker = threading.Thread(target=_worker_loop, daemon=True)
    worker.start()

    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(_on_message_receive)
        .register_p2_card_action_trigger(_on_card_action)
        .build()
    )
    ws_client = lark.ws.Client(
        FEISHU_APP_ID,
        FEISHU_APP_SECRET,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    logger.info("Starting Apple Notes Cognitive Agent v3 via Feishu Long-Connection WebSocket...")
    ws_client.start()


if __name__ == "__main__":
    main()
