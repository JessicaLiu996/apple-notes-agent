from __future__ import annotations

import json
import logging
import queue
import threading
from collections import deque

import lark_oapi as lark
from lark_oapi.api.im.v1 import (
    CreateMessageRequest,
    CreateMessageRequestBody,
    P2ImMessageReceiveV1,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)

from agent import handle_user_message
from config import FEISHU_APP_ID, FEISHU_APP_SECRET, LOGS_DIR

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
_task_queue: queue.Queue[tuple[str, str, str]] = queue.Queue()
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


def _build_card_content(title: str, markdown_body: str, color: str = "blue") -> str:
    card = {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": color,
            "title": {"tag": "plain_text", "content": title},
        },
        "elements": [
            {"tag": "markdown", "content": markdown_body[:12000]},
        ],
    }
    return json.dumps(card, ensure_ascii=False)


def reply_card(message_id: str, title: str, markdown_body: str, color: str = "blue") -> None:
    client = _get_api_client()
    req = (
        ReplyMessageRequest.builder()
        .message_id(message_id)
        .request_body(
            ReplyMessageRequestBody.builder()
            .msg_type("interactive")
            .content(_build_card_content(title, markdown_body, color))
            .build()
        )
        .build()
    )
    resp = client.im.v1.message.reply(req)
    if not resp.success():
        logger.warning("Card reply failed (%s: %s), falling back to plain text", resp.code, resp.msg)
        reply_text(message_id, f"{title}\n\n{markdown_body}")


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


def send_dm_card(open_id: str, title: str, markdown_body: str, color: str = "orange") -> bool:
    """Proactively push an interactive card to a user's Feishu DM by open_id."""
    client = _get_api_client()
    req = (
        CreateMessageRequest.builder()
        .receive_id_type("open_id")
        .request_body(
            CreateMessageRequestBody.builder()
            .receive_id(open_id)
            .msg_type("interactive")
            .content(_build_card_content(title, markdown_body, color))
            .build()
        )
        .build()
    )
    resp = client.im.v1.message.create(req)
    if not resp.success():
        logger.error("Feishu DM card send failed: code=%s msg=%s", resp.code, resp.msg)
        return False
    return True


def _worker_loop() -> None:
    while True:
        message_id, chat_id, text = _task_queue.get()
        try:
            logger.info("Handling query (chat=%s): %s", chat_id[:12], text[:80])
            reply = handle_user_message(text, chat_id=chat_id or "default")
            if reply.mode == "card":
                reply_card(message_id, reply.title, reply.body, reply.color)
            else:
                reply_text(message_id, reply.body)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed handling msg=%s chat=%s", message_id, chat_id)
            reply_text(message_id, f"⚠️ 处理出错：{exc}")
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

    if sender_open_id:
        logger.info("Incoming message from open_id=%s", sender_open_id)

    if msg.message_type != "text":
        reply_text(message_id, "目前请直接发文字提问，或发「回忆」「周报」「看记忆」「帮助」。")
        return

    try:
        content = json.loads(msg.content or "{}")
        text = content.get("text", "")
    except json.JSONDecodeError:
        text = ""

    text = text.replace("@_user_1", "").strip()
    if text:
        _task_queue.put((message_id, chat_id, text))


def main() -> None:
    if not FEISHU_APP_ID or not FEISHU_APP_SECRET:
        raise RuntimeError("请先在 .env 中填写 FEISHU_APP_ID 和 FEISHU_APP_SECRET。")

    worker = threading.Thread(target=_worker_loop, daemon=True)
    worker.start()

    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(_on_message_receive)
        .build()
    )
    ws_client = lark.ws.Client(
        FEISHU_APP_ID,
        FEISHU_APP_SECRET,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    logger.info("Starting Apple Notes Cognitive Agent v2 via Feishu Long-Connection WebSocket...")
    ws_client.start()


if __name__ == "__main__":
    main()
