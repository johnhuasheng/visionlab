"""PaddleOCR 工作进程。

PaddlePaddle 与 PyTorch 在 Windows 同一进程内可能加载冲突的动态库，因此单独运行。
协议：标准输入输出上传输“4 字节长度 + JSON 头 + 图像字节”。
"""

from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np


def _read_exact(stream, n: int) -> bytes | None:
    data = b""
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data


def send(stream, header: dict, payload: bytes = b"") -> None:
    head = json.dumps({**header, "size": len(payload)}, ensure_ascii=False).encode("utf-8")
    stream.write(struct.pack("<I", len(head)) + head + payload)
    stream.flush()


def receive(stream) -> tuple[dict, bytes] | None:
    raw = _read_exact(stream, 4)
    if raw is None:
        return None
    head = _read_exact(stream, struct.unpack("<I", raw)[0])
    if head is None:
        return None
    header = json.loads(head)
    payload = _read_exact(stream, header["size"]) if header["size"] else b""
    return None if payload is None else (header, payload)


def main(_args: list[str]) -> int:
    # 第三方库会向 stdout 打印内容，必须把协议通道与之隔离
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    stdin = sys.stdin.buffer
    try:
        from paddleocr import PaddleOCR

        engine = PaddleOCR(lang="ch", use_doc_orientation_classify=False, use_doc_unwarping=False,
                           use_textline_orientation=True, device="cpu", enable_mkldnn=False)
        engine.predict(np.full((64, 256, 3), 255, np.uint8))
    except Exception as exc:
        send(channel, {"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    send(channel, {"ready": True})
    while (message := receive(stdin)) is not None:
        header, payload = message
        try:
            image = np.frombuffer(payload, np.uint8).reshape(header["shape"])
            items = []
            for page in engine.predict(image):
                for text, score, poly in zip(page["rec_texts"], page["rec_scores"], page["rec_polys"], strict=True):
                    items.append([str(text), float(score), np.asarray(poly).astype(float).tolist()])
            send(channel, {"items": items})
        except Exception as exc:
            send(channel, {"error": f"{type(exc).__name__}: {exc}"})
    return 0
