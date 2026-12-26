"""图像来源：相机、视频、图片、文件夹、RTSP。

所有来源实现同一接口，由采集线程调用。来源对象本身不创建线程。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ..core.imgio import imread, list_images


class SourceError(RuntimeError):
    """来源无法打开或读取。"""


class Source:
    kind = "none"
    live = False  # 实时来源断线后重连，且允许丢弃旧帧
    seekable = False

    def __init__(self) -> None:
        self.name = ""
        self.fps = 0.0
        self.count = 0  # 总帧数，未知为 0
        self.size = (0, 0)

    def open(self) -> None:
        raise NotImplementedError

    def read(self) -> tuple[np.ndarray, float] | None:
        """返回（图像, 时间戳秒）。文件类来源返回 None 表示结束，实时来源表示读取失败。"""
        raise NotImplementedError

    def close(self) -> None:
        pass

    def seek(self, index: int) -> None:
        pass

    def position(self) -> int:
        """下一帧的序号。"""
        return 0

    def spec(self) -> dict:
        """可写入项目文件的描述，与 create_source 互逆。"""
        return {"kind": self.kind}


class _CaptureSource(Source):
    cap: cv2.VideoCapture | None = None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class CameraSource(_CaptureSource):
    kind = "camera"
    live = True

    PROPS = {
        "exposure": cv2.CAP_PROP_EXPOSURE,
        "brightness": cv2.CAP_PROP_BRIGHTNESS,
        "contrast": cv2.CAP_PROP_CONTRAST,
    }

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: float = 30,
                 controls: dict[str, float] | None = None):
        super().__init__()
        self.index, self.width, self.height, self.req_fps = index, width, height, fps
        self.controls = dict(controls or {})
        self.name = f"相机 {index}"

    def open(self) -> None:
        # Windows 上 DirectShow 打开快且支持曝光控制，失败时再试 MSMF
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            # MJPG 必须先于分辨率设置，否则 USB 带宽会把 720p 限制在 10 FPS 左右
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.req_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None:
                self.cap = cap
                self.size = (frame.shape[1], frame.shape[0])
                self.fps = cap.get(cv2.CAP_PROP_FPS) or self.req_fps
                for key, value in self.controls.items():
                    self.set_control(key, value)
                return
            cap.release()
        raise SourceError(f"无法打开相机 {self.index}：设备不存在、被其他程序占用，或系统未授予相机权限")

    def set_control(self, key: str, value: float | None) -> bool:
        """设置曝光/亮度/对比度。返回驱动是否接受；value 为 None 表示恢复自动曝光。"""
        if key == "exposure":
            if value is None:
                self.controls.pop(key, None)
                return bool(self.cap and self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75))
            if self.cap:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        if value is None:
            return False
        self.controls[key] = float(value)
        return bool(self.cap and self.cap.set(self.PROPS[key], float(value)))

    def get_control(self, key: str) -> float | None:
        return self.cap.get(self.PROPS[key]) if self.cap else None

    def read(self) -> tuple[np.ndarray, float] | None:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return (frame, time.monotonic()) if ok and frame is not None else None

    def spec(self) -> dict:
        return {"kind": self.kind, "index": self.index, "width": self.width, "height": self.height,
                "fps": self.req_fps, "controls": self.controls}


class RtspSource(_CaptureSource):
    kind = "rtsp"
    live = True

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        # 界面与日志中不显示账号密码
        self.name = "RTSP " + (url.rsplit("@", 1)[-1] if "@" in url else url.split("://", 1)[-1])

    def open(self) -> None:
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"无法连接视频流：{self.name}")
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self) -> tuple[np.ndarray, float] | None:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return (frame, time.monotonic()) if ok and frame is not None else None

    def spec(self) -> dict:
        return {"kind": self.kind, "url": self.url}


class VideoSource(_CaptureSource):
    kind = "video"
    seekable = True

    def __init__(self, path: str | Path, loop: bool = False):
        super().__init__()
        self.path, self.loop = Path(path), loop
        self.name = self.path.name
        self._next = 0
        self._time_base = 0.0

    def open(self) -> None:
        if not self.path.exists():
            raise SourceError(f"视频文件不存在：{self.path}")
        cap = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"无法解码视频：{self.path.name}")
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._next = 0

    def read(self) -> tuple[np.ndarray, float] | None:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok and self.loop and self._next > 0:
            # 循环播放时让时间继续递增，避免测速与计数出现倒退
            self._time_base += self._next / self.fps
            self.seek(0)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        stamp = self._time_base + self._next / self.fps
        self._next += 1
        return frame, stamp

    def seek(self, index: int) -> None:
        if self.cap is None:
            return
        index = max(0, min(index, max(0, self.count - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        self._next = index

    def position(self) -> int:
        return self._next

    def spec(self) -> dict:
        return {"kind": self.kind, "path": str(self.path), "loop": self.loop}


class ImageSource(Source):
    """单张图片或一组图片，逐张输出一次。"""

    kind = "images"
    seekable = True

    def __init__(self, paths: list[str | Path], folder: str | Path | None = None):
        super().__init__()
        self.paths = [Path(p) for p in paths]
        self.folder = Path(folder) if folder else None
        self.name = self.folder.name if self.folder else (self.paths[0].name if self.paths else "图片")
        self._next = 0
        self.fps = 2.0 if len(self.paths) > 1 or folder else 0.0
        self.last_path: Path | None = None
        self.skipped: list[Path] = []

    @classmethod
    def from_folder(cls, folder: str | Path) -> ImageSource:
        return cls([], folder)

    def open(self) -> None:
        if self.folder is not None:
            if not self.folder.is_dir():
                raise SourceError(f"文件夹不存在：{self.folder}")
            self.paths = list_images(self.folder)
        if not self.paths:
            raise SourceError("没有找到可用的图片")
        self.count, self._next = len(self.paths), 0
        self.skipped.clear()
        for path in self.paths:
            first = imread(path)
            if first is not None:
                self.size = (first.shape[1], first.shape[0])
                return
        raise SourceError("图片无法读取：文件损坏或格式不受支持")

    def read(self) -> tuple[np.ndarray, float] | None:
        while self._next < len(self.paths):
            path = self.paths[self._next]
            image = imread(path)
            self._next += 1
            if image is not None:
                self.last_path = path
                return image, float(self._next - 1)
            self.skipped.append(path)
        return None

    def seek(self, index: int) -> None:
        self._next = max(0, min(index, len(self.paths) - 1))

    def position(self) -> int:
        return self._next

    def spec(self) -> dict:
        if self.folder:
            return {"kind": "folder", "path": str(self.folder)}
        return {"kind": self.kind, "paths": [str(p) for p in self.paths]}


def create_source(spec: dict) -> Source:
    kind = spec.get("kind")
    if kind == "camera":
        return CameraSource(int(spec.get("index", 0)), int(spec.get("width", 1280)),
                            int(spec.get("height", 720)), float(spec.get("fps", 30)), spec.get("controls"))
    if kind == "video":
        return VideoSource(spec["path"], bool(spec.get("loop", False)))
    if kind == "images":
        return ImageSource(spec["paths"])
    if kind == "folder":
        return ImageSource.from_folder(spec["path"])
    if kind == "rtsp":
        return RtspSource(spec["url"])
    raise SourceError(f"未知的图像来源类型：{kind}")


def discover_cameras(max_index: int = 6) -> list[dict]:
    """逐个尝试打开相机编号，返回真正能出图的设备。耗时操作，须在后台线程调用。"""
    found: list[dict] = []
    if sys.platform.startswith("linux"):
        indices = [i for i in range(max_index) if Path(f"/dev/video{i}").exists()]
    else:
        indices = list(range(max_index))
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    for index in indices:
        cap = cv2.VideoCapture(index, backend)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    found.append({"index": index, "width": frame.shape[1], "height": frame.shape[0]})
        finally:
            cap.release()
    return found
