import datetime
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import cv2


class VideoRecorder(object):
    """
    Simple video record that creates a video from a stream of images.
    """

    def __init__(self, path="./LocoMuJoCo_recordings", tag=None, video_name=None, fps=60, compress=True):
        """
        Constructor.

        Args:
            path: Path at which videos will be stored.
            tag: Name of the directory at path in which the video will be stored. If None, a timestamp will be created.
            video_name: Name of the video without extension. Default is "recording".
            fps: Frame rate of the video.
            compress: Whether to compress the video after recording.
        """

        if tag is None:
            date_time = datetime.datetime.now()
            tag = date_time.strftime("%d-%m-%Y_%H-%M-%S")

        self._path = Path(path)
        self._path = self._path / tag

        self._video_name = video_name if video_name else "recording"
        self._counter = 0

        self._fps = fps

        self._compress = compress
        self._video_writer = None
        self._video_writer_path = None

    def __call__(self, frame):
        """
        Args:
            frame (np.ndarray): Frame to be added to the video (H, W, RGB)
        """
        assert frame is not None

        if self._video_writer is None:
            height, width = frame.shape[:2]
            self._create_video_writer(height, width)

        self._video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def _create_video_writer(self, height, width):

        name = self._video_name
        if self._counter > 0:
            name += f"-{self._counter}.mp4"
        else:
            name += ".mp4"

        self._path.mkdir(parents=True, exist_ok=True)

        path = self._path / name

        self._video_writer_path = str(path)
        self._video_writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc('m', 'p', '4', 'v'),
                                             self._fps, (width, height))
        if not self._video_writer.isOpened():
            self._video_writer = None
            raise RuntimeError(
                f"Could not open an MP4 video writer for {path}. Check that OpenCV has a video codec backend."
            )

    def stop(self):
        if self._video_writer is None:
            return self._video_writer_path

        self._video_writer.release()
        self._video_writer = None
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            # destroyAllWindows may be unavailable in headless OpenCV builds.
            pass

        # compress video
        if self._compress and self._video_writer_path and os.path.isfile(self._video_writer_path):
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                warnings.warn(
                    "ffmpeg was not found on PATH; keeping the original OpenCV video without compression: "
                    f"{self._video_writer_path}",
                    RuntimeWarning,
                )
            else:
                tmp_file = str(self._path / "tmp_") + self._video_name + ".mp4"
                try:
                    subprocess.run(
                        [
                            ffmpeg,
                            "-i", self._video_writer_path,
                            "-c:v", "libx264",
                            "-profile:v", "baseline",
                            "-preset", "fast",
                            "-crf", "23",
                            "-an",
                            "-r", "30",
                            "-y",
                            tmp_file,
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                        check=True,
                    )
                    if not os.path.isfile(tmp_file) or os.path.getsize(tmp_file) == 0:
                        raise RuntimeError("ffmpeg completed without producing a non-empty output file")
                    os.replace(tmp_file, self._video_writer_path)
                    print("Successfully compressed recorded video and saved at: ", self._video_writer_path)
                except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
                    if os.path.exists(tmp_file):
                        os.remove(tmp_file)
                    detail = getattr(exc, "stderr", None)
                    if detail:
                        detail = detail.strip().splitlines()[-1]
                    warnings.warn(
                        "Video compression failed; keeping the original OpenCV video. "
                        f"Reason: {detail or exc}. File: {self._video_writer_path}",
                        RuntimeWarning,
                    )

        self._counter += 1

        return self._video_writer_path

    @property
    def file_path(self):
        """Path of the current or most recently finalized recording."""
        return self._video_writer_path
