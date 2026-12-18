"""Use the same face scale and JPEG settings for every source."""
import cv2
import numpy as np
from celeb import WORK, combined


def normalize(clips):
    assert len(clips), "No face found"
    out = np.empty_like(clips)
    for i, clip in enumerate(clips):
        for j, frame in enumerate(clip):
            small = cv2.resize(frame[:, :, ::-1], (160, 160), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            assert ok
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            out[i, j] = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    return out


def encode(data):
    import embed
    import moon
    cv2.setNumThreads(1)
    (WORK / "moon").mkdir(exist_ok=True)
    embed.main(data, WORK, normalize)
    moon.main(data, WORK / "moon", normalize)


if __name__ == "__main__":
    encode(combined())
