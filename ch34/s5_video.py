import datasets
import torch
from datasets import load_dataset
from PIL import Image as PILImage
from torchcodec.encoders import VideoEncoder
from torchvision.transforms.v2.functional import pil_to_tensor

import lantern
from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

frames = torch.stack([pil_to_tensor(PILImage.open(p["path"])
                                    .resize((160, 160)))
                      for p in data.photos()])
clip = lantern.work("ch34/video/train/catalog.mp4")
VideoEncoder(frames, frame_rate=2).to_file(str(clip))

vids = load_dataset("videofolder", data_dir=str(clip.parents[1]))
v = vids["train"][0]["video"]
m = v.metadata
print(type(v).__name__, len(v), m.codec, m.width, m.height,
      m.average_fps, m.duration_seconds, clip.stat().st_size)
print("v[3]:", tuple(v[3].shape), v[3].dtype)
fb = v.get_frames_at(indices=[0, 10, 23])
print("indices:", tuple(fb.data.shape), fb.pts_seconds.tolist())
fb = v.get_frames_played_at(seconds=[0.4, 5.2])
print("seconds:", tuple(fb.data.shape), fb.pts_seconds.tolist())
