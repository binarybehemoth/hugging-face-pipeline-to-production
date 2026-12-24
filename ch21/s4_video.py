import subprocess

from transformers import VideoMAEVideoProcessor

import lantern

clip = str(lantern.work("ch21/testsrc.mp4"))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f",
                "lavfi", "-i", "testsrc=duration=4:size=320x240",
                "-c:v", "mpeg4", clip], check=True)
vp = VideoMAEVideoProcessor()
pv = vp(clip, return_tensors="pt")["pixel_values"]
print("all frames", tuple(pv.shape), f"{pv.nbytes / 1e6:.0f} MB")
out = vp(clip, do_sample_frames=True, num_frames=8,
         return_metadata=True, return_tensors="pt")
meta = out["video_metadata"][0]
print("8 frames  ", tuple(out["pixel_values"].shape))
print(meta.total_num_frames, meta.fps, meta.duration,
      meta.video_backend, meta.frames_indices.tolist())
