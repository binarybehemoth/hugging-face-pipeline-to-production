"""Exercise 2: the micro-batched app with MAX_BATCH from the environment."""
import os

import s6_service

s6_service.MAX_BATCH = int(os.environ.get("MAX_BATCH", "16"))
batched = s6_service.batched
