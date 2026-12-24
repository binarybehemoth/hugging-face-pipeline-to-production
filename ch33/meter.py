"""The byte counter of s1_stream.py, as a module for s3."""
from huggingface_hub import hf_file_system

fetch = hf_file_system.HfFileSystemFile._fetch_range
got = []                             # one entry per range request


def counted(self, start, end):
    got.append(end - start)
    return fetch(self, start, end)


hf_file_system.HfFileSystemFile._fetch_range = counted
