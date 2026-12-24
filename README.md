# Hugging Face from Pipeline to Production: the companion code

The companion code of the book *Hugging Face from Pipeline to Production: Running, Fine-Tuning, Evaluating and
Deploying Open Models in Python with Transformers, Datasets, PEFT, Diffusers and the Hub* by Chong Lip Phang
(2026).

Every listing of the book is a file here, printed whole or as contiguous blocks, and the outputs the book prints
were printed by these files. The folder also holds `lantern`, the book's helper package, with the data of the
fictional outdoor-gear shop Larch & Lantern (support tickets, a 60-document handbook, conversations, orders,
12 voice notes and 24 product photos), which cannot be retyped from the page. Appendix E of the book describes
everything in detail.

## Install

The five steps of Appendix E (sections 3.2 and 3.3 explain each one):

1. Create a virtual environment with Python 3.11 or later (the book used 3.14.3) and activate it:

   ```
   python -m venv .venv
   .venv\Scripts\activate            (Windows; on Linux and macOS: source .venv/bin/activate)
   ```

2. Install PyTorch 2.16.0 from the index of your GPU build (`cu132` for an NVIDIA GeForce GTX 16 series card or
   newer): `pip install torch==2.16.0 torchvision==0.29.2`, then `--index-url` and the address that the selector
   on pytorch.org shows for your system (section 3.2.2). On Windows a plain `pip install torch` gives a CPU-only
   build; check that `torch.version.cuda` is not `None`.

3. Install the pinned libraries from this folder:

   ```
   pip install -r requirements.txt
   ```

4. Put this folder (the one that holds `lantern/`) on Python's import path. Save these lines as a `.py` file and
   run it once, with the environment active, from this folder; it writes a one-line `.pth` file into the
   environment's `site-packages`:

   ```python
   import os, sysconfig
   site = sysconfig.get_paths()["purelib"]
   with open(os.path.join(site, "hf-book.pth"), "w") as f:
       f.write(os.getcwd())
   ```

   Setting the environment variable `PYTHONPATH` to this folder does the same for one terminal.

5. Run the smoke test of section 3.7. Its last line should read `smoke test passed`:

   ```
   cd ch03
   python s7_smoke.py
   ```

A few chapters need more: the extras `transformers[serving]` (Chapter 56), `transformers[sentencepiece]`
(Chapter 15) and `gradio[mcp]` (sections 60.7 and 64.3); llama.cpp build b13368 with its `llama` command and its
converter, found through the variable `LLAMA_CPP_DIR` (sections 53.5 and 53.7); FFmpeg's shared libraries for
torchcodec (section 21.6; Chapters 23, 24 and 34); and Node.js 20 or later for the JavaScript in `js/` (Chapters 29, 58 and 73):
run `npm install` in `js/` once. Tools that pin other versions of the stack, such as `optimum-onnx` and vLLM,
need environments of their own (section 3.3.3).

Some chapters also import libraries that `requirements.txt` does not install. `requirements-extra.txt` pins them
at the versions of the book's runs, with the chapters that use each; install it after `requirements.txt`:

```
pip install -r requirements-extra.txt
```

The entity model of Chapter 40 and the adapter of Chapter 44 import `seqeval` and `rouge-score`, so later chapters
that reuse them need those two as well.

## What is where

```
requirements.txt      the pins of section 3.3.1
requirements-extra.txt  libraries that single chapters import
lantern/              the helper package: the shop's data and the helpers
  files/              tickets, handbook, chats, orders, ...
    voice/  photos/   12 voice notes, 24 product photos
  build/              the seeded generator of the text files
  tests/              the package's own tests (python -m pytest lantern/tests, from this folder)
ch01/ ... ch74/       one folder per chapter
  s3_pipeline.py      a listing of section 3
  router.py           a module that later chapters import
  ex1_*.py            code of the worked exercise answers
  fig_*.py            scripts that draw the chapter's charts
js/                   the Node project of Chapters 29, 58 and 73
  package.json        exact pins of the two npm packages
work/                 everything the programs write (empty in the download)
```

`chNN/sM_name.py` belongs to section N.M. Files without the `s` prefix are modules that later chapters import
or companion programs whose results the text quotes. A chapter whose product later chapters need exports an
`ensure_` function that returns it and builds it when it is missing, so you can start in the middle of the book
(Appendix E lists them; Table C.1 of the book lists the artifacts). `work/` is output, not code:
`lantern.work(name)` returns the folder `work/name` and creates it, and the environment variable `LANTERN_WORK`
moves it elsewhere. Expect it to grow to several gigabytes.

## Running a listing

Open a terminal in the chapter's folder, activate the environment and run the file:

```
cd ch03
python s6_lantern.py
```

The book's runs had these environment variables set: `HF_HUB_OFFLINE=1`, so every model came from the cache (a
listing that queries the Hub, and the first download of each model, need it unset or `0`); `USE_HUB_KERNELS=0`,
which Windows needs (section 3.4.1); `HF_HUB_DISABLE_UPDATE_CHECK=1` and `HF_HUB_DISABLE_TELEMETRY=1`; and
`HF_EVALUATE_OFFLINE` set like `HF_HUB_OFFLINE` (Appendix F).

Greedy decoding and fixed seeds make most outputs repeat; seconds, speeds and free memory will differ, and the
book's numbers come from its own machine (a 2015 desktop with a 4 GB GeForce GTX 1650). A server started by a
listing listens on 127.0.0.1 only, at port 21000 plus ten times its chapter, and stops itself. A listing that
needs an account, a paid service, Linux or more than 4 GB of GPU memory is printed in the book without output,
with the reason.

## Hub repository names: `your-name`

Repository names in the code belong to the example account `your-name`, as in `your-name/ticket-router`.
Replace it with your own account or organization name before you upload anything. The listings that upload
need a Hugging Face account and a write token (Chapter 4); only the listings of section 74.6 switch a repository
to public, as the text explains.

## Licence

The companion code and the shop's data in `lantern/files` are licensed under the Creative Commons Attribution 4.0
International licence (CC BY 4.0); the full legal code is in [LICENSE](LICENSE) and at
<https://creativecommons.org/licenses/by/4.0/>. You may share and adapt them for any purpose, also commercially,
as long as you give credit:

> Chong Lip Phang, *Hugging Face from Pipeline to Production* (2026)

The material is provided as is, without warranty of any kind (sections 5 and 6 of the licence).

The models, datasets and other files that the programs download from the Hugging Face Hub, npm or elsewhere are
not part of this repository and keep their own licences; check each model card or dataset card before you use
or publish what you build with them (the book lists them with their licences in Appendix C).
