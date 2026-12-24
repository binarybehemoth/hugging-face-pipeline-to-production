hf jobs run --flavor t4-small --timeout 10m --detach \
  python:3.12 python -c "print('hello from a T4')"
hf jobs logs JOB_ID
hf jobs uv run --flavor a10g-small --timeout 1h train.py
