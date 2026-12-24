hf repos create your-name/ticket-router-demo-gpu --type space \
  --sdk gradio --flavor zero-a10g --private \
  -e MODEL_REPO=your-name/ticket-router \
  -s HF_TOKEN="$SPACE_READ_TOKEN"
hf upload your-name/ticket-router-demo-gpu \
  ../work/ch61/ticket-router-demo-gpu --type space
hf spaces logs your-name/ticket-router-demo-gpu --build --follow
