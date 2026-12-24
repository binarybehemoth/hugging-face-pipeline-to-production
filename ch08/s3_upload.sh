hf upload your-name/ticket-router ../work/ch05/router . \
  --private --exclude "*.bin" --commit-message "Tour router"
hf upload your-name/ticket-router ../work/ch05/router . \
  --include "*.json" --create-pr --commit-message "Fix labels"
