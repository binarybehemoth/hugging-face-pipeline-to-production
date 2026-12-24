hf upload your-name/larch-tickets \
  ../work/ch74/release/larch-tickets/README.md README.md \
  --type dataset --commit-message "Card: known issues"
hf repos settings your-name/larch-tickets --type dataset \
  --gated false
