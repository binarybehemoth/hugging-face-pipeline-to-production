hf repos create your-name/larch-tickets --repo-type dataset \
  --private --exist-ok
hf upload your-name/larch-tickets ../work/ch35/larch-tickets . \
  --repo-type dataset --private \
  --commit-message "Tickets 1.0"
