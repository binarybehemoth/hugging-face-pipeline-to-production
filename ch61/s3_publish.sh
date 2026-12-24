hf repos create your-name/ticket-router-demo --type space \
  --sdk static --private
hf upload your-name/ticket-router-demo \
  ../work/ch61/ticket-router-demo --type space
hf spaces wait your-name/ticket-router-demo
