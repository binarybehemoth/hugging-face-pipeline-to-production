from huggingface_hub import create_repo, upload_folder

import lantern

repo_id = "your-name/ticket-router"          # private, as in 38.8
create_repo(repo_id, private=True, exist_ok=True)
upload_folder(repo_id=repo_id,
              folder_path=lantern.work("ch69/ticket-router"),
              commit_message="Ticket router 1.0, card with CIs")
