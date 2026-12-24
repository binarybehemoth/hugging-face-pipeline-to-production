from huggingface_hub import HfApi

api = HfApi(token=False)
for repo in ("HuggingFaceTB/SmolLM2-135M-Instruct",
             "openai-community/gpt2", "microsoft/Florence-2-base",
             "mcpotato/42-eicar-street"):
    status = api.model_info(repo, securityStatus=True
                            ).security_repo_status
    issues = [f["path"] + ": " + f["level"]
              for f in status["filesWithIssues"]]
    print(f"{repo.split('/')[1]:22} {status['scansDone']!s:5}",
          len(issues), *issues[:1])
