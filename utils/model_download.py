from huggingface_hub import snapshot_download


def main() -> None:
    snapshot_download(
        repo_id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        local_dir="DeepSeek-R1-Distill-Llama-8B",
    )


if __name__ == "__main__":
    main()