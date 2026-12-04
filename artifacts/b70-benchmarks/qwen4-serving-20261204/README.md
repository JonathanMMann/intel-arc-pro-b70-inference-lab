# Qwen4 prefix-cache serving check, December 4

This functional check used the broader-INT4 Qwen4 profile with prefix caching enabled. It verifies cache reuse, rather than measuring throughput.

[prefix-cache-check.json](prefix-cache-check.json) retains two identical 4,173-token chat prompts with a unique shared leading tag. Both returned the expected answer, `391`. The first request recorded no cached-token hits; after the repeated request the engine's cumulative prefix-hit counter increased by **3,264 tokens**. This verifies actual prefix reuse rather than relying only on launch arguments.

All current Qwen4 profiles enable prefix caching. The prior six-cell and depth benchmark receipts used it disabled and remain unchanged. Use the launcher's `--no-prefix-caching` option to reproduce that engine setting. No formal cache-enabled performance suite is claimed here.
