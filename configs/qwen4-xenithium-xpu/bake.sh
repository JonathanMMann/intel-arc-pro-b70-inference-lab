#!/usr/bin/env bash
set -euo pipefail
cd /opt/xenithium
source scripts/oneapi-env.sh
B=build/xenithium-bake
nice -n 19 "$B" ple --src /models/official --out /models/baked.work/ple --threads 8
nice -n 19 "$B" rtn --src /models/official --out /models/baked --threads 8
nice -n 19 "$B" assemble --src /models/official --out /models/baked --ple /models/baked.work/ple --act-bits 16 --natives optional
nice -n 19 "$B" pack-native --model /models/baked --out /models/baked/native
build/xenithium-inspect /models/baked --cards 1 --context 262144 --kv-bytes 1
