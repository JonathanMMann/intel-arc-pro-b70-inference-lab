# Native-token-count extension

`0002-bline-native-tokenize.patch` adapts the native counting routes from the
owner's Qwen B-Line extension for the pinned public Glimmer recipe. The patch
and the B-Line engine changes are licensed under Apache-2.0; see `LICENSE`.

Public source: <https://github.com/nxtlvlyt/b-line>, base
`013c4c798388e708ea31a69fe035ced1b661410c`, with patches 0065–0069 from
<https://github.com/otaliptus/glimmer-1.5-b70> at
`b7b277cd4e1c14b7ece198c6bb799db77116b066`.

The local extension adds authenticated `/tokenize` and `/v1/tokenize` routes
using the same chat preparation and tokenizer as generation. It rejects media
requests. It changes no model kernels. The source tree and patch hash are
checked in `pins.json`; long serial comparisons and controlled ordinary
replays are recorded in the measurement artifacts.

The Glimmer recipe is MIT licensed; the engine and its patches remain under
their upstream Apache-2.0 terms. Model weights are downloaded separately and
retain the model publisher's license. This repository distributes no model
weights or compiled inference binaries.
