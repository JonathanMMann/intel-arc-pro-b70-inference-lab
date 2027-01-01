# Nemo source port and release kernels

`0004-nemo-f9-tuned.patch` is an Apache-2.0 derivative of xe-serve
`f9e3671593f67f44bc0eec80a515ec83f71067aa`. It includes the local HTTP EOS
extension, the reviewed upstream PR544 changes, the public shorter-head and
copy-proposal work, and local configuration/file-format validation.

Sources and authorship:

- [xe-serve](https://github.com/SergiioB/xe-serve), SergiioB and contributors.
- [Reviewed PR544](https://github.com/SergiioB/xe-serve/pull/544), merge
  `085f066fd202c6936c26e12a0e7a3056ddfcb4b4`.
- [Public Nemo B70 recipe](https://github.com/otaliptus/mistral-5-nano-b70),
  `54845bea09459f8280d5cacaa2bd7f37e49a8e20`, patches0072/0073.

See `LICENSE` and `NOTICE` for the retained Apache-2.0 terms and attribution.
The recipe scripts and supplied-source editing fixture are MIT licensed;
their license is retained in `NEMO-RECIPE-LICENSE.txt`.

Deployment explicitly selects the unchanged v0.20.0 release kernel pack
inside the HTTP compatibility image. The isolated recompiled full kernel
set failed the serial output comparison and is not selected by the launch
profiles. The build helper still records compiler/CPU gates for its optional
modules; passing those gates alone does not establish model equivalence.
Expected messages about absent optional specializations select the general
release kernels. Keep the explicit kernel directory in the tested profile.

The source tree, patch hash, build receipts and runtime validation are
recorded separately. No model weights or compiled binaries are distributed
in this repository.
