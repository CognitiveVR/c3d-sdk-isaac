# Third-party notices

Cognitive3D for Isaac Sim is licensed under the Cognitive3D SDK Software License (`LICENSE`). It uses the third-party
components below, each under its own license.

The extension's `pip_prebundle` folder holds its Python dependencies as their own wheels install them, each with its
license files in `pip_prebundle/<name>.dist-info/`. Installing the `cognitive3d-isaac` package with pip installs the
same dependencies from their own distributions. What Isaac Sim already ships (numpy, h5py, and the packages it shares
with these) is Isaac Sim's own copy and isn't redistributed. So is the camera encoder: NVIDIA's video encoder in Isaac
Sim (omni.videoencoding), which uploads run inside Isaac Sim.

## Python dependencies

| component | license | used for | platforms |
| -- | -- | -- | -- |
| pycapnp | BSD-2-Clause | the upload payloads | all |
| zstandard | BSD-3-Clause | the pose stream's compression | all |
| keyring, jaraco.classes, jaraco.context, jaraco.functools, more-itertools | MIT | keeping the API keys in the OS keyring | all |
| jeepney | MIT | keyring's Secret Service backend | Linux |
| SecretStorage | BSD-3-Clause | keyring's Secret Service backend | Linux |
| pywin32-ctypes | BSD-3-Clause | keyring's Windows Credential Manager backend | Windows |
| watchdog | Apache-2.0 | noticing new recordings in watched folders | all |

### Cap'n Proto and KJ

Compiled into pycapnp's extension module. pycapnp's own license, in its `.dist-info`, covers pycapnp alone.

```text
MIT License

Copyright (c) 2013-2017 Sandstorm Development Group, Inc. and contributors
Copyright (c) 2017-2023 Cloudflare, Inc. and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### Zstandard

The C library compiled into zstandard's extension module. zstandard's own license, in its `.dist-info`, covers the
Python bindings alone.

```text
BSD License

For Zstandard software

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook, nor Meta, nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Included in this repository

### `src/cognitive3d_isaac/schemas/java.capnp`

The annotation schema that the other schemas in `schemas/` import: an unmodified copy of
`compiler/src/main/schema/capnp/java.capnp` from [capnproto-java](https://github.com/capnproto/capnproto-java), which
carries its license header.

```text
Copyright (c) 2013-2015 Sandstorm Development Group, Inc. and contributors
Licensed under the MIT License:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
