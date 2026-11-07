# 第三者ライセンス（Third-Party Notices）

このリポジトリ（espnet-burn）は、以下の第三者ソフトウェアを利用・翻訳・改変（移植）しています。
各コンポーネントの著作権表示とライセンス条件を以下に記載します。

本リポジトリ自身のライセンスは `LICENSE`（Apache License 2.0）を参照してください。

---

## 1. ESPnet — Apache License 2.0

本リポジトリの Rust コードの多くは、ESPnet2
(<https://github.com/espnet/espnet>) の Python 実装を Burn へ移植したものです。

- Copyright 2017 Shinji Watanabe
- 移植対象モジュールの著作権: Copyright 2021 Tomoki Hayashi
- ライセンス: Apache License 2.0（全文は [`LICENSE`](LICENSE)）

移植元の各ファイルは、リポジトリ内でもファイル冒頭に `//! Ported from ...` として出典を
明記しています。

---

## 2. ParallelWaveGAN — MIT License

`src/modules/hifi_gan/generator.rs` および `src/modules/wavenet.rs` は、ESPnet2 経由で
ParallelWaveGAN (<https://github.com/kan-bayashi/ParallelWaveGAN>) のコードを基にしています。

```
MIT License

Copyright (c) 2020 Tomoki Hayashi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 3. VITS — MIT License

本リポジトリの VITS 関連モジュール（`src/tts/espnet_tts/model/gan/vits/` など）は、
VITS (<https://github.com/jaywalnut310/vits>) を起源とする実装を移植したものです。

```
MIT License

Copyright (c) 2021 Jaehyeon Kim

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 4. openjtalk-rs（依存クレート）— Apache License 2.0

日本語テキストの解析・音素化に使う Open JTalk フロントエンドは、別クレート
openjtalk-rs（<https://github.com/hydriod/openjtalk-rs>、Apache License 2.0）を
git 依存で利用しています。本リポジトリは Open JTalk 本体を同梱しません。

かつて本リポジトリに同梱していた Open JTalk / MeCab / 日本語辞書
（NAIST-jdic / UniDic）および `cxx` 等のライセンス告知は、openjtalk-rs
リポジトリ側の記載を参照してください。

---

## 5. pyopenjtalk — MIT License

`src/text/phoneme_tokenizer.rs` の `pyopenjtalk_g2p_prosody`（HTS ラベルから音素・
韻律記号を抽出する処理）は、pyopenjtalk (<https://github.com/r9y9/pyopenjtalk>)
の `g2p.py` を移植したものです。pyopenjtalk 自体は同梱せず、ポートのみを行っています。

出典: <https://github.com/r9y9/pyopenjtalk/blob/master/LICENSE.md>

```
The pyopenjtalk package is licensed under the MIT "Expat" License:

Copyright (c) 2018: Ryuichi Yamamoto.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 6. Rust クレート依存

`Cargo.toml` / `Cargo.lock` で参照する Rust クレート。直接依存は下表のとおりです
（いずれもパーミッシブライセンス）。

| クレート | バージョン | ライセンス |
| --- | --- | --- |
| burn | 0.21.0 | MIT OR Apache-2.0 |
| burn-store | 0.21.0 | MIT OR Apache-2.0 |
| regex | 1.13.1 | MIT OR Apache-2.0 |
| openjtalk-rs | 0.1.0 | Apache-2.0 |
| serde | 1.0.229 | MIT OR Apache-2.0 |
| yaml_serde | 0.10.7 | MIT OR Apache-2.0 |
| thiserror | 2.0.20 | MIT OR Apache-2.0 |

> 注: 上表は直接依存のみです。推移的依存も含めた正確な SPDX 識別子は、次のコマンドで
> 機械的に確認してください。
>
> ```bash
> cargo install cargo-license
> cargo license
> ```

---

## 7. モデル重み・音声データについて

本リポジトリは学習済みモデルの重み（`.pth` など）や音声データを配布するものでは
ありません。利用するモデル・辞書・音声には、それぞれの提供元（例: COEIROINK の
利用規約）が定める別個のライセンス・規約が適用されます。
