<p align="center"><img src="assets/mark.svg" width="100" alt="Interleaved compute tiles"></p>
<h1 align="center">Ideogram46 Metal</h1>

<p align="center"><img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-18243b?style=flat-square&amp;logo=apple&amp;logoColor=white"> <img alt="Rust" src="https://img.shields.io/badge/Rust-171b22?style=flat-square&amp;logo=rust"> <img alt="Metal and MLX" src="https://img.shields.io/badge/Metal%20%2B%20MLX-007d83?style=flat-square"> <img alt="Apache-2.0 code" src="https://img.shields.io/badge/Code-Apache--2.0-5865c4?style=flat-square"></p>

<p align="center"><b>公式BF16の画像生成を、ピーク物理フットプリント2.39 GiBで。</b></p>
<p align="center"><a href="#使い方">使い方</a> · <a href="#実測">実測</a> · <a href="benchmarks/README.md">再現手順</a> · <a href="README.md">English</a></p>

---

[Ideogram 4.6 Dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) の独立したRust推論実装です。公式BF16重みを必要な層ごとに読み込むため、モデル全体を常駐させる必要がありません。追加量子化・Python・Swiftの実行環境は不要です。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/memory-dark.svg"><img src="assets/memory-light.svg" width="760" alt="Original BF16: 2.39 GiB peak process physical footprint. Separate Q8 benchmark: mflux 20.63 GiB, Ideogram46 Metal 1.80 GiB, 91% lower."></picture></p>

## 実測

| 重み | 生成時間 | ピーク物理フットプリント | RGB一致率 |
|---|---:|---:|---:|
| 公式BF16（公開版） | 188.63秒 | 2.39 GiB | 100% |
| 公式BF16（先行計測） | 168.25秒 | 2.38 GiB | 100% |

M1 Max (32 GiB)・1024²・12ステップ・seed 42。RGB一致率は同じBF16重みのRust対照版との比較です。[測定条件・8bit比較・再現手順](benchmarks/README.md)。

## 使い方

Apple Silicon、Metal 3.1・BF16対応macOS、Rust、Xcode開発ツール、CMake、Git、curl、jqが必要です。M1 Max / macOS 27.2 / Xcode 27.2 / Rust 1.99.1 / MLX 0.32.2で検証しました。公式推論重みには約35 GBのディスク容量と別途ビルド容量が必要です。

[公式モデルページ](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)で利用条件に同意し、アクセス権のある[読み取り用トークン](https://huggingface.co/settings/tokens)を取得して、環境変数 `HF_TOKEN` またはHugging Faceのトークンファイルに安全に設定します。

```sh
# If needed: brew install cmake jq
git clone https://github.com/kikutadev/ideogram46-metal.git
cd ideogram46-metal
bash scripts/fetch-bf16.sh
cargo build --release --locked
target/release/ideogram46 generate models/bf16 \
  "A quiet garden at moonrise" 1024 1024 12 42 image.png
```

中断したダウンロードの再開、固定リビジョンとハッシュの検証に対応しています。出力は `image.png` です。`target/release/ideogram46 --help` でCLIを確認できます。

## 構造

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/streaming-dark.svg"><img src="assets/streaming-light.svg" width="760" alt="CPU prefetch overlaps GPU compute using two reusable slots."></picture></p>

- テキスト重みの遅延読み込みと、DiTの2スロット先読み。
- MetalのBF16行列積・FP32積和による34層DiT。
- Attention分割、作業バッファ再利用、VAEの行単位処理。テキスト・条件付け・VAEはMLX。

## 対応範囲とライセンス

text-to-image研究プレビューです。公式BF16が主対象で、既存8bitの実測は[ベンチマーク](benchmarks/README.md)に分離しています。画素一致は指定の回帰条件での結果であり、すべてのプロンプト・上流実装との一致を意味しません。他のMac・OSは未検証です。

コードは[Apache-2.0](LICENSE)、上流コードの通知は[NOTICE](NOTICE)。**モデル重みは配布しません。** 重みと出力の利用には[モデル利用契約](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)が適用され、商用利用には条件があります。Ideogram公式の製品ではありません。
