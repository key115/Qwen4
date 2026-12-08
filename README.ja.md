# Qwen4 を日本語で読む

このリポジトリには、Qwen4 シリーズを紹介する [README.md](README.md) と、その設計の一部を先に採用した Qwen3.8-Flash-Next の[技術レポート](tech_report.pdf)があります。Qwen4 を試したい人は README の **Quickstart** へ、長い文章を効率よく扱う仕組みに興味がある人は技術レポートの **Figure 1** へ進んでください。

## README の読み方

| 英語の見出し | ここで分かること |
| --- | --- |
| Introduction | モデルの特徴を紹介します。たとえば *context window* は、一度の処理でモデルが扱える文章の長さです。README が挙げる「100万」はトークン単位です。トークンは文章をモデル用に区切った単位で、1文字や1単語と常に一致するわけではありません。 |
| News / Models | 公開情報とモデルの入手先です。*Model weights*（重み）は、学習で決まった数値の集まりです。README のリンクから Hugging Face Hub や ModelScope の配布ページに移れます。 |
| Benchmarks | モデルを共通の問題で評価した結果です。図を見るときは、最初にモデル名とタスク名を確認すると、どの能力を比べているか分かります。 |
| Quickstart | 使い始める方法です。**Official** は提供元のサービス、**Local Use** は自分の機器で動かす方法、**Deployment** はほかのプログラムから呼び出せるようにサーバーで動かす方法です。 |
| Finetuning | 学習済みモデルを特定の用途に合わせて追加学習するためのツールを紹介します。 |
| License Agreement / Citation | 利用条件は使うモデルの配布ページにあるライセンスで確認します。研究などで出典を示すときは Citation の書誌情報を参照できます。 |

モデル名 **Qwen4-35B-A3B** の **B** は *billion*（10億）です。35B は全体で約350億個のパラメータ、A3B は1トークンの処理で約30億個が働くという意味です。これは *Mixture of Experts*（MoE）という、入力に応じて使う計算部分を選ぶ仕組みに関係します。

## 技術レポートの読み方

PDF の表題 *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability* は「Qwen3.8-Next の設計を、性能評価・効率・学習の安定性から調べる」という意味です。実験対象は **Qwen3.8-Flash-Next** です。

1. **Abstract（要旨）** で研究の問いをつかみます。著者らは「計算量を減らしつつ、前世代の大型モデルの性能をどこまで保てるか」を調べています。冒頭の *activated per token* は、モデル全体のうち、各トークンの処理に実際に使うパラメータの数を表します。
2. **Figure 1 と第2節 Model Architecture（モデルの構造）** で図と用語を結び付けます。たとえば **Gated DeltaNet** はそれまでの文脈を一定サイズの状態に要約し、**Qwen Sparse Attention** は過去の文脈を小さなまとまりに分けて重要な箇所を選びます。長文を効率よく扱うために、この二つを組み合わせています。
3. **第3節 Optimization（学習方法の調整）** は、学習中の数値をどう更新すると安定するかを扱います。*Learning rate*（学習率）は、1回の更新でパラメータをどの程度動かすかを決める値です。
4. **第4節 Evaluation（評価）の Table 11** で要旨の主張を確かめられます。Qwen3.8-Flash-Next は事前学習後の14項目のうち8項目で Qwen3.7-Plus を上回った、と著者らは報告しています。関心のある項目を一つ選び、表の同じ行で両モデルの値を読み比べてみてください。
