# 図解で読む Qwen4

**長い議事録から、変更後の集合時刻をどう探す？**　Qwen4 は、ここまでの情報をまとめておく仕組みと、必要な箇所を選んで読み返す仕組みを組み合わせています。

[英語版 README](README.md#introduction) が紹介する Qwen4 の特徴は、一度に扱える文脈（*context window*）が **100万トークン** に及ぶこと、複数の手順を要する作業をこなせること、少ないやり取りで作業を終えられることです。トークンは文章をモデル用に区切った単位で、1文字や1単語とは限りません。

[長文を読む仕組み](#長文を読む仕組み) · [モデルの中をたどる](#モデルの中をたどる) · [実験結果を読む](#実験結果を読む) · [使い方を選ぶ](#使い方を選ぶ) · [理解度チェック](#理解度チェック)

## 長文を読む仕組み

> 月曜　青空会の集合は **10時** です。<br>
> 火曜　青空会の集合を **14時** に変更します。<br>
> 水曜　読書会の集合は **16時** です。<br>
> 質問　青空会の集合は何時ですか？

答えは **14時**。最初の「青空会」だけ拾うと10時、最後の時刻だけ拾うと16時です。間に何万行もあったら、どうやって「青空会」と「変更」を結び付けるのでしょうか。

ここからは、Qwen4 の設計を先に採用した **Qwen3.8-Flash-Next** の[技術レポート](tech_report.pdf)を使います。まずは[図1](tech_report.pdf#page=2)から、文章のどの部分に注目するかを決める処理（*Attention*）に絞って見てみましょう。

```mermaid
flowchart TD
    A["議事録を読み込む"] --> B["GDN 層 × 3<br/>文脈をまとめて更新"]
    B --> C["QSA 層 × 1<br/>必要な箇所を読み返す"]
    C -->|次の4層へ| B
    C -->|最後の4層の後| D["次のトークンを予測"]
    classDef state fill:#E3F3EB,stroke:#287553,color:#123D2B
    classDef lookup fill:#E4EEFF,stroke:#3366AC,color:#163A71
    class B state
    class C lookup
```

モデルの中で情報を加工する一つひとつの段階を **層** と呼びます。このモデルでは、同じトークンが GDN の層を3つ、QSA の層を1つ、順に通ります。この4層が1組です。

### GDN はどうやって記憶を更新するのか

「青空会は10時」の後に「14時に変更」が来たら、会の名前は残し、時刻を更新したいところです。**Gated DeltaNet（GDN）** は、それまでの状態から予測した値と、新しく入った値との差を使って、記憶にあたる数値のまとまりを更新します。文章が伸びても、GDN が持ち越すこの状態の大きさは一定です。

[PDF pp.3–4・図2と式1〜5](tech_report.pdf#page=3)

### QSA はどうやって読み返す場所を絞るのか

**Qwen Sparse Attention（QSA）** は、まず短いまとまりごとに関連度を見積もります。次に、選んだまとまりの中をトークン単位で詳しく調べます。議事録の例で、どこに注目できると答えにたどり着くかを図にしました。

```mermaid
flowchart TD
    Q["青空会の集合は何時？"] --> A["月曜・青空会<br/>10時の予定"]
    Q --> B["火曜・青空会<br/>14時に変更"]
    Q -.-> C["水曜・読書会<br/>16時の予定"]
    A --> D["予定と変更を照合<br/>青空会は14時"]
    B --> D
    classDef selected fill:#E4EEFF,stroke:#3366AC,color:#163A71
    classDef answer fill:#E3F3EB,stroke:#287553,color:#123D2B
    class A,B selected
    class D answer
```

実線は答えに必要な箇所、点線は今回は使わない箇所です。図では説明のために日ごとに分けました。実装では **4トークンを1組** として、処理中の各トークンから見て関連度が高い組を最大512組選びます。選んだ組を元のトークンに戻すと、最大 **4 × 512 ＝ 2,048 トークン**。末尾に4個未満の端数があれば、それも含めます。

[PDF pp.5–7・図3、式19、Implementation Details](tech_report.pdf#page=5)

## モデルの中をたどる

今度は同じ議事録を、モデルの内部から見ます。原論文の図1は下から上へ読む図です。ここでは入力を上に置き、最初の4層を拡大しました。

```mermaid
flowchart TD
    T["入力トークン"] --> E["埋め込み<br/>トークンを数値列に変換"]
    T --> N["N-gram の表<br/>数値列を先読み"]
    E --> L1["第1層　GDN → MoE"]
    L1 --> L2["第2層　GDN → MoE"]
    N -->|ここだけで合流| L2
    L2 --> L3["第3層　GDN → MoE"]
    L3 --> L4["第4層　QSA → MoE"]
    L4 --> F["次の4層へ"]
    classDef state fill:#E3F3EB,stroke:#287553,color:#123D2B
    classDef lookup fill:#E4EEFF,stroke:#3366AC,color:#163A71
    classDef extra fill:#FFF0D5,stroke:#A86610,color:#663C06
    class L1,L2,L3 state
    class L4 lookup
    class N extra
```

**なぜ第2層で合流する？**　N-gram は、今のトークンまでの短い連続した並びです。その並びを手がかりに、学習済みの表から数値列を取り出して入力の表現を補います。第1層の計算中にホスト側のメモリから先読みできるので、第2層で使うときの待ち時間を減らせます。

[PDF p.2・図1](tech_report.pdf#page=2) ／ [pp.14–15・表7](tech_report.pdf#page=14)

### MoE と QSA は何を選ぶのか

QSA は **文章のどこを参照するか** を選びます。MoE（Mixture of Experts）は **どの計算部分を使うか** を選びます。モデル内部には、エキスパートと呼ばれる計算部分がいくつもあります。各層のルーターが、トークンごとに使うエキスパートを決めます。

```mermaid
flowchart TD
    X["あるトークンの<br/>数値列"] --> R{"ルーター"}
    R --> A["選ばれた<br/>エキスパート"]
    R -.-> B["使わない<br/>エキスパート"]
    A --> Y["結果を統合"]
    X --> S["共通の処理"]
    S --> Y
    classDef active fill:#E4EEFF,stroke:#3366AC,color:#163A71
    class A,S active
```

英語の README に出てくる **Qwen4-35B-A3B** も、この考え方で読めます。B は *billion*（10億）、A は *activated*（そのとき使う）を表します。

| モデル | 本体のパラメータ数 | 1トークンで使う数 |
| --- | ---: | ---: |
| Qwen4-35B-A3B | 35B（約350億） | 3B（約30億） |
| Qwen3.8-Flash-Next | 125B（約1,250億） | 6B（約60億） |

パラメータは学習で調整する数値です。技術レポートは Qwen3.8-Flash-Next の N-gram の表を別枠で **51B（約510億）** と数えています。動かす機器を選ぶときは、使うモデル全体の重みをどこに置くかも考える必要があります。

[README の Models](README.md#models) ／ [PDF p.16・エキスパートとルーター](tech_report.pdf#page=16) ／ [p.22・表11](tech_report.pdf#page=22)

<details>
<summary>図1の「GR Read」「GR Write」と、学習を安定させる工夫を読む</summary>

**Gated Residual（GR）** は、各層が途中の情報をどう受け渡すかを調整します。4本の経路から情報を読み取るときは、数値ごとに通す強さを決めます。計算結果を書き戻すときは、経路ごとに加える量を決めます。図1では GDN や QSA の前後と、MoE の前後の両方に登場します。

**Optimization（最適化）** は、学習中にパラメータをどう更新するかを扱います。著者らは主な行列の更新に Muon を使い、MoE のルーターなどには AdamW を使いました。

**Learning rate（学習率）** は1回の更新の大きさを左右します。28層のモデルで最適値の4倍に固定した負荷試験では、従来構成で学習中の誤差が1万ステップあたり183回急増し、GR と Muon を組み合わせた構成では0回でした。

[PDF p.11・式30〜34](tech_report.pdf#page=11) ／ [p.16・第3.1節](tech_report.pdf#page=16) ／ [pp.19–20・図10と負荷試験](tech_report.pdf#page=19)

</details>

## 実験結果を読む

技術レポートの要旨（*Abstract*）で著者らが掲げた目標は、**前世代の大型モデルの性能を、ずっと少ない計算量でどこまで保てるか** を確かめることです。まず議事録の例に近い長文検索の成績を見て、次に計算の速さと学習に必要な演算量を見ます。

### 100万トークン入れば、最後まで正確に探せる？

下の表は、長い文脈から指定した情報を取り出す試験 **MRCR（8-needle）** の抜粋です。列見出しは入力のトークン数で、K は千、M は百万を表します。点数が高いほど良い成績です。

| Qwen3.8-Flash-Next の方式 | 128K | 512K | 1M（100万） |
| --- | ---: | ---: | ---: |
| 全体を参照する方式（Full Attention） | **97.14** | 30.66 | 20.71 |
| 参照先を絞る方式（QSA） | 95.98 | **40.53** | **26.44** |

**縦に読む**と、100万トークンでは QSA が 5.73 ポイント上回ります。**横に読む**と、QSA でも 95.98 から 26.44 に下がります。議事録が丸ごと入力に収まっても、変更の一文を正しく拾えるかは別の評価軸です。

[PDF p.8・表3の MRCR 欄](tech_report.pdf#page=8)

### 「7.6倍」と「約9分の1」は何を測った数字？

| 数字 | 測定対象 | 比較条件 |
| --- | --- | --- |
| **7.6倍** | 入力をまとめて読む処理（prefill）の速度 | 100万トークンで、QSA と全体を参照する方式（Dense GQA）の Attention 部分を比較 |
| **4.9倍** | 続きを生成する処理（decode）の速度 | 同じ条件で Attention 部分を比較 |
| **約9分の1** | モデルを学習させる演算量（FLOPs） | Qwen3.8-Flash-Next と Qwen3.7-Plus の比較 |

最初の2行が測っているのは、応答を作る計算の一部です。最後の行は、1トークンで使うパラメータ数が約3分の1、学習に使うトークン数も約3分の1なので、掛け合わせて約9分の1という概算です。

[PDF p.9・図6](tech_report.pdf#page=9) ／ [pp.22–23・表11と考察](tech_report.pdf#page=22)

<details>
<summary>計算量を減らしても、コードを書く力は保てた？</summary>

表11で事前学習後のモデルを比べると、Qwen3.8-Flash-Next-Base は Qwen3.7-Plus-Base を14項目中8項目で上回りました。同じコード分野でも、試験によって順位が入れ替わります。

| 試験 | Qwen3.8-Flash-Next-Base | Qwen3.7-Plus-Base |
| --- | ---: | ---: |
| EvalPlus | **78.76** | 78.06 |
| MultiPL-E | 79.09 | **81.68** |

たとえば複数の言語でコードを書く用途なら、Python、C++、Java など8言語を含む MultiPL-E の行に注目できます。Qwen4-35B-A3B の結果は英語版に別の図があります。

[PDF p.22・表11](tech_report.pdf#page=22) ／ [README の Benchmarks](README.md#benchmarks)

</details>

## 使い方を選ぶ

公開モデルは英語版の [News](README.md#news) で確認できます。[Quickstart](README.md#quickstart) では、どこでモデルを動かすかによって入口が分かれます。

```mermaid
flowchart LR
    Q(["利用目的"]) --> A["提供元の<br/>サービスを使う"]
    Q --> B["自分で<br/>モデルを動かす"]
    A --> C["アプリから呼ぶ<br/>Qwen API"]
    A --> D["端末で開発する<br/>Qwen Code"]
    B --> E["手元で試す<br/>Local Use"]
    B --> F["API として提供する<br/>Deployment"]
    classDef service fill:#E4EEFF,stroke:#3366AC,color:#163A71
    classDef local fill:#E3F3EB,stroke:#287553,color:#123D2B
    class A,C,D service
    class B,E,F local
```

- **サービスを使う**　[Qwen API](README.md#qwen-api) は自作アプリから呼び出す入口です。[Qwen Code](README.md#qwen-code) はターミナルで開発作業を支援します。
- **手元で試す**　[Local Use](README.md#local-use) には、Python で使う Transformers、GGUF 形式を使う llama.cpp、Apple Silicon 向けの MLX などがあります。学習済みの重みは [Models](README.md#models) の配布先から入手できます。
- **サーバーで動かす**　[Deployment](README.md#deployment) には、OpenAI 互換の API を提供できる SGLang、vLLM、TokenSpeed の手順へのリンクがあります。
- **用途に合わせて追加学習する**　[Finetuning](README.md#finetuning) に学習用ツールがまとまっています。利用条件は[各モデルのライセンス](README.md#license-agreement)、研究での引用方法は [Citation](README.md#citation) を参照してください。

## 理解度チェック

先に自分の言葉で答えてから、各問を開いてみてください。

<details>
<summary>議事録を読むとき、GDN と QSA の役割はどう違う？</summary>

GDN は読み進めながら一定サイズの状態を更新します。QSA は関係が深そうな箇所を選んで、元のトークンを参照します。例の「14時に変更」という記述を詳しく見るのが後者です。

</details>

<details>
<summary>QSA の 2,048 と、Qwen4 の 100万は矛盾する？</summary>

両方ともトークン数ですが、数える対象が違います。2,048 はレポートの QSA が一つの位置から選ぶ完全な組の上限をトークンに換算した数です。100万は README が Qwen4 について示す文脈全体の長さです。

</details>

<details>
<summary>35B-A3B の A3B を見て、モデル全体の保存容量は決められる？</summary>

A3B は1トークンで使う約30億個を表します。保存容量を見積もるには、全体の約350億個のパラメータをそれぞれ何ビットで保存するかなど、重みの形式も必要です。

</details>
