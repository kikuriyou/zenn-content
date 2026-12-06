---
title: "複数のコーディングエージェントをsubagentとして使うためのsandboxツール選定（2026年11月）"
emoji: "🍀"
type: "tech" # tech: 技術記事 / idea: アイデア
topics: ["sandbox", "claudecode", "codex", "antigravity", "microvm"]
published: false
---

## はじめに

最近はモデルの性能が上がり、ハーネスなし、あるいは薄いハーネスでもコーディングエージェントがかなり良い仕事をしてくれるようになりました。一方で、プロジェクトや組織に固有の評価方法・開発方針・プロセスを考慮してハーネスを作ると、そのプロジェクトでの性能はさらに向上します。

ハーネスに組み込みたい機能の1つが検証プロセスです。仕様・設計・計画や実装について、同じプロバイダのモデルは似た結果を好む傾向があることは広く知られています。そのため、複数プロバイダのモデルにレビューさせることは品質向上に効果が大きいと期待できます。

こうした背景から、筆者は agy（Antigravity）、Claude Code、Codex、pi agent を組み合わせて仕様検討・実装・レビューを行うエージェントハーネスを開発・運用しています。ただ、各エージェントをsubagentとして使うときの権限設定は、仕様も形式もエージェントごとに異なり、保守運用の手間になっていました。

そこで、sandboxツールの導入を検討しました。権限はsandbox側で設定し、その中では各エージェントを `--dangerously-skip-permissions` などで完全オートにする、というやり方にすれば、実装も保守運用も簡潔にできます。この記事はそのツール選定の記録です。

:::message
本記事は2026年11月時点の内容です。この領域は変化が速いため、利用前に必ず公式ドキュメントを確認してください。また、調査にはAIを活用した情報収集を含むため、誤りが混入している可能性があります。お気づきの点はご一報いただけると幸いです。
:::


## 選定の観点・要件の洗い出し

### 選定にあたっての観点

- **上記4つのコーディングエージェントで使えること**
- **実行環境：ローカル or クラウド**
  今回はローカル開発での使用なので、リソースの外出しやクラウド実行の従量課金を避けるため、ローカル実行を優先します。
- **商用利用が可能か**
  個人開発を前提としていますが、上手くいったら業務でも使いたいので、商用利用できると嬉しいです。
- **軽量で設定が手軽、費用が安いこと**

### AIとの壁打ちで出てきた観点

- **認証情報の扱い・管理方法**
  - サブスクの認証情報を使えるか：各プロバイダの規約を守ることを前提に、サブスクの認証情報を埋め込めるようにします（規約については[以前の記事](https://zenn.dev/kikuriyou/articles/2603210527_openclaw-tos-research)でも整理しています）。
  - APIキーをプロキシで注入する仕組み：今回はスキップします。
- **外向き通信の制御**
  検索やライブラリの追加が想定されるため、一律禁止ではなく、subagentの種類によって許可・禁止を指定したいです。万が一のプロンプトインジェクションが怖いので、許可する場合もドメイン指定などの許可リスト方式で行います。
- **CPUやメモリなどの使用リソースの上限設定**：設定できるようにしたいです。
- **sandbox内でDockerを使えるか**：使いたいです。
- **ログの取得しやすさ**：現時点では考慮しなくて良いことにします。


## 2026年11月時点のsandboxツールの比較

まず、候補となるツールをざっくり比較します。

| ツール | 実行環境 | 特徴 | 起動時間 |
|---|---|---|---|
| [sandbox-runtime（srt）](https://github.com/anthropic-experimental/sandbox-runtime) | ローカル | Anthropic製。OSのsandbox機能でプロセスをラップ。Claude Codeのsandboxの土台 | ほぼゼロ |
| [nono](https://github.com/always-further/nono) | ローカル | OSのsandbox機能を利用。プロキシによる認証情報注入、スナップショットからのロールバックなど | ほぼゼロ |
| [Docker Sandboxes（sbx）](https://docs.docker.com/ai/sandboxes/) | ローカル / クラウド | コーディングエージェント専用のmicroVM。sandboxごとに専用のDocker Engine | 公式の数値記載なし |
| [microsandbox](https://github.com/superradcompany/microsandbox) | ローカル | 汎用のmicroVM。SDKからコードで起動・制御できる | 100ms未満（公称） |
| [E2B](https://e2b.dev/) | クラウド | Firecrackerベースのクラウドsandbox | ー |
| [Daytona](https://www.daytona.io/) | クラウド | 従量課金のみで月額料金なし | 90ms未満（公称） |

クラウド型は、大量に並列実行したい場合や、手元のマシンから切り離して長時間動かしたい場合に向いています。今回はローカル実行を優先するので、以降はローカルのsandboxツールに絞って詳しく比較します。


## ローカルsandboxツールの比較

ローカルのsandboxツールを、以下の観点で整理します。

| | srt | nono | Docker Sandboxes（sbx） | microsandbox |
|---|---|---|---|---|
| 隔離方法 | OSレベル（macOS: Seatbelt / Linux: bubblewrap） | OSレベル（macOS: Seatbelt / Linux: Landlock） | microVM | microVM（libkrun） |
| 起動時間 | ほぼゼロ | ほぼゼロ | 公式の数値記載なし（初回はmicroVMの初期化で時間がかかる） | 100ms未満（M1でのゲスト起動、公称） |
| 認証情報の渡し方 | 読めなくする（deny）か、ダミー値にして通信時に本物へ差し替える（mask） | sandbox外のプロキシが本物のキーを注入 | ホスト側のプロキシが認証ヘッダを注入。サブスクはsandbox内でログイン | 宛先ホストと紐づけて登録し、VM内には入れない |
| 外向き通信の制御 | ドメインの許可リスト＋拒否リスト（拒否が優先） | プロキシ経由のドメインフィルタ | 既定で全拒否＋許可・拒否ルール | ホスト・ポートの許可リスト |
| 使用リソースの上限設定 | 記載なし | 記載なし | `--cpus` / `--memory` | CPU数・メモリをSDKやYAMLで指定 |
| sandbox内でのDocker | 不可 | 記載なし | 可（sandboxごとに専用のDocker Engine） | 可（公式ガイドあり） |
| 成熟度 | research preview | 開発が活発 | 製品版（ローカルは商用でも無料） | beta |

補足として、ツールごとの注意点を挙げます。

- **srt**：mask方式を使うにはTLS終端（experimental）が必要で、ファイルのmaskはLinuxのみ対応です。
- **nono**：built-inのプロファイルにClaude Code、Codex、piなどがあります。
- **sbx**：Claude Code、Codexなどは組み込みで、既定で `--dangerously-skip-permissions` 付きで起動します。agyやpiは組み込みにないため、Kitで自作する必要があります。また、`--cpus` の既定値は0（ホストのCPUを全部使う）なので、並列で動かすなら明示的に指定します。ホストの `~/.claude` などのユーザー設定は引き継がれません。
- **microsandbox**：外向き通信が既定で全拒否になるかはドキュメントに明記がなく、導入時に検証が必要です。

:::message
「記載なし」は、2026年11月時点の公式ドキュメント・READMEで確認できなかったことを意味します。
:::

### 隔離方法による違い

比較表の違いの多くは、隔離方法の違いから来ています。

```mermaid
flowchart LR
  subgraph OSレベル
    A1[エージェント<br>（ホスト上のプロセス）] --> K1[ホストのカーネル<br>（ルールを毎回チェック）]
  end
  subgraph microVM
    A2[エージェント] --> K2[VM専用のカーネル] --> H[ハイパーバイザー] --> K3[ホストのカーネル]
  end
```

**OSレベルの軽量sandbox**では、エージェントはホスト上の普通のプロセスで、「このフォルダは読めない」「このホスト以外には通信できない」といったルールをホストのカーネルがチェックします。新しく立ち上げるものがないので、起動はほぼゼロ秒で、メモリもほとんど余分に使いません。一方で、カーネルを共有しているので、ルールの書き漏れや、カーネルの脆弱性からルールの外に出られる可能性があります。Dockerはカーネルの機能を直接使うため、中でDockerを動かすこともできません。

**microVM**では、エージェントは小さな仮想マシンの中で、VM専用のカーネルの上で動きます。中で何をしても影響はVMの中に閉じるので、隔離はOSレベルより一段強くなります。VMの中は「まるごと1台のマシン」なので、Dockerを動かす、パッケージを入れるといった普通の開発作業がそのままできます。また、VMには「CPU何個、メモリ何GB」という単位が最初からあるので、リソース上限も自然にかけられます。代わりに、カーネルを起動する分の時間とメモリがかかり、ホストにKVMなどの仮想化機能が必要です。

選定の観点に照らすと、次のようになります。

- **外向き通信の制御**：隔離方法によらず、4ツールとも許可リスト方式で制御できます。情報の持ち出し対策は、隔離方法とは別に、通信制御と認証情報の扱いで決まります。
- **使用リソースの上限設定**：組み込みで設定できるのはmicroVM型（sbx、microsandbox）だけです。OSレベル型では、cgroupなど外側の仕組みで別途かける必要があります。
- **sandbox内でのDocker**：使えるのはmicroVM型だけです。

今回はsubagentにある程度自由に作業させたい（Dockerでテスト用のDBを立てる、パッケージを入れるなど）ので、**microVM方式**にします。

### 結局、Docker Sandboxesとmicrosandboxのどっち？

microVM方式の2つは、どちらも今回の要件をおおむね満たします。

- **Docker Sandboxes**：コーディングエージェント専用で、認証情報の注入やネットワークポリシーがCLIで揃っています。ローカルとクラウドを同じCLIで扱え、`sbx move` でsandboxをローカルとクラウドの間で移動できます。
- **microsandbox**：汎用のmicroVMで、起動が速く、デーモンなしでSDKからハーネスのコードに直接組み込めます。

今回はローカル開発での利便性を考え、起動時間が速いmicrosandboxを選定しました。後々クラウド環境に移行することを想定しているなら、Docker Sandboxesの方が楽になりそうです。


## おわりに

今回の用途から最終的にmicrosandboxを選定し、現在実装して特に問題もなく使っています。

ただ、要件が違えば他のツールが選ばれることも容易に想像できました。たとえば、Dockerを使わず軽さを優先するならOSレベル型、クラウドで大量に並列実行するならクラウド型が候補になります。

また、エージェント用sandboxツールはちょうど今変化が大きい領域です。今後も最新情報を追いつつ、要件を整理しながら検討していく必要がありそうです。

### 参考リンク

- [anthropic-experimental/sandbox-runtime — GitHub](https://github.com/anthropic-experimental/sandbox-runtime)
- [always-further/nono — GitHub](https://github.com/always-further/nono)
- [Docker Sandboxes — Docker Docs](https://docs.docker.com/ai/sandboxes/)
- [Docker Sandboxes — Security](https://docs.docker.com/ai/sandboxes/security)
- [sbx create — Docker Docs](https://docs.docker.com/reference/cli/sbx/create/)
- [Why MicroVMs: The Architecture Behind Docker Sandboxes — Docker Blog](https://www.docker.com/blog/why-microvms-the-architecture-behind-docker-sandboxes/)
- [superradcompany/microsandbox — GitHub](https://github.com/superradcompany/microsandbox)
- [E2B Pricing](https://e2b.dev/pricing)
- [Daytona Pricing](https://www.daytona.io/pricing)
