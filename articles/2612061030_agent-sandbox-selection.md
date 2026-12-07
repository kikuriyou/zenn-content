---
title: "コーディングエージェント用sandboxツールの選定"
emoji: "🍀"
type: "tech" # tech: 技術記事 / idea: アイデア
topics: ["sandbox", "microvm", "antigravity", "claudecode", "codex"]
published: false
---

## はじめに
この記事は [JP_Google Developer Experts Advent Calendar 2026](https://adventar.org/calendars/13174) の5日目の記事です。（滑り込みアウト）

最近はモデルの性能が上がり、ハーネスなしや最低限のハーネスでもコーディングエージェントがかなり良い仕事をしてくれるようになりました。一方でプロジェクトや組織に固有の評価方法・開発方針・プロセスを考慮してハーネスを作ると、そのプロジェクトでの性能はさらに向上します。ハーネスに組み込みたい機能の1つが検証プロセスです。仕様・設計・計画や実装について、同じプロバイダのモデルは似た結果を好む傾向があることは広く知られています。そのため、複数プロバイダのモデルにレビューさせることは品質向上の効果が大きいことが期待されます。

こうした背景から、筆者は Antigravity (agy)、Claude Code、Codex、pi agent を組み合わせて仕様や設計の検討・実装・レビューを行うハーネスを開発・運用しています。ただ各コーディングエージェント純正の権限設定は仕様も形式も異なり、保守運用の手間になっていました。

こういった課題に対してsandboxツール導入を検討しました。権限はsandbox側で設定し、その中でsubagentを `--dangerously-skip-permissions` などで完全オートに動作させられれば実装も保守運用も簡潔にできます。そのsandboxツールの選定の流れや考え方をこの記事にまとめます。

:::message
本記事は2026年11月時点の内容です。この領域は変化が速いため、実際の検討や利用の前には必ず公式ドキュメントや最新情報を確認してください。また、調査にはAIを活用した情報収集を含むため、誤りが混入している可能性があります。お気づきの点はご一報いただけると幸いです。
:::


## 選定の観点・要件の洗い出し

ツールを比較するにあたって、比較の観点や何を重視するかを整理しておきます。

まず agy、Claude Code、Codex、pi agentの4つのエージェントで使えることを前提とします。実行環境はローカル型とクラウド型の両方式がありますが、リソースを外に出したり、クラウド実行の従量課金を避けたいために、ここではローカル型を優先します。個人開発を前提としていますが、上手くいったら業務でも使いたいので商用利用できると嬉しいです。また、軽量で設定が手軽で費用が安いと使用感や保守運用的に嬉しいです。

認証情報の管理としては、各プロバイダの規約を守ることを前提にサブスクの認証情報を使えるようにしたいです。外向き通信は、検索やライブラリ追加があるので一律には禁止せず、subagentの種類ごとに許可・禁止を指定したいです。プロンプトインジェクション対策として、許可する場合もドメイン指定の許可リスト方式にします。

使用リソースについては、気づかぬうちにCPUやメモリを食いまくるのを避けるために上限を設定したいです。sandbox内でのDockerも想定します。一方、ログ取得については現時点では考慮しません。

| 観点 | 今回の要件・方針 |
|---|---|
| 対応エージェント | agy、Claude Code、Codex、pi agentの4つで使える |
| 実行環境 (ローカル or クラウド) | リソースの外出しやクラウド実行の従量課金を避けたいためローカル優先 |
| 商用利用 | 個人開発が前提だが、上手くいったら業務でも使いたいので可能だと嬉しい |
| 手軽さ・費用 | 軽量で設定が手軽、費用が安い |
| 認証情報の扱い | 各プロバイダの規約を守ることを前提に、サブスクの認証情報を使えるようにする |
| 外向き通信の制御 | 検索やライブラリ追加があるので一律禁止にはせず、subagentの種類ごとに許可・禁止を指定したい。プロンプトインジェクション対策として、許可する場合もドメイン指定の許可リスト方式にする |
| 使用リソースの上限 | 気づかぬうちにCPUやメモリを食いまくるのを避けるために設定できるようにしたい |
| sandbox内でのDocker | 使いたい |
| ログの取得しやすさ | 現時点では考慮しない |


## 2026年11月時点のsandboxツールの比較

前章でまとめた観点や要件で、候補となるツールをざっくり比較します。

| ツール | 実行環境 | 特徴 |
|---|---|---|
| [sandbox-runtime (srt)](https://github.com/anthropic-experimental/sandbox-runtime) | ローカル | Anthropic製でClaude Codeで使用される。OSのsandbox機能でプロセスをラップ |
| [nono](https://github.com/always-further/nono) | ローカル | OSのsandbox機能を利用。プロキシによる認証情報注入、スナップショットからのロールバックなど |
| [Docker Sandboxes (sbx)](https://docs.docker.com/ai/sandboxes/) | ローカル / クラウド | コーディングエージェント専用のmicroVM。sandboxごとに専用のDocker Engine |
| [microsandbox](https://github.com/superradcompany/microsandbox) | ローカル | 汎用のmicroVM。SDKからコードで起動・制御できる |
| [E2B](https://e2b.dev/) | クラウド | Firecrackerベースのクラウドsandbox |
| [Daytona](https://www.daytona.io/) | クラウド | 従量課金のみで月額料金なし |

各ツールはまず実行環境がローカルかクラウドかで全体的な特徴が分かれ、ローカル型の中でも、OSレベルの軽量sandboxか、microVMかで特徴が分かれるように見えます。クラウド型はワークロードを分離して多数のsubagentを並列実行したい場合やバックグラウンドで長時間動かしたいケースに場合に向いていると考えられます。ただ今回はローカル開発での利用を想定しており、リソースの外出しや従量課金を避けたいことから、ローカル型を中心に絞ります。

ローカル型の4ツールはどれも無料で商用利用できる点は共通していますが、その他の認証情報、外向き通信、リソース上限、Docker利用に関して違いが出てきます。そこで次の章ではローカル型の4ツールに絞ってこれらの観点で詳しく比較します。


## ローカル型sandboxツールの比較

ローカル型sandboxツールを詳しく比較するために、以下の観点で整理します。

| 観点 | 何を見るか・確認意図 |
|---|---|
| 隔離方法 | OSレベルの軽量sandbox、またはmicroVM。隔離方法によって他の観点の多くが影響される |
| 起動時間 | 基本的に早いほど体感が良いため |
| 認証情報の渡し方 | サブスクやAPIキーなどの認証情報をsandbox内にどう渡すか、セキュアな形で渡せるか |
| 外向き通信の制御 | subagentの種類ごとに許可リストで通信先を絞れるか |
| 使用リソースの上限設定 | 並列で動かしたときに、ホストのCPUやメモリを使いすぎないように |

隔離方法が他の観点の多くに影響を与えるため、その方式の違いを確認しておきます。

OSレベルの軽量sandboxでは、エージェントはホスト上の普通のプロセスとして「このフォルダを読めるか」「このホスト以外には通信できるか」といったルールをホストのカーネルがチェックします。VMを新しく立てるわけではないので起動時間やメモリのオーバーヘッドも小さくなります。一方でカーネルを共有しているため、ルールの抜け漏れやカーネルの脆弱性を原因としてルールが守られない可能性があります。Dockerはカーネルの機能を直接使うため、中でDockerを動かすこともできません。

microVMでは、エージェントは小さな仮想マシンの中で専用のカーネルの上で動きます。VMのハードウェア仮想化によって隔てられるため、隔離の度合いはOSレベルより強くなります。VMの場合はDockerを起動したりパッケージを追加したりといった処理が可能です。また、リソース上限もVMの元々の機能で設定できます。代わりに、起動のための時間やメモリがかかり、ホストにKVMなどの仮想化機能が必要です。

![OSレベルの軽量sandboxとmicroVMの隔離の違い](/images/articles/agent-sandbox-selection/comparison_os_base_micro_vm.png)

改めて、今回の各観点や要件で、sandbox-runtime、nono、Docker Sandboxes、microsandboxの4ツールを比較します。

| | sandbox-runtime | nono | Docker Sandboxes | microsandbox |
|---|---|---|---|---|
| 隔離方法 | OSレベル（macOS: Seatbelt / Linux: bubblewrap） | OSレベル（macOS: Seatbelt / Linux: Landlock） | microVM | microVM（libkrun） |
| 起動時間 | ほぼゼロ | ほぼゼロ | 公式の数値記載なし（参考：数秒程度[^sbx-boot]） | 100ms未満（公称） |
| 認証情報の渡し方 | 読めなくする（deny）か、ダミー値にして通信時に本物へ差し替える（mask）。maskはTLS終端（experimental）が必要で、ファイルのmaskはLinuxのみ | sandbox外のプロキシが本物のキーを注入 | ホスト側のプロキシが認証ヘッダを注入。サブスクはsandbox内でログイン | 宛先ホストと紐づけて登録し、VM内には入れない |
| 外向き通信の制御 | ドメインの許可リスト+拒否リスト（拒否が優先） | プロキシ経由のドメインフィルタ | 既定で全拒否＋許可・拒否ルール | ホスト・ポートの許可リスト。既定で全拒否かは明記なく要検証 |
| 使用リソースの上限設定 | 記載なし | 記載なし | `--cpus` / `--memory`。`--cpus` の既定値0はホストのCPUを全部使うので、並列時は明示する | CPU数・メモリをSDKやYAMLで指定 |
| 4エージェントへの対応 | 任意のプロセスをラップ | Claude Code、Codex、piはプロファイルあり。agyは自作 | Claude Code、Codexは組み込み（既定で `--dangerously-skip-permissions`）。agy、piはKitを自作。ホストの `~/.claude` などは引き継がれない | 汎用のため、各エージェント用のイメージを用意 |
| sandbox内でのDocker | 不可 | 記載なし | 可（sandboxごとに専用のDocker Engine） | 可（公式ガイドあり） |
| 成熟度 | research preview | 開発が活発 | 製品版（ローカルは商用でも無料） | beta |

隔離方法の違いを踏まえて比較すると、次のようなことがわかります。

- 外向き通信の制御は、隔離方法によらず4ツールとも許可リスト方式で実現できる。情報の持ち出し対策は、隔離方法とは別に、通信制御と認証情報の扱いで決まる。
- 使用リソースの上限設定は、microVM型（Docker Sandboxes、microsandbox）で行える。OSレベル方式では別途追加する必要がある。
- sandbox内でのDocker利用は、microVM方式のみで可能。

今回想定する用途では、リソース設定を行いたかったりDocker利用を想定していることから、microVM方式が適合していると言えます。microVM方式の2つはどちらも今回の要件をおおむね満たします。この2つの比較は以下のようにまとめられるでしょうか。

- Docker Sandboxesはコーディングエージェント専用で作られたため、認証情報の管理やネットワークポリシーが揃っています。ローカルとクラウドを両方扱えるため、はじめにローカルで開発して後々クラウドに移行することが可能。
- microsandboxは汎用のmicroVMで、起動が速く、デーモンなしでSDKからハーネスのコードに直接組み込める。

今回の用途では最終的に、ローカル開発での利便性を重視して起動が速いmicrosandboxを選定しました。その後実装、運用し、現在も特に問題もなく使っています。


## おわりに

以上、エージェント用sandboxツールの選定の考え方を簡単に紹介しました。全体の流れからもわかるように、要件が違えば他のツールが選ばれることも容易に想像できるかと思います。たとえば、Dockerを使わず軽さを優先するならOSレベル型、実行基盤を分離して大量にsubagentを並列実行するならクラウド型が有力になります。後々クラウド環境に移行することを想定している場合はDocker Sandboxesも良い選択肢になるでしょう。また、エージェント用sandboxツールはちょうど今、変化が大きい領域です。今後も最新情報を追いつつ、要件と照らし合わせながら検討していくようご注意ください。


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

[^sbx-boot]: 公式ドキュメントには起動時間の数値がないため、第三者による報告を参考として載せます。Codex CLIと組み合わせた解説記事では、microVMの起動によるオーバーヘッドは2〜5秒程度とされています（[Daniel Vaughan](https://codex.danielvaughan.com/2026/04/13/docker-sandboxes-codex-cli-microvm-isolation/)）。なお、バージョンによって起動が遅くなる不具合も報告されています（[docker/sbx-releases#961](https://github.com/docker/sbx-releases/issues/961)）。
