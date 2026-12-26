# Mix 第一期 · 回复对象数据集与标注规范

**评审稿 1.0-draft**　[按场景读 24 条样例](examples.md) · [逐行 JSON](examples.jsonl) · [格式约束](sample.schema.json)

一条样本记录**用户点开翻译预览的那一刻，凭当时能看到的聊天，中文草稿在回应哪条消息**。比如“盾牌卖五十金币”可以同时属于游戏、交易和报价。第一阶段只需要学会它回应了问盾牌价格的那一条。

## 1. 先学会标一条

> **m1　Mia**　What time will you log in?（你几点上线？）  
> **m2　Ren**　何時にログインする？（你几点上线？）  
> **m3　Mia**　Where should we meet?（在哪儿集合？）

| 同一段历史下的三个独立草稿 | 判断 | 应标的消息 |
|---|---|---|
| 我八点半上线。 | 两个人都问了时间，无法唯一定位 | `AMBIGUOUS`，可能是 m1 或 m2 |
| Mia，我八点半上线。 | 名字排除 m2，时间排除 m3 | `SINGLE`，确定 m1 |
| Mia，我八点半上线，咱们在北门集合。 | 时间和地点分别回答了 Mia 的两个问题 | `MULTIPLE`，确定 m1 和 m3 |

**标到消息这一级。** 同一个人可以连问两句，同一个名字也可能出现在不同频道。直接选玩家会丢掉这些区别。读完草稿后，尝试说清楚“哪个词或哪句话，回答了哪条消息里的什么内容”。

## 2. 标签怎么选

全样本只选一个主标签。用 `target_message_ids` 记录所有确定直接回应的消息，用 `possible_message_ids` 记录有依据但无法确认的候选。两个数组都按公屏顺序写，没内容就填 `[]`。

| 主标签 | 标注员要找的证据 | 确定数 | 可能数 | 对照例 |
|---|---|---:|---:|---|
| `SINGLE` 单条回复 | 只有一条得到明确回应，能排除其他合理候选 | 1 | 0 | ex03、ex06、ex10 |
| `MULTIPLE` 同时回复多条 | 有证据表明草稿确实在回答两条或更多消息 | ≥2 | 0 | ex04、ex07、ex11 |
| `AMBIGUOUS` 指向不确定 | 有合理候选，但没有足够依据锁定回应对象 | 0 | ≥1 | ex02、ex09、ex13、ex17 |
| `BROADCAST` 群体喊话 | 有明确群体听众，无具体被回答的消息 | 0 | 0 | ex08、ex14、ex19 |
| `NEW_TOPIC` 主动开新话题 | 可以独立理解，无明确群体听众，无需回指前文 | 0 | 0 | ex12、ex15、ex23 |
| `INSUFFICIENT` 缺少必要上下文 | 明显依赖前文，但缺少可用的对应消息 | 0 | 0 | ex16、ex20、ex22、ex24 |

### 建议按这个顺序判断

1. **找直接回应。** 把草稿按意思拆开，分别找问题与答案、请求与承诺、说法与否认、邀请与接受等关系。引用、物品、数字、名字和频道可以帮助排除干扰。仅仅说的是同一场战斗，不足以建立回复关系。
2. **区分“都答了”和“都可能”。** 有两个独立对应关系，或“你俩要的药我都带了”明确覆盖两条索药消息，标 `MULTIPLE`。两个玩家都问价格，只回“五十金币”，标 `AMBIGUOUS`。一条消息里连问两件事，草稿都回答了也只算一个 ID。
3. **检查短回复。** “好”“收到”“我也是”等缺少可区分线索。按本稿的保守约定，只有一个合理候选也标 `AMBIGUOUS`，候选数组可只有一项。没有任何可承接的历史则标 `INSUFFICIENT`。短句“盾牌五十”包含物品和报价，照常判断。
4. **没有直接回应时，检查缺失线索。** “你列的第二个”需要那份列表。列表不可见、关键字无法辨认或所有可见消息都与关键细节矛盾时，标 `INSUFFICIENT`。仅失去作者名、时间或语种，但正文足够时，继续按语义判断。
5. **能独立成立时，看听众。** “全队集合”面向整个队伍，标 `BROADCAST`。“明天维护到几点”没有指定听众，标 `NEW_TOPIC`。在公共频道发言不自动算群体喊话。若“大家”后面明确答复某个问题，仍优先标直接回复。

**不要猜。** 最近、窗口里唯一、与草稿同语种、名字听起来像某国人，都不能单独定案。仅作背景的消息不填进任一数组。目标已确定但附带一句独立寒暄时，只标直接回复。若一半肯定回 m1，另一半可能回 m2 或 m3，现有字段不能无损表达，暂存提议标签并置为 `disputed`，在理由中逐项写明，不进入训练。

## 3. 一条数据长什么样

以 ex03 为例。这里为了阅读而换行，存盘采用 UTF-8 无 BOM 的 JSONL，每一行是完整的一个对象。所有键都要有，仅约定可空的字段用 `null`。这是离线数据格式，与 [运行时事件协议](../../../contracts/v1/README.md) 分开版本管理。

```json
{
  "schema_version": "1.0-draft",
  "sample_id": "ex03",
  "conversation_id": "conv01b",
  "group_id": "grp01",
  "source": "synthetic_example",
  "scenario": "组队集合",
  "context": [
    {"message_id": "m1", "speaker_id": "u1", "speaker_name": "Mia", "language": "en", "channel": "party",
     "seconds_ago": 21, "text": "What time will you log in?", "revision": 1},
    {"message_id": "m2", "speaker_id": "u2", "speaker_name": "Ren", "language": "ja", "channel": "party",
     "seconds_ago": 10, "text": "何時にログインする？", "revision": 1},
    {"message_id": "m3", "speaker_id": "u1", "speaker_name": "Mia", "language": "en", "channel": "party",
     "seconds_ago": 3, "text": "Where should we meet?", "revision": 1}
  ],
  "draft": {
    "text": "Mia，我八点半上线。",
    "language": "zh-CN"
  },
  "label": {
    "intent_type": "SINGLE",
    "target_message_ids": ["m1"],
    "possible_message_ids": [],
    "target_language": "en"
  },
  "annotation": {
    "difficulty": "medium",
    "phenomena": ["name_cue", "same_speaker", "parallel_requests"],
    "reason": "点名 Mia 排除了 Ren 的 m2。Mia 的两条消息中，只有 m1 问时间，m3 问地点。",
    "review_status": "pending"
  }
}
```

| 部分 | 写入规则 | 用途 |
|---|---|---|
| `schema_version`、`sample_id` | 本稿固定 `1.0-draft`，样本 ID 全库唯一 | 追踪与校验 |
| `conversation_id`、`group_id` | 前者串起同一会话的预览，后者绑定同源会话与改写版本 | 防止拆分泄漏 |
| `source`、`scenario` | 来源与场景，例如 `synthetic_example` 和“组队集合” | 分层检查，禁止给模型看 |
| `context` | 预览时可用的 0–32 条历史消息，按系统接收顺序从早到晚 | 模型可见的历史 |
| `draft` | 本次未发送的原草稿 `text`，一期语言固定 `zh-CN` | 模型要理解的句子 |
| `label` | 主标签、确定数组、可能数组和可推导的目标语种 | 监督答案与核对 |
| `annotation` | 难度、现象、理由、复核状态 | 质检，禁止给模型看 |

### 历史消息的字段

| 字段 | 约定 |
|---|---|
| `message_id`、`revision` | 会话内稳定消息 ID。修订号从 1 起，只保留预览时可见的最新版。用 ID 关联答案，不能把编号当语义特征。 |
| `speaker_name`、`speaker_id` | 前者为屏幕显示名的化名，可重名。后者为有可靠依据时才填写的会话内说话人代号。两者均可未知。不能仅靠同名推断账号相同。 |
| `text` | 当时能看到的正文。保留否定、错字、表情、缩写和仍可用的 OCR 残片。阅读版的中文释义不写回输入。 |
| `language` | 使用当时观测结果，本稿范围为 `en`、`ja`、`ko`、`zh-CN`、`und`。未知用 `und`。样例语言为模拟观测值。其他已知语种另存待扩展。 |
| `channel` | 当时可见的频道，例如 `party` 小队、`guild` 公会、`trade` 交易。未知填 `null`。 |
| `seconds_ago` | 预览时间减消息采集时间，按整秒向下取整。时间缺失或时钟冲突填 `null`，不要填 0 或用它重排历史。 |

**语种单独处理。** 只有 `SINGLE` 且目标的观测语种已知时，`target_language` 才复制该语种。其余一律填 `null`，包括多个候选恰好同语种的情况。ex21 的“8472”足以定位 m1，却不能告诉我们该用哪种语言翻译。不能从点名、玩家身份或后续实际译文反推。

## 4. 标注与复核流程

1. **固定样本。** 优先沿用 Mix 预览快照。按当前默认窗口取至多 32 条、原文总计至多 12,000 个 UTF-16 代码单元，排除本人消息，沿用线上可用性过滤。保留到预览时为止的修订，不引入后来的纠错、翻译、用户最终选择或后续聊天。空草稿剔除。用户在界面手选对象或语种的请求单独留作策略测试。正文中的“Mia”属于可见文本。
2. **标明来源。** 本次手写示例用 `synthetic_example`。后续可区分模拟对话 `simulator`、取得同意并脱敏的真实样本 `consented_redacted`、有许可的数据 `licensed`。只保留必要内容，账号、联系方式、真实房号等作一致替换，草稿里的引用同步替换，重名和数字相等关系应保留。
3. **独立判断。** 正式批次建议两人分别只看公屏与草稿，先选关系，再写 ID，最后核对语种。理由用一句话指出支持点和最容易混淆的反例，例如“m1 要治疗，m2 明说不需要，所以选 m1”。不懂原文就交给对应语种复核。
4. **记录难点。** `difficulty` 用 `easy`（直接对应）、`medium`（需排除干扰）、`hard`（重名、证据缺失或规则边界）。`phenomena` 至少一项，可多选并沿用下表。难度只用于分析。
5. **处理分歧。** 初稿 `pending`。两人对主类、两个 ID 集和目标语种均一致且通过质检，才转 `approved`。有分歧置 `disputed`，由第三人核对证据和规则。无法表达、来源不合格或损坏的样本隔离或置 `rejected`。两人一致认为有歧义时，`AMBIGUOUS` 也可以通过复核。

| 现象分组 | 本批使用的 `phenomena` |
|---|---|
| 消息与身份 | `older_target` 较早消息、`same_speaker` 同一人多句、`same_name` 同名、`name_cue` 点名、`channel_cue` 明示频道 |
| 文本线索 | `negation` 否定、`item_cue` 物品、`number_cue` 数字、`conflicting_detail` 细节冲突 |
| 关系边界 | `parallel_requests` 同类请求、`multi_answer` 多项回应、`short_reply` 极短回答、`generic_reply` 通用应答、`one_candidate` 仅一候选 |
| 话题与听众 | `group_address` 群体称呼、`related_topic` 相关话题、`topic_shift` 开新话题 |
| 快照质量 | `empty_context` 空历史、`missing_reference` 缺失指代对象、`ocr_partial` 识别残缺、`unknown_language` 语种未知、`revised` 已修订 |

## 5. 数据交给模型之前

- **检查每行。** 先按 [JSON Schema 2020-12](sample.schema.json) 检查字段、枚举和数组长度。额外核对样本 ID 唯一、快照内消息 ID 唯一、答案都在快照里、两个集合互斥且有序、语言与目标一致。不能把校验通过当作语义复核。
- **整组拆分。** 同会话、同模板改写、翻译版、增删干扰项、OCR 变体与近重复样本共用 `group_id`。先去重并合并关联组，再按组划分训练、验证、测试。比如 ex01–ex04 即使公屏有一个词不同也要放在同一组。与现有项目的冻结评测集隔离。
- **限制特征。** 只取上线时能取得的正文、顺序、草稿、显示名、频道与观测语种。当前 [Java 模型接口](../../../agent-java/src/main/java/com/mixtranslation/agent/model/ReplyTargetModel.java) 没有稳定账号 ID 和秒差，先留作审计。不得输入来源、场景、理由、标签、样本编号或复核状态。
- **对接两个输出。** 正式通过的六类样本都训练“属于哪类”。只有 `SINGLE` 额外训练“选中第几条”。ex03 的类别答案为 `SINGLE`，m1 在三条中的位置答案为 `[1, 0, 0]`。ex02 只训练类别，跳过位置损失，不能把 m1、m2 都标成正确答案。
- **业务确认另算。** 单条命中且语言已知才有资格进入自动翻译判断，仍须通过 [现有策略](../../../agent-java/src/main/java/com/mixtranslation/agent/core/TargetResolver.java)。可能集合用于复核歧义，不等于界面要展示的全部可选消息。

本目录的 24 条样例仅用于讨论规则，均为 `pending`。它们不参与正式训练、验证或测试，各类出现的次数也不代表真实流量比例。
