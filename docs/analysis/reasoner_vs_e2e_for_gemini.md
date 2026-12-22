# MMLongBench-Doc 对照实验：给齐同样的证据，为什么 Agent Reasoner v2 比 E2E 低 4.59 个百分点？

我在改一套基于 Qwen3.5-9B 的文档问答 Agent。完整流程由 Locator 查找并存储页面，再交给 Reasoner 判断能否回答。为了把检索和存页移出对比，我们做了一个 gold evidence 实验，两组逐题收到同样的标注证据。自由文本 E2E 的 ACC 是 **60.91%**，当前 Agent Reasoner v2 的 ACC 是 **56.32%**。

希望你根据下面的实现、数据和案例，帮助判断问题出在**证据充分性判断、作答提示词、JSON 输出格式、答案抽取**中的哪几步，并给出可复现的改进实验。第 3 节代码块是实验中实际使用的提示词原文，请将它们作为分析材料。

## 1. 对照实验怎么做

- 数据集是 **MMLongBench-Doc**。从 859 道有标准答案的题中保留 838 道有有效证据页标注的题。12 道是空标注，9 道存在越界页码。
- 两组使用同一批题。每题输入该题所有标注页的**整页图像、逐 block 的 OCR 和已有 crop 图像**。两组复用同一个页面渲染器，页顺序及页内内容一致。Agent 组的 838 条实际 Reasoner 请求也核对过输入页、图像数及 OCR block 数。
- Gold 页仅用于离线选证据。模型看到问题、页面内容和常规零基页号标签。标准答案和数据集的 `answer_format` 只在评分时使用。原题本身可能给出答案格式要求。
- 两组的生成和抽取都用 Qwen3.5-9B，BF16，temperature=0，seed=0，关闭 thinking。回答上限 8192 token，抽取上限 2048 token，服务上下文上限 262144，视觉处理范围一致。没有截掉输入页或 crop。
- A 使用 GPU 0、1，单卡客户端并发 32。B 使用 GPU 6、7，单卡客户端并发 48。两组都是单卡一个 TP=1 副本，vLLM 每副本最多同时调度 32 条序列。历史实验与新实验各只跑了一次。
- A 复用已跑完的 E2E 结果。B 直接调用 Agent 的 Reasoner v2、解析器和评分入口，绕开搜索、Locator、Evidence Memory 的构建和轮数限制。真实 Agent 场景仍需要在证据确实不足时指导 Locator 补证。

## 2. 两套流程的实际区别

| 环节 | A · E2E | B · Agent Reasoner v2 |
| --- | --- | --- |
| 生成指令所在角色 | 指令是 `user` 多模态消息中的第一段文本 | 单独的 `system` 消息 |
| 问题位置 | 问题在证据后 | 问题在证据前 |
| 生成目标 | 根据文档自由作答，要求在不能作答时输出 `Not answerable` | 在 JSON 中给出 `analysis` 和 `status`，再给 `answer` 或 `missing` |
| 可答时送去抽取的内容 | 自由文本回答全文 | 通常是 `analysis + "\n\n" + answer`，两段放进同一个 `Analysis:` 文本字段 |
| 生成方认为不可答时 | 仍把非空自由文本送给抽取器，抽取器可能产出 `Not answerable` | 合法 `insufficient` 直接结束评分路径。抽取器未调用，固定分母下这题计 0 |
| 格式异常处理 | 自由文本直接进入抽取流程 | 尝试 JSON 解析和修复。无法解析、纯文本等情况有原文抽取回退 |
| 抽取提示词与消息角色 | 两组相同。详见第 3.3 节 | 两组相同。区别在于送给它的回答内容 |
| 官方评分 | 对抽取结果算逐题分数和总体 ACC/F1 | 同一个评分实现及同一题集 |

生成请求结构如下。代码里的 `evidence_parts` 在同一题上等价。每页依次发送 `page_index={index} full page image:`、整页图，以及后续 OCR 和 crop。

~~~python
# E2E
messages = [{"role": "user", "content": [
    {"type": "text", "text": E2E_INSTRUCTION},
    *evidence_parts,
    {"type": "text", "text": "Question: " + question},
]}]

# Agent Reasoner v2
messages = [
    {"role": "system", "content": REASONER_V2_PROMPT},
    {"role": "user", "content": [
        {"type": "text", "text": "Question: " + question},
        *evidence_parts,
    ]},
]
~~~

Reasoner v2 当前靠提示词约束 JSON。请求未附带服务端 JSON schema 或 `response_format`。解析器先尝试直接解析，兼容 Markdown 围栏、可定位的 JSON 和可修复的 JSON。它将字符串数组形式的 `answer` 序列化成字符串供下游使用，也接受非空字符串形式的 `answer`，因此模型把列表写成一句话时仍可能通过结构校验。对于合法 `insufficient`，程序保留 `missing`，将字符串条目转成 `{"missing_claim": "..."}`。该分支的 `analysis` 留在原始日志里。

### 两边共用的抽取请求

~~~
user: <第 3.3 节完整抽取提示词>

assistant: "\n\nQuestion:" + question + "\nAnalysis:" + raw + "\n"
~~~

- E2E 的 `raw` 是生成模型的自由文本输出。
- Agent v2 的 `raw` 通常是 JSON 中的 `analysis`、两个换行、JSON 中的 `answer`。有 `answer` 而无非空 `analysis` 时，只传 `answer`。指定的格式异常回退会传原始生成文本。
- 抽取器看不到证据页。两个实验都要求出现 `Extracted answer:` 和 `Answer format:`，实际解析取两者之间的文本。评分器依据**数据集标注**的答案类型计算分数，抽取器自己写的 `Answer format` 只在这里提供文本边界。
- 对 List，官方评分先对齐元素个数，元素个数不同直接记 0。元素转成可比分数时涉及字符串规范化、排序以及精确或相似度规则，附带类型说明、额外元素或不匹配的页码格式都可能导致失分。空列表和空列表在当前代码里判满分。

## 3. 三份完整提示词原文

### 3.1 E2E 回答指令

~~~~text
Read all pages of the document and answer the question based on the document. If the question cannot be answered from the document, answer 'Not answerable'.
~~~~

### 3.2 Agent Reasoner v2 系统提示词

~~~~text
You are the Reasoner for multimodal document question answering. Answer the user's question accurately and concisely using only the supplied evidence memory.

## Understand the evidence

Use full-page images, OCR text, and available crops together. Use full-page images to understand layout and order, OCR text to obtain textual information, and crops to inspect visual details.

The `page_index` labels are zero-based physical PDF indices. Resolve page and section references using visible numbering, headings, and page content. A numbering mismatch alone does not imply that evidence is missing.

## Reason and decide

Identify and integrate relevant evidence across the supplied pages. Perform the necessary reasoning, calculations, or comparisons according to the question.

Return `answerable` whenever the supplied evidence directly supports the answer or allows it to be derived.

Use `insufficient` only when a specific fact essential to answering the question cannot be established. Do not require additional evidence, precision, or confirmation beyond what the question needs.

## Output format

Return a single valid JSON object with the fields in the order shown below.

Use `analysis` to briefly describe your evidence-based reasoning. Keep the analysis concise and proportional to the complexity of the question.

Use `answer` to answer the question directly and completely, following the requested answer format. Represent a single answer as a string and a list answer as an array of strings.

If the evidence is sufficient:

{"analysis":"Brief evidence-based reasoning.","status":"answerable","answer":"Direct answer."}

If the evidence is insufficient:

{"analysis":"Evidence analysis and information gaps.","status":"insufficient","missing":["Specific missing information"]}

Return only the JSON object.
~~~~

### 3.3 两边共用的答案抽取提示词

~~~~text
Given the question and analysis, you are tasked to extract answers with required formats from the free-form analysis. 
- Your extracted answers should be one of the following formats: (1) Integer, (2) Float, (3) String and (4) List. If you find the analysis the question can not be answered from the given documents, type "Not answerable". Exception: If the analysis only tells you that it can not read/understand the images or documents, type "Fail to answer".
- Please make your response as concise as possible. Also note that your response should be formatted as below:
```
Extracted answer: [answer]
Answer format: [answer format]
```

Please read the following example, then extract the answer from the model response and type it at the end of the prompt. 

---
Question: List the primary questions asked about the services in this report.
Analysis:  The primary questions asked about the services in the report for The Limes Residential Home are:\n\n1. Is the service safe?\n2. Is the service effective?\n3. Is the service caring?\n4. Is the service responsive?\n5. Is the service well-led?
Extracted answer: ['Is the servife safe?', 'Is the service effective', 'Is the serve caring?', 'Is the service responsive?', 'Is the service well-led?']
Answer format: List

---
Question: How many regulations of the HSCA 2008 are breached in all according to this report?
Analysis: According to the report, the provider breached 10 Health and Social Care Act 2008 (Regulated Activities) Regulations in total. Here are the specifics:\n\n1. Regulation 13: Safeguarding service users from abuse and improper treatment\n2. Regulation 12: Safe care and treatment\n3. Regulation 18: Staffing\n4. Regulation 11: Need for consent\n5. Regulation 10: Dignity and respect\n6. Regulation 9: Person-centred care\n7. Regulation 17: Good governance\n8. Regulation 18 (CQC Registration Regulations 2009): Notification of other incidents\n9. Regulation 18: Failure to maintain an accurate and up-to-date care plan\n10. Regulation 11: Failure to implement the Mental Capacity Act 2005 code of practice effectively\n\nThese breaches involve issues concerning staffing, safeguarding, medicines management, dignity and respect, consent, care planning, governance, and failure to notify the CQC of incidents.
Extracted answer: 10
Answer format: Integer

---
Question: According to the survey that is the percentage of Chinese who are paying more or about the same attention to politics after Trump's election?
Analysis: The survey provided does not specify the percentage of Chinese individuals specifically who are paying more or about the same attention to politics after Trump's election. The report focuses primarily on American demographics and does not include specific details about the Chinese population in relation to this question. If you need information about a different demographic or a summary of the findings from the American demographic, I can certainly help with that!
Extracted answer: Not answerable
Answer format: String

---
Question: How many quotations from male respondent over 50 years old are included in this report?
Analysis: The image you've provided appears to be a screenshot of a document with multiple charts. However, the text is too small and blurry to read accurately. If you can provide a clearer image or more context, I might be able to help you with your question.
Extracted answer: Fail to answer
Answer format: String

---
~~~~

## 4. 实测结果与失分拆分

### 总体指标

| 指标 | E2E | Agent Reasoner v2 |
| --- | ---: | ---: |
| 官方 ACC | **60.91%** | **56.32%** |
| 官方 F1 | 63.69% | 56.42% |
| 满分 | 468 | 437 |
| 部分得分 | 49 | 42 |
| 评分后为 0 | 321 | 271 |
| 未评分 | 0 | 88 |

按同一题比较，Agent 有 70 题升分、106 题降分、662 题持平。838 题均已结束，Agent 有 750 题进入评分，88 题在 `insufficient` 后止步。Agent 此次没有抽取或评分程序异常，输入未截断。有 3 次生成因为达到输出上限而截断，都走了格式异常回退。

E2E 归档原始指标为 ACC 60.79%、F1 63.56%。归档第 73 题的标准答案和抽取答案都是 `[]`，旧评分器因访问空列表而报错。用当前评分器复算已存的 E2E 抽取答案后，只有这一题变化。本文使用同评分器的 60.91% 对照。

### ACC 差距按 Agent 结果拆开

| Agent 结果 | 题数 | 这些题的 E2E ACC | 这些题的 Agent ACC | 对全体 838 题 ACC 的贡献 |
| --- | ---: | ---: | ---: | ---: |
| 正常解析为 `answerable` | 732 | 65.97% | 63.26% | −2.371 个百分点 |
| 合法 `insufficient` | 88 | 16.60% | 0.00% | −1.743 个百分点 |
| 格式异常，经回退送去抽取 | 18 | 71.68% | 49.62% | −0.474 个百分点 |

这三组按 Agent 的实际结果划分。统计的是各组逐题分差对总体的贡献。每组中的题目难度、答案类型和原始回答质量也可能不同，分组差值无法当作单独替换某个模块后的预期收益。

- **拒答**。88 道 `insufficient` 中，E2E 有 13 道满分、2 道部分得分、73 道得 0。前 15 道说明至少部分题在当前评分规则下有可取得的分数。E2E 答对可用于选出值得审查的样本，个别样本仍可能涉及标注、问题措辞或推断边界。
- **作答**。732 道已解析为 `answerable` 的题里，87 道最终低于 E2E。其中 82 道直接用 Agent 的 `answer` 评分时就低于 E2E 的最终分数，5 道的原始 `answer` 匹配或超过 E2E，抽取后才落后。直评分数会受输出措辞和标准格式影响，适合定位信息在哪一步变化。
- **抽取**。在同样的 732 道题上，直接用 `answer` 评分是 59.10%，现有抽取后为 63.26%。相对直评，41 道加分，9 道减分，其中 8 道从满分降到不足满分，39 道从不足满分升到满分。**全量删除抽取存在明显的得分风险。** 同时有多道样本表明，抽取器会用 `analysis` 里的数字覆盖正确的 `answer`。
- **解析**。解析路径计数为 strict_json 679，json_array 90，json_repair 29，trailing_json 22，unrecovered 13，plain_text 5。前两类包括能从围栏中取出后解析成功的 JSON。后两类共 18 道走了原文回退，其中 8 道满分。仅修复格式出错的请求所能触及的范围有限。
- **官方 F1 的额外差距**。官方实现会从 precision 分母中排除预测文本恰为 `Not answerable` 的题。E2E 有 73 条这种预测，Agent 已抽取结果有 3 条，另 88 个 `insufficient` 使用评测器的失败占位参与计算。做一个只改记账标签的离线检查，把这 88 条映射成 `Not answerable`，Agent ACC 仍是 56.32%，F1 会从 56.42% 变为 59.56%。这说明比较 F1 时需要明确状态映射口径。

### 按标准答案类型

| 数据集答案类型 | 题数 | E2E ACC | Agent ACC | Agent − E2E |
| --- | ---: | ---: | ---: | ---: |
| List | 149 | 52.11% | 40.44% | −11.67 个百分点 |
| Str | 241 | 70.46% | 63.38% | −7.08 个百分点 |
| Float | 159 | 72.96% | 70.44% | −2.52 个百分点 |
| Int | 289 | 50.87% | 50.87% | 0.00 个百分点 |

List 和 Str 合计占约 90% 的净失分。129 道两边都评分的列表题中，有 15 道 E2E 的列表长度与标准一致、Agent 不一致，反方向为 5 道。应检查漏项、额外项、页码和单位格式，以及抽取是否把本来应拆开的多个值合并成了一段文本。

## 5. 可以用来定位问题的真实样本

以下编号是 benchmark 样本索引，页码列指实际请求中的零基 `page_index`。表内的分析文字为节选或摘要。

| 样本 | 问题、答案与输入 | Reasoner v2 的行为 | 观察 |
| --- | --- | --- | --- |
| #492 | “How many triangles appear on the eighth side?” Gold / E2E 为 `4`。输入页 `[7]`。 | `analysis` 已识别出幻灯片脚标 8，也数出 4 个三角形。它把 “eighth side” 理解成几何图形的第八个边，最终判 `insufficient`。 | 候选答案已经出现。题目指代的合理解释及 `status` 判定需要分开考虑。 |
| #237 | “What date is mentioned on the second page? Format the date as YYYY-MM” Gold / E2E 为 `2009-07`。输入页 `[2]`。 | `analysis` 识别出 July 2009，但把当前页当作标题页，推断下一物理页才是第二页，判 `insufficient`。 | 提示词已经提醒过零基页号和可见页码可能不同。还需要用同题消融验证更明确的页码策略是否有效。 |
| #803 | “What are the five steps of ValueEdge Insights?” Gold / E2E 为 Plan、Build、Test、Deliver、Run。输入页 `[16]`。 | `analysis` 已列出这五项，但根据页内标题和页码差异，要求再提供一页，判 `insufficient`。 | 术语或标题略有出入时，模型可能没有采用当前证据中最符合问题的解释。 |
| #199 | 列出介绍如何重装软件的页。Gold / E2E 为 Page 45、Page 49、Page 50。输入页 `[44, 48, 49]`。 | 原始 `answer` 只列了 Page 45、Page 49，抽取后同样漏掉 Page 50，得 0。 | 生成时可以逐页收集候选、核对是否漏项，再提交列表。 |
| #338 | NUSSU constituent clubs 和 committees 分别有多少，要求列表。Gold 为 `['15', '9']`，E2E 抽取为 `[15, 9]`。输入页 `[9]`。 | `analysis` 已正确读出两项数字，却输出 `["15 constituent clubs", "9 committees"]`，抽取原样保留，得 0。 | 数字正确。列表元素输出粒度和单位策略需要单独解决。 |
| #174 | “Which country had the highest percentage of respondents for whom traditional values mean a lot?” Gold / E2E 为 `Oman`。输入页 `[10]`。 | `analysis` 写的是 Oman 最高，为 60%。`answer` 是 `Oman`。抽取器却输出 `Extracted answer: 60` 和 `Answer format: Integer`，得 0。 | 将 `analysis` 和 `answer` 连在一起交给自由文本抽取器，可能让它用邻近数字替换回答字段里的正确实体。 |

## 6. 我建议优先怎么改

### 第一优先级：让结构化 `answer` 成为抽取的主输入，保留必要的规范化

先用**已保存的 732 条 `answerable` 输出**做离线对照，保持生成和证据固定。比较三种处理：

1. 现有抽取器看 `analysis + answer`，作为对照。
2. 同一抽取器只看问题和 `answer`，验证拿掉分析里的干扰值会怎样。
3. 让抽取器分别收到 `Question`、`Candidate answer`、可选的 `Supporting analysis`。明确要求保留候选的实体、数值、时间及逐项含义，只按问题做格式规范化。分析可用于补全确实缺失的答案成分，这类改写应单独记录。

同时加入“通过确定性格式校验就直接评分”的候选路径。对合法字符串数组，直接保留元素边界。对标量保留问题要求的单位、名称和日期格式。格式不清楚时再调用抽取。不应按标准答案选择哪条路径，也不建议把非数字解释一律删掉。用 `#174`、`#338` 及现有抽取明显帮助的题做回归，主要看逐题分数升降和列表长度错误。

### 第二优先级：改进 `insufficient` 的触发条件

提示词可以要求模型先写出证据支持的候选答案，再检查是否确实缺少一个必须事实。对页码、图号、翻译不顺或标题略有不同，先尝试用页内编号、标题和内容做消歧。对 `List` 和计数题，核对题目是要求遍历整文档，还是要求枚举给定证据中已经覆盖的对象。对问法包含轻微歧义、但证据支持明显首选解释的题，允许按该解释作答并在分析里标注假设。

可以先在现有的 88 道 `insufficient` 题上做一个受控重跑。固定证据和模型，对比原判定、修改判定提示词、要求输出证据支持的最佳候选三个条件。记录分数、候选是否已写在原 `analysis`、还缺什么事实。另保留一组确实缺页或不可答的题，观察改动有没有让实际 Agent 把缺证据的题过早当成已完成。纯 gold 实验可以试“优先给出最佳候选”，上线使用仍需要可信的补证信号。

### 第三优先级：分开检验生成提示词和 JSON 约束

在同一证据输入、消息角色、问题位置、解码配置和抽取路径上成对变化，每次只改一个因素：

| 对照 | 固定项 | 唯一改变的因素 |
| --- | --- | --- |
| 自由文本 vs 结构化 | E2E 任务指令、证据、问题位置、同一个抽取策略 | 输出自由文本，或输出只含 `answer` 的 JSON |
| 是否设置充分性判定 | 同一套消息结构和 JSON `answer` 形状 | 是否加入 `status` / `missing` 判定 |
| Agent 的细化提示 | 相同结构和评分路径 | 是否加入逐页查漏、严格元素粒度、页码消歧和适度推断的内容 |
| 问题位置 | 同一生成指令、格式、证据与评分 | 问题放证据前或后 |

做格式对照时，抽取器拿到统一的候选文本。结构化组解出 `answer` 再送入，共用相同的下游数据槽。保留完整生成文本以便区分语义漏答、JSON 格式错误和抽取改写。抽取对照可以先在现有输出上完成，然后再跑需要重新生成的条件。

### 输出规范和衡量指标

- 结构化答案可以对标量和列表分别做类型检查，并对明确要求多项的题保留数组。数字列表用最小答案单元，页面引用采用题目要求的形式。对存在歧义的格式保留原义，避免在规范化时擅自改变答案。
- 抽取后记录是否改写原候选的实体、数值、单位和列表元素数。把内容改写与标点、序列化等格式改写区分开，便于追查 `#174` 这类问题。
- 每个条件报告全 838 题的 ACC、F1、满分、部分分、已评分 0 分、拒答及接口/解析/抽取错误。重点另列 List、Str、E2E 答对而 Agent 拒答、原 `answer` 满分但抽取失分。F1 比较额外写清 `insufficient` 和 `Not answerable` 的映射口径。

## 7. 希望 Gemini 重点回答

1. 结合数据和代码，哪些问题最值得先修？哪些结论还需要消融才能确认？
2. 请给出一版可直接替换的 **Reasoner v2 提示词**。保留可用于 Agent 补证的 `status` 和 `missing`，减少页码、标题或题面轻微歧义导致的误拒答，并改进逐页检查和列表答案的元素格式。
3. 请给出一版**以候选 `answer` 为主的答案抽取提示词**及输入消息结构，能够处理至少 `#174` 和 `#338` 两种失败。请说明什么时候可以跳过 LLM 抽取，什么时候应保留。
4. 如果预算只够两三个实验，如何安排才能区分提示词、拒答、JSON 格式和抽取各自的影响？请给出每轮固定项、改动项和判定指标。
