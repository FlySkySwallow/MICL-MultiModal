# 数据集体验截图解读

这份文档解读 16 道留出题的 80 张现场推理截图。每道题单独比较 ActICL 自适应、ActICL 固定 4 条、相似度检索 4 条、随机选例 4 条和零样本。

得分、保留示例数和工具记录均按截图抄录。两种 ActICL 设置使用联合 RL 模型，三种基线使用 Qwen2.5-VL-7B 底座。ScienceQA 与 VQAv2 使用精确匹配，CIFAR-100 使用类别词召回，Flickr30k 使用 CIDEr。获取 token 统计主动选例阶段，相似度检索、随机选例和零样本在此列显示 0。

[ScienceQA](#scienceqa) · [VQAv2](#vqav2) · [CIFAR-100](#cifar-100) · [Flickr30k](#flickr30k)

## ScienceQA

### sqa_00432 · 判断辉绿岩是矿物还是岩石

参考答案为 `rock`。

<details>
<summary>查看示例截图 · ActICL 固定 4 条</summary>

![ScienceQA sqa_00432 ActICL 固定 4 条作答截图](sqa_00432/ScienceQA-sqa_00432-ActICL固定4条.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | rock | 1 / 1 | 1 | 3,685 | 0 / 4 | [截图](sqa_00432/ScienceQA-sqa_00432-ActICL自适应.png) |
| ActICL 固定 4 条 | rock | 1 / 1 | 4 | 7,438 | 0 / 7 | [截图](sqa_00432/ScienceQA-sqa_00432-ActICL固定4条.png) |
| 相似度检索 4 条 | B. rock | 1 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_00432/ScienceQA-sqa_00432-相似度检索4条.png) |
| 随机选例 4 条 | B. rock | 1 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_00432/ScienceQA-sqa_00432-随机选例4条.png) |
| 零样本 | B. rock | 1 / 1 | 0 | 0 | 0 / 0 | [截图](sqa_00432/ScienceQA-sqa_00432-零样本.png) |

五种模式都判为岩石。基线答案带选项字母，归一化后依然命中。自适应与固定 4 条同分，获取 token 少 3,753。零样本也取得满分，这道题加示例没有带来可见得分收益。

### sqa_02218 · 辨认弹珠的属性

在 `soft` 与 `colorful` 中选择，参考答案为 `colorful`。

<details>
<summary>查看示例截图 · ActICL 固定 4 条</summary>

![ScienceQA sqa_02218 ActICL 固定 4 条作答截图](sqa_02218/ScienceQA-sqa_02218-ActICL固定4条.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | colorful | 1 / 1 | 1 | 3,194 | 0 / 4 | [截图](sqa_02218/ScienceQA-sqa_02218-ActICL自适应.png) |
| ActICL 固定 4 条 | colorful | 1 / 1 | 4 | 7,052 | 0 / 7 | [截图](sqa_02218/ScienceQA-sqa_02218-ActICL固定4条.png) |
| 相似度检索 4 条 | colorful | 1 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_02218/ScienceQA-sqa_02218-相似度检索4条.png) |
| 随机选例 4 条 | colorful | 1 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_02218/ScienceQA-sqa_02218-随机选例4条.png) |
| 零样本 | B. colorful | 1 / 1 | 0 | 0 | 0 / 0 | [截图](sqa_02218/ScienceQA-sqa_02218-零样本.png) |

所有模式都命中了颜色属性。自适应保留 1 条即可达到固定 4 条的得分，获取 token 少 3,858。零样本同样答对。

### sqa_03575 · 判断磁铁相吸还是相斥

参考答案为 `repel`（相斥）。

<details>
<summary>查看示例截图 · ActICL 固定 4 条</summary>

![ScienceQA sqa_03575 ActICL 固定 4 条作答截图](sqa_03575/ScienceQA-sqa_03575-ActICL固定4条.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | attract | 0 / 1 | 1 | 3,729 | 0 / 4 | [截图](sqa_03575/ScienceQA-sqa_03575-ActICL自适应.png) |
| ActICL 固定 4 条 | repel | 1 / 1 | 4 | 6,574 | 0 / 6 | [截图](sqa_03575/ScienceQA-sqa_03575-ActICL固定4条.png) |
| 相似度检索 4 条 | B. attract | 0 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_03575/ScienceQA-sqa_03575-相似度检索4条.png) |
| 随机选例 4 条 | repel | 1 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_03575/ScienceQA-sqa_03575-随机选例4条.png) |
| 零样本 | B. attract | 0 / 1 | 0 | 0 | 0 / 0 | [截图](sqa_03575/ScienceQA-sqa_03575-零样本.png) |

固定 4 条和随机选例答对，其余三种模式都选了相吸。截图提示自适应、固定 4 条、相似度检索、随机选例分别保留了 1、4、4、1 条与待答题同题干且同答案的示例。相似度检索看到同题示例后仍答错，固定和随机模式的命中也应结合这一提示解读。

### sqa_06892 · 判断哪种鸟的喙也适合从泥里滤食

参考答案为 `northern pintail`（针尾鸭）。

<details>
<summary>查看示例截图 · ActICL 自适应</summary>

![ScienceQA sqa_06892 ActICL 自适应作答截图](sqa_06892/ScienceQA-sqa_06892-ActICL自适应.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | northern pintail | 1 / 1 | 1 | 4,335 | 0 / 4 | [截图](sqa_06892/ScienceQA-sqa_06892-ActICL自适应.png) |
| ActICL 固定 4 条 | northern pintail | 1 / 1 | 4 | 7,234 | 0 / 6 | [截图](sqa_06892/ScienceQA-sqa_06892-ActICL固定4条.png) |
| 相似度检索 4 条 | northern pintail | 1 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_06892/ScienceQA-sqa_06892-相似度检索4条.png) |
| 随机选例 4 条 | northern pintail | 1 / 1 | 4 | 0 | 0 / 0 | [截图](sqa_06892/ScienceQA-sqa_06892-随机选例4条.png) |
| 零样本 | B. northern pintail | 1 / 1 | 0 | 0 | 0 / 0 | [截图](sqa_06892/ScienceQA-sqa_06892-零样本.png) |

五种模式都选择了针尾鸭。自适应用 1 条示例达到固定 4 条的得分，获取 token 少 2,899。零样本的答案虽然带选项字母，也被记为正确。

## VQAv2

### vqa_03504 · 回答图像背景中有什么

参考答案包含 `mountains`，也有提到树木、岩石或悬崖的版本。

<details>
<summary>查看示例截图 · ActICL 自适应</summary>

![VQAv2 vqa_03504 ActICL 自适应作答截图](vqa_03504/VQAv2-vqa_03504-ActICL自适应.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | mountains | 1 / 1 | 1 | 3,619 | 0 / 4 | [截图](vqa_03504/VQAv2-vqa_03504-ActICL自适应.png) |
| ActICL 固定 4 条 | mountains | 1 / 1 | 4 | 7,784 | 0 / 7 | [截图](vqa_03504/VQAv2-vqa_03504-ActICL固定4条.png) |
| 相似度检索 4 条 | mountains | 1 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_03504/VQAv2-vqa_03504-相似度检索4条.png) |
| 随机选例 4 条 | mountains | 1 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_03504/VQAv2-vqa_03504-随机选例4条.png) |
| 零样本 | mountains | 1 / 1 | 0 | 0 | 0 / 0 | [截图](vqa_03504/VQAv2-vqa_03504-零样本.png) |

五种回答的文本一致，均命中已有参考答案。相比固定 4 条，自适应少用 3 条示例和 4,165 个获取 token。零样本的得分相同。

### vqa_05937 · 判断图中的风格与哪个历史时期相关

截图的多参考答案包含 `victorian`、`baroque` 和 `colonial`。

<details>
<summary>查看示例截图 · ActICL 自适应</summary>

![VQAv2 vqa_05937 ActICL 自适应作答截图](vqa_05937/VQAv2-vqa_05937-ActICL自适应.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | Baroque | 1 / 1 | 1 | 3,563 | 0 / 4 | [截图](vqa_05937/VQAv2-vqa_05937-ActICL自适应.png) |
| ActICL 固定 4 条 | baroque | 1 / 1 | 4 | 7,682 | 0 / 7 | [截图](vqa_05937/VQAv2-vqa_05937-ActICL固定4条.png) |
| 相似度检索 4 条 | 18th century | 0 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_05937/VQAv2-vqa_05937-相似度检索4条.png) |
| 随机选例 4 条 | 1800s | 0 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_05937/VQAv2-vqa_05937-随机选例4条.png) |
| 零样本 | 1800s | 0 / 1 | 0 | 0 | 0 / 0 | [截图](vqa_05937/VQAv2-vqa_05937-零样本.png) |

两种 ActICL 都答出参考列表中的 `baroque`，大小写归一化后同分。相似度检索答了世纪，随机选例和零样本答了年代，均未命中参考词。自适应比固定 4 条少用 4,119 个获取 token，仍保持满分。

### vqa_163316 · 数图中的脸

参考答案为 `2`。

<details>
<summary>查看示例截图 · ActICL 自适应</summary>

![VQAv2 vqa_163316 ActICL 自适应作答截图](vqa_163316/VQAv2-vqa_163316-ActICL自适应.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | 2 | 1 / 1 | 1 | 3,653 | 0 / 4 | [截图](vqa_163316/VQAv2-vqa_163316-ActICL自适应.png) |
| ActICL 固定 4 条 | 2 | 1 / 1 | 4 | 7,686 | 0 / 7 | [截图](vqa_163316/VQAv2-vqa_163316-ActICL固定4条.png) |
| 相似度检索 4 条 | two | 0 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_163316/VQAv2-vqa_163316-相似度检索4条.png) |
| 随机选例 4 条 | 2 | 1 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_163316/VQAv2-vqa_163316-随机选例4条.png) |
| 零样本 | 2 | 1 / 1 | 0 | 0 | 0 / 0 | [截图](vqa_163316/VQAv2-vqa_163316-零样本.png) |

五种回答表达的数量都是二。相似度检索用英文单词 `two`，与唯一参考形式 `2` 未精确匹配，截图记 0 分。其余四种都写成数字并获满分。两种 ActICL 同分，自适应比固定 4 条少用 4,033 个获取 token。

### vqa_62037 · 判断照片是否拍摄于白天

多参考答案中包含 `no`。

<details>
<summary>查看示例截图 · ActICL 自适应</summary>

![VQAv2 vqa_62037 ActICL 自适应作答截图](vqa_62037/VQAv2-vqa_62037-ActICL自适应.png)

</details>

| 作答模式 | 模型回答 | 精确匹配 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | No | 1 / 1 | 1 | 3,672 | 0 / 4 | [截图](vqa_62037/VQAv2-vqa_62037-ActICL自适应.png) |
| ActICL 固定 4 条 | no | 1 / 1 | 4 | 7,831 | 0 / 7 | [截图](vqa_62037/VQAv2-vqa_62037-ActICL固定4条.png) |
| 相似度检索 4 条 | no | 1 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_62037/VQAv2-vqa_62037-相似度检索4条.png) |
| 随机选例 4 条 | no | 1 / 1 | 4 | 0 | 0 / 0 | [截图](vqa_62037/VQAv2-vqa_62037-随机选例4条.png) |
| 零样本 | No | 1 / 1 | 0 | 0 | 0 / 0 | [截图](vqa_62037/VQAv2-vqa_62037-零样本.png) |

五种模式的判断一致，大小写差异没有影响评分。自适应比固定 4 条少用 4,159 个获取 token，零样本也达到相同得分。

## CIFAR-100

### c100_13436 · 识别图中的甲虫

参考类别为 `beetle`。

<details>
<summary>查看示例截图 · ActICL 自适应</summary>

![CIFAR-100 c100_13436 ActICL 自适应作答截图](c100_13436/CIFAR-100-c100_13436-ActICL自适应.png)

</details>

| 作答模式 | 模型回答 | 类别词召回 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | beetle | 100.0% | 1 | 1,630 | 0 / 4 | [截图](c100_13436/CIFAR-100-c100_13436-ActICL自适应.png) |
| ActICL 固定 4 条 | cockroach | 0.0% | 4 | 3,427 | 0 / 7 | [截图](c100_13436/CIFAR-100-c100_13436-ActICL固定4条.png) |
| 相似度检索 4 条 | cockroach | 0.0% | 4 | 0 | 0 / 0 | [截图](c100_13436/CIFAR-100-c100_13436-相似度检索4条.png) |
| 随机选例 4 条 | bug | 0.0% | 4 | 0 | 0 / 0 | [截图](c100_13436/CIFAR-100-c100_13436-随机选例4条.png) |
| 零样本 | Bug | 0.0% | 0 | 0 | 0 / 0 | [截图](c100_13436/CIFAR-100-c100_13436-零样本.png) |

只有自适应模式答出了目标类名。固定 4 条和相似度检索将它判成蟑螂，随机与零样本给出了较泛的 `bug`，三种表述均未命中类别词 `beetle`。就这道题而言，保留 1 条示例的自适应比分别保留 4 条的模式表现更好。

### c100_21593 · 识别图中的蜜蜂

参考类别为 `bee`。

<details>
<summary>查看示例截图 · ActICL 固定 4 条</summary>

![CIFAR-100 c100_21593 ActICL 固定 4 条作答截图](c100_21593/CIFAR-100-c100_21593-ActICL固定4条.png)

</details>

| 作答模式 | 模型回答 | 类别词召回 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | bee | 100.0% | 1 | 1,632 | 0 / 4 | [截图](c100_21593/CIFAR-100-c100_21593-ActICL自适应.png) |
| ActICL 固定 4 条 | bee | 100.0% | 4 | 3,427 | 0 / 7 | [截图](c100_21593/CIFAR-100-c100_21593-ActICL固定4条.png) |
| 相似度检索 4 条 | bee | 100.0% | 4 | 0 | 0 / 0 | [截图](c100_21593/CIFAR-100-c100_21593-相似度检索4条.png) |
| 随机选例 4 条 | bee | 100.0% | 4 | 0 | 0 / 0 | [截图](c100_21593/CIFAR-100-c100_21593-随机选例4条.png) |
| 零样本 | Bee | 100.0% | 0 | 0 | 0 / 0 | [截图](c100_21593/CIFAR-100-c100_21593-零样本.png) |

五种模式都答为蜜蜂。加入示例只改变了本次的示例数量和选例开销，得分相同。自适应比固定 4 条少用 1,795 个获取 token。

### c100_38259 · 识别图中的鼠

参考类别为 `mouse`。

<details>
<summary>查看示例截图 · ActICL 自适应</summary>

![CIFAR-100 c100_38259 ActICL 自适应作答截图](c100_38259/CIFAR-100-c100_38259-ActICL自适应.png)

</details>

| 作答模式 | 模型回答 | 类别词召回 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | mouse | 100.0% | 1 | 1,632 | 0 / 4 | [截图](c100_38259/CIFAR-100-c100_38259-ActICL自适应.png) |
| ActICL 固定 4 条 | mouse | 100.0% | 4 | 3,422 | 0 / 7 | [截图](c100_38259/CIFAR-100-c100_38259-ActICL固定4条.png) |
| 相似度检索 4 条 | mouse | 100.0% | 4 | 0 | 0 / 0 | [截图](c100_38259/CIFAR-100-c100_38259-相似度检索4条.png) |
| 随机选例 4 条 | mouse | 100.0% | 4 | 0 | 0 / 0 | [截图](c100_38259/CIFAR-100-c100_38259-随机选例4条.png) |
| 零样本 | Mouse | 100.0% | 0 | 0 | 0 / 0 | [截图](c100_38259/CIFAR-100-c100_38259-零样本.png) |

五种模式都命中 `mouse`，包括不添加示例的零样本。自适应与固定 4 条同分，获取 token 少 1,790。

### c100_43882 · 将鱼识别为水族鱼

参考类别为 `aquarium fish`，评分按两个类别词的命中比例计。

<details>
<summary>查看示例截图 · ActICL 固定 4 条</summary>

![CIFAR-100 c100_43882 ActICL 固定 4 条作答截图](c100_43882/CIFAR-100-c100_43882-ActICL固定4条.png)

</details>

| 作答模式 | 模型回答 | 类别词召回 | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | fish | 50.0% | 1 | 1,630 | 0 / 4 | [截图](c100_43882/CIFAR-100-c100_43882-ActICL自适应.png) |
| ActICL 固定 4 条 | aquarium fish | 100.0% | 4 | 3,432 | 0 / 7 | [截图](c100_43882/CIFAR-100-c100_43882-ActICL固定4条.png) |
| 相似度检索 4 条 | fish | 50.0% | 4 | 0 | 0 / 0 | [截图](c100_43882/CIFAR-100-c100_43882-相似度检索4条.png) |
| 随机选例 4 条 | fish | 50.0% | 4 | 0 | 0 / 0 | [截图](c100_43882/CIFAR-100-c100_43882-随机选例4条.png) |
| 零样本 | Fish | 50.0% | 0 | 0 | 0 / 0 | [截图](c100_43882/CIFAR-100-c100_43882-零样本.png) |

固定 4 条给出完整的 `aquarium fish`，其余四种只说 `fish`，命中两个类别词中的一个。固定 4 条比自适应多用 1,802 个获取 token，在这道题上补全了细粒度的类别名称。

## Flickr30k

### f30k_05774 · 描述草地上喝饮料的人和木屋

参考描述主要提到躺在草地上的人、饮料和前方的木屋。

<details>
<summary>查看示例截图 · ActICL 固定 4 条</summary>

![Flickr30k f30k_05774 ActICL 固定 4 条作答截图](f30k_05774/Flickr30k-f30k_05774-ActICL固定4条.png)

</details>

| 作答模式 | 模型回答 | CIDEr | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | A person lies on the grass, holding a drink, while two wooden cabins sit nestled among trees under a clear sky. | 0.0461 | 1 | 3,575 | 0 / 4 | [截图](f30k_05774/Flickr30k-f30k_05774-ActICL自适应.png) |
| ActICL 固定 4 条 | A person is lying on the grass, enjoying a drink while looking at two small wooden cabins nestled among trees. | 0.0698 | 4 | 7,696 | 0 / 7 | [截图](f30k_05774/Flickr30k-f30k_05774-ActICL固定4条.png) |
| 相似度检索 4 条 | A person is lying on the grass, holding a drink, with two small wooden cabins situated nearby amidst a lush, green landscape. | 0.0695 | 4 | 0 | 0 / 0 | [截图](f30k_05774/Flickr30k-f30k_05774-相似度检索4条.png) |
| 随机选例 4 条 | A person is relaxing on the grass, holding a drink, with small wooden cabins in the background surrounded by greenery. | 0.0510 | 4 | 0 | 0 / 0 | [截图](f30k_05774/Flickr30k-f30k_05774-随机选例4条.png) |
| 零样本 | A person is relaxing on the grass near two wooden cabins surrounded by a lush green landscape with trees and bushes. | 0.0462 | 0 | 0 | 0 / 0 | [截图](f30k_05774/Flickr30k-f30k_05774-零样本.png) |

固定 4 条和相似度检索都写到了躺在草地、饮料及两座小木屋，两者 CIDEr 只差 0.0003。零样本保留了草地与木屋，省略了饮料。自适应也提及了饮料，但在本题上的 CIDEr 与零样本接近。

### f30k_23894 · 描述露天市场里的红衣男子

参考描述多次提到红衣男子和市场，其中一条明确提到蓝色摊位。

<details>
<summary>查看示例截图 · 随机选例 4 条</summary>

![Flickr30k f30k_23894 随机选例 4 条作答截图](f30k_23894/Flickr30k-f30k_23894-随机选例4条.png)

</details>

| 作答模式 | 模型回答 | CIDEr | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | A man in a red shirt is walking through an outdoor market, where vendors display fresh produce under遮阳篷。 | 0.1183 | 1 | 3,524 | 0 / 4 | [截图](f30k_23894/Flickr30k-f30k_23894-ActICL自适应.png) |
| ActICL 固定 4 条 | A person wearing a red shirt is shopping at an outdoor market under遮阳篷。 | 0.0841 | 4 | 7,723 | 0 / 7 | [截图](f30k_23894/Flickr30k-f30k_23894-ActICL固定4条.png) |
| 相似度检索 4 条 | A man in a red shirt is shopping at an outdoor market under a blue canopy, surrounded by various stalls and people browsing the goods. | 0.0942 | 4 | 0 | 0 / 0 | [截图](f30k_23894/Flickr30k-f30k_23894-相似度检索4条.png) |
| 随机选例 4 条 | A man in a red shirt walks through an outdoor market under a blue canopy. | 0.1189 | 4 | 0 | 0 / 0 | [截图](f30k_23894/Flickr30k-f30k_23894-随机选例4条.png) |
| 零样本 | A man in a red shirt is walking under a blue canopy at an outdoor market, with other people and produce visible in the background. | 0.1036 | 0 | 0 | 0 / 0 | [截图](f30k_23894/Flickr30k-f30k_23894-零样本.png) |

五种回答都识别了红衣人物和市场。随机选例用一句话写出红衣男子走过蓝色遮阳篷，CIDEr 为 0.1189，与自适应的 0.1183 接近。两种 ActICL 回答末尾混用了中英文，固定 4 条的得分在本题五种模式中最低。

### f30k_27015 · 描述对着镜头大笑的人

参考描述涉及大幅微笑、眼睛和头发等细节，头发颜色的说法有差异。

<details>
<summary>查看示例截图 · 随机选例 4 条</summary>

![Flickr30k f30k_27015 随机选例 4 条作答截图](f30k_27015/Flickr30k-f30k_27015-随机选例4条.png)

</details>

| 作答模式 | 模型回答 | CIDEr | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | A person with blonde hair and glasses is smiling widely, showing their teeth, against an outdoor background with blurred vehicles and lights. | 0.0233 | 1 | 3,356 | 0 / 4 | [截图](f30k_27015/Flickr30k-f30k_27015-ActICL自适应.png) |
| ActICL 固定 4 条 | A person with blonde hair, wearing a green shirt, is smiling widely and looking directly at the camera. | 0.0336 | 4 | 7,202 | 0 / 7 | [截图](f30k_27015/Flickr30k-f30k_27015-ActICL固定4条.png) |
| 相似度检索 4 条 | A person with light-colored hair and a green shirt is smiling widely, showing their teeth, with a background that includes a red sign and some blurred vehicles. | 0.0271 | 4 | 0 | 0 / 0 | [截图](f30k_27015/Flickr30k-f30k_27015-相似度检索4条.png) |
| 随机选例 4 条 | A person with red hair and blue eyes is smiling widely, showing their teeth. | 0.1483 | 4 | 0 | 0 / 0 | [截图](f30k_27015/Flickr30k-f30k_27015-随机选例4条.png) |
| 零样本 | The image shows a close-up of a person with light-colored hair, wearing a green shirt, smiling widely with an expressive face. | 0.0166 | 0 | 0 | 0 / 0 | [截图](f30k_27015/Flickr30k-f30k_27015-零样本.png) |

五种模式都抓住了笑容。随机选例还集中写出了红发、蓝眼睛和露齿，与部分参考句的细节重合，本题 CIDEr 最高。自适应、相似度检索和零样本写入了不同的衣着或背景细节，固定 4 条也提到了绿衣和面向镜头。

### f30k_27653 · 描述围桌看笔记本电脑的女性

多条参考描述提到女性看笔记本电脑，其中两条明确写出四位女性。

<details>
<summary>查看示例截图 · 随机选例 4 条</summary>

![Flickr30k f30k_27653 随机选例 4 条作答截图](f30k_27653/Flickr30k-f30k_27653-随机选例4条.png)

</details>

| 作答模式 | 模型回答 | CIDEr | 保留示例 | 获取 token | 工具被拒 / 总调用 | 原图 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ActICL 自适应 | A group of people gather around laptops, seemingly engaged in discussion or collaboration. | 0.0566 | 1 | 3,597 | 0 / 4 | [截图](f30k_27653/Flickr30k-f30k_27653-ActICL自适应.png) |
| ActICL 固定 4 条 | A group of people, including individuals wearing badges, gather around laptops at what appears to be an event or conference setting. | 0.0415 | 4 | 7,743 | 0 / 7 | [截图](f30k_27653/Flickr30k-f30k_27653-ActICL固定4条.png) |
| 相似度检索 4 条 | A group of four women are gathered around a table, engaged in conversation while looking at laptops. | 0.1395 | 4 | 0 | 0 / 0 | [截图](f30k_27653/Flickr30k-f30k_27653-相似度检索4条.png) |
| 随机选例 4 条 | A group of four women are gathered around a table, looking at laptops and engaging in conversation. | 0.1421 | 4 | 0 | 0 / 0 | [截图](f30k_27653/Flickr30k-f30k_27653-随机选例4条.png) |
| 零样本 | A group of people is gathered around a table, looking at laptops and engaging in what appears to be a collaborative or educational activity. | 0.0890 | 0 | 0 | 0 / 0 | [截图](f30k_27653/Flickr30k-f30k_27653-零样本.png) |

随机和相似度检索都明确写出四位女性围桌看电脑，得分分别为 0.1421 和 0.1395。零样本写到了桌子和电脑，但人物仍是泛称。两种 ActICL 也采用泛称，并分别加入讨论协作或会议场景的推测，本题得分较低。
